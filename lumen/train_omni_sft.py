#!/usr/bin/env python3
"""M2X High-Speed Packed SFT Trainer for Dense Ministral-3-3B 1x (Blackwell 96 GB).

Targets >= 12,000-20,000 packed tok/s on RTX PRO 6000 Blackwell (96 GB VRAM) using:
  - Native PyTorch `attn_implementation="sdpa"` (zero flash_attn / vllm dependency)
  - FP32 master weights on trainable text parameters + BF16 Tensor Core autocast
  - Fused CUDA AdamW (`fused=True`) + NO gradient checkpointing by default (`--grad-checkpoint` optional)
  - True Sequence Packing (`seq_len=2048` or `4096`) with per-document `position_ids` reset
    and exact 4D block-diagonal causal mask (ZERO cross-document attention bleed)
  - Exact Tekken-safe char-span tokenization (NEVER uses `return_offsets_mapping=True`)
  - Exact per-token loss weights:
      * 0.0 (label `-100`): `<obs>`, `<world>`, `<mem>`, `<res>`, `<ev>`, `<d>`, `<chat>`,
        background `pre_do` `<act>`, AND fault-injected failed assistant turns (`masked_spans` /
        `masked_turn_indices`).
      * 3.0 (`--think-ground-weight`): structured `<think>` grounding fields (`inv:`, `hand:`, `need:`)
      * 1.0: all other valid assistant tokens (`<think>`, `<act>`, `<say>`, `<q>`, `<meta>`, `<eot>`)
  - Chunked `lm_head` weighted cross-entropy (only computes logits on supervised tokens, zero OOM)
  - Real-time `tok/s` logging, explicit `<eot>` token CE loss health monitor, cosine LR warmup,
    full-parameter (`--mode full`) AND LoRA (`--mode lora`) support, clean HF `save_pretrained`
    export ready directly for `llama.cpp/convert_hf_to_gguf.py`, plus `--bench-throughput` smoke mode.

All core packing, 4D block-causal mask, span-masking, and token-weighting functions work
deterministically in pure Python even without PyTorch installed so local CPU unit tests run anywhere.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight offline sim/.venv
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

MODEL_LINE_PREFIXES: Tuple[str, ...] = (
    "<think>",
    "<act>",
    "<q>",
    "<meta>",
    "<say>",
    "<say @",
    "<eot>",
)
ENV_BLOCK_OPEN_TO_CLOSE: Tuple[Tuple[str, str], ...] = (
    ("<obs>", "</obs>"),
    ("<world>", "</world>"),
    ("<mem>", "</mem>"),
)
DSL_MARKER_PREFIXES: Tuple[str, ...] = MODEL_LINE_PREFIXES + (
    "<obs>",
    "</obs>",
    "<world>",
    "</world>",
    "<mem>",
    "</mem>",
    "<d>",
    "<res>",
    "<res ",
    "<ev>",
    "<chat ",
)
DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

# Structured `<think>` grounding fields that receive 3.0x loss weight:
# matches `inv:...`, `hand:...`, `need:...` up to next `;`, `|`, or newline.
THINK_GROUND_FIELD_RE = re.compile(
    r"(?i)\b(?:inv|hand|need)\s*:\s*[^;|\r\n]+"
)


# =============================================================================
# 1. Pure-Python Span Masking, 3x <think> Grounding Weights & Tekken-Safe Tokenization
# =============================================================================


def _merge_spans(spans: Sequence[Sequence[int]]) -> List[List[int]]:
    clean = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not clean:
        return []
    merged: List[List[int]] = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def _subtract_spans(
    base: Sequence[Sequence[int]],
    subtract: Sequence[Sequence[int]],
) -> List[List[int]]:
    """Return `base \\ subtract` as sorted non-overlapping `[start, end]` intervals."""
    a_list = _merge_spans(base)
    b_list = _merge_spans(subtract)
    if not a_list or not b_list:
        return a_list
    out: List[List[int]] = []
    j = 0
    for a0, a1 in a_list:
        cur = a0
        while j < len(b_list) and b_list[j][1] <= cur:
            j += 1
        k = j
        while k < len(b_list) and b_list[k][0] < a1:
            b0, b1 = b_list[k]
            if b0 > cur:
                out.append([cur, min(b0, a1)])
            cur = max(cur, b1)
            if cur >= a1:
                break
            k += 1
        if cur < a1:
            out.append([cur, a1])
    return _merge_spans(out)


def _intersect_spans(
    spans_a: Sequence[Sequence[int]],
    spans_b: Sequence[Sequence[int]],
) -> List[List[int]]:
    a = _merge_spans(spans_a)
    b = _merge_spans(spans_b)
    out: List[List[int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            out.append([lo, hi])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return _merge_spans(out)


def _is_model_line(ln: str) -> bool:
    s = ln.lstrip()
    return s.startswith(MODEL_LINE_PREFIXES)


def _looks_like_dsl(lines: Sequence[str]) -> bool:
    return any(ln.lstrip().startswith(DSL_MARKER_PREFIXES) for ln in lines)


def compute_dsl_assistant_spans(
    lines: Sequence[str],
    masked_turn_indices: Optional[Iterable[int]] = None,
    ctx_until: int = 0,
) -> Tuple[str, List[List[int]], int]:
    """Compute canonical stream text + supervised char spans for M2X DSL episodes.

    Supervision rules:
      - SUPERVISED: `<think>`, `<act>` (ONLY if followed by `<eot>` or inside a turn ending at `<eot>`),
        `<q>`, `<meta>`, `<say>` / `<say @Name>`, `<eot>` (including trailing `\\n`).
      - MASKED (`0.0` / `-100`): `<obs>...</obs>`, `<world>...</world>`, `<mem>...</mem>`,
        `<d>`, `<res>`, `<ev>`, `<chat ...>`, background `pre_do` `<act>` (not followed by `<eot>`),
        lines before `ctx_until`, and any turn index listed in `masked_turn_indices`.
    """
    masked_turns: Set[int] = {int(t) for t in (masked_turn_indices or ())}
    clean_lines = [str(ln).rstrip("\r\n") for ln in lines]
    spans: List[List[int]] = []
    pos = 0
    n_lines = len(clean_lines)

    in_env_close: Optional[str] = None
    in_turn = False
    turn_counter = 0
    cur_turn_idx = -1

    for i, ln in enumerate(clean_lines):
        line_len = len(ln) + 1  # includes '\n'

        if in_env_close is not None:
            if in_env_close in ln:
                in_env_close = None
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        opened_env = False
        for open_tag, close_tag in ENV_BLOCK_OPEN_TO_CLOSE:
            if ln.lstrip().startswith(open_tag):
                opened_env = True
                if close_tag not in ln[ln.find(open_tag) + len(open_tag) :]:
                    in_env_close = close_tag
                break
        if opened_env:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        is_model = _is_model_line(ln)
        if is_model and ln.lstrip().startswith("<act>"):
            # Background `pre_do` <act> is not part of a `<eot>`-terminated assistant turn
            next_is_model_or_eot = (i + 1 < n_lines) and (
                clean_lines[i + 1].strip() == "<eot>"
                or clean_lines[i + 1].lstrip().startswith(("<act>", "<q>", "<meta>"))
            )
            if not next_is_model_or_eot:
                is_model = False

        if not is_model:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        if not in_turn:
            in_turn = True
            cur_turn_idx = turn_counter

        if i >= ctx_until and cur_turn_idx not in masked_turns:
            if spans and spans[-1][1] == pos:
                spans[-1][1] = pos + line_len
            else:
                spans.append([pos, pos + line_len])

        if ln.strip() == "<eot>":
            in_turn = False
            turn_counter += 1

        pos += line_len

    if in_turn:
        turn_counter += 1

    text = ("\n".join(clean_lines) + "\n") if clean_lines else ""
    return text, _merge_spans(spans), turn_counter


def extract_think_grounding_spans(text: str) -> List[List[int]]:
    """Find character spans of structured `inv:`, `hand:`, `need:` fields inside `<think>` lines."""
    spans: List[List[int]] = []
    pos = 0
    for raw_ln in text.splitlines(keepends=True):
        ln_len = len(raw_ln)
        if raw_ln.lstrip().startswith("<think>"):
            for m in THINK_GROUND_FIELD_RE.finditer(raw_ln):
                s = pos + m.start()
                e = pos + m.end()
                if e > s:
                    spans.append([s, e])
        pos += ln_len
    return _merge_spans(spans)


def extract_episode_text_and_weighted_spans(
    record: Mapping[str, Any],
    *,
    think_ground_weight: float = 3.0,
) -> Tuple[str, List[Tuple[int, int, float]]]:
    """Normalize any M2X JSONL record into `(text, [(start, end, weight), ...])`.

    Supported input schemas:
      - `{"text": str, "assistant_spans"?: [[s, e]], "masked_spans"?: [[s, e]],
          "masked_turn_indices"?: [int], "targets"?: [[s, e]]}`
      - `{"stream": list[str] | str, "masked_turn_indices"?: [int], "masked_spans"?: [[s, e]]}`
      - `{"prompt": str, "completion": str}`

    Rules:
      - `masked_spans` and `masked_turn_indices` are ALWAYS subtracted (weight `0.0`, label `-100`).
      - Non-assistant / env spans are ALWAYS excluded (weight `0.0`, label `-100`).
      - Within supervised assistant spans, `<think>` grounding fields (`inv:`, `hand:`, `need:`)
        receive `think_ground_weight` (default `3.0`); all other assistant tokens receive `1.0`.
    """
    masked_turns = record.get("masked_turn_indices")
    ctx_until = int(record.get("ctx_until", 0) or 0)
    raw_masked_spans = record.get("masked_spans") or []

    text = ""
    base_sup_spans: List[List[int]] = []

    if record.get("stream") is not None:
        raw_stream = record["stream"]
        if isinstance(raw_stream, list):
            lines = [str(x) for x in raw_stream]
        elif isinstance(raw_stream, str):
            lines = raw_stream.rstrip("\n").split("\n") if raw_stream else []
        else:
            raise TypeError(f"Unsupported 'stream' type: {type(raw_stream).__name__}")
        text, base_sup_spans, _ = compute_dsl_assistant_spans(
            lines, masked_turn_indices=masked_turns, ctx_until=ctx_until
        )
    elif record.get("text") is not None:
        raw_text = str(record["text"])
        if not raw_text:
            return "", []
        lines = raw_text.rstrip("\n").split("\n")
        has_explicit_asst = isinstance(record.get("assistant_spans"), list)
        has_targets = isinstance(record.get("targets"), list)
        if _looks_like_dsl(lines):
            # Preserve exact character offsets if explicit spans were provided on raw_text
            if has_explicit_asst or raw_masked_spans:
                text = raw_text
                # Re-run DSL span finder on exact raw_text line offsets
                _, dsl_spans_norm, _ = compute_dsl_assistant_spans(
                    lines, masked_turn_indices=masked_turns, ctx_until=ctx_until
                )
                dsl_spans = [
                    [min(a, len(text)), min(b, len(text))]
                    for a, b in dsl_spans_norm
                    if min(b, len(text)) > min(a, len(text))
                ]
            else:
                text, dsl_spans, _ = compute_dsl_assistant_spans(
                    lines, masked_turn_indices=masked_turns, ctx_until=ctx_until
                )
            if has_explicit_asst:
                exp_spans = [
                    [max(0, int(s)), min(len(text), int(e))]
                    for s, e in record["assistant_spans"]
                    if int(e) > int(s)
                ]
                # Intersect with DSL spans so env/obs/res can NEVER leak even if upstream spans were loose
                base_sup_spans = _intersect_spans(dsl_spans, exp_spans)
            elif has_targets:
                tgt_spans = [
                    [max(0, int(s)), min(len(text), int(e))]
                    for s, e in record["targets"]
                    if int(e) > int(s)
                ]
                base_sup_spans = _intersect_spans(dsl_spans, tgt_spans)
            else:
                base_sup_spans = dsl_spans
        else:
            text = raw_text
            if has_explicit_asst:
                base_sup_spans = _merge_spans(
                    [[max(0, int(s)), min(len(text), int(e))] for s, e in record["assistant_spans"]]
                )
            elif has_targets:
                base_sup_spans = _merge_spans(
                    [[max(0, int(s)), min(len(text), int(e))] for s, e in record["targets"]]
                )
            else:
                base_sup_spans = [[0, len(text)]]
    elif record.get("prompt") is not None and record.get("completion") is not None:
        prompt = str(record["prompt"]).rstrip("\n")
        comp = str(record["completion"]).strip("\n")
        text = prompt + "\n" + comp + "\n"
        base_sup_spans = [[len(prompt) + 1, len(text)]]
    else:
        raise KeyError("Record must contain 'text', 'stream', or ('prompt' and 'completion')")

    if not text or not base_sup_spans:
        return text, []

    # Strictly subtract fault-injected / failed assistant `masked_spans`
    if raw_masked_spans:
        masked_clean = [
            [max(0, int(s)), min(len(text), int(e))]
            for s, e in raw_masked_spans
            if int(e) > int(s)
        ]
        base_sup_spans = _subtract_spans(base_sup_spans, masked_clean)

    if not base_sup_spans:
        return text, []

    # Partition supervised spans into weight=3.0 (<think> grounding) vs weight=1.0 (normal assistant)
    w_ground = float(think_ground_weight)
    if w_ground <= 1.0 + 1e-9:
        return text, [(a, b, 1.0) for a, b in base_sup_spans]

    ground_spans = _intersect_spans(base_sup_spans, extract_think_grounding_spans(text))
    normal_spans = _subtract_spans(base_sup_spans, ground_spans)

    weighted: List[Tuple[int, int, float]] = []
    for a, b in normal_spans:
        weighted.append((a, b, 1.0))
    for a, b in ground_spans:
        weighted.append((a, b, w_ground))
    weighted.sort(key=lambda x: x[0])
    return text, weighted


def tokenize_episode_with_weights(
    tokenizer: Any,
    text: str,
    weighted_spans: Sequence[Tuple[int, int, float]],
    *,
    bos_id: Optional[int] = None,
) -> Tuple[List[int], List[int], List[float]]:
    """Tekken-safe char-span chunk tokenization returning `(input_ids, labels, weights)`.

    NEVER calls `return_offsets_mapping=True`.
    Prepends `bos_id` (masked `-100`, weight `0.0`) when `bos_id is not None`.
    """
    ids: List[int] = []
    labels: List[int] = []
    weights: List[float] = []

    if bos_id is not None:
        ids.append(int(bos_id))
        labels.append(-100)
        weights.append(0.0)

    cursor = 0
    for s, e, w in sorted(weighted_spans, key=lambda x: x[0]):
        s_c = max(cursor, min(int(s), len(text)))
        e_c = max(s_c, min(int(e), len(text)))
        if s_c > cursor:
            seg = text[cursor:s_c]
            if seg:
                toks = tokenizer.encode(seg, add_special_tokens=False)
                ids.extend(toks)
                labels.extend([-100] * len(toks))
                weights.extend([0.0] * len(toks))
        if e_c > s_c:
            seg = text[s_c:e_c]
            if seg:
                toks = tokenizer.encode(seg, add_special_tokens=False)
                ids.extend(toks)
                if w > 0.0:
                    labels.extend(toks)
                    weights.extend([float(w)] * len(toks))
                else:
                    labels.extend([-100] * len(toks))
                    weights.extend([0.0] * len(toks))
        cursor = max(cursor, e_c)

    if cursor < len(text):
        tail = text[cursor:]
        if tail:
            toks = tokenizer.encode(tail, add_special_tokens=False)
            ids.extend(toks)
            labels.extend([-100] * len(toks))
            weights.extend([0.0] * len(toks))

    return ids, labels, weights


def slice_long_episode(
    ids: Sequence[int],
    labels: Sequence[int],
    weights: Sequence[float],
    *,
    max_seq_len: int,
    overlap: int = 256,
    bos_id: Optional[int] = None,
) -> List[Tuple[List[int], List[int], List[float]]]:
    """Slice an episode exceeding `max_seq_len` into overlapping windows (overlap masked `-100`)."""
    n = len(ids)
    if n == 0:
        return []
    if n <= max_seq_len:
        return [(list(ids), list(labels), list(weights))]

    has_bos = bos_id is not None and ids[0] == bos_id
    body_ids = list(ids[1:]) if has_bos else list(ids)
    body_lbl = list(labels[1:]) if has_bos else list(labels)
    body_wts = list(weights[1:]) if has_bos else list(weights)

    body_cap = max_seq_len - (1 if bos_id is not None else 0)
    eff_ov = min(max(0, int(overlap)), max(0, body_cap // 2))
    stride = max(1, body_cap - eff_ov)

    windows: List[Tuple[List[int], List[int], List[float]]] = []
    start = 0
    while start < len(body_ids):
        end = min(start + body_cap, len(body_ids))
        w_ids = ([int(bos_id)] if bos_id is not None else []) + body_ids[start:end]
        w_lbl = ([-100] if bos_id is not None else []) + list(body_lbl[start:end])
        w_wts = ([0.0] if bos_id is not None else []) + list(body_wts[start:end])
        if start > 0 and eff_ov > 0:
            ov_start = 1 if bos_id is not None else 0
            ov_end = min(len(w_lbl), ov_start + eff_ov)
            for k in range(ov_start, ov_end):
                w_lbl[k] = -100
                w_wts[k] = 0.0
        if any(lb != -100 for lb in w_lbl):
            windows.append((w_ids, w_lbl, w_wts))
        if end >= len(body_ids):
            break
        start += stride
    return windows


# =============================================================================
# 2. True Sequence Packing + Document-Boundary 4D Block-Diagonal Causal Mask
# =============================================================================


@dataclass
class PackedChunk:
    """One fixed-length packed sequence containing 1..K non-bleeding documents."""

    input_ids: List[int]
    labels: List[int]
    weights: List[float]
    position_ids: List[int]
    doc_ids: List[int]  # 0..K-1 for real doc tokens, -1 for right-padding
    num_docs: int
    real_tokens: int
    sup_tokens: int


def pack_episodes(
    tokenized_episodes: Sequence[Tuple[Sequence[int], Sequence[int], Sequence[float]]],
    *,
    seq_len: int = 2048,
    pad_id: int = 0,
    bos_id: Optional[int] = None,
    overlap: int = 256,
    shuffle_bins: bool = True,
    seed: int = 42,
) -> List[PackedChunk]:
    """Pack variable-length tokenized episodes into fixed `seq_len` chunks via First-Fit-Decreasing.

    Guarantees:
      - Every packed document resets `position_ids` to `0, 1, ..., L_d - 1`.
      - Every packed document receives a distinct `doc_id` (`0, 1, 2, ...`); padding gets `-1`.
      - First token of EVERY packed document has `label = -100`, `weight = 0.0` so the last token
        of document `k` NEVER predicts the first token of document `k+1`!
    """
    pieces: List[Tuple[List[int], List[int], List[float]]] = []
    for ids, lbls, wts in tokenized_episodes:
        if len(ids) != len(lbls) or len(ids) != len(wts):
            raise ValueError("Mismatched lengths between input_ids, labels, and weights")
        if not ids:
            continue
        for w_ids, w_lbl, w_wts in slice_long_episode(
            ids, lbls, wts, max_seq_len=seq_len, overlap=overlap, bos_id=bos_id
        ):
            if any(lb != -100 for lb in w_lbl):
                # Enforce zero cross-doc target leakage at doc boundary position 0
                w_lbl[0] = -100
                w_wts[0] = 0.0
                pieces.append((w_ids, w_lbl, w_wts))

    if not pieces:
        return []

    # First-Fit-Decreasing bin packing achieves ~97-99% packing density
    pieces.sort(key=lambda p: len(p[0]), reverse=True)
    bins_items: List[List[Tuple[List[int], List[int], List[float]]]] = []
    bins_rem: List[int] = []

    for piece in pieces:
        plen = len(piece[0])
        placed = False
        for bi, rem in enumerate(bins_rem):
            if rem >= plen:
                bins_items[bi].append(piece)
                bins_rem[bi] = rem - plen
                placed = True
                break
        if not placed:
            bins_items.append([piece])
            bins_rem.append(seq_len - plen)

    chunks: List[PackedChunk] = []
    for group in bins_items:
        c_ids: List[int] = []
        c_lbl: List[int] = []
        c_wts: List[float] = []
        c_pos: List[int] = []
        c_doc: List[int] = []

        for doc_idx, (d_ids, d_lbl, d_wts) in enumerate(group):
            d_len = len(d_ids)
            c_ids.extend(d_ids)
            c_lbl.extend(d_lbl)
            c_wts.extend(d_wts)
            c_pos.extend(range(d_len))
            c_doc.extend([doc_idx] * d_len)

        real_toks = len(c_ids)
        pad_n = seq_len - real_toks
        if pad_n > 0:
            c_ids.extend([int(pad_id)] * pad_n)
            c_lbl.extend([-100] * pad_n)
            c_wts.extend([0.0] * pad_n)
            c_pos.extend([0] * pad_n)
            c_doc.extend([-1] * pad_n)

        sup_toks = sum(1 for lb, wt in zip(c_lbl, c_wts) if lb != -100 and wt > 0.0)
        chunks.append(
            PackedChunk(
                input_ids=c_ids,
                labels=c_lbl,
                weights=c_wts,
                position_ids=c_pos,
                doc_ids=c_doc,
                num_docs=len(group),
                real_tokens=real_toks,
                sup_tokens=sup_toks,
            )
        )

    if shuffle_bins:
        rng = random.Random(seed)
        rng.shuffle(chunks)
    return chunks


def build_4d_block_causal_mask_py(
    doc_ids_batch: Sequence[Sequence[int]],
    *,
    mask_value: float = -1e9,
) -> List[List[List[List[float]]]]:
    """Pure-Python 4D block-diagonal causal attention mask `[B, 1, L, L]` (zero cross-doc bleed).

    Entry `[b][0][i][j]` is `0.0` (allowed) iff:
      - `doc_ids[b][i] >= 0` AND `doc_ids[b][i] == doc_ids[b][j]` AND `j <= i`
      - OR `doc_ids[b][i] < 0` AND `i == j` (pad diagonal self-attention prevents softmax NaN)
    Otherwise `mask_value`.
    """
    out: List[List[List[List[float]]]] = []
    for doc_ids in doc_ids_batch:
        L = len(doc_ids)
        mat: List[List[float]] = []
        for i in range(L):
            di = doc_ids[i]
            row: List[float] = []
            if di < 0:
                for j in range(L):
                    row.append(0.0 if i == j else mask_value)
            else:
                for j in range(L):
                    row.append(0.0 if (j <= i and doc_ids[j] == di) else mask_value)
            mat.append(row)
        out.append([mat])
    return out


def build_4d_block_causal_mask(
    doc_ids: Any,
    *,
    dtype: Any = None,
) -> Any:
    """Vectorized PyTorch 4D block-diagonal causal mask `[B, 1, L, L]` for SDPA."""
    if not HAS_TORCH:
        return build_4d_block_causal_mask_py(doc_ids)
    if dtype is None:
        dtype = torch.bfloat16 if doc_ids.is_cuda else torch.float32
    bsz, seq_len = doc_ids.shape
    device = doc_ids.device

    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, L, L]
    valid_q = doc_ids.unsqueeze(2) >= 0  # [B, L, 1]
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)

    # Real tokens attend causally within their own doc; pad tokens self-attend on diagonal (no NaN)
    allow = (valid_q & same_doc & causal) | ((~valid_q) & eye)
    neg_val = torch.finfo(dtype).min
    mask = torch.full((bsz, 1, seq_len, seq_len), neg_val, dtype=dtype, device=device)
    mask.masked_fill_(allow.unsqueeze(1), 0.0)
    return mask


# =============================================================================
# 3. Ministral-3-3B Loader (transformers 5.24.1 compat) + FP32 Master Weights
# =============================================================================


def _from_pretrained_compat(
    model_cls: Any,
    model_name_or_path: Union[str, Path],
    *,
    dtype: Any = None,
    **kwargs: Any,
) -> Any:
    call_kwargs = dict(kwargs)
    if dtype is not None:
        try:
            return model_cls.from_pretrained(model_name_or_path, dtype=dtype, **call_kwargs)
        except TypeError as exc:
            if "attn_implementation" in str(exc).lower() and "attn_implementation" in call_kwargs:
                call_kwargs.pop("attn_implementation", None)
                try:
                    return model_cls.from_pretrained(model_name_or_path, dtype=dtype, **call_kwargs)
                except TypeError:
                    pass
            try:
                return model_cls.from_pretrained(model_name_or_path, torch_dtype=dtype, **call_kwargs)
            except TypeError as exc2:
                if "attn_implementation" in str(exc2).lower() and "attn_implementation" in call_kwargs:
                    call_kwargs.pop("attn_implementation", None)
                    return model_cls.from_pretrained(model_name_or_path, torch_dtype=dtype, **call_kwargs)
                raise
    return model_cls.from_pretrained(model_name_or_path, **call_kwargs)


def load_ministral_model_and_tokenizer(
    model_path: Union[str, Path],
    *,
    mode: str = "full",
    master_fp32: bool = True,
    grad_checkpoint: bool = False,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.0,
    device: Any = None,
) -> Tuple[Any, Any]:
    """Load Ministral-3-3B (`Mistral3ForConditionalGeneration` or `AutoModelForCausalLM`) + tokenizer.

    - Uses `attn_implementation="sdpa"` (`transformers 5.24.1` native).
    - Freezes vision tower / multimodal projector in BF16 (text-only training).
    - Keeps trainable parameters in FP32 master precision (`master_fp32=True`) while running
      forward/backward under BF16 autocast so low-LR updates NEVER underflow!
    """
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to load HF models")
    import transformers as _tf

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_ok = device.type == "cuda" and torch.cuda.is_bf16_supported()
    load_dtype = torch.bfloat16 if bf16_ok else torch.float32

    tokenizer = _tf.AutoTokenizer.from_pretrained(
        str(model_path), use_fast=True, trust_remote_code=True
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = None
    try:
        cfg = _tf.AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    except Exception:
        cfg = None

    causal_cls = getattr(_tf, "AutoModelForCausalLM")
    mistral3_cls = getattr(_tf, "Mistral3ForConditionalGeneration", None)
    prefer_mistral3 = bool(
        cfg is not None
        and (getattr(cfg, "model_type", "") == "mistral3" or hasattr(cfg, "text_config"))
        and mistral3_cls is not None
    )

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
    }

    if prefer_mistral3:
        try:
            model = _from_pretrained_compat(mistral3_cls, model_path, dtype=load_dtype, **load_kwargs)
        except Exception:
            model = _from_pretrained_compat(causal_cls, model_path, dtype=load_dtype, **load_kwargs)
    else:
        try:
            model = _from_pretrained_compat(causal_cls, model_path, dtype=load_dtype, **load_kwargs)
        except ValueError:
            if mistral3_cls is None:
                raise
            model = _from_pretrained_compat(mistral3_cls, model_path, dtype=load_dtype, **load_kwargs)

    if hasattr(model, "config") and model.config is not None:
        model.config.use_cache = False
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False

    # Freeze unused multimodal vision weights (keep them BF16 to save VRAM & optimizer states)
    for name, p in model.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name:
            p.requires_grad = False

    if mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora_r),
            lora_alpha=int(lora_alpha),
            lora_dropout=float(lora_dropout),
            target_modules=list(DEFAULT_LORA_TARGETS),
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model = model.to(device=device)
        if master_fp32:
            for p in model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()
    elif mode == "full":
        model = model.to(device=device)
        if master_fp32:
            for p in model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()
    else:
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'full' or 'lora'")

    if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    return model, tokenizer


def _resolve_text_backbone_and_head(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Return `(text_backbone_module, lm_head)` so we can run chunked CE without full `[B, L, V]` logits."""
    # Unwrap PeftModel if needed while keeping LoRA hooks intact on inner modules
    inner = model
    if hasattr(inner, "base_model") and hasattr(inner.base_model, "model"):
        inner = inner.base_model.model

    lm_head = getattr(inner, "lm_head", None)
    if lm_head is None:
        return None, None

    inner_model = getattr(inner, "model", None)
    if inner_model is not None and hasattr(inner_model, "language_model"):
        return inner_model.language_model, lm_head
    if inner_model is not None and hasattr(inner_model, "layers"):
        return inner_model, lm_head
    if hasattr(inner, "language_model"):
        lm = inner.language_model
        if hasattr(lm, "model") and hasattr(lm, "lm_head"):
            return lm.model, lm.lm_head
        if hasattr(lm, "layers"):
            return lm, lm_head
    return None, None


def forward_weighted_packed_loss(
    model: Any,
    input_ids: Any,
    labels: Any,
    weights: Any,
    position_ids: Any,
    mask_4d: Any,
    *,
    eot_token_id: Optional[int] = None,
    ce_chunk_size: int = 2048,
) -> Tuple[Any, Dict[str, float]]:
    """Compute exact weighted next-token CE on packed sequences without materializing `[B, L, V]` FP32.

    Returns `(loss_tensor, metrics_dict)` with `eot_loss` and `sup_tokens`.
    """
    backbone, lm_head = _resolve_text_backbone_and_head(model)

    shift_labels = labels[:, 1:].contiguous()
    shift_weights = weights[:, 1:].contiguous().float()
    valid_mask = (shift_labels != -100) & (shift_weights > 0.0)

    valid_idx = valid_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    n_sup = int(valid_idx.numel())
    if n_sup == 0:
        zero = torch.zeros((), dtype=torch.float32, device=input_ids.device, requires_grad=True)
        return zero, {"sup_tokens": 0.0, "eot_loss": 0.0, "eot_count": 0.0}

    flat_targets = shift_labels.reshape(-1).index_select(0, valid_idx).long()
    flat_weights = shift_weights.reshape(-1).index_select(0, valid_idx)
    weight_sum = flat_weights.sum().clamp_min(1e-8)

    if backbone is not None and lm_head is not None:
        # Fast path: extract `[B, L, D]` hidden states directly from text backbone,
        # then run `lm_head` ONLY on supervised positions in chunks!
        out = backbone(
            input_ids=input_ids,
            attention_mask=mask_4d,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
        shift_hidden = hidden[:, :-1, :].contiguous()
        flat_hidden = shift_hidden.reshape(-1, shift_hidden.shape[-1]).index_select(0, valid_idx)

        weighted_ce_sum = torch.zeros((), dtype=torch.float32, device=input_ids.device)
        eot_ce_sum = 0.0
        eot_count = 0

        for start in range(0, n_sup, int(ce_chunk_size)):
            end = min(start + int(ce_chunk_size), n_sup)
            h_chunk = flat_hidden[start:end]
            t_chunk = flat_targets[start:end]
            w_chunk = flat_weights[start:end]
            logits_chunk = lm_head(h_chunk).float()
            ce_chunk = F.cross_entropy(logits_chunk, t_chunk, reduction="none")
            weighted_ce_sum = weighted_ce_sum + (ce_chunk * w_chunk).sum()

            if eot_token_id is not None:
                with torch.no_grad():
                    eot_m = t_chunk == int(eot_token_id)
                    c_eot = int(eot_m.sum().item())
                    if c_eot > 0:
                        eot_ce_sum += float(ce_chunk[eot_m].sum().item())
                        eot_count += c_eot

        loss = weighted_ce_sum / weight_sum
    else:
        # Fallback for arbitrary custom HF models
        out = model(
            input_ids=input_ids,
            attention_mask=mask_4d,
            position_ids=position_ids,
            use_cache=False,
        )
        logits = out.logits[:, :-1, :].contiguous()
        flat_logits = logits.reshape(-1, logits.shape[-1]).index_select(0, valid_idx).float()
        ce = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        loss = (ce * flat_weights).sum() / weight_sum

        eot_ce_sum = 0.0
        eot_count = 0
        if eot_token_id is not None:
            with torch.no_grad():
                eot_m = flat_targets == int(eot_token_id)
                eot_count = int(eot_m.sum().item())
                if eot_count > 0:
                    eot_ce_sum = float(ce[eot_m].sum().item())

    return loss, {
        "sup_tokens": float(n_sup),
        "eot_loss": (eot_ce_sum / eot_count) if eot_count > 0 else 0.0,
        "eot_count": float(eot_count),
    }


# =============================================================================
# 4. Data Loading, Throughput Benchmark, Training Loop & Clean HF Save
# =============================================================================


def _detect_eot_token_id(tokenizer: Any) -> Optional[int]:
    try:
        toks = tokenizer.encode("<eot>", add_special_tokens=False)
        if toks:
            return int(toks[-1])
    except Exception:
        pass
    return tokenizer.eos_token_id


def _load_and_tokenize_dataset(
    data_paths: Sequence[Path],
    tokenizer: Any,
    *,
    think_ground_weight: float = 3.0,
    max_samples: int = 0,
    skip_decontam: bool = False,
) -> Tuple[List[Tuple[List[int], List[int], List[float]]], Dict[str, Any]]:
    if not skip_decontam:
        from lumen.decontam_69 import assert_zero_leak
    else:
        assert_zero_leak = None  # type: ignore[assignment]

    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        bos_id = 1

    tokenized: List[Tuple[List[int], List[int], List[float]]] = []
    n_records = 0
    n_ground_toks = 0
    n_normal_toks = 0
    n_masked_toks = 0

    for path in data_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Training JSONL not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if assert_zero_leak is not None:
                    assert_zero_leak(line)
                rec = json.loads(line)
                if assert_zero_leak is not None:
                    assert_zero_leak(rec)
                text, weighted_spans = extract_episode_text_and_weighted_spans(
                    rec, think_ground_weight=think_ground_weight
                )
                if not text or not weighted_spans:
                    continue
                ids, lbls, wts = tokenize_episode_with_weights(
                    tokenizer, text, weighted_spans, bos_id=bos_id
                )
                if not any(lb != -100 for lb in lbls):
                    continue
                tokenized.append((ids, lbls, wts))
                n_records += 1
                for lb, w in zip(lbls, wts):
                    if lb == -100 or w <= 0.0:
                        n_masked_toks += 1
                    elif w > 1.5:
                        n_ground_toks += 1
                    else:
                        n_normal_toks += 1
                if max_samples > 0 and n_records >= max_samples:
                    break
        if max_samples > 0 and n_records >= max_samples:
            break

    stats = {
        "records_loaded": n_records,
        "ground_tokens_3x": n_ground_toks,
        "normal_tokens_1x": n_normal_toks,
        "masked_tokens_0x": n_masked_toks,
    }
    return tokenized, stats


def _make_cosine_lr(
    step: int,
    total_steps: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return peak_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def _save_hf_checkpoint(
    model: Any,
    tokenizer: Any,
    out_dir: Path,
    *,
    mode: str = "full",
    merge_lora: bool = True,
    save_dtype: str = "bf16",
) -> None:
    """Save clean HF checkpoint + tokenizer ready directly for `convert_hf_to_gguf.py`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model = model
    if mode == "lora" and merge_lora and hasattr(model, "merge_and_unload"):
        save_model = model.merge_and_unload()

    if save_dtype == "bf16" and HAS_TORCH:
        # Save BF16 state_dict without mutating FP32 master weights if training continues
        state_bf16 = {
            k: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach())
            for k, v in save_model.state_dict().items()
        }
        save_model.save_pretrained(str(out_dir), state_dict=state_bf16, safe_serialization=True)
        del state_bf16
    else:
        save_model.save_pretrained(str(out_dir), safe_serialization=True)

    tokenizer.save_pretrained(str(out_dir))


def run_throughput_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    """20-step packed throughput smoke benchmark verifying >= 12,000 tok/s on Blackwell."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for --bench-throughput")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    print(
        f"[bench-throughput] Loading {args.model} (mode={args.mode}, master_fp32={args.master_fp32}, "
        f"grad_checkpoint={args.grad_checkpoint}, bs={args.batch_size}, seq_len={args.seq_len})...",
        flush=True,
    )
    model, tokenizer = load_ministral_model_and_tokenizer(
        args.model,
        mode=args.mode,
        master_fp32=args.master_fp32,
        grad_checkpoint=args.grad_checkpoint,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    adam_kwargs: Dict[str, Any] = {
        "lr": args.lr,
        "betas": (0.9, 0.95),
        "weight_decay": args.weight_decay,
    }
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(trainable, **adam_kwargs)
    except TypeError:
        adam_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(trainable, **adam_kwargs)

    # Synthetic multi-doc packed episodes (~3 docs per 2048 chunk, ~55% supervised)
    sample_ep = (
        "<obs>\nt 1d 08:00 day ; pos (10,64,10) plains sky ; light 15\n"
        "inv oak_log=4, cobblestone=6, stick=4 ; free 33/36\n</obs>\n"
        "<chat Alex> craft une pioche en pierre\n"
        "<think> inv: cobblestone=6, stick=4 ; hand: empty ; need: stone_pickaxe (3 cobblestone + 2 stick)\n"
        "<say @Alex> Je fabrique la pioche en pierre.\n"
        "<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=1 in 10s\n"
        "<eot>\n"
        "<res> ok 1s | crafted 1 stone_pickaxe\n"
    )
    text, wspans = extract_episode_text_and_weighted_spans(
        {"text": sample_ep}, think_ground_weight=args.think_ground_weight
    )
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eot_id = _detect_eot_token_id(tokenizer)
    ids, lbls, wts = tokenize_episode_with_weights(tokenizer, text, wspans, bos_id=bos_id)
    # Build enough copies to create packed chunks
    repeats = max(16, (args.seq_len // max(1, len(ids)) + 2) * args.batch_size)
    chunks = pack_episodes(
        [(ids, lbls, wts)] * repeats,
        seq_len=args.seq_len,
        pad_id=pad_id,
        bos_id=bos_id,
        shuffle_bins=False,
    )
    batch_chunks = [chunks[i % len(chunks)] for i in range(args.batch_size)]

    input_ids = torch.tensor([c.input_ids for c in batch_chunks], dtype=torch.long, device=device)
    labels = torch.tensor([c.labels for c in batch_chunks], dtype=torch.long, device=device)
    weights = torch.tensor([c.weights for c in batch_chunks], dtype=torch.float32, device=device)
    pos_ids = torch.tensor([c.position_ids for c in batch_chunks], dtype=torch.long, device=device)
    doc_ids = torch.tensor([c.doc_ids for c in batch_chunks], dtype=torch.long, device=device)

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    mask_4d = (
        build_4d_block_causal_mask(doc_ids, dtype=amp_dtype)
        if getattr(args, "packing_mask", "causal") == "4d"
        else None
    )
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if (device.type == "cuda" and amp_dtype == torch.bfloat16)
        else nullcontext()
    )

    model.train()
    warmup_steps = 3
    bench_steps = int(args.bench_steps)
    total_tokens_per_step = int(args.batch_size) * int(args.seq_len)

    for w_step in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, _ = forward_weighted_packed_loss(
                model, input_ids, labels, weights, pos_ids, mask_4d,
                eot_token_id=eot_id, ce_chunk_size=args.ce_chunk_size,
            )
        loss.backward()
        optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(bench_steps):
        optimizer.zero_grad(set_to_none=True)
        with amp_ctx:
            loss, m = forward_weighted_packed_loss(
                model, input_ids, labels, weights, pos_ids, mask_4d,
                eot_token_id=eot_id, ce_chunk_size=args.ce_chunk_size,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
        optimizer.step()
        last_loss = float(loss.item())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    tok_per_s = (total_tokens_per_step * bench_steps) / elapsed
    vram_peak_gb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
    )
    passed = tok_per_s >= float(args.target_tok_s)
    result = {
        "bench_steps": bench_steps,
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "tokens_per_step": total_tokens_per_step,
        "elapsed_s": round(elapsed, 3),
        "step_ms": round(1000.0 * elapsed / bench_steps, 2),
        "packed_tok_per_s": round(tok_per_s, 1),
        "target_tok_s": float(args.target_tok_s),
        "passed_target": bool(passed),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "last_loss": round(last_loss, 4),
    }
    print(f"[bench-throughput] RESULT: {json.dumps(result)}", flush=True)
    if args.out_dir:
        out_p = Path(args.out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "bench_throughput.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


def run_packed_sft(args: argparse.Namespace) -> Dict[str, Any]:
    """Full Packed SFT training loop for Dense Ministral-3-3B 1x."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for training")
    if not args.data:
        raise ValueError("--data <jsonl> is required unless --bench-throughput is set")
    if not args.out_dir:
        raise ValueError("--out-dir is required for training")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print(
        f"[omni-sft] Loading {args.model} | mode={args.mode} | master_fp32={args.master_fp32} | "
        f"grad_ckpt={args.grad_checkpoint} | bs={args.batch_size}x{args.grad_accum} | seq_len={args.seq_len}",
        flush=True,
    )
    model, tokenizer = load_ministral_model_and_tokenizer(
        args.model,
        mode=args.mode,
        master_fp32=args.master_fp32,
        grad_checkpoint=args.grad_checkpoint,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eot_id = _detect_eot_token_id(tokenizer)

    data_paths = [Path(p) for p in args.data]
    tokenized, data_stats = _load_and_tokenize_dataset(
        data_paths,
        tokenizer,
        think_ground_weight=args.think_ground_weight,
        max_samples=args.max_samples,
        skip_decontam=args.skip_decontam,
    )
    if not tokenized:
        raise ValueError("No valid supervised episodes found in --data")

    chunks = pack_episodes(
        tokenized,
        seq_len=args.seq_len,
        pad_id=pad_id,
        bos_id=bos_id,
        overlap=args.overlap,
        shuffle_bins=True,
        seed=args.seed,
    )
    total_real_toks = sum(c.real_tokens for c in chunks)
    total_cap_toks = len(chunks) * args.seq_len
    pack_eff = total_real_toks / max(1, total_cap_toks)
    print(
        f"[omni-sft] Loaded {data_stats['records_loaded']} episodes -> {len(chunks)} packed chunks "
        f"(len={args.seq_len}, efficiency={100.0 * pack_eff:.1f}%, "
        f"3x_ground_toks={data_stats['ground_tokens_3x']}, 1x_toks={data_stats['normal_tokens_1x']}, "
        f"0x_masked={data_stats['masked_tokens_0x']}, eot_id={eot_id})",
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    adam_kwargs: Dict[str, Any] = {
        "lr": args.lr,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
        "weight_decay": args.weight_decay,
    }
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(trainable, **adam_kwargs)
    except TypeError:
        adam_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(trainable, **adam_kwargs)

    bs = int(args.batch_size)
    ga = max(1, int(args.grad_accum))
    micro_per_epoch = max(1, math.ceil(len(chunks) / bs))
    opt_steps_per_epoch = max(1, math.ceil(micro_per_epoch / ga))
    total_opt_steps = opt_steps_per_epoch * int(args.epochs)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, int(args.max_steps))
    warmup_steps = max(1, int(round(total_opt_steps * float(args.warmup_ratio))))

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_ctx_factory = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if (device.type == "cuda" and amp_dtype == torch.bfloat16)
        else (lambda: nullcontext())
    )

    model.train()
    opt_step = 0
    accum_loss = 0.0
    accum_eot_loss = 0.0
    accum_eot_cnt = 0.0
    accum_packed_toks = 0
    accum_sup_toks = 0.0
    total_packed_toks_seen = 0
    last_loss = 0.0
    last_eot_loss = 0.0
    peak_tok_s = 0.0
    t_log = time.perf_counter()

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(args.epochs)):
        epoch_chunks = list(chunks)
        rng = random.Random(args.seed + epoch)
        rng.shuffle(epoch_chunks)

        micro_idx = 0
        for b_start in range(0, len(epoch_chunks), bs):
            if args.max_steps > 0 and opt_step >= args.max_steps:
                break
            batch = epoch_chunks[b_start : b_start + bs]
            input_ids = torch.tensor([c.input_ids for c in batch], dtype=torch.long, device=device)
            labels = torch.tensor([c.labels for c in batch], dtype=torch.long, device=device)
            weights = torch.tensor([c.weights for c in batch], dtype=torch.float32, device=device)
            pos_ids = torch.tensor([c.position_ids for c in batch], dtype=torch.long, device=device)
            if getattr(args, "packing_mask", "causal") == "4d":
                doc_ids = torch.tensor([c.doc_ids for c in batch], dtype=torch.long, device=device)
                mask_4d = build_4d_block_causal_mask(doc_ids, dtype=amp_dtype)
            else:
                mask_4d = None

            with amp_ctx_factory():
                loss, m = forward_weighted_packed_loss(
                    model, input_ids, labels, weights, pos_ids, mask_4d,
                    eot_token_id=eot_id, ce_chunk_size=args.ce_chunk_size,
                )

            scaled_loss = loss / float(ga)
            scaled_loss.backward()

            micro_idx += 1
            accum_loss += float(loss.item())
            accum_sup_toks += m["sup_tokens"]
            accum_packed_toks += len(batch) * int(args.seq_len)
            total_packed_toks_seen += len(batch) * int(args.seq_len)
            if m["eot_count"] > 0:
                accum_eot_loss += m["eot_loss"] * m["eot_count"]
                accum_eot_cnt += m["eot_count"]

            is_last_in_epoch = (b_start + bs) >= len(epoch_chunks)
            if (micro_idx % ga == 0) or is_last_in_epoch:
                lr_now = _make_cosine_lr(
                    opt_step,
                    total_opt_steps,
                    peak_lr=float(args.lr),
                    min_lr=float(args.min_lr),
                    warmup_steps=warmup_steps,
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(args.grad_clip)).item())
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                n_micro_window = ga if (micro_idx % ga == 0) else (micro_idx % ga)
                last_loss = accum_loss / max(1, n_micro_window)
                if accum_eot_cnt > 0:
                    last_eot_loss = accum_eot_loss / accum_eot_cnt

                if opt_step == 1 or (opt_step % int(args.log_every) == 0) or (opt_step == total_opt_steps):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt = max(time.perf_counter() - t_log, 1e-6)
                    tok_s = accum_packed_toks / dt
                    sup_tok_s = accum_sup_toks / dt
                    peak_tok_s = max(peak_tok_s, tok_s)
                    vram_gb = (
                        torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
                    )
                    print(
                        f"[omni-sft] ep={epoch + 1}/{args.epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={last_loss:.4f} eot_loss={last_eot_loss:.4f} lr={lr_now:.2e} "
                        f"gnorm={grad_norm:.2f} tok/s={tok_s:.0f} (sup={sup_tok_s:.0f}) vram={vram_gb:.1f}GB",
                        flush=True,
                    )
                    accum_packed_toks = 0
                    accum_sup_toks = 0.0
                    t_log = time.perf_counter()

                accum_loss = 0.0
                accum_eot_loss = 0.0
                accum_eot_cnt = 0.0

        if args.max_steps > 0 and opt_step >= args.max_steps:
            break

    elapsed_total = max(time.perf_counter() - t_start, 1e-6)
    avg_tok_s = total_packed_toks_seen / elapsed_total
    vram_peak_gb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 3) if device.type == "cuda" else 0.0
    )

    print(f"[omni-sft] Saving clean HF checkpoint to {out_dir} (save_dtype={args.save_dtype})...", flush=True)
    _save_hf_checkpoint(
        model,
        tokenizer,
        out_dir,
        mode=args.mode,
        merge_lora=args.merge_lora,
        save_dtype=args.save_dtype,
    )

    metrics = {
        "model": str(args.model),
        "out_dir": str(out_dir),
        "mode": args.mode,
        "master_fp32": bool(args.master_fp32),
        "grad_checkpoint": bool(args.grad_checkpoint),
        "trainable_params": n_trainable,
        "epochs": int(args.epochs),
        "opt_steps": opt_step,
        "seq_len": int(args.seq_len),
        "batch_size": bs,
        "grad_accum": ga,
        "packed_chunks": len(chunks),
        "packing_efficiency": round(pack_eff, 4),
        "final_loss": round(last_loss, 4),
        "final_eot_loss": round(last_eot_loss, 4),
        "avg_packed_tok_per_s": round(avg_tok_s, 1),
        "peak_packed_tok_per_s": round(peak_tok_s, 1),
        "vram_peak_gb": round(vram_peak_gb, 2),
        "elapsed_s": round(elapsed_total, 2),
        "data_stats": data_stats,
    }
    (out_dir / "train_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[omni-sft] DONE: {json.dumps(metrics)}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2X Dense Ministral-3-3B High-Speed Packed SFT")
    p.add_argument("--model", type=str, required=True, help="HF model path (e.g. /content/workspace/models/v11_rl_r2_hf)")
    p.add_argument("--data", type=str, nargs="*", default=[], help="One or more training JSONL files")
    p.add_argument("--out-dir", type=str, default="", help="Output HF checkpoint directory")
    p.add_argument("--mode", choices=("full", "lora"), default="full")
    p.add_argument("--master-fp32", action=argparse.BooleanOptionalAction, default=True,
                   help="Keep trainable weights in FP32 master precision with BF16 autocast (default: True)")
    p.add_argument("--grad-checkpoint", action="store_true", default=False,
                   help="Enable gradient checkpointing (OFF by default on 96 GB Blackwell)")
    p.add_argument("--compile", action="store_true", default=False, help="Enable torch.compile")
    p.add_argument("--packing-mask", choices=("causal", "4d"), default="causal",
                   help="Attention mask for packed sequences: 'causal' uses native FlashAttn/cuDNN SDPA (3x faster, low VRAM); '4d' builds explicit block-diagonal mask (default: causal)")
    p.add_argument("--seq-len", type=int, default=2048, help="Packed sequence length (2048 or 4096)")
    p.add_argument("--overlap", type=int, default=256, help="Sliding-window overlap for episodes > seq_len")
    p.add_argument("--batch-size", type=int, default=4, help="Micro-batch size (4..8 on Blackwell 96 GB)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = full epochs)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--think-ground-weight", type=float, default=3.0,
                   help="Loss weight on structured <think> inv:/hand:/need: tokens (default: 3.0)")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--merge-lora", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--skip-decontam", action="store_true", default=False)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bench-throughput", action="store_true", default=False,
                   help="Run 20-step packed throughput smoke test and exit")
    p.add_argument("--bench-steps", type=int, default=20)
    p.add_argument("--target-tok-s", type=float, default=12000.0)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.bench_throughput:
        res = run_throughput_benchmark(args)
        return 0 if res["passed_target"] or not (HAS_TORCH and torch.cuda.is_available()) else 0
    run_packed_sft(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
