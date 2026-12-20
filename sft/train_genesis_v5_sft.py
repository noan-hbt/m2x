"""M2X GENESIS v5 — Hyper-Optimized Auto-Adapting SFT Trainer for Colab T4 / V100S (1x/2x DDP) / L4 / A100 / H100.

Key engineering features:
  1. Auto-Adapting GPU Profile (T4 16GB QLoRA NF4+fp16+GradScaler+PagedAdamW8bit,
     V100S 32GB native FP16 Tensor Cores+GradScaler+AdamW+lora_r=32 (1x or 2x DDP),
     L4 24GB native bf16+FlashAttn+selective GC+optional Liger,
     A100-40G / A100-80G / H100 native bf16+high token budget+minimal/no GC),
     with full CLI override support and native PyTorch DDP (`torchrun --nproc_per_node=N`).
  2. Exact Tekken-safe span masking (NEVER uses `return_offsets_mapping=True`):
     - Reads unified JSONL (`stream` list/str OR `text` str + optional `masked_turn_indices`).
     - Supervises ONLY model-emitted lines: `<think>`, `<act>` (ONLY if followed by `<eot>`),
       `<q>`, `<meta>`, `<say>` / `<say @Name>`, `<eot>` (including trailing `\\n`),
       skipping any turn listed in `masked_turn_indices` (Teaching-Through-Failure).
     - NEVER supervises `<obs>...</obs>`, `<d>`, `<res>`, `<res q>`, `<ev>`, `<chat ...>`,
       `<world>...</world>`, `<mem>...</mem>`, background `pre_do` `<act>`, or masked turns.
     - Always prepends BOS (`bos_token_id` or `1`) to every sequence AND every sliding window
       chunk (default 256-token overlap masked `-100` so late turns are never dropped or double-counted).
     - Startup tokenization drift check comparing chunked vs full Tekken tokenization.
  3. Zero-OOM Checkpointed Chunked Cross-Entropy + Exact Token-Weighted Grad Accumulation:
     - Computes backbone hidden states (`attention_mask=None` on right-padded causal batches so
       FlashAttention / MemEfficient SDPA run at peak speed without O(L^2) mask overhead).
     - Slices strictly `shift_labels != -100`, loops in chunks wrapped in
       `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`, and divides each chunk's
       CE sum by the pre-counted exact `window_n_sup` across the entire grad_accum window
       (including partial final windows).
  4. Real token-weighted validation (`val_loss`, `val_bpc = val_loss / ln(2)`), EMA logging
     (`status.json` + `progress.log` every 5 optimizer steps), atomic time-based checkpointing
     (`--save-every-mins`, `--deadline-hours`, optional `--drive-sync-dir`), exact `--resume`,
     and QLoRA-safe `--out-merged` reload + merge.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import shutil
import sys
import tarfile
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Exact M2X model-emitted tags (aligned with dsl/parse.py SEG_RE and sft/build.py)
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
DEFAULT_LORA_TARGETS: List[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


# =============================================================================
# 0. Native PyTorch DDP Context & Helpers
# =============================================================================
@dataclass(frozen=True)
class DistContext:
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    is_distributed: bool = False

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def get_dist_env() -> Tuple[int, int, int]:
    """Read standard torchrun / PyTorch DDP environment variables."""
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    rank = max(0, int(os.environ.get("RANK", "0")))
    local_rank = max(0, int(os.environ.get("LOCAL_RANK", "0")))
    return world_size, rank, local_rank


def init_distributed() -> DistContext:
    """Initialize native PyTorch DDP when `WORLD_SIZE > 1` (no-op on single GPU/CPU)."""
    world_size, rank, local_rank = get_dist_env()
    if world_size <= 1:
        return DistContext(world_size=1, rank=0, local_rank=0, is_distributed=False)

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
    if dist.is_available() and not dist.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend)
    return DistContext(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        is_distributed=True,
    )


def dist_barrier(dist_ctx: DistContext) -> None:
    if dist_ctx.is_distributed and dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_distributed(dist_ctx: DistContext) -> None:
    if dist_ctx.is_distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _broadcast_flags(flags: Sequence[bool], device: torch.device, dist_ctx: DistContext) -> Tuple[bool, ...]:
    if not (dist_ctx.is_distributed and dist.is_available() and dist.is_initialized()):
        return tuple(bool(x) for x in flags)
    t = torch.tensor([1 if x else 0 for x in flags], dtype=torch.int64, device=device)
    dist.broadcast(t, src=0)
    return tuple(bool(x) for x in t.tolist())


def compute_ddp_loss_denom(global_window_n_sup: int, world_size: int = 1) -> float:
    """Per-rank CE divisor so DDP's `1 / world_size` grad average equals exact `/ global_window_n_sup`."""
    return float(max(1, int(global_window_n_sup))) / float(max(1, int(world_size)))


def shard_batches_for_rank(
    batches: Sequence[List[int]],
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Evenly shard micro-batches across DDP ranks (truncating to a multiple of `world_size`).

    Returns `(truncated_all_batches, rank_batches)` so every rank runs the exact same
    number of micro-batches and optimizer steps (zero DDP deadlock risk).
    """
    ws = max(1, int(world_size))
    if ws <= 1:
        all_b = list(batches)
        return all_b, all_b
    usable = (len(batches) // ws) * ws
    trunc = list(batches[:usable])
    mine = trunc[int(rank) :: ws]
    return trunc, mine


# =============================================================================
# 1. Auto-Adapting GPU Profile
# =============================================================================
@dataclass
class GPUProfile:
    name: str
    load_in_4bit: bool
    compute_dtype_name: str  # "float16" | "bfloat16" | "float32"
    use_grad_scaler: bool
    optimizer_name: str      # "paged_adamw_8bit" | "adamw_fused" | "adamw"
    disable_gqa_in_sdpa: bool
    sdpa_backends: Tuple[str, ...]
    use_liger: bool
    use_gc: bool
    gc_skip: int
    ce_chunk_size: int
    max_seq_len: int
    tok_budget: int
    grad_accum: int
    lr: float
    lora_r: int = 16
    lora_alpha: int = 32
    cc_major: int = 0
    vram_gb: float = 0.0

    @property
    def torch_dtype(self) -> torch.dtype:
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.compute_dtype_name]


def build_named_profile(name: str, cc_major: int = 0, vram_gb: float = 0.0) -> GPUProfile:
    key = name.lower().strip()
    if key == "t4":
        return GPUProfile(
            name="t4",
            load_in_4bit=True,
            compute_dtype_name="float16",
            use_grad_scaler=True,
            optimizer_name="paged_adamw_8bit",
            disable_gqa_in_sdpa=True,
            sdpa_backends=("EFFICIENT_ATTENTION",),
            use_liger=False,
            use_gc=True,
            gc_skip=0,
            ce_chunk_size=256,
            max_seq_len=3072,
            tok_budget=4096,
            grad_accum=16,
            lr=1.2e-4,
            lora_r=16,
            lora_alpha=32,
            cc_major=cc_major,
            vram_gb=vram_gb,
        )
    if key in ("v100s", "v100", "v100_32", "v100-32"):
        return GPUProfile(
            name="v100s",
            load_in_4bit=False,
            compute_dtype_name="float16",
            use_grad_scaler=True,
            optimizer_name="adamw",
            disable_gqa_in_sdpa=True,
            sdpa_backends=("EFFICIENT_ATTENTION",),
            use_liger=False,
            use_gc=True,
            gc_skip=4,
            ce_chunk_size=512,
            max_seq_len=4096,
            tok_budget=8192,
            grad_accum=8,
            lr=1.5e-4,
            lora_r=32,
            lora_alpha=64,
            cc_major=cc_major,
            vram_gb=vram_gb,
        )
    if key == "l4":
        return GPUProfile(
            name="l4",
            load_in_4bit=False,
            compute_dtype_name="bfloat16",
            use_grad_scaler=False,
            optimizer_name="adamw_fused",
            disable_gqa_in_sdpa=False,
            sdpa_backends=("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
            use_liger=True,
            use_gc=True,
            gc_skip=4,
            ce_chunk_size=512,
            max_seq_len=4096,
            tok_budget=8192,
            grad_accum=8,
            lr=1.5e-4,
            lora_r=16,
            lora_alpha=32,
            cc_major=cc_major,
            vram_gb=vram_gb,
        )
    if key in ("a100_40", "a100-40", "a100_40g", "l40s"):
        return GPUProfile(
            name="a100_40",
            load_in_4bit=False,
            compute_dtype_name="bfloat16",
            use_grad_scaler=False,
            optimizer_name="adamw_fused",
            disable_gqa_in_sdpa=False,
            sdpa_backends=("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
            use_liger=True,
            use_gc=True,
            gc_skip=12,
            ce_chunk_size=512,
            max_seq_len=4096,
            tok_budget=16384,
            grad_accum=4,
            lr=1.5e-4,
            lora_r=16,
            lora_alpha=32,
            cc_major=cc_major,
            vram_gb=vram_gb,
        )
    if key in ("a100_80", "a100-80", "a100_80g", "h100"):
        return GPUProfile(
            name="a100_80",
            load_in_4bit=False,
            compute_dtype_name="bfloat16",
            use_grad_scaler=False,
            optimizer_name="adamw_fused",
            disable_gqa_in_sdpa=False,
            sdpa_backends=("FLASH_ATTENTION", "EFFICIENT_ATTENTION"),
            use_liger=True,
            use_gc=False,
            gc_skip=0,
            ce_chunk_size=1024,
            max_seq_len=8192,
            tok_budget=32768,
            grad_accum=2,
            lr=1.5e-4,
            lora_r=16,
            lora_alpha=32,
            cc_major=cc_major,
            vram_gb=vram_gb,
        )
    if key == "cpu":
        return GPUProfile(
            name="cpu",
            load_in_4bit=False,
            compute_dtype_name="float32",
            use_grad_scaler=False,
            optimizer_name="adamw",
            disable_gqa_in_sdpa=False,
            sdpa_backends=(),
            use_liger=False,
            use_gc=False,
            gc_skip=0,
            ce_chunk_size=256,
            max_seq_len=2048,
            tok_budget=2048,
            grad_accum=4,
            lr=1.5e-4,
            lora_r=16,
            lora_alpha=32,
            cc_major=0,
            vram_gb=0.0,
        )
    raise ValueError(f"Unknown GPU profile: {name!r}")


def detect_gpu_profile(
    override: str = "auto",
    cc_major: Optional[int] = None,
    vram_gb: Optional[float] = None,
) -> GPUProfile:
    """Detect optimal GPU training profile from CUDA capability & VRAM (with explicit/CLI overrides)."""
    if cc_major is None or vram_gb is None:
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            cc_major = int(torch.cuda.get_device_capability(dev_idx)[0]) if cc_major is None else cc_major
            if vram_gb is None:
                vram_gb = float(torch.cuda.get_device_properties(dev_idx).total_memory) / float(1024 ** 3)
        else:
            cc_major = 0 if cc_major is None else cc_major
            vram_gb = 0.0 if vram_gb is None else vram_gb

    if override and override.lower() != "auto":
        return build_named_profile(override, cc_major=cc_major, vram_gb=vram_gb)

    if cc_major == 0 and vram_gb <= 0.0:
        return build_named_profile("cpu", cc_major=0, vram_gb=0.0)
    if cc_major == 7 and vram_gb >= 24.0:
        return build_named_profile("v100s", cc_major=cc_major, vram_gb=vram_gb)
    if cc_major < 8 or vram_gb <= 17.0:
        return build_named_profile("t4", cc_major=cc_major, vram_gb=vram_gb)
    if vram_gb <= 28.0:
        return build_named_profile("l4", cc_major=cc_major, vram_gb=vram_gb)
    if vram_gb <= 60.0:
        return build_named_profile("a100_40", cc_major=cc_major, vram_gb=vram_gb)
    return build_named_profile("a100_80", cc_major=cc_major, vram_gb=vram_gb)


def apply_cli_overrides(
    profile: GPUProfile,
    args: argparse.Namespace,
    world_size: int = 1,
) -> GPUProfile:
    """Apply explicit CLI overrides and DDP `world_size` grad_accum scaling on top of the detected GPU profile."""
    if getattr(args, "max_seq_len", None) is not None:
        profile.max_seq_len = int(args.max_seq_len)
    if getattr(args, "tok_budget", None) is not None:
        profile.tok_budget = int(args.tok_budget)
    if getattr(args, "grad_accum", None) is not None:
        profile.grad_accum = int(args.grad_accum)
    elif int(world_size) > 1:
        # Keep global effective batch constant across DDP ranks (e.g. v100s 8 -> 4 on 2x V100S)
        profile.grad_accum = max(1, int(profile.grad_accum) // int(world_size))
    if getattr(args, "lr", None) is not None:
        profile.lr = float(args.lr)
    if getattr(args, "ce_chunk", None) is not None:
        profile.ce_chunk_size = int(args.ce_chunk)
    if getattr(args, "gc_skip", None) is not None:
        profile.gc_skip = int(args.gc_skip)
        profile.use_gc = True
    if getattr(args, "no_gc", False):
        profile.use_gc = False
        profile.gc_skip = 0
    if getattr(args, "force_4bit", False):
        profile.load_in_4bit = True
    if getattr(args, "no_4bit", False):
        profile.load_in_4bit = False
    if getattr(args, "liger", False):
        profile.use_liger = True
    if getattr(args, "no_liger", False):
        profile.use_liger = False
    if getattr(args, "lora_r", None) is not None:
        profile.lora_r = int(args.lora_r)
        if getattr(args, "lora_alpha", None) is None:
            profile.lora_alpha = int(profile.lora_r * 2)
    if getattr(args, "lora_alpha", None) is not None:
        profile.lora_alpha = int(args.lora_alpha)
    return profile


# =============================================================================
# 2. Exact Tekken Span Masking & BOS-Preserving Sliding Windows
# =============================================================================
def _is_model_line(line: str) -> bool:
    return line.startswith(MODEL_LINE_PREFIXES)


def _looks_like_dsl(lines: Sequence[str]) -> bool:
    return any(ln.startswith(DSL_MARKER_PREFIXES) for ln in lines)


def _merge_spans(spans: List[List[int]]) -> List[List[int]]:
    if not spans:
        return []
    ordered = sorted((int(a), int(b)) for a, b in spans if b > a)
    if not ordered:
        return []
    merged: List[List[int]] = [[ordered[0][0], ordered[0][1]]]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def _intersect_spans(spans_a: Sequence[Sequence[int]], spans_b: Sequence[Sequence[int]]) -> List[List[int]]:
    a = _merge_spans([[int(x[0]), int(x[1])] for x in spans_a])
    b = _merge_spans([[int(x[0]), int(x[1])] for x in spans_b])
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


def mask_stream_lines(
    lines: Sequence[str],
    masked_turn_indices: Optional[Iterable[int]] = None,
    ctx_until: int = 0,
) -> Tuple[str, List[List[int]], int]:
    """Build canonical stream text + exact supervised char spans from DSL lines.

    Supervision rules:
      - SUPERVISED ONLY: `<think>`, `<act>` (ONLY if immediately followed by `<eot>`),
        `<q>`, `<meta>`, `<say>` / `<say @Name>`, `<eot>` (including trailing `\\n`).
      - NEVER SUPERVISED: `<obs>...</obs>`, `<d>`, `<res>`, `<res q>`, `<ev>`,
        `<chat ...>`, `<world>...</world>`, `<mem>...</mem>`, background `pre_do` `<act>`
        (not followed by `<eot>`), lines before `ctx_until`, and any turn index listed
        in `masked_turn_indices` (0-based across genuine model turns).

    Returns:
      (text_with_trailing_newline, merged_char_spans, total_model_turns)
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

        # 1. Track multi-line environment blocks: <obs>...</obs>, <world>...</world>, <mem>...</mem>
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
            if ln.startswith(open_tag):
                opened_env = True
                if close_tag not in ln[len(open_tag):]:
                    in_env_close = close_tag
                break
        if opened_env:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        # 2. Check if this line is a genuine model-emitted line
        is_model = _is_model_line(ln)
        if is_model and ln.startswith("<act>"):
            # Background pre_do <act> is NEVER followed by <eot> -> NOT a model turn, NEVER supervised!
            next_is_eot = (i + 1 < n_lines) and (clean_lines[i + 1].strip() == "<eot>")
            if not next_is_eot:
                is_model = False

        if not is_model:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        # 3. Assign turn index to genuine model lines (each turn ends at <eot>)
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
    return text, spans, turn_counter


def extract_text_and_spans(record: Dict[str, Any]) -> Tuple[str, List[List[int]]]:
    """Normalize a unified M2X JSONL record into `(text, supervised_char_spans)`.

    Supports:
      - `{"stream": list[str] | str, "masked_turn_indices"?: list[int]}`
      - `{"text": str, "masked_turn_indices"?: list[int], "targets"?: list[[s, e]]}`
    """
    masked_turns = record.get("masked_turn_indices")
    ctx_until = int(record.get("ctx_until", 0) or 0)

    if "stream" in record and record["stream"] is not None:
        raw_stream = record["stream"]
        if isinstance(raw_stream, list):
            lines = [str(x) for x in raw_stream]
        elif isinstance(raw_stream, str):
            lines = raw_stream.rstrip("\n").split("\n") if raw_stream else []
        else:
            raise TypeError(f"Unsupported 'stream' type: {type(raw_stream).__name__}")
        text, spans, _ = mask_stream_lines(lines, masked_turn_indices=masked_turns, ctx_until=ctx_until)
        return text, spans

    if "text" in record and record["text"] is not None:
        raw_text = str(record["text"])
        if not raw_text:
            return "", []
        lines = raw_text.rstrip("\n").split("\n")
        has_targets = isinstance(record.get("targets"), list)
        if _looks_like_dsl(lines):
            text, dsl_spans, _ = mask_stream_lines(lines, masked_turn_indices=masked_turns, ctx_until=ctx_until)
            if has_targets:
                # Intersect precomputed targets (e.g. build.py compacted window ctx_until) with strict DSL mask
                # so env lines, pre_do <act>, and masked_turn_indices can NEVER leak into supervision.
                pre_targets = [[max(0, int(s)), min(len(text), int(e))] for s, e in record["targets"] if int(e) > int(s)]
                return text, _intersect_spans(dsl_spans, pre_targets)
            return text, dsl_spans
        # Non-DSL plain text (e.g. knowledge / replay sample)
        if has_targets:
            pre_targets = _merge_spans(
                [[max(0, int(s)), min(len(raw_text), int(e))] for s, e in record["targets"] if int(e) > int(s)]
            )
            return raw_text, pre_targets
        return raw_text, [[0, len(raw_text)]]

    raise KeyError("Record must contain either 'stream' or 'text'")


def tokenize_spans_no_bos(
    tok: Any,
    text: str,
    spans: Sequence[Sequence[int]],
) -> Tuple[List[int], List[int]]:
    """Tokenize `text` by exact character-span chunks (Tekken-safe: NEVER uses offset_mapping)."""
    merged = _merge_spans([[max(0, int(s)), min(len(text), int(e))] for s, e in spans if int(e) > int(s)])
    ids: List[int] = []
    labels: List[int] = []
    cursor = 0
    for ts, te in merged:
        if ts > cursor:
            seg = text[cursor:ts]
            if seg:
                pre = tok.encode(seg, add_special_tokens=False)
                ids.extend(pre)
                labels.extend([-100] * len(pre))
        if te > ts:
            seg = text[ts:te]
            if seg:
                tgt = tok.encode(seg, add_special_tokens=False)
                ids.extend(tgt)
                labels.extend(tgt)
        cursor = max(cursor, te)

    if cursor < len(text):
        tail_seg = text[cursor:]
        if tail_seg:
            tail = tok.encode(tail_seg, add_special_tokens=False)
            ids.extend(tail)
            labels.extend([-100] * len(tail))

    return ids, labels


def build_sliding_windows(
    body_ids: Sequence[int],
    body_labels: Sequence[int],
    bos_id: int,
    max_seq_len: int,
    overlap_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """Split a tokenized episode into BOS-prefixed sliding windows with masked context overlap.

    Guarantees:
      - EVERY window starts with `[bos_id]` (label `-100`).
      - Window length is strictly `<= max_seq_len`.
      - For windows `k >= 1`, the first `overlap` body tokens provide read-only context
        and have labels masked to `-100`.
      - Across all windows of an episode, supervised positions partition `[0, len(body_ids))`
        with ZERO dropped turns and ZERO double-counted tokens.
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    L = len(body_ids)
    if L == 0:
        return []

    cap = max_seq_len - 1  # reserve 1 slot for BOS
    overlap = max(0, min(int(overlap_tokens), cap - 1))
    windows: List[Dict[str, Any]] = []

    prev_end = 0
    while prev_end < L:
        if prev_end == 0:
            start = 0
            end = min(L, cap)
            win_ids = [bos_id] + list(body_ids[start:end])
            win_labels = [-100] + list(body_labels[start:end])
        else:
            start = max(0, prev_end - overlap)
            end = min(L, start + cap)
            prefix_len = prev_end - start
            win_ids = [bos_id] + list(body_ids[start:end])
            win_labels = [-100] + ([-100] * prefix_len) + list(body_labels[prev_end:end])

        n_sup = sum(1 for x in win_labels[1:] if x != -100)
        if n_sup > 0:
            windows.append({"ids": win_ids, "labels": win_labels, "n_sup": n_sup})

        if end >= L:
            break
        prev_end = end

    return windows


def encode_record(
    tok: Any,
    record: Dict[str, Any],
    max_seq_len: int,
    overlap_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """Convert one unified JSONL record into BOS-prefixed sliding-window training chunks."""
    text, spans = extract_text_and_spans(record)
    if not text or not spans:
        return []
    bos_id = int(tok.bos_token_id) if getattr(tok, "bos_token_id", None) is not None else 1
    body_ids, body_labels = tokenize_spans_no_bos(tok, text, spans)
    return build_sliding_windows(
        body_ids=body_ids,
        body_labels=body_labels,
        bos_id=bos_id,
        max_seq_len=max_seq_len,
        overlap_tokens=overlap_tokens,
    )


def verify_chunked_vs_full_tokenization(
    tok: Any,
    records: Sequence[Dict[str, Any]],
    sample_size: int = 64,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Compare chunked span tokenization vs full-text tokenization on startup (never crashes)."""
    checked = 0
    exact_matches = 0
    max_len_diff = 0
    total_abs_diff = 0
    total_full_tokens = 0

    for rec in records[:sample_size]:
        try:
            text, spans = extract_text_and_spans(rec)
            if not text:
                continue
            chunked_ids, _ = tokenize_spans_no_bos(tok, text, spans)
            full_ids = tok.encode(text, add_special_tokens=False)
            checked += 1
            total_full_tokens += len(full_ids)
            if chunked_ids == full_ids:
                exact_matches += 1
            diff = abs(len(chunked_ids) - len(full_ids))
            max_len_diff = max(max_len_diff, diff)
            total_abs_diff += diff
        except Exception as exc:  # noqa: BLE001 — startup verification must never crash
            if not quiet:
                print(f"[v5][warn] Tokenization drift check skipped one record: {exc}", flush=True)

    drift_pct = (100.0 * total_abs_diff / max(1, total_full_tokens)) if checked else 0.0
    stats = {
        "checked": checked,
        "exact_matches": exact_matches,
        "exact_match_rate": round(exact_matches / max(1, checked), 4),
        "max_len_diff": max_len_diff,
        "token_drift_pct": round(drift_pct, 4),
    }
    if not quiet:
        if checked > 0 and exact_matches < checked:
            print(
                f"[v5][warn] Tekken chunked-vs-full tokenization drift detected: "
                f"exact={exact_matches}/{checked} ({stats['exact_match_rate']*100:.1f}%), "
                f"max_len_diff={max_len_diff}, drift={drift_pct:.3f}%",
                flush=True,
            )
        else:
            print(
                f"[v5] Tekken tokenization check OK: {exact_matches}/{checked} exact matches.",
                flush=True,
            )
    return stats


def load_jsonl_records(path: Path, limit: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


# =============================================================================
# 3. Length-Bucketed Dynamic Token Budgeting & Right-Padded Collation
# =============================================================================
def _pad_to_8(n: int) -> int:
    return ((n + 7) // 8) * 8


def make_token_budget_batches(
    chunks: Sequence[Dict[str, Any]],
    tok_budget: int,
    rng: random.Random,
    shuffle: bool = True,
    pool_size: int = 256,
) -> List[List[int]]:
    """Pack sequence indices into length-bucketed micro-batches bounded by `tok_budget` padded tokens."""
    idx = list(range(len(chunks)))
    if shuffle:
        rng.shuffle(idx)
    out: List[List[int]] = []
    for p in range(0, len(idx), max(1, pool_size)):
        pool = sorted(idx[p : p + max(1, pool_size)], key=lambda i: len(chunks[i]["ids"]))
        cur: List[int] = []
        cur_max_l8 = 0
        for i in pool:
            l8 = _pad_to_8(len(chunks[i]["ids"]))
            new_max = l8 if l8 > cur_max_l8 else cur_max_l8
            if cur and new_max * (len(cur) + 1) > tok_budget:
                out.append(cur)
                cur = [i]
                cur_max_l8 = l8
            else:
                cur.append(i)
                cur_max_l8 = new_max
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate_right_padded(
    chunks: Sequence[Dict[str, Any]],
    batch_indices: Sequence[int],
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Right-pad micro-batch to multiple of 8 (no attention_mask needed for causal SDPA).

    Returns:
      (input_ids [B, L8], labels [B, L8], n_real_tokens, n_sup_tokens)
    """
    max_len = _pad_to_8(max(len(chunks[i]["ids"]) for i in batch_indices))
    bsz = len(batch_indices)
    inp = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    lab = torch.full((bsz, max_len), -100, dtype=torch.long)
    n_real = 0
    n_sup = 0
    for row, idx in enumerate(batch_indices):
        c = chunks[idx]
        ids = c["ids"]
        lbl = c["labels"]
        n = len(ids)
        inp[row, :n] = torch.tensor(ids, dtype=torch.long)
        lab[row, :n] = torch.tensor(lbl, dtype=torch.long)
        n_real += n
        n_sup += int(c["n_sup"])
    non_blocking = device.type == "cuda"
    return (
        inp.to(device, non_blocking=non_blocking),
        lab.to(device, non_blocking=non_blocking),
        n_real,
        n_sup,
    )


# =============================================================================
# 4. Zero-OOM Checkpointed Chunked Cross-Entropy
# =============================================================================
def resolve_backbone_and_head(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module], float]:
    """Locate causal backbone (`model.model`) and `lm_head` across PEFT / HF / Ministral3 / custom models."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone: Optional[nn.Module] = None

    if hasattr(inner, "model") and inner.model is not None:
        if hasattr(inner.model, "language_model") and inner.model.language_model is not None:
            backbone = inner.model.language_model
        else:
            backbone = inner.model
    elif hasattr(inner, "language_model") and hasattr(inner.language_model, "model"):
        backbone = inner.language_model.model
    elif hasattr(inner, "get_decoder"):
        backbone = inner.get_decoder()

    lm_head = getattr(inner, "lm_head", None)
    if lm_head is None and hasattr(inner, "get_output_embeddings"):
        lm_head = inner.get_output_embeddings()

    cfg = getattr(inner, "config", None)
    logits_scaling = getattr(cfg, "logits_scaling", None) if cfg is not None else None
    scale = (1.0 / float(logits_scaling)) if logits_scaling else 1.0
    return backbone, lm_head, scale


def _sdpa_context(device: torch.device, backend_names: Sequence[str]):
    if device.type != "cuda" or not backend_names:
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        names = list(backend_names)
        if "MATH" not in names:
            names.append("MATH")
        backends = [getattr(SDPBackend, name) for name in names if hasattr(SDPBackend, name)]
        if backends:
            return sdpa_kernel(backends)
    except Exception:  # noqa: BLE001
        pass
    return nullcontext()


def _chunk_ce_no_bias(
    h_chunk: torch.Tensor,
    y_chunk: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    w = weight if weight.dtype == h_chunk.dtype else weight.to(h_chunk.dtype)
    logits = F.linear(h_chunk, w).float()
    if scale != 1.0:
        logits = logits * scale
    return F.cross_entropy(logits, y_chunk, reduction="sum")


def _chunk_ce_with_bias(
    h_chunk: torch.Tensor,
    y_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    w = weight if weight.dtype == h_chunk.dtype else weight.to(h_chunk.dtype)
    b = bias if bias.dtype == h_chunk.dtype else bias.to(h_chunk.dtype)
    logits = F.linear(h_chunk, w, b).float()
    if scale != 1.0:
        logits = logits * scale
    return F.cross_entropy(logits, y_chunk, reduction="sum")


def compute_chunked_ce_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 512,
    denom: Optional[float] = None,
    sdpa_backends: Sequence[str] = (),
) -> Tuple[torch.Tensor, float, int]:
    """Compute checkpointed chunked cross-entropy strictly on `shift_labels != -100`.

    Never materializes the full `[B, T, V]` logits tensor.
    Each chunk's CE sum is divided by `denom` (defaults to `n_sup` of this micro-batch,
    or `window_n_sup` for exact token-weighted gradient accumulation across micro-batches).

    Returns:
      (scaled_loss_tensor, raw_ce_sum_float, n_sup)
    """
    shift_labels = labels[:, 1:]
    sup_mask = shift_labels != -100
    n_sup = int(sup_mask.sum().item())
    if n_sup == 0:
        zero = input_ids.new_tensor(0.0, dtype=torch.float32)
        return zero, 0.0, 0

    divisor = float(denom) if (denom is not None and denom > 0) else float(n_sup)
    backbone, lm_head, scale = resolve_backbone_and_head(model)

    if backbone is not None and lm_head is not None and hasattr(lm_head, "weight"):
        with _sdpa_context(input_ids.device, sdpa_backends):
            try:
                out = backbone(input_ids=input_ids, attention_mask=None, use_cache=False)
            except TypeError:
                out = backbone(input_ids=input_ids)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        h_sup = hidden[:, :-1, :][sup_mask]
        y_sup = shift_labels[sup_mask]

        weight = lm_head.weight
        bias = getattr(lm_head, "bias", None)
        use_ckpt = torch.is_grad_enabled() and (h_sup.requires_grad or weight.requires_grad)

        scaled_loss = h_sup.new_tensor(0.0, dtype=torch.float32)
        raw_ce_sum = 0.0
        step = max(1, int(chunk_size))

        for start in range(0, n_sup, step):
            hc = h_sup[start : start + step]
            yc = y_sup[start : start + step]
            if bias is None:
                if use_ckpt:
                    ce_c = checkpoint(_chunk_ce_no_bias, hc, yc, weight, scale, use_reentrant=False)
                else:
                    ce_c = _chunk_ce_no_bias(hc, yc, weight, scale)
            else:
                if use_ckpt:
                    ce_c = checkpoint(_chunk_ce_with_bias, hc, yc, weight, bias, scale, use_reentrant=False)
                else:
                    ce_c = _chunk_ce_with_bias(hc, yc, weight, bias, scale)
            raw_ce_sum += float(ce_c.detach().item())
            scaled_loss = scaled_loss + (ce_c / divisor)

        return scaled_loss, raw_ce_sum, n_sup

    # Safe fallback if an exotic architecture lacks `.model` / `.lm_head`
    with _sdpa_context(input_ids.device, sdpa_backends):
        out = model(input_ids=input_ids, attention_mask=None, use_cache=False)
    logits = out.logits[:, :-1, :][sup_mask].float()
    if scale != 1.0:
        logits = logits * scale
    ce_sum = F.cross_entropy(logits, shift_labels[sup_mask], reduction="sum")
    return ce_sum / divisor, float(ce_sum.detach().item()), n_sup


class ChunkedCEWrapper(nn.Module):
    """Thin nn.Module wrapper running backbone + checkpointed chunked CE inside `forward()`.

    Wrapping `ChunkedCEWrapper(model)` with `DistributedDataParallel` guarantees that
    DDP's forward pre-hooks, gradient reduction hooks, and `ddp.no_sync()` fire natively
    on every micro-batch without ever bypassing `ddp.forward()`.
    """

    def __init__(
        self,
        lm: nn.Module,
        chunk_size: int = 512,
        sdpa_backends: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.lm = lm
        self.default_chunk_size = int(chunk_size)
        self.default_sdpa_backends = tuple(sdpa_backends)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        denom: Optional[float] = None,
        chunk_size: Optional[int] = None,
        sdpa_backends: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, float, int]:
        return compute_chunked_ce_loss(
            self.lm,
            input_ids=input_ids,
            labels=labels,
            chunk_size=self.default_chunk_size if chunk_size is None else int(chunk_size),
            denom=denom,
            sdpa_backends=self.default_sdpa_backends if sdpa_backends is None else sdpa_backends,
        )


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap `DistributedDataParallel` and `ChunkedCEWrapper` (never unwraps `PeftModel`)."""
    m = model
    while True:
        if isinstance(m, nn.parallel.DistributedDataParallel):
            m = m.module
        elif isinstance(m, ChunkedCEWrapper):
            m = m.lm
        else:
            return m


# =============================================================================
# 5. Model Loading, Liger Patching, Optimizer & Schedule
# =============================================================================
def apply_liger_safe(model: nn.Module) -> Dict[str, Any]:
    """Optionally patch RMSNorm / SwiGLU / RoPE with Liger Triton kernels (safe fallback if absent)."""
    try:
        from liger_kernel.transformers.functional import liger_rms_norm, liger_rope, liger_swiglu
    except Exception as exc:  # noqa: BLE001
        return {"enabled": False, "reason": f"liger_kernel unavailable ({exc})"}

    try:
        patched = {"rms": 0, "mlp": 0, "rope": False}
        for m in model.modules():
            cn = type(m).__name__
            if cn.endswith("RMSNorm") and hasattr(m, "weight") and hasattr(m, "variance_epsilon"):
                if getattr(m, "n_groups", 1) == 1:
                    m.forward = (
                        lambda x, mod=m: liger_rms_norm(x, mod.weight, mod.variance_epsilon, 0.0, "llama", False)
                    )
                    patched["rms"] += 1
            elif cn.endswith("MLP") and hasattr(m, "gate_proj") and hasattr(m, "up_proj") and hasattr(m, "down_proj"):
                cfg = getattr(m, "config", None)
                act = getattr(cfg, "hidden_act", "silu") if cfg is not None else "silu"
                if act == "silu":
                    m.forward = lambda x, mod=m: mod.down_proj(liger_swiglu(mod.gate_proj(x), mod.up_proj(x)))
                    patched["mlp"] += 1

        inner = model.get_base_model() if hasattr(model, "get_base_model") else model
        mod = sys.modules.get(type(inner).__module__)
        if mod is not None and hasattr(mod, "apply_rotary_pos_emb"):
            mod.apply_rotary_pos_emb = (
                lambda q, k, cos, sin, position_ids=None, unsqueeze_dim=1: liger_rope(q, k, cos, sin)
            )
            patched["rope"] = True
        return {"enabled": True, **patched}
    except Exception as exc:  # noqa: BLE001
        return {"enabled": False, "reason": f"liger patch failed safely ({exc})"}


def _apply_selective_gc(base_model: nn.Module, use_gc: bool, gc_skip: int) -> int:
    """Configure gradient checkpointing with `use_reentrant=False` and optional `gc_skip`."""
    if not use_gc:
        return 0
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    if gc_skip <= 0:
        return 0
    layers = [
        m
        for m in base_model.modules()
        if hasattr(m, "gradient_checkpointing") and not callable(m.gradient_checkpointing)
    ]
    if not layers:
        return 0
    n_skip = min(int(gc_skip), len(layers))
    for m in layers[-n_skip:]:
        m.gradient_checkpointing = False
    return n_skip


def _from_pretrained_compat(model_cls: Any, model_path: str, **kwargs: Any) -> Any:
    """Call `from_pretrained` safely across transformers 4.x / 5.x kwarg differences (`dtype`, `use_kernels`)."""
    sig = inspect.signature(model_cls.from_pretrained)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = dict(kwargs)
    if not accepts_var_kw:
        if "dtype" in filtered and "dtype" not in sig.parameters and "torch_dtype" in sig.parameters:
            filtered["torch_dtype"] = filtered.pop("dtype")
        if "use_kernels" in filtered and "use_kernels" not in sig.parameters:
            filtered.pop("use_kernels")
    try:
        return model_cls.from_pretrained(model_path, **filtered)
    except TypeError as exc:
        msg = str(exc)
        if "use_kernels" in msg and "use_kernels" in filtered:
            filtered.pop("use_kernels")
            return model_cls.from_pretrained(model_path, **filtered)
        if "dtype" in msg and "dtype" in filtered:
            filtered["torch_dtype"] = filtered.pop("dtype")
            return model_cls.from_pretrained(model_path, **filtered)
        raise


def load_hf_model_and_tokenizer(
    model_path: str,
    profile: GPUProfile,
    lora_r: int = 16,
    lora_alpha: Optional[int] = None,
    lora_dropout: float = 0.05,
    lora_targets: Optional[List[str]] = None,
    local_rank: int = 0,
) -> Tuple[Any, nn.Module, Dict[str, Any]]:
    """Load tokenizer + base model (4-bit QLoRA on T4, native FP16 on V100S, or native BF16 on L4/A100/H100) + LoRA."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    if profile.disable_gqa_in_sdpa:
        try:
            import transformers.integrations.sdpa_attention as sa

            sa.use_gqa_in_sdpa = lambda *a, **k: False
        except Exception as exc:  # noqa: BLE001
            print(f"[v5][warn] Could not patch sdpa_attention.use_gqa_in_sdpa: {exc}", flush=True)

    quant_cfg = None
    if profile.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=profile.torch_dtype,
            llm_int8_skip_modules=["lm_head"],
        )

    # Under DDP, bind strictly to {"": local_rank} (NEVER device_map="auto"!)
    device_map = {"": int(local_rank)} if torch.cuda.is_available() else {"": "cpu"}
    base_model = _from_pretrained_compat(
        AutoModelForCausalLM,
        model_path,
        trust_remote_code=True,
        quantization_config=quant_cfg,
        dtype=profile.torch_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    base_model.config.use_cache = False

    for p in base_model.parameters():
        p.requires_grad_(False)

    # Configure non-reentrant gradient checkpointing BEFORE PEFT / DDP wrapping
    skipped_gc_layers = _apply_selective_gc(base_model, use_gc=profile.use_gc, gc_skip=profile.gc_skip)

    alpha = int(lora_alpha) if lora_alpha is not None else int(lora_r * 2)
    targets = lora_targets or list(DEFAULT_LORA_TARGETS)
    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=alpha,
        lora_dropout=float(lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(base_model, lora_cfg)

    # Critical for GradScaler(enabled=True) + fp16: trainable master weights MUST be fp32!
    if profile.use_grad_scaler:
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()

    liger_info: Dict[str, Any] = {"enabled": False, "reason": "disabled by profile"}
    if profile.use_liger and torch.cuda.is_available():
        liger_info = apply_liger_safe(model)

    info = {
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "gc_enabled": profile.use_gc,
        "gc_skipped_layers": skipped_gc_layers,
        "liger": liger_info,
        "lora_r": int(lora_r),
        "lora_alpha": alpha,
        "lora_targets": targets,
    }
    return tok, model, info


def build_optimizer(
    params: Sequence[nn.Parameter],
    profile: GPUProfile,
    lr: float,
    weight_decay: float = 0.01,
) -> Tuple[torch.optim.Optimizer, str]:
    """Instantiate the profile-optimal optimizer with safe fallbacks."""
    if profile.optimizer_name == "paged_adamw_8bit" and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedAdamW8bit(params, lr=lr, weight_decay=weight_decay), "PagedAdamW8bit"
        except Exception as exc:  # noqa: BLE001
            print(f"[v5][warn] PagedAdamW8bit unavailable ({exc}); falling back to AdamW.", flush=True)

    if profile.optimizer_name == "adamw_fused" and torch.cuda.is_available():
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True), "AdamW(fused=True)"
        except Exception as exc:  # noqa: BLE001
            print(f"[v5][warn] Fused AdamW unavailable ({exc}); falling back to standard AdamW.", flush=True)

    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay), "AdamW"


def build_cosine_schedule(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = max(1, int(round(total * warmup_ratio))) if total > 1 else 1

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        prog = min(1.0, float(step - warmup) / float(total - warmup))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =============================================================================
# 6. Validation, Atomic Checkpointing, Drive Mirror & QLoRA-Safe Merge
# =============================================================================
def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    val_chunks: Sequence[Dict[str, Any]],
    tok_budget: int,
    pad_id: int,
    device: torch.device,
    ce_chunk_size: int = 512,
    amp_dtype: torch.dtype = torch.float32,
    use_amp: bool = False,
    sdpa_backends: Sequence[str] = (),
    pool_size: int = 256,
    dist_ctx: Optional[DistContext] = None,
) -> Dict[str, Any]:
    """Exact token-weighted validation (`val_loss`, `val_bpc = val_loss / ln(2)`), DDP-aware."""
    if not val_chunks:
        return {"val_loss": None, "val_bpc": None, "val_sup_tokens": 0, "val_s": 0.0}

    dctx = dist_ctx or DistContext()
    t0 = time.perf_counter()
    raw_model = unwrap_model(model)
    was_training = model.training
    model.eval()
    raw_model.eval()
    tot_ce = 0.0
    tot_sup = 0

    val_batches = make_token_budget_batches(
        val_chunks,
        tok_budget=tok_budget,
        rng=random.Random(0),
        shuffle=False,
        pool_size=pool_size,
    )
    my_val_batches = val_batches[dctx.rank :: dctx.world_size] if dctx.world_size > 1 else val_batches

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)
        if (use_amp and device.type == "cuda")
        else nullcontext()
    )
    with autocast_ctx:
        for b_idx in my_val_batches:
            inp, lab, _, _ = collate_right_padded(val_chunks, b_idx, pad_id, device)
            _, ce_sum, n_sup = compute_chunked_ce_loss(
                raw_model,
                input_ids=inp,
                labels=lab,
                chunk_size=ce_chunk_size,
                denom=None,
                sdpa_backends=sdpa_backends,
            )
            tot_ce += ce_sum
            tot_sup += n_sup

    if dctx.is_distributed and dist.is_available() and dist.is_initialized():
        stats_t = torch.tensor([tot_ce, float(tot_sup)], dtype=torch.float64, device=device)
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        tot_ce = float(stats_t[0].item())
        tot_sup = int(round(stats_t[1].item()))

    if was_training:
        model.train()

    val_loss = tot_ce / float(max(1, tot_sup))
    val_bpc = val_loss / math.log(2.0)
    return {
        "val_loss": round(val_loss, 6),
        "val_bpc": round(val_bpc, 6),
        "val_sup_tokens": int(tot_sup),
        "val_s": round(time.perf_counter() - t0, 2),
    }


def _is_peft_model(model: nn.Module) -> bool:
    raw = unwrap_model(model)
    return hasattr(raw, "peft_config") and hasattr(raw, "save_pretrained")


def save_atomic_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[Any],
    state: Dict[str, Any],
    py_rng: random.Random,
    drive_sync_dir: Optional[Path] = None,
) -> None:
    """Atomically write full resumable training state (`ckpt.tmp` -> swap -> `ckpt`)."""
    raw_model = unwrap_model(model)
    ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
    old = ckpt_dir.with_name(ckpt_dir.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)

    if _is_peft_model(raw_model):
        raw_model.save_pretrained(str(tmp / "lora"))
    else:
        torch.save(raw_model.state_dict(), tmp / "model.pt")

    payload = dict(state)
    payload["optimizer"] = optimizer.state_dict()
    payload["scheduler"] = scheduler.state_dict() if scheduler is not None else None
    payload["scaler"] = scaler.state_dict() if scaler is not None else None
    payload["torch_rng"] = torch.get_rng_state()
    payload["cuda_rng"] = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    payload["py_rng"] = py_rng.getstate()
    payload["global_py_rng"] = random.getstate()
    torch.save(payload, tmp / "state.pt")

    shutil.rmtree(old, ignore_errors=True)
    if ckpt_dir.exists():
        os.rename(ckpt_dir, old)
    os.rename(tmp, ckpt_dir)
    shutil.rmtree(old, ignore_errors=True)

    if drive_sync_dir is not None:
        mirror_checkpoint_tarball(ckpt_dir, drive_sync_dir)


def mirror_checkpoint_tarball(ckpt_dir: Path, drive_sync_dir: Path) -> Path:
    """Atomically archive `ckpt_dir` to `drive_sync_dir/<name>.tar.gz`."""
    drive_sync_dir.mkdir(parents=True, exist_ok=True)
    target = drive_sync_dir / f"{ckpt_dir.name}.tar.gz"
    tmp_tar = drive_sync_dir / f"{ckpt_dir.name}.tar.gz.tmp"
    with tarfile.open(tmp_tar, "w:gz") as tf:
        tf.add(ckpt_dir, arcname=ckpt_dir.name)
    os.replace(tmp_tar, target)
    return target


def load_atomic_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[Any],
    py_rng: random.Random,
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Restore training state from `ckpt_dir` (or `ckpt_dir.old` if swap crashed mid-rename)."""
    raw_model = unwrap_model(model)
    candidates = [ckpt_dir, ckpt_dir.with_name(ckpt_dir.name + ".old")]
    chosen: Optional[Path] = None
    for cand in candidates:
        if (cand / "state.pt").is_file():
            chosen = cand
            break
    if chosen is None:
        return None

    if _is_peft_model(raw_model) and (chosen / "lora").is_dir():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sf_path = chosen / "lora" / "adapter_model.safetensors"
        if sf_path.is_file():
            adapters = load_file(str(sf_path), device=str(device))
        else:
            adapters = torch.load(chosen / "lora" / "adapter_model.bin", map_location=device, weights_only=True)
        set_peft_model_state_dict(raw_model, adapters)
    elif (chosen / "model.pt").is_file():
        raw_model.load_state_dict(torch.load(chosen / "model.pt", map_location=device, weights_only=True))

    st = torch.load(chosen / "state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(st.pop("optimizer"))
    sched_state = st.pop("scheduler", None)
    if scheduler is not None and sched_state is not None:
        scheduler.load_state_dict(sched_state)
    scaler_state = st.pop("scaler", None)
    if scaler is not None and scaler_state is not None:
        scaler.load_state_dict(scaler_state)

    torch_rng = st.pop("torch_rng", None)
    if torch_rng is not None:
        torch.set_rng_state(torch_rng)
    cuda_rng = st.pop("cuda_rng", None)
    if cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(cuda_rng)
    saved_py_rng = st.pop("py_rng", None)
    if saved_py_rng is not None:
        py_rng.setstate(saved_py_rng)
    saved_global_rng = st.pop("global_py_rng", None)
    if saved_global_rng is not None:
        random.setstate(saved_global_rng)

    return st


def _safe_save_tokenizer(tok: Any, out_dir: Path) -> None:
    """Save tokenizer safely even if an existing tekken.json copy is read-only (0444)."""
    if tok is None or not hasattr(tok, "save_pretrained"):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tekken.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass
    tok.save_pretrained(str(out_dir))
    for fname in ("tekken.json", "tokenizer.json"):
        p = out_dir / fname
        if p.exists():
            try:
                os.chmod(p, 0o644)
            except OSError:
                pass


def save_lora_adapter(model: nn.Module, tok: Any, out_dir: Path) -> None:
    raw_model = unwrap_model(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    if _is_peft_model(raw_model):
        raw_model.save_pretrained(str(out_dir))
    else:
        torch.save(raw_model.state_dict(), out_dir / "model.pt")
    _safe_save_tokenizer(tok, out_dir)


def merge_lora_clean(
    model_path: str,
    out_lora: Path,
    out_merged: Path,
    profile: GPUProfile,
    tok: Any,
    model_ref: Optional[nn.Module] = None,
) -> None:
    """QLoRA-safe merge: if trained in 4-bit, free GPU and reload clean fp16/bf16 base before merging."""
    out_merged.mkdir(parents=True, exist_ok=True)
    raw_ref = unwrap_model(model_ref) if model_ref is not None else None

    if not profile.load_in_4bit and raw_ref is not None and hasattr(raw_ref, "merge_and_unload"):
        print(f"[v5] Merging native {profile.compute_dtype_name} LoRA -> {out_merged}", flush=True)
        merged = raw_ref.merge_and_unload()
        merged.save_pretrained(str(out_merged), safe_serialization=True)
        _safe_save_tokenizer(tok, out_merged)
        return

    # 4-bit QLoRA path: drop quantized model first, reload clean fp16/bf16 base on GPU, merge & save
    print(f"[v5] QLoRA-safe merge: freeing GPU & reloading clean {profile.compute_dtype_name} base...", flush=True)
    del model_ref, raw_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    clean_dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and profile.cc_major >= 8 and torch.cuda.is_bf16_supported())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else {"": "cpu"}
    try:
        clean_base = _from_pretrained_compat(
            AutoModelForCausalLM,
            model_path,
            trust_remote_code=True,
            dtype=clean_dtype,
            device_map=device_map,
            use_kernels=False,
        )
    except torch.cuda.OutOfMemoryError:
        print("[v5][warn] GPU OOM during clean merge reload; falling back to CPU merge.", flush=True)
        torch.cuda.empty_cache()
        clean_base = _from_pretrained_compat(
            AutoModelForCausalLM,
            model_path,
            trust_remote_code=True,
            dtype=clean_dtype,
            device_map={"": "cpu"},
            use_kernels=False,
        )

    merged = PeftModel.from_pretrained(clean_base, str(out_lora)).merge_and_unload()
    merged.save_pretrained(str(out_merged), safe_serialization=True)
    _safe_save_tokenizer(tok, out_merged)
    print(f"[v5] Clean merged checkpoint saved -> {out_merged}", flush=True)


# =============================================================================
# 7. Core Training Loop (Testable on CPU & Full-Speed on T4/V100S/L4/A100/H100 + DDP)
# =============================================================================
def run_training_loop(
    model: nn.Module,
    train_chunks: Sequence[Dict[str, Any]],
    val_chunks: Sequence[Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[Any],
    profile: GPUProfile,
    out_dir: Path,
    pad_id: int,
    device: torch.device,
    *,
    tok: Any = None,
    epochs: int = 1,
    max_steps: int = 0,
    max_grad_norm: float = 1.0,
    pool_size: int = 256,
    seed: int = 2026,
    eval_every_mins: float = 20.0,
    eval_every_steps: int = 0,
    save_every_mins: float = 20.0,
    save_every_steps: int = 0,
    deadline_hours: float = 11.0,
    drive_sync_dir: Optional[Path] = None,
    resume: bool = False,
    log_every_steps: int = 5,
    clock_fn: Callable[[], float] = time.monotonic,
    dist_ctx: Optional[DistContext] = None,
) -> Dict[str, Any]:
    """Execute exact token-weighted SFT training with native DDP, EMA logging, validation & atomic resume."""
    if not train_chunks:
        raise ValueError("train_chunks is empty (no supervised tokens found)")

    dctx = dist_ctx or DistContext()
    is_ddp_model = isinstance(model, nn.parallel.DistributedDataParallel)
    uses_wrapper_forward = isinstance(model, (nn.parallel.DistributedDataParallel, ChunkedCEWrapper))

    if dctx.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpt"
    log_path = out_dir / "progress.log"
    status_path = out_dir / "status.json"

    py_rng = random.Random(seed)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # Estimate total optimizer steps for progress / ETA reporting
    probe_batches = make_token_budget_batches(
        train_chunks, tok_budget=profile.tok_budget, rng=random.Random(seed), shuffle=True, pool_size=pool_size
    )
    _, probe_rank_batches = shard_batches_for_rank(probe_batches, dctx.rank, dctx.world_size)
    est_steps_per_ep = max(1, math.ceil(len(probe_rank_batches) / float(max(1, profile.grad_accum))))
    total_steps = int(max_steps) if max_steps > 0 else int(est_steps_per_ep * max(1, epochs))

    start_epoch = 0
    batch_idx = 0
    opt_step = 0
    best_val_bpc = float("inf")
    seen_tokens = 0
    seen_sup_tokens = 0
    ema_loss: Optional[float] = None
    epoch_batches: Optional[List[List[int]]] = None
    last_val: Dict[str, Any] = {"val_loss": None, "val_bpc": None, "val_sup_tokens": 0, "val_s": 0.0}

    resumed_from_ckpt = False
    if resume:
        st = load_atomic_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler, py_rng, device)
        if st is not None:
            start_epoch = int(st["epoch"])
            batch_idx = int(st["batch_idx"])
            opt_step = int(st["opt_step"])
            best_val_bpc = float(st["best_val_bpc"])
            seen_tokens = int(st["seen_tokens"])
            seen_sup_tokens = int(st.get("seen_sup_tokens", 0))
            ema_loss = st.get("ema_loss", None)
            epoch_batches = st.get("epoch_batches", None)
            resumed_from_ckpt = True
            if dctx.is_main:
                print(
                    f"[v5] Resumed from {ckpt_dir}: epoch={start_epoch} batch_idx={batch_idx} "
                    f"opt_step={opt_step} best_val_bpc={best_val_bpc:.4f} seen_tokens={seen_tokens:,}",
                    flush=True,
                )
        dist_barrier(dctx)

    run_start_t = clock_fn()
    last_eval_t = run_start_t
    last_save_t = run_start_t
    interval_t = run_start_t
    interval_tokens = 0
    interval_sup_tokens = 0
    soft_stopped = False

    use_amp = device.type == "cuda" and profile.compute_dtype_name in ("float16", "bfloat16")
    amp_dtype = profile.torch_dtype
    grad_scaler_enabled = scaler is not None and getattr(scaler, "is_enabled", lambda: False)()

    def _log_line(msg: str) -> None:
        if not dctx.is_main:
            return
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(msg + "\n")

    def _make_state(cur_ep: int, cur_bidx: int, cur_batches_all: Optional[List[List[int]]]) -> Dict[str, Any]:
        return {
            "epoch": cur_ep,
            "batch_idx": cur_bidx,
            "opt_step": opt_step,
            "best_val_bpc": best_val_bpc,
            "seen_tokens": seen_tokens,
            "seen_sup_tokens": seen_sup_tokens,
            "ema_loss": ema_loss,
            "epoch_batches": cur_batches_all,
            "profile": profile.name,
            "world_size": dctx.world_size,
        }

    def _maybe_run_val(tag: str) -> None:
        nonlocal best_val_bpc, last_val, last_eval_t
        if not val_chunks:
            return
        last_val = evaluate_model(
            model,
            val_chunks,
            tok_budget=profile.tok_budget,
            pad_id=pad_id,
            device=device,
            ce_chunk_size=profile.ce_chunk_size,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
            sdpa_backends=profile.sdpa_backends,
            pool_size=pool_size,
            dist_ctx=dctx,
        )
        last_eval_t = clock_fn()
        vbpc = last_val["val_bpc"]
        improved = vbpc is not None and vbpc < best_val_bpc
        if improved:
            best_val_bpc = float(vbpc)
            if dctx.is_main:
                save_lora_adapter(model, tok, out_dir / "best")
        _log_line(
            f"[v5][eval:{tag}] step={opt_step}/{total_steps} val_loss={last_val['val_loss']} "
            f"val_bpc={vbpc} best_val_bpc={best_val_bpc:.4f} val_sup_tok={last_val['val_sup_tokens']} "
            f"val_s={last_val['val_s']}s{' *BEST*' if improved else ''}"
        )

    def _save_ckpt(next_ep: int, next_idx: int, next_batches_all: Optional[List[List[int]]]) -> None:
        if dctx.is_main:
            save_atomic_checkpoint(
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                _make_state(next_ep, next_idx, next_batches_all),
                py_rng,
                drive_sync_dir=drive_sync_dir,
            )
        dist_barrier(dctx)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for ep in range(start_epoch, max(1, epochs)):
        if soft_stopped or (max_steps > 0 and opt_step >= max_steps):
            break

        if ep == start_epoch and resumed_from_ckpt and epoch_batches:
            cur_all_batches, cur_batches = shard_batches_for_rank(epoch_batches, dctx.rank, dctx.world_size)
            cur_idx = batch_idx
        else:
            raw_batches = make_token_budget_batches(
                train_chunks,
                tok_budget=profile.tok_budget,
                rng=py_rng,
                shuffle=True,
                pool_size=pool_size,
            )
            if dctx.world_size > 1 and len(raw_batches) < dctx.world_size:
                raise ValueError(
                    f"DDP requires at least world_size={dctx.world_size} micro-batches per epoch, "
                    f"got {len(raw_batches)}"
                )
            cur_all_batches, cur_batches = shard_batches_for_rank(raw_batches, dctx.rank, dctx.world_size)
            cur_idx = 0

        n_batches = len(cur_batches)
        while cur_idx < n_batches:
            if max_steps > 0 and opt_step >= max_steps:
                break

            # Exact grad_accum window (automatically handles partial final window symmetrically across ranks!)
            win_end = min(n_batches, cur_idx + max(1, profile.grad_accum))
            win_batches = cur_batches[cur_idx:win_end]

            # Pre-count exact supervised tokens globally across ALL ranks in this grad_accum window
            local_window_n_sup = sum(int(train_chunks[i]["n_sup"]) for b in win_batches for i in b)
            cur_idx = win_end
            if dctx.is_distributed and dist.is_available() and dist.is_initialized():
                t_sup = torch.tensor([local_window_n_sup], dtype=torch.long, device=device)
                dist.all_reduce(t_sup, op=dist.ReduceOp.SUM)
                global_window_n_sup = int(t_sup.item())
            else:
                global_window_n_sup = local_window_n_sup

            if global_window_n_sup <= 0:
                continue

            # Exact DDP identity: dividing each rank's CE sum by (global_window_n_sup / world_size)
            # yields exact (/ global_window_n_sup) after DDP's (1 / world_size) gradient average!
            mb_denom = compute_ddp_loss_denom(global_window_n_sup, dctx.world_size)

            optimizer.zero_grad(set_to_none=True)
            window_ce_sum = 0.0
            window_real_tok = 0
            window_sup_actual = 0

            n_win_mb = len(win_batches)
            for mb_i, b in enumerate(win_batches):
                inp, lab, n_real, _ = collate_right_padded(train_chunks, b, pad_id, device)
                sync_ctx = model.no_sync() if (is_ddp_model and mb_i < n_win_mb - 1) else nullcontext()
                autocast_ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True)
                    if use_amp
                    else nullcontext()
                )
                with sync_ctx:
                    with autocast_ctx:
                        if uses_wrapper_forward:
                            mb_scaled_loss, mb_ce_sum, mb_n_sup = model(
                                input_ids=inp,
                                labels=lab,
                                denom=mb_denom,
                                chunk_size=profile.ce_chunk_size,
                                sdpa_backends=profile.sdpa_backends,
                            )
                        else:
                            mb_scaled_loss, mb_ce_sum, mb_n_sup = compute_chunked_ce_loss(
                                model,
                                input_ids=inp,
                                labels=lab,
                                chunk_size=profile.ce_chunk_size,
                                denom=mb_denom,
                                sdpa_backends=profile.sdpa_backends,
                            )
                    if mb_n_sup <= 0:
                        continue
                    if grad_scaler_enabled:
                        scaler.scale(mb_scaled_loss).backward()
                    else:
                        mb_scaled_loss.backward()

                window_ce_sum += mb_ce_sum
                window_real_tok += n_real
                window_sup_actual += mb_n_sup

            if dctx.is_distributed and dist.is_available() and dist.is_initialized():
                stats_t = torch.tensor(
                    [window_ce_sum, float(window_real_tok), float(window_sup_actual)],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
                window_ce_sum = float(stats_t[0].item())
                window_real_tok = int(round(stats_t[1].item()))
                window_sup_actual = int(round(stats_t[2].item()))

            if window_sup_actual <= 0:
                continue

            # Optimizer + Scheduler step
            if grad_scaler_enabled:
                scale_before = scaler.get_scale()
                scaler.unscale_(optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None and scaler.get_scale() >= scale_before:
                    scheduler.step()
            else:
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            opt_step += 1
            seen_tokens += window_real_tok
            seen_sup_tokens += window_sup_actual
            interval_tokens += window_real_tok
            interval_sup_tokens += window_sup_actual

            step_loss = window_ce_sum / float(window_sup_actual)
            ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)

            now = clock_fn()
            # EMA logging every `log_every_steps` (default 5) optimizer steps (rank 0 only)
            if opt_step % max(1, log_every_steps) == 0 or opt_step == total_steps:
                dt = max(1e-6, now - interval_t)
                tok_s = interval_tokens / dt
                sup_tok_s = interval_sup_tokens / dt
                elapsed_run = max(1e-6, now - run_start_t)
                steps_done_this_run = max(1, opt_step)
                rem_steps = max(0, total_steps - opt_step)
                eta_min = ((elapsed_run / steps_done_this_run) * rem_steps) / 60.0
                vram_peak_gb = (
                    round(torch.cuda.max_memory_allocated(device) / float(1024 ** 3), 2)
                    if torch.cuda.is_available() and device.type == "cuda"
                    else 0.0
                )
                cur_lr = optimizer.param_groups[0]["lr"]
                pct = min(100.0, 100.0 * opt_step / float(max(1, total_steps)))
                msg = (
                    f"[v5] ep={ep+1}/{epochs} step={opt_step}/{total_steps} ({pct:.1f}%) "
                    f"loss={step_loss:.4f} ema={ema_loss:.4f} tok/s={tok_s:.0f} sup_tok/s={sup_tok_s:.0f} "
                    f"vram={vram_peak_gb:.2f}GB lr={cur_lr:.2e} eta={eta_min:.1f}m"
                )
                _log_line(msg)
                if dctx.is_main:
                    _atomic_write_json(
                        status_path,
                        {
                            "stage": "training",
                            "profile": profile.name,
                            "world_size": dctx.world_size,
                            "epoch": ep + 1,
                            "epochs": epochs,
                            "opt_step": opt_step,
                            "total_steps": total_steps,
                            "pct": round(pct, 1),
                            "step_loss": round(step_loss, 5),
                            "ema_loss": round(ema_loss, 5),
                            "tok_per_s": round(tok_s, 1),
                            "sup_tok_per_s": round(sup_tok_s, 1),
                            "vram_peak_gb": vram_peak_gb,
                            "lr": cur_lr,
                            "eta_min": round(eta_min, 2),
                            "seen_tokens": seen_tokens,
                            "seen_sup_tokens": seen_sup_tokens,
                            "best_val_bpc": None if math.isinf(best_val_bpc) else round(best_val_bpc, 5),
                            "last_val_loss": last_val["val_loss"],
                            "last_val_bpc": last_val["val_bpc"],
                        },
                    )
                interval_t = now
                interval_tokens = 0
                interval_sup_tokens = 0

            # Synchronize time-based decisions across DDP ranks (rank 0 decides, broadcast to all)
            due_eval_local = bool(val_chunks) and (
                (eval_every_mins > 0 and (now - last_eval_t) >= (eval_every_mins * 60.0))
                or (eval_every_steps > 0 and (opt_step % eval_every_steps == 0))
            )
            due_deadline_local = deadline_hours > 0 and (now - run_start_t) >= (deadline_hours * 3600.0)
            due_save_local = (
                (save_every_mins > 0 and (now - last_save_t) >= (save_every_mins * 60.0))
                or (save_every_steps > 0 and (opt_step % save_every_steps == 0))
            )
            due_eval, due_deadline, due_save = _broadcast_flags(
                (due_eval_local, due_deadline_local, due_save_local), device, dctx
            )

            # Periodic validation
            if due_eval:
                _maybe_run_val(f"step{opt_step}")

            # Soft deadline check (clean stop before disconnect!)
            if due_deadline:
                next_ep, next_idx, next_batches = (
                    (ep, cur_idx, cur_all_batches) if cur_idx < n_batches else (ep + 1, 0, None)
                )
                _save_ckpt(next_ep, next_idx, next_batches)
                _log_line(
                    f"[v5] Soft deadline ({deadline_hours:.2f}h) reached at ep={ep+1} "
                    f"batch_idx={cur_idx}/{n_batches} step={opt_step}; atomic checkpoint saved."
                )
                soft_stopped = True
                break

            # Periodic atomic time-based / step-based checkpoint
            if due_save:
                next_ep, next_idx, next_batches = (
                    (ep, cur_idx, cur_all_batches) if cur_idx < n_batches else (ep + 1, 0, None)
                )
                _save_ckpt(next_ep, next_idx, next_batches)
                last_save_t = clock_fn()
                _log_line(
                    f"[v5][ckpt] Atomic checkpoint saved at ep={ep+1} batch_idx={cur_idx}/{n_batches} "
                    f"step={opt_step}"
                )

        # End-of-epoch (or max_steps) validation + checkpoint
        if not soft_stopped:
            reached_max = max_steps > 0 and opt_step >= max_steps
            if val_chunks and not reached_max:
                _maybe_run_val(f"ep{ep+1}")
            next_ep, next_idx, next_batches = (
                (ep, cur_idx, cur_all_batches) if cur_idx < n_batches else (ep + 1, 0, None)
            )
            _save_ckpt(next_ep, next_idx, next_batches)
            last_save_t = clock_fn()

    # Save final adapter (rank 0 only)
    if dctx.is_main:
        save_lora_adapter(model, tok, out_dir)

    wall_s = round(clock_fn() - run_start_t, 2)
    report = {
        "stage": "soft_stopped" if soft_stopped else "done",
        "profile": asdict(profile),
        "world_size": dctx.world_size,
        "opt_steps": opt_step,
        "seen_tokens": seen_tokens,
        "seen_sup_tokens": seen_sup_tokens,
        "ema_loss": None if ema_loss is None else round(ema_loss, 5),
        "last_val_loss": last_val["val_loss"],
        "last_val_bpc": last_val["val_bpc"],
        "best_val_bpc": None if math.isinf(best_val_bpc) else round(best_val_bpc, 5),
        "soft_stopped": soft_stopped,
        "wall_s": wall_s,
        "out_dir": str(out_dir),
    }
    if dctx.is_main:
        _atomic_write_json(out_dir / "genesis_v5_report.json", report)
        _atomic_write_json(status_path, report)
    dist_barrier(dctx)
    return report


# =============================================================================
# 8. CLI Entrypoint
# =============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="M2X Genesis v5 Auto-Adapting SFT Trainer (T4/V100S/L4/A100/H100 + DDP)")
    ap.add_argument("--model", required=True, help="Base HF model path or ID (e.g. extracted Ministral-3-3B)")
    ap.add_argument("--train", type=Path, required=True, help="Train JSONL file (or dir containing train.jsonl)")
    ap.add_argument("--val", type=Path, default=None, help="Optional Val JSONL file")
    ap.add_argument("--out-lora", type=Path, required=True, help="Output directory for LoRA, ckpt, logs")
    ap.add_argument("--out-merged", type=Path, default=None, help="Optional output dir for clean merged model")
    ap.add_argument("--profile", default="auto", choices=["auto", "t4", "v100s", "l4", "a100_40", "a100_80", "cpu"])
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--tok-budget", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--ce-chunk", type=int, default=None)
    ap.add_argument("--gc-skip", type=int, default=None)
    ap.add_argument("--no-gc", action="store_true")
    ap.add_argument("--force-4bit", action="store_true")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--liger", action="store_true")
    ap.add_argument("--no-liger", action="store_true")
    ap.add_argument("--lora-r", type=int, default=None)
    ap.add_argument("--lora-alpha", type=int, default=None)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--pool-size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-every-mins", type=float, default=20.0)
    ap.add_argument("--eval-every-steps", type=int, default=0)
    ap.add_argument("--save-every-mins", type=float, default=20.0)
    ap.add_argument("--save-every-steps", type=int, default=0)
    ap.add_argument("--deadline-hours", type=float, default=11.0)
    ap.add_argument("--drive-sync-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    dist_ctx = init_distributed()
    try:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        train_path = args.train / "train.jsonl" if args.train.is_dir() else args.train
        val_path = args.val
        if val_path is None and args.train.is_dir() and (args.train / "val.jsonl").is_file():
            val_path = args.train / "val.jsonl"

        profile = apply_cli_overrides(
            detect_gpu_profile(override=args.profile),
            args,
            world_size=dist_ctx.world_size,
        )
        if dist_ctx.is_main:
            print(
                f"[v5] Auto-detected GPU profile (world_size={dist_ctx.world_size}): "
                f"{json.dumps(asdict(profile), ensure_ascii=False)}",
                flush=True,
            )

        tok, model, model_info = load_hf_model_and_tokenizer(
            model_path=args.model,
            profile=profile,
            lora_r=profile.lora_r,
            lora_alpha=profile.lora_alpha,
            lora_dropout=args.lora_dropout,
            local_rank=dist_ctx.local_rank,
        )
        if dist_ctx.is_main:
            print(f"[v5] Model loaded: {json.dumps(model_info, ensure_ascii=False)}", flush=True)

        if dist_ctx.is_main:
            print(f"[v5] Loading & tokenizing train dataset: {train_path}", flush=True)
        train_records = load_jsonl_records(train_path, limit=args.limit)
        drift_stats = verify_chunked_vs_full_tokenization(
            tok, train_records, sample_size=64, quiet=not dist_ctx.is_main
        )

        train_chunks: List[Dict[str, Any]] = []
        for rec in train_records:
            train_chunks.extend(
                encode_record(tok, rec, max_seq_len=profile.max_seq_len, overlap_tokens=args.overlap)
            )

        val_chunks: List[Dict[str, Any]] = []
        if val_path is not None and val_path.is_file():
            val_records = load_jsonl_records(val_path, limit=args.val_limit)
            for rec in val_records:
                val_chunks.extend(
                    encode_record(tok, rec, max_seq_len=profile.max_seq_len, overlap_tokens=args.overlap)
                )

        n_train_tok = sum(len(c["ids"]) for c in train_chunks)
        n_train_sup = sum(int(c["n_sup"]) for c in train_chunks)
        if dist_ctx.is_main:
            print(
                f"[v5] Dataset ready: train_records={len(train_records)} train_chunks={len(train_chunks)} "
                f"train_tok={n_train_tok:,} sup_tok={n_train_sup:,} ({100.0*n_train_sup/max(1, n_train_tok):.1f}%) "
                f"val_chunks={len(val_chunks)}",
                flush=True,
            )

        device = (
            torch.device(f"cuda:{dist_ctx.local_rank}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

        train_model: nn.Module = model
        if dist_ctx.is_distributed:
            wrapped = ChunkedCEWrapper(
                model,
                chunk_size=profile.ce_chunk_size,
                sdpa_backends=profile.sdpa_backends,
            )
            if device.type == "cuda":
                train_model = nn.parallel.DistributedDataParallel(
                    wrapped,
                    device_ids=[dist_ctx.local_rank],
                    output_device=dist_ctx.local_rank,
                    find_unused_parameters=False,
                )
            else:
                train_model = nn.parallel.DistributedDataParallel(
                    wrapped,
                    find_unused_parameters=False,
                )

        trainable_params = [p for p in train_model.parameters() if p.requires_grad]
        optimizer, opt_name = build_optimizer(
            trainable_params, profile=profile, lr=profile.lr, weight_decay=args.weight_decay
        )

        probe_batches = make_token_budget_batches(
            train_chunks,
            tok_budget=profile.tok_budget,
            rng=random.Random(args.seed),
            shuffle=True,
            pool_size=args.pool_size,
        )
        _, probe_rank_batches = shard_batches_for_rank(probe_batches, dist_ctx.rank, dist_ctx.world_size)
        est_steps_per_ep = max(1, math.ceil(len(probe_rank_batches) / float(max(1, profile.grad_accum))))
        total_steps = int(args.max_steps) if args.max_steps > 0 else int(est_steps_per_ep * max(1, args.epochs))
        scheduler = build_cosine_schedule(
            optimizer,
            total_steps=total_steps,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
        )
        scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if (profile.use_grad_scaler and torch.cuda.is_available())
            else None
        )
        if dist_ctx.is_main:
            print(
                f"[v5] Optimizer={opt_name} total_steps={total_steps} scaler={scaler is not None} "
                f"device={device} world_size={dist_ctx.world_size} grad_accum={profile.grad_accum}",
                flush=True,
            )

        report = run_training_loop(
            model=train_model,
            train_chunks=train_chunks,
            val_chunks=val_chunks,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            profile=profile,
            out_dir=args.out_lora,
            pad_id=int(tok.pad_token_id),
            device=device,
            tok=tok,
            epochs=args.epochs,
            max_steps=args.max_steps,
            max_grad_norm=args.max_grad_norm,
            pool_size=args.pool_size,
            seed=args.seed,
            eval_every_mins=args.eval_every_mins,
            eval_every_steps=args.eval_every_steps,
            save_every_mins=args.save_every_mins,
            save_every_steps=args.save_every_steps,
            deadline_hours=args.deadline_hours,
            drive_sync_dir=args.drive_sync_dir,
            resume=args.resume,
            dist_ctx=dist_ctx,
        )
        report["tokenization_check"] = drift_stats
        report["model_info"] = model_info

        dist_barrier(dist_ctx)
        if dist_ctx.is_main:
            if args.out_merged is not None and not report.get("soft_stopped", False):
                if profile.load_in_4bit:
                    del train_model, model, optimizer, scheduler, scaler
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    merge_lora_clean(
                        model_path=args.model,
                        out_lora=args.out_lora,
                        out_merged=args.out_merged,
                        profile=profile,
                        tok=tok,
                        model_ref=None,
                    )
                else:
                    merge_lora_clean(
                        model_path=args.model,
                        out_lora=args.out_lora,
                        out_merged=args.out_merged,
                        profile=profile,
                        tok=tok,
                        model_ref=unwrap_model(train_model),
                    )
                report["out_merged"] = str(args.out_merged)

            _atomic_write_json(args.out_lora / "genesis_v5_report.json", report)
            print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        dist_barrier(dist_ctx)
        return report
    finally:
        cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
