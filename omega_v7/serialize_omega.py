"""M2X OMEGA v7.1 — Curriculum & Differential-Loss Serializer.

Produces training-ready artifacts aligned with `M2X_OMEGA_V7_PLAN.md` (§4, §5, §10)
and 100% compatible with both `sft/train_genesis_v5_sft.py` and `omega_v7/train_omega_v7.py`:

1. Exact Per-Segment Token Loss Weighting (§4):
   - `0.00`: `<world>`, `<obs>`, `<mem>`, `<d>`, `<chat ...>`, `<res>`, `<res q>`, `<ev>`,
             `<mood ...>` (input), background `pre_do` `<act>`, replayed lines
             (`replay_line_indices` / `replay_event_ids` / `stream_entries[*].replayed`),
             failed/masked student turns (`masked_turn_indices`), lines `< ctx_until`,
             BOS, padding, and sliding-window overlap prefixes.
   - `0.45`: `<think>`
   - `0.80`: `<say>` / `<say @Name>` (standard)
   - `1.20`: `<say>` / `<say @Name>` on critical negotiation / refusal
   - `1.10`: `<meta>`, `<q>`
   - `1.40`: `<act>` (including `expect:`)
   - `1.00`: `<eot>`
   - `×1.25` multiplier (capped at `1.75`) on every supervised target span belonging to
     `corrective_turn_indices` (first verified Teaching-Through-Failure recovery turn!).

2. Tekken-Safe Exact Weighted Span Serialization (ZERO `offset_mapping` needed):
   - Emits `weighted_spans: [[start_char, end_char, weight], ...]` aligned to exact line
     boundaries (`\\n`) + backwards-compatible `targets: [[start_char, end_char], ...]`.
   - Provides `tokenize_weighted_spans_no_bos(...)`, `build_weighted_sliding_windows(...)`,
     and `verify_weighted_tokenization_alignment(...)` extending `sft/train_genesis_v5_sft.py`.

3. 3-Stage Curricular SFT Shards (v7.1 Pivot §10):
   - `stage1_foundations.jsonl`
   - `stage2_cf_pro_human_ttf.jsonl`
   - `stage3_live_living_mind.jsonl` (targeting **35–45%** live / live-calibrated decision weight)

4. Additional Training & Quantization Artifacts:
   - `midtrain_1_21_11.jsonl` (conditional H4–H8 mid-training corpus)
   - `dpo_verified_pairs.jsonl` (same-state validated & decontaminated DPO pairs)
   - `imatrix_calibration_512.txt` (512 dedicated train calibration sequences × ~1024 tokens:
     40% live/pro-human, 25% TTF errors, 15% long compaction, 10% social/chat,
     10% inventory/arith — 0% bench data!)

CLI usage:
    sim/.venv/Scripts/python.exe omega_v7/serialize_omega.py \\
        --curated-dir data/omega_v7/curated --out-dir data/omega_v7/serialized
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    extract_record_texts,
    normalize_text,
)

# ---------------------------------------------------------------------------
# 1. Exact Differential Loss Weight Table (Plan §4)
# ---------------------------------------------------------------------------

WEIGHT_CONTEXT: float = 0.0
WEIGHT_THINK: float = 0.45
WEIGHT_SAY: float = 0.80
WEIGHT_SAY_CRITICAL: float = 1.20
WEIGHT_META: float = 1.10
WEIGHT_Q: float = 1.10
WEIGHT_ACT: float = 1.40
WEIGHT_EOT: float = 1.00

CORRECTIVE_MULTIPLIER: float = 1.25
CORRECTIVE_WEIGHT_CAP: float = 1.75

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
    "<mood ",
)

# Critical negotiation / refusal / priority-conflict cues for <say> weight 1.20
_CRITICAL_NEGOTIATION_RE = re.compile(
    r"("
    r"\bimpossible\b|\bje ne peux pas\b|\bpeux pas\b|\bpas possible\b|\bcannot\b|\bcan't\b|\bwon't\b|"
    r"\brefus\w*\b|\bdésolé\b|\bdesole\b|\bsorry\b|\bcompromis\w*\b|\bnégoci\w*\b|\bnegoci\w*\b|"
    r"\bpriorit[ée]\b|\bpriority\b|\bd'abord\b|\bavant de\b|\binstead\b|\bplutôt\b|\bplutot\b|"
    r"\bréserv[ée]\w*\b|\breserv[ée]\w*\b|\breserved\b|\bpas assez\b|\bnot enough\b|\bil manque\b|\bmissing\b|"
    r"\btrop dangereux\b|\btoo dangerous\b|\btu préfères\b|\btu preferes\b|\bwould you prefer\b|"
    r"\bconfirm\w*\b|\bannul[ée]\w*\b|\bcancel\w*\b|\bconflit\b|\bconflict\b|\bincompatible\b"
    r")",
    re.IGNORECASE,
)

# Implied Q&A / Arithmetic answer splitters for non-DSL external records
_QA_ANSWER_LINE_RE = re.compile(
    r"^(?:Calcul|Calculation|Solution|Réponse|Reponse|Answer|Raisonnement)\s*:",
    re.IGNORECASE,
)

# IMatrix target distribution (Plan §5: 512 sequences × ~1024 tokens)
IMATRIX_TARGET_COUNT: int = 512
IMATRIX_TARGET_TOKENS: int = 1024
IMATRIX_BUCKET_SHARES: Dict[str, float] = {
    "live_pro_human": 0.40,
    "ttf_errors": 0.25,
    "long_compaction": 0.15,
    "social_chat": 0.10,
    "inventory_arith": 0.10,
}
assert abs(sum(IMATRIX_BUCKET_SHARES.values()) - 1.0) < 1e-9

# Stage 3 live / live-calibrated target share (v7.1 Pivot §10)
STAGE3_LIVE_SHARE_MIN: float = 0.35
STAGE3_LIVE_SHARE_MAX: float = 0.45
STAGE3_LIVE_SHARE_TARGET: float = 0.40


# ---------------------------------------------------------------------------
# 2. Helpers: Token Estimation, Span Normalization & Negotiation Detection
# ---------------------------------------------------------------------------


def estimate_tokens_fast(text: str) -> int:
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.6)))


def detect_critical_negotiation_or_refusal(say_line: str) -> bool:
    """Return True if a `<say>` line expresses critical negotiation, refusal, or priority compromise."""
    s = say_line.strip()
    if s.startswith("<say"):
        body = s.split(">", 1)[1].strip() if ">" in s else s
    else:
        body = s
    if not body:
        return False
    return bool(_CRITICAL_NEGOTIATION_RE.search(body))


def _merge_weighted_spans(spans: Sequence[Sequence[Any]]) -> List[List[Any]]:
    """Sort & merge adjacent/overlapping spans that share the exact same weight; drop zero/negative weights."""
    cleaned: List[Tuple[int, int, float]] = []
    for sp in spans:
        s, e, w = int(sp[0]), int(sp[1]), float(sp[2])
        if e > s and w > 0.0:
            cleaned.append((s, e, round(w, 6)))
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: (x[0], x[1]))
    merged: List[List[Any]] = [[cleaned[0][0], cleaned[0][1], cleaned[0][2]]]
    for s, e, w in cleaned[1:]:
        prev = merged[-1]
        if s == prev[1] and abs(w - prev[2]) < 1e-9:
            prev[1] = e
        elif s < prev[1]:
            # Overlapping spans should never occur from line masking; resolve deterministically
            if e > prev[1]:
                if abs(w - prev[2]) < 1e-9:
                    prev[1] = e
                else:
                    merged.append([prev[1], e, w])
        else:
            merged.append([s, e, w])
    return merged


def weighted_spans_to_targets(weighted_spans: Sequence[Sequence[Any]]) -> List[List[int]]:
    """Convert `weighted_spans` into merged `[start, end]` targets compatible with `train_genesis_v5_sft.py`."""
    pos = sorted((int(s), int(e)) for s, e, w in weighted_spans if int(e) > int(s) and float(w) > 0.0)
    if not pos:
        return []
    out: List[List[int]] = [[pos[0][0], pos[0][1]]]
    for s, e in pos[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def _looks_like_dsl(lines: Sequence[str]) -> bool:
    return any(ln.lstrip().startswith(DSL_MARKER_PREFIXES) for ln in lines)


def _expand_record_lines_with_replay(
    record: Dict[str, Any],
) -> Tuple[List[str], Set[int]]:
    """Extract canonical flat lines + exact 0-based `replay_line_indices` from any M2X record.

    Handles:
      - `stream_entries` (from `CognitiveEpisode.export_training_record()` with `replayed` & `event_id`)
      - `replay_line_indices` (explicit 0-based line indices)
      - `replay_event_ids` matched against `stream_entries[*].event_id` or `line_event_ids`
      - `stream` (list[str] | str) or `text` (str) or `lines` (list[str])
    """
    replay_line_indices: Set[int] = {
        int(i)
        for i in (
            list(record.get("replay_line_indices") or ())
            + list(record.get("replayed_line_indices") or ())
        )
    }
    replay_event_ids: Set[int] = {int(e) for e in (record.get("replay_event_ids") or ())}
    lines: List[str] = []

    if isinstance(record.get("stream_entries"), list) and record["stream_entries"]:
        for entry in record["stream_entries"]:
            if not isinstance(entry, dict) or entry.get("text") is None:
                continue
            eid = entry.get("event_id")
            is_rep = bool(entry.get("replayed", False)) or (
                eid is not None and int(eid) in replay_event_ids
            )
            sub_lines = str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n").split("\n")
            for sl in sub_lines:
                idx = len(lines)
                lines.append(sl)
                if is_rep:
                    replay_line_indices.add(idx)
        return lines, replay_line_indices

    raw_stream = record.get("stream")
    if isinstance(raw_stream, list):
        line_event_ids = record.get("line_event_ids") if isinstance(record.get("line_event_ids"), list) else None
        for chunk_i, item in enumerate(raw_stream):
            sub_lines = str(item).replace("\r\n", "\n").replace("\r", "\n").split("\n")
            eid = line_event_ids[chunk_i] if (line_event_ids is not None and chunk_i < len(line_event_ids)) else None
            is_rep = (eid is not None and int(eid) in replay_event_ids)
            for sl in sub_lines:
                idx = len(lines)
                lines.append(sl)
                if is_rep:
                    replay_line_indices.add(idx)
        return lines, replay_line_indices

    if isinstance(raw_stream, str) and raw_stream:
        lines = raw_stream.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")
    elif isinstance(record.get("text"), str) and record["text"]:
        lines = record["text"].replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")
    elif isinstance(record.get("lines"), list):
        for item in record["lines"]:
            lines.extend(str(item).replace("\r\n", "\n").replace("\r", "\n").split("\n"))

    line_event_ids = record.get("line_event_ids")
    if isinstance(line_event_ids, list) and replay_event_ids:
        for idx, eid in enumerate(line_event_ids):
            if eid is not None and int(eid) in replay_event_ids:
                replay_line_indices.add(idx)

    return lines, replay_line_indices


# ---------------------------------------------------------------------------
# 3. Differential-Loss Span Masking (Core Plan §4 Implementation)
# ---------------------------------------------------------------------------


def _infer_corrective_turns(
    clean_lines: Sequence[str],
    masked_turns: Set[int],
) -> Set[int]:
    """Infer first verified recovery turn after a masked failed turn when `corrective_turn_indices` is omitted."""
    if not masked_turns:
        return set()
    # Map each model turn to its following <res> status
    in_env_close: Optional[str] = None
    in_turn = False
    turn_counter = 0
    cur_turn_idx = -1
    turn_res: Dict[int, Optional[str]] = {}
    last_completed_turn: Optional[int] = None
    n_lines = len(clean_lines)

    for i, ln in enumerate(clean_lines):
        if in_env_close is not None:
            if in_env_close in ln:
                in_env_close = None
            continue
        opened = False
        for otag, ctag in ENV_BLOCK_OPEN_TO_CLOSE:
            if ln.startswith(otag):
                opened = True
                if ctag not in ln[len(otag):]:
                    in_env_close = ctag
                break
        if opened:
            continue

        is_model = ln.startswith(MODEL_LINE_PREFIXES)
        if is_model and ln.startswith("<act>"):
            next_is_eot = (i + 1 < n_lines) and (clean_lines[i + 1].strip() == "<eot>")
            if not next_is_eot:
                is_model = False

        if is_model:
            if not in_turn:
                in_turn = True
                cur_turn_idx = turn_counter
                turn_res.setdefault(cur_turn_idx, None)
            if ln.strip() == "<eot>":
                in_turn = False
                last_completed_turn = cur_turn_idx
                turn_counter += 1
        else:
            if in_turn:
                in_turn = False
                last_completed_turn = cur_turn_idx
                turn_counter += 1
            if ln.startswith("<res> ") and last_completed_turn is not None:
                toks = ln[6:].split()
                if toks and turn_res.get(last_completed_turn) is None:
                    turn_res[last_completed_turn] = toks[0]

    inferred: Set[int] = set()
    for mt in sorted(masked_turns):
        # First unmasked turn strictly after `mt` that achieves `<res> ok` (or has no failing res)
        nxt = mt + 1
        while nxt < turn_counter and nxt in masked_turns:
            nxt += 1
        if nxt < turn_counter:
            status = turn_res.get(nxt)
            if status in ("ok", None):
                inferred.add(nxt)
    return inferred


def mask_stream_lines_weighted(
    lines: Sequence[str],
    *,
    masked_turn_indices: Optional[Iterable[int]] = None,
    corrective_turn_indices: Optional[Iterable[int]] = None,
    replay_line_indices: Optional[Iterable[int]] = None,
    critical_say_turn_indices: Optional[Iterable[int]] = None,
    critical_say_line_indices: Optional[Iterable[int]] = None,
    ctx_until: int = 0,
    auto_detect_critical_say: bool = True,
    auto_infer_corrective: bool = True,
    force_critical_say: Optional[bool] = None,
) -> Tuple[str, List[List[Any]], Dict[str, Any]]:
    """Build canonical stream text + exact per-segment differential `weighted_spans` (Plan §4).

    Returns:
      (text_with_trailing_newline, weighted_spans, stats)
      where `weighted_spans` is `[[start_char, end_char, weight], ...]` (strictly positive weights;
      everything outside `weighted_spans` has weight 0.0 / label -100).
    """
    clean_lines = [str(ln).rstrip("\r\n") for ln in lines]
    masked_turns: Set[int] = {int(t) for t in (masked_turn_indices or ())}
    replay_lines: Set[int] = {int(i) for i in (replay_line_indices or ())}
    crit_turns: Set[int] = {int(t) for t in (critical_say_turn_indices or ())}
    crit_lines: Set[int] = {int(i) for i in (critical_say_line_indices or ())}

    if corrective_turn_indices is not None:
        corrective_turns: Set[int] = {int(t) for t in corrective_turn_indices}
    elif auto_infer_corrective and masked_turns:
        corrective_turns = _infer_corrective_turns(clean_lines, masked_turns)
    else:
        corrective_turns = set()

    raw_spans: List[List[Any]] = []
    segment_char_counts: Counter[str] = Counter()
    segment_line_counts: Counter[str] = Counter()
    corrective_lines_count = 0
    replayed_masked_count = 0

    pos = 0
    n_lines = len(clean_lines)
    in_env_close: Optional[str] = None
    in_turn = False
    turn_counter = 0
    cur_turn_idx = -1

    for i, ln in enumerate(clean_lines):
        line_len = len(ln) + 1  # includes trailing '\n'

        # 1. Multi-line environment blocks (<obs>...</obs>, <world>...</world>, <mem>...</mem>) -> weight 0.0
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

        # 2. Check genuine model-emitted line (identical boundary rules to train_genesis_v5_sft.py)
        is_model = ln.startswith(MODEL_LINE_PREFIXES)
        if is_model and ln.startswith("<act>"):
            next_is_eot = (i + 1 < n_lines) and (clean_lines[i + 1].strip() == "<eot>")
            if not next_is_eot:
                # Background pre_do <act> -> NEVER supervised
                is_model = False

        if not is_model:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        # 3. Assign model turn index
        if not in_turn:
            in_turn = True
            cur_turn_idx = turn_counter

        # 4. Determine exact per-segment weight (0.0 if before ctx_until, replayed, or in masked_turn_indices)
        is_replayed = i in replay_lines
        if is_replayed:
            replayed_masked_count += 1

        if (i >= ctx_until) and (not is_replayed) and (cur_turn_idx not in masked_turns):
            seg_kind: str
            base_w: float
            if ln.startswith("<think>"):
                seg_kind = "think"
                base_w = WEIGHT_THINK
            elif ln.startswith(("<say>", "<say @")):
                is_crit = (
                    (force_critical_say is True)
                    or (cur_turn_idx in crit_turns)
                    or (i in crit_lines)
                    or (
                        force_critical_say is not False
                        and auto_detect_critical_say
                        and detect_critical_negotiation_or_refusal(ln)
                    )
                )
                seg_kind = "say_critical" if is_crit else "say"
                base_w = WEIGHT_SAY_CRITICAL if is_crit else WEIGHT_SAY
            elif ln.startswith("<meta>"):
                seg_kind = "meta"
                base_w = WEIGHT_META
            elif ln.startswith("<q>"):
                seg_kind = "q"
                base_w = WEIGHT_Q
            elif ln.startswith("<act>"):
                seg_kind = "act"
                base_w = WEIGHT_ACT
            elif ln.startswith("<eot>"):
                seg_kind = "eot"
                base_w = WEIGHT_EOT
            else:
                seg_kind = "other"
                base_w = 0.0

            if base_w > 0.0:
                eff_w = base_w
                if cur_turn_idx in corrective_turns:
                    eff_w = min(CORRECTIVE_WEIGHT_CAP, round(base_w * CORRECTIVE_MULTIPLIER, 6))
                    corrective_lines_count += 1
                raw_spans.append([pos, pos + line_len, eff_w])
                segment_char_counts[seg_kind] += line_len
                segment_line_counts[seg_kind] += 1

        if ln.strip() == "<eot>":
            in_turn = False
            turn_counter += 1

        pos += line_len

    if in_turn:
        turn_counter += 1

    text = ("\n".join(clean_lines) + "\n") if clean_lines else ""
    merged = _merge_weighted_spans(raw_spans)
    stats = {
        "total_model_turns": turn_counter,
        "masked_turn_indices": sorted(masked_turns),
        "corrective_turn_indices": sorted(corrective_turns),
        "replayed_lines_masked": replayed_masked_count,
        "corrective_lines_boosted": corrective_lines_count,
        "segment_char_counts": dict(segment_char_counts),
        "segment_line_counts": dict(segment_line_counts),
    }
    return text, merged, stats


def compute_weighted_spans(record: Dict[str, Any]) -> Tuple[str, List[List[Any]], Dict[str, Any]]:
    """Compute canonical `(text, weighted_spans, stats)` for any OMEGA v7.1 record (DSL or non-DSL).

    Non-DSL records (1.21.11 facts, exact arithmetic solver, GSM8K, OASST1 speech acts):
      - Q&A / Arithmetic (`Question: ...\nCalcul/Calculation/Solution: ...`): prompt `0.0`, answer `1.0`.
      - Speech acts (`oasst1` / `persona`): `1.20` for negotiation/refusal, `0.80` for general speech.
      - Plain declarative 1.21.11 facts: full text `1.0`.
    """
    lines, replay_lines = _expand_record_lines_with_replay(record)
    if not lines:
        return "", [], {"total_model_turns": 0, "is_dsl": False}

    if _looks_like_dsl(lines):
        speech_act = str(record.get("speech_act") or "").lower()
        force_crit: Optional[bool] = None
        if record.get("critical_negotiation") is True or speech_act in ("negotiation", "refusal", "conflict", "compromise"):
            force_crit = True
        elif record.get("critical_negotiation") is False:
            force_crit = False

        text, wspans, stats = mask_stream_lines_weighted(
            lines,
            masked_turn_indices=record.get("masked_turn_indices"),
            corrective_turn_indices=record.get("corrective_turn_indices"),
            replay_line_indices=replay_lines,
            critical_say_turn_indices=record.get("critical_say_turn_indices"),
            critical_say_line_indices=record.get("critical_say_line_indices"),
            ctx_until=int(record.get("ctx_until", 0) or 0),
            force_critical_say=force_crit,
        )
        stats["is_dsl"] = True
        return text, wspans, stats

    # Non-DSL external knowledge / arithmetic / speech acts
    clean_lines = [str(ln).rstrip("\r\n") for ln in lines]
    text = "\n".join(clean_lines) + "\n"
    speech_act = str(record.get("speech_act") or "").lower()
    src = str(record.get("source") or "").lower()

    # Check if Q&A / math format -> mask question line(s), supervise reasoning & answer
    ans_start_char: Optional[int] = None
    pos = 0
    for idx, ln in enumerate(clean_lines):
        if idx > 0 and _QA_ANSWER_LINE_RE.match(ln.strip()):
            ans_start_char = pos
            break
        pos += len(ln) + 1

    if ans_start_char is not None and ans_start_char < len(text):
        wspans = [[ans_start_char, len(text), 1.0]]
        seg_kind = "qa_answer"
    elif "oasst1" in src or "persona" in src or speech_act:
        w = WEIGHT_SAY_CRITICAL if speech_act in ("negotiation", "refusal") else WEIGHT_SAY
        wspans = [[0, len(text), w]]
        seg_kind = "speech_critical" if w == WEIGHT_SAY_CRITICAL else "speech"
    else:
        wspans = [[0, len(text), 1.0]]
        seg_kind = "knowledge_fact"

    return text, wspans, {
        "total_model_turns": 0,
        "is_dsl": False,
        "masked_turn_indices": [],
        "corrective_turn_indices": [],
        "replayed_lines_masked": 0,
        "corrective_lines_boosted": 0,
        "segment_char_counts": {seg_kind: wspans[0][1] - wspans[0][0]},
        "segment_line_counts": {seg_kind: len(clean_lines)},
    }


# ---------------------------------------------------------------------------
# 4. Tekken-Safe Weighted Span Tokenization & BOS-Preserving Sliding Windows
#    (Direct OMEGA v7 extension of `sft/train_genesis_v5_sft.py`)
# ---------------------------------------------------------------------------


def tokenize_weighted_spans_no_bos(
    tok: Any,
    text: str,
    weighted_spans: Sequence[Sequence[Any]],
) -> Tuple[List[int], List[int], List[float]]:
    """Tokenize `text` by exact character-span chunks with per-token float weights (NO `offset_mapping`).

    Compatible with Tekken BPE (`MistralTokenizer` / HF `AutoTokenizer` for Ministral 3 3B)
    and any tokenizer implementing `encode(s, add_special_tokens=False) -> list[int]`.

    Returns:
      `(ids, labels, weights)` of identical length where `labels[i] == -100` iff `weights[i] == 0.0`.
    """
    merged = _merge_weighted_spans(
        [
            [max(0, int(s)), min(len(text), int(e)), float(w)]
            for s, e, w in weighted_spans
            if int(e) > int(s) and float(w) > 0.0
        ]
    )
    ids: List[int] = []
    labels: List[int] = []
    weights: List[float] = []
    cursor = 0

    for ts, te, w in merged:
        if ts > cursor:
            seg = text[cursor:ts]
            if seg:
                pre = tok.encode(seg, add_special_tokens=False)
                ids.extend(pre)
                labels.extend([-100] * len(pre))
                weights.extend([0.0] * len(pre))
        if te > ts:
            seg = text[ts:te]
            if seg:
                tgt = tok.encode(seg, add_special_tokens=False)
                ids.extend(tgt)
                labels.extend(tgt)
                weights.extend([float(w)] * len(tgt))
        cursor = max(cursor, te)

    if cursor < len(text):
        tail_seg = text[cursor:]
        if tail_seg:
            tail = tok.encode(tail_seg, add_special_tokens=False)
            ids.extend(tail)
            labels.extend([-100] * len(tail))
            weights.extend([0.0] * len(tail))

    return ids, labels, weights


def build_weighted_sliding_windows(
    body_ids: Sequence[int],
    body_labels: Sequence[int],
    body_weights: Sequence[float],
    bos_id: int,
    max_seq_len: int,
    overlap_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """Split a weighted tokenized episode into BOS-prefixed sliding windows with masked overlap.

    Guarantees:
      - EVERY window starts with `[bos_id]` (`label=-100`, `weight=0.0`).
      - Window length is strictly `<= max_seq_len`.
      - For windows `k >= 1`, the first `overlap` body tokens have `label=-100` and `weight=0.0`.
      - Across all windows, supervised tokens & weights partition `[0, len(body_ids))` with
        ZERO dropped turns and ZERO double-counted tokens.
    """
    if max_seq_len < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    L = len(body_ids)
    if L == 0:
        return []
    if len(body_labels) != L or len(body_weights) != L:
        raise ValueError("body_ids, body_labels, and body_weights must have identical length")

    cap = max_seq_len - 1
    overlap = max(0, min(int(overlap_tokens), cap - 1))
    windows: List[Dict[str, Any]] = []

    prev_end = 0
    while prev_end < L:
        if prev_end == 0:
            start = 0
            end = min(L, cap)
            win_ids = [int(bos_id)] + list(body_ids[start:end])
            win_labels = [-100] + list(body_labels[start:end])
            win_weights = [0.0] + [float(w) for w in body_weights[start:end]]
        else:
            start = max(0, prev_end - overlap)
            end = min(L, start + cap)
            prefix_len = prev_end - start
            win_ids = [int(bos_id)] + list(body_ids[start:end])
            win_labels = [-100] + ([-100] * prefix_len) + list(body_labels[prev_end:end])
            win_weights = [0.0] + ([0.0] * prefix_len) + [float(w) for w in body_weights[prev_end:end]]

        n_sup = sum(1 for x in win_labels[1:] if x != -100)
        w_sum = round(sum(win_weights[1:]), 6)
        if n_sup > 0 and w_sum > 0.0:
            windows.append({
                "ids": win_ids,
                "labels": win_labels,
                "weights": win_weights,
                "n_sup": n_sup,
                "weight_sum": w_sum,
            })

        if end >= L:
            break
        prev_end = end

    return windows


def verify_weighted_tokenization_alignment(
    tok: Any,
    text: str,
    weighted_spans: Sequence[Sequence[Any]],
) -> Dict[str, Any]:
    """Verify exact equality between span-chunked tokenization and full-text tokenization."""
    chunked_ids, labels, weights = tokenize_weighted_spans_no_bos(tok, text, weighted_spans)
    full_ids = tok.encode(text, add_special_tokens=False)
    label_weight_consistent = all(
        (lb == -100 and w == 0.0) or (lb != -100 and w > 0.0)
        for lb, w in zip(labels, weights)
    )
    return {
        "exact_match": chunked_ids == full_ids,
        "chunked_len": len(chunked_ids),
        "full_len": len(full_ids),
        "len_diff": abs(len(chunked_ids) - len(full_ids)),
        "label_weight_consistent": label_weight_consistent,
        "n_sup": sum(1 for lb in labels if lb != -100),
        "weight_sum": round(sum(weights), 6),
    }


# ---------------------------------------------------------------------------
# 5. Stratum Classification & 3-Stage v7.1 Curriculum Builder
# ---------------------------------------------------------------------------


def classify_stratum(record: Dict[str, Any], stats: Dict[str, Any]) -> str:
    """Classify a curated record into its fine-grained OMEGA v7.1 curriculum stratum."""
    explicit = str(record.get("stratum") or "").strip().lower()
    valid_strata = {
        "external_facts",
        "external_arith",
        "external_speech",
        "pro_human_early",
        "pro_human",
        "rust_cf_core",
        "rust_cf_ttf_long",
        "rust_live_calibrated",
        "living_mind",
        "live_pro",
    }
    if explicit in valid_strata:
        return explicit

    bucket = str(record.get("source_bucket") or "").lower()
    src = str(record.get("source") or "").lower()
    kind = str(record.get("kind") or record.get("category") or record.get("family") or "").lower()
    is_dsl = bool(stats.get("is_dsl", False))
    n_turns = int(stats.get("total_model_turns", 0))
    has_ttf = bool(stats.get("masked_turn_indices") or stats.get("corrective_turn_indices"))
    has_compaction = bool(record.get("compactions", 0) or record.get("has_compaction", False))

    if bucket == "live_pro" or any(k in src for k in ("live_pro", "live_1_21", "real_server", "mc_live")):
        return "live_pro"
    if any(k in src for k in ("live_calibrated", "mirror_calibrat", "perturbed_live", "calibrated_sim")) or record.get("live_calibrated"):
        return "rust_live_calibrated"
    if bucket == "living_mind" or any(k in src for k in ("living_mind", "curiosity", "empathy", "mood_persona")):
        return "living_mind"
    if bucket == "pro_human" or any(k in src for k in ("vpt", "craftjarvis", "minedojo", "pro_human")):
        return "pro_human_early" if (n_turns <= 3 and not has_ttf and not has_compaction) else "pro_human"
    if not is_dsl:
        if "arith" in src or "gsm8k" in src or "math" in kind:
            return "external_arith"
        if "oasst1" in src or "persona" in src or record.get("speech_act"):
            return "external_speech"
        return "external_facts"

    # Rust CF episodes
    if has_ttf or has_compaction or n_turns >= 6:
        return "rust_cf_ttf_long"
    return "rust_cf_core"


def _build_serialized_record(
    record: Dict[str, Any],
    *,
    stage: str,
    sample_weight: float = 1.0,
    precomputed: Optional[Tuple[str, List[List[Any]], Dict[str, Any], str]] = None,
) -> Dict[str, Any]:
    if precomputed is not None:
        text, wspans, stats, stratum = precomputed
    else:
        text, wspans, stats = compute_weighted_spans(record)
        stratum = classify_stratum(record, stats)

    targets = weighted_spans_to_targets(wspans)
    tok_est = estimate_tokens_fast(text)
    sup_chars = sum(int(e) - int(s) for s, e, _ in wspans)
    sup_tok_est = max(1, int(math.ceil(sup_chars / 3.6))) if sup_chars > 0 else 0
    w_sum_est = round(
        sum(((int(e) - int(s)) / 3.6) * float(w) for s, e, w in wspans),
        3,
    )

    out: Dict[str, Any] = {
        "id": record.get("id") or record.get("root_id") or hashlib.sha1(text.encode("utf-8")).hexdigest()[:12],
        "root_id": record.get("root_id") or record.get("id") or "",
        "cluster_id": record.get("cluster_id"),
        "source": record.get("source", ""),
        "source_bucket": record.get("source_bucket", ""),
        "stratum": stratum,
        "stage": stage,
        "is_dsl": bool(stats.get("is_dsl", False)),
        "text": text,
        "weighted_spans": wspans,
        "targets": targets,
        "masked_turn_indices": stats.get("masked_turn_indices", []),
        "corrective_turn_indices": stats.get("corrective_turn_indices", []),
        "replay_line_indices": sorted({int(x) for x in (record.get("replay_line_indices") or ())}),
        "replay_event_ids": sorted({int(x) for x in (record.get("replay_event_ids") or ())}),
        "quality_score": record.get("quality_score", 1.0),
        "sample_weight": round(float(sample_weight), 4),
        "token_estimate": tok_est,
        "sup_token_estimate": sup_tok_est,
        "weight_sum_estimate": w_sum_est,
        "segment_char_counts": stats.get("segment_char_counts", {}),
    }
    if record.get("night_category"):
        out["night_category"] = record["night_category"]
    return out


def serialize_record(
    record: Dict[str, Any],
    *,
    stage: str = "sft",
    sample_weight: float = 1.0,
) -> Dict[str, Any]:
    """Serialize a single record into canonical text + differential `weighted_spans` + `targets`.

    Directly consumed by `omega_v7/train_omega_v7.py::extract_text_and_weighted_spans`.
    """
    return _build_serialized_record(record, stage=stage, sample_weight=sample_weight)


def _group_by_cluster(items: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group records by `cluster_id` so counterfactual twins stay together in the same stage."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, it in enumerate(items):
        cid = it["record"].get("cluster_id")
        key = f"cluster:{cid}" if cid not in (None, "") else f"solo:{idx}"
        groups[key].append(it)
    return list(groups.values())


def build_three_stage_curriculum(
    curated_sft: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    max_live_repeat: int = 8,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build the 3 OMEGA v7.1 curricular SFT shards with Stage 3 targeting 35–45% live/live-calibrated weight."""
    rng = random.Random(seed)
    prepped: List[Dict[str, Any]] = []

    for rec in curated_sft:
        text, wspans, stats = compute_weighted_spans(rec)
        if not text or not wspans:
            continue
        stratum = classify_stratum(rec, stats)
        sup_chars = sum(int(e) - int(s) for s, e, _ in wspans)
        decision_weight = sum(((int(e) - int(s)) / 3.6) * float(w) for s, e, w in wspans)
        prepped.append({
            "record": rec,
            "precomputed": (text, wspans, stats, stratum),
            "stratum": stratum,
            "sup_tokens": max(1, int(math.ceil(sup_chars / 3.6))),
            "decision_weight": max(1.0, decision_weight),
        })

    by_stratum: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in prepped:
        by_stratum[it["stratum"]].append(it)

    # Helper to split cluster-grouped items deterministically by fractions
    def _split_groups(items: Sequence[Dict[str, Any]], fracs: Tuple[float, float, float]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        groups = _group_by_cluster(items)
        rng.shuffle(groups)
        n = len(groups)
        c1 = int(round(n * fracs[0]))
        c2 = int(round(n * (fracs[0] + fracs[1])))
        g1 = [x for g in groups[:c1] for x in g]
        g2 = [x for g in groups[c1:c2] for x in g]
        g3 = [x for g in groups[c2:] for x in g]
        return g1, g2, g3

    stage1_raw: List[Dict[str, Any]] = []
    stage2_raw: List[Dict[str, Any]] = []
    stage3_live_raw: List[Dict[str, Any]] = []
    stage3_other_raw: List[Dict[str, Any]] = []

    # 1. External facts & arithmetic -> primarily Stage 1 foundations (with small retention in Stage 2)
    for st in ("external_facts", "external_arith"):
        s1, s2, _ = _split_groups(by_stratum[st], (0.85, 0.15, 0.0))
        stage1_raw.extend(s1)
        stage2_raw.extend(s2)

    # 2. External speech acts -> Stage 1 (40%), Stage 2 (35%), Stage 3 (25% social richness)
    s1, s2, s3 = _split_groups(by_stratum["external_speech"], (0.40, 0.35, 0.25))
    stage1_raw.extend(s1)
    stage2_raw.extend(s2)
    stage3_other_raw.extend(s3)

    # 3. Core counterfactual thresholds -> Stage 1 (65%) + Stage 2 (35%)
    s1, s2, _ = _split_groups(by_stratum["rust_cf_core"], (0.65, 0.35, 0.0))
    stage1_raw.extend(s1)
    stage2_raw.extend(s2)

    # 4. Early pro-human macros -> Stage 1 (70%) + Stage 2 (30%)
    s1, s2, _ = _split_groups(by_stratum["pro_human_early"], (0.70, 0.30, 0.0))
    stage1_raw.extend(s1)
    stage2_raw.extend(s2)

    # 5. Pro-human trajectories -> Stage 2 (70%) + Stage 3 (30%)
    _, s2, s3 = _split_groups(by_stratum["pro_human"], (0.0, 0.70, 0.30))
    stage2_raw.extend(s2)
    stage3_other_raw.extend(s3)

    # 6. Full Rust CF + TTF + 20-80 turn compaction -> Stage 2 (75%) + Stage 3 (25% hard compaction/TTF)
    _, s2, s3 = _split_groups(by_stratum["rust_cf_ttf_long"], (0.0, 0.75, 0.25))
    stage2_raw.extend(s2)
    stage3_other_raw.extend(s3)

    # 7. Living Mind (persona/emotions/curiosity) -> Stage 2 (45%) + Stage 3 (55%)
    _, s2, s3 = _split_groups(by_stratum["living_mind"], (0.0, 0.45, 0.55))
    stage2_raw.extend(s2)
    stage3_other_raw.extend(s3)

    # 8. Live 1.21.11 + Live-Calibrated Perturbations -> Plan §5 (2/5/11 split ~ 11% / 28% / 61%)
    #    with heavy Stage 3 transfer targeting 35–45% supervised decision weight!
    for st in ("live_pro", "rust_live_calibrated"):
        items = by_stratum[st]
        if len(items) >= 9:
            s1, s2, s3 = _split_groups(items, (0.11, 0.28, 0.61))
        elif len(items) >= 3:
            s1, s2, s3 = _split_groups(items, (0.15, 0.25, 0.60))
        else:
            s1, s2, s3 = [], [], list(items)
        stage1_raw.extend(s1)
        stage2_raw.extend(s2)
        stage3_live_raw.extend(s3)

    # Stage 3 live / live-calibrated decision-weight calibration (target 35–45%, center 40%)
    live_w_raw = sum(x["decision_weight"] for x in stage3_live_raw)
    other_w_raw = sum(x["decision_weight"] for x in stage3_other_raw)
    stage3_selected_live: List[Dict[str, Any]] = list(stage3_live_raw)
    stage3_selected_other: List[Dict[str, Any]] = list(stage3_other_raw)
    live_repeat_used = 1.0
    live_deficit = False

    if live_w_raw > 0.0 and other_w_raw > 0.0:
        cur_share = live_w_raw / (live_w_raw + other_w_raw)
        if cur_share < STAGE3_LIVE_SHARE_MIN:
            # NEVER upsample legacy sky-arena records flagged `stage3_upsample_allowed=False`
            live_fixed = [x for x in stage3_live_raw if (x.get("record") or x).get("stage3_upsample_allowed") is False or (x.get("record") or x).get("legacy_sky_arena") is True]
            live_upsamplable = [x for x in stage3_live_raw if x not in live_fixed]
            fixed_w = sum(x["decision_weight"] for x in live_fixed)
            ups_w = sum(x["decision_weight"] for x in live_upsamplable)

            stage3_selected_live = list(live_fixed)
            if ups_w > 0.0:
                needed_live_w = (STAGE3_LIVE_SHARE_TARGET / (1.0 - STAGE3_LIVE_SHARE_TARGET)) * other_w_raw
                needed_ups_w = max(ups_w, needed_live_w - fixed_w)
                ideal_mult = needed_ups_w / ups_w
                capped_mult = min(float(max_live_repeat), ideal_mult)
                full_reps = int(math.floor(capped_mult))
                frac = capped_mult - full_reps
                for _ in range(max(1, full_reps)):
                    stage3_selected_live.extend(live_upsamplable)
                if frac > 1e-6:
                    live_groups = _group_by_cluster(live_upsamplable)
                    rng.shuffle(live_groups)
                    extra_target_w = frac * ups_w
                    acc_w = 0.0
                    for g in live_groups:
                        if acc_w >= extra_target_w:
                            break
                        stage3_selected_live.extend(g)
                        acc_w += sum(x["decision_weight"] for x in g)
            live_repeat_used = round(len(stage3_selected_live) / max(1, len(stage3_live_raw)), 3)

            # If still below 35% even at max_live_repeat, trim excess non-live to land cleanly in [35%, 45%]
            new_live_w = sum(x["decision_weight"] for x in stage3_selected_live)
            if new_live_w / (new_live_w + other_w_raw) < STAGE3_LIVE_SHARE_MIN:
                live_deficit = True
                target_other_w = new_live_w * ((1.0 - STAGE3_LIVE_SHARE_TARGET) / STAGE3_LIVE_SHARE_TARGET)
                other_groups = _group_by_cluster(stage3_other_raw)
                rng.shuffle(other_groups)
                # Prefer keeping living_mind & pro_human over plain external_speech
                other_groups.sort(
                    key=lambda g: (
                        g[0]["stratum"] in ("living_mind", "pro_human", "rust_cf_ttf_long"),
                        g[0]["record"].get("quality_score", 0.0),
                    ),
                    reverse=True,
                )
                trimmed_other: List[Dict[str, Any]] = []
                acc_ow = 0.0
                for g in other_groups:
                    gw = sum(x["decision_weight"] for x in g)
                    if acc_ow + gw <= target_other_w or not trimmed_other:
                        trimmed_other.extend(g)
                        acc_ow += gw
                stage3_selected_other = trimmed_other
        elif cur_share > STAGE3_LIVE_SHARE_MAX:
            # Rare case: live exceeds 45% of Stage 3 -> upsample living_mind/other to balance into [35%, 45%]
            needed_other_w = ((1.0 - STAGE3_LIVE_SHARE_TARGET) / STAGE3_LIVE_SHARE_TARGET) * live_w_raw
            mult = min(4.0, needed_other_w / other_w_raw)
            full_reps = int(math.floor(mult))
            stage3_selected_other = []
            for _ in range(max(1, full_reps)):
                stage3_selected_other.extend(stage3_other_raw)
    elif live_w_raw == 0.0:
        live_deficit = True

    stage3_raw = stage3_selected_live + stage3_selected_other

    # Shuffle within each stage while keeping cluster_id twins adjacent
    def _finalize_stage(raw_items: Sequence[Dict[str, Any]], stage_name: str) -> List[Dict[str, Any]]:
        groups = _group_by_cluster(raw_items)
        rng.shuffle(groups)
        out_rows: List[Dict[str, Any]] = []
        for g in groups:
            for it in g:
                out_rows.append(
                    _build_serialized_record(
                        it["record"],
                        stage=stage_name,
                        sample_weight=1.0,
                        precomputed=it["precomputed"],
                    )
                )
        return out_rows

    stage1 = _finalize_stage(stage1_raw, "stage1_foundations")
    stage2 = _finalize_stage(stage2_raw, "stage2_cf_pro_human_ttf")
    stage3 = _finalize_stage(stage3_raw, "stage3_live_living_mind")

    # Compute exact Stage 3 live / live-calibrated decision-weight stats
    s3_live_w = sum(
        r["weight_sum_estimate"]
        for r in stage3
        if r["stratum"] in ("live_pro", "rust_live_calibrated")
    )
    s3_tot_w = sum(r["weight_sum_estimate"] for r in stage3)
    s3_live_pct = round(100.0 * s3_live_w / max(1e-9, s3_tot_w), 2) if s3_tot_w > 0 else 0.0

    def _stage_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        strata = Counter(r["stratum"] for r in rows)
        return {
            "rows": len(rows),
            "approx_raw_tokens": sum(r["token_estimate"] for r in rows),
            "approx_sup_tokens": sum(r["sup_token_estimate"] for r in rows),
            "approx_weight_sum": round(sum(r["weight_sum_estimate"] for r in rows), 2),
            "strata": dict(strata),
        }

    curriculum_stats = {
        "stage1_foundations": _stage_stats(stage1),
        "stage2_cf_pro_human_ttf": _stage_stats(stage2),
        "stage3_live_living_mind": {
            **_stage_stats(stage3),
            "live_and_calibrated_decision_weight_pct": s3_live_pct,
            "target_live_decision_weight_pct": [35.0, 45.0],
            "live_repeat_factor": live_repeat_used,
            "live_volume_deficit": live_deficit,
        },
    }
    return stage1, stage2, stage3, curriculum_stats


# ---------------------------------------------------------------------------
# 6. Mid-Training, DPO Verified Pairs & 512-Sequence IMatrix Calibration
# ---------------------------------------------------------------------------


def build_midtrain_records(curated_sft: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build `midtrain_1_21_11.jsonl` for conditional H4–H8 Mid-training (1.21.11 facts, arith, GSM8K, speech)."""
    out: List[Dict[str, Any]] = []
    for rec in curated_sft:
        text, wspans, stats = compute_weighted_spans(rec)
        if not text or not wspans:
            continue
        stratum = classify_stratum(rec, stats)
        if stratum in ("external_facts", "external_arith", "external_speech"):
            out.append(
                _build_serialized_record(
                    rec,
                    stage="midtrain_1_21_11",
                    precomputed=(text, wspans, stats, stratum),
                )
            )
    return out


def build_verified_dpo_pairs(
    dpo_candidates: Sequence[Dict[str, Any]],
    *,
    decontam_index: Optional[DecontaminationIndex] = None,
    min_margin: float = 0.20,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Validate, decontaminate & annotate same-state `(prompt, chosen, rejected)` DPO pairs."""
    index = decontam_index if decontam_index is not None else DecontaminationIndex(ROOT)
    accepted: List[Dict[str, Any]] = []
    rejected_reasons: Counter[str] = Counter()

    for rec in dpo_candidates:
        if not isinstance(rec, dict):
            rejected_reasons["invalid_type"] += 1
            continue
        prompt = str(rec.get("prompt") or "").rstrip("\n")
        chosen = str(rec.get("chosen") or "").rstrip("\n")
        rejected = str(rec.get("rejected") or "").rstrip("\n")
        if not prompt.strip() or not chosen.strip() or not rejected.strip():
            rejected_reasons["empty_field"] += 1
            continue
        if normalize_text(chosen) == normalize_text(rejected):
            rejected_reasons["identical_chosen_rejected"] += 1
            continue

        # Enforce zero bench leakage
        dres = index.check_record(rec)
        if not dres["ok"]:
            for r in dres["reasons"]:
                rejected_reasons[r.split(":", 1)[0]] += 1
            continue

        # Margin check when scores are provided (Plan §5: margin >= 0.20 or proven violation)
        sc_c = rec.get("chosen_score")
        sc_r = rec.get("rejected_score")
        proven_viol = bool(rec.get("proven_violation") or rec.get("violation_type"))
        if sc_c is not None and sc_r is not None:
            margin = float(sc_c) - float(sc_r)
            if margin < min_margin and not proven_viol:
                rejected_reasons["insufficient_margin"] += 1
                continue
        else:
            margin = float(rec.get("margin", min_margin))

        # Validate chosen DSL turn syntax if DSL
        chosen_full = prompt + "\n" + chosen + "\n"
        rejected_full = prompt + "\n" + rejected + "\n"
        chosen_lines = chosen_full.rstrip("\n").split("\n")
        is_dsl = _looks_like_dsl(chosen_lines)
        if is_dsl:
            c_turn = chosen.strip()
            p_res = dsl_parse.parse_turn(c_turn)
            if not p_res["ok"]:
                rejected_reasons["chosen_invalid_dsl"] += 1
                continue

        # Compute exact differential spans for chosen & rejected (context prompt gets 0.0!)
        prompt_line_count = len(prompt.split("\n"))
        c_text, c_wspans, _ = mask_stream_lines_weighted(
            chosen_full.rstrip("\n").split("\n"),
            ctx_until=prompt_line_count,
        ) if is_dsl else (chosen_full, [[len(prompt) + 1, len(chosen_full), 1.0]], {})
        r_text, r_wspans, _ = mask_stream_lines_weighted(
            rejected_full.rstrip("\n").split("\n"),
            ctx_until=prompt_line_count,
        ) if is_dsl else (rejected_full, [[len(prompt) + 1, len(rejected_full), 1.0]], {})

        accepted.append({
            "id": rec.get("id") or hashlib.sha1((prompt + chosen + rejected).encode("utf-8")).hexdigest()[:12],
            "root_id": rec.get("root_id") or "",
            "cluster_id": rec.get("cluster_id"),
            "source": rec.get("source", ""),
            "category": rec.get("category") or rec.get("violation_type") or "general",
            "verifier_engine": rec.get("verifier_engine") or ("rust_sim" if is_dsl else "rule"),
            "prompt": prompt + "\n",
            "chosen": chosen + "\n",
            "rejected": rejected + "\n",
            "chosen_weighted_spans": c_wspans,
            "rejected_weighted_spans": r_wspans,
            "margin": round(margin, 4),
            "proven_violation": proven_viol,
        })

    return accepted, {
        "input_candidates": len(dpo_candidates),
        "verified_pairs": len(accepted),
        "rejected_reasons": dict(rejected_reasons),
    }


def _classify_imatrix_bucket(record: Dict[str, Any]) -> str:
    stratum = str(record.get("stratum") or "").lower()
    bucket = str(record.get("source_bucket") or "").lower()
    src = str(record.get("source") or "").lower()
    has_ttf = bool(record.get("masked_turn_indices") or record.get("corrective_turn_indices"))
    has_compaction = bool(record.get("compactions", 0) or record.get("has_compaction", False))
    text = str(record.get("text") or "")

    if has_ttf or "<res> failed" in text or "<res> partial" in text:
        return "ttf_errors"
    if has_compaction or text.count("<obs>") >= 2 or len(text) >= 6000:
        return "long_compaction"
    if stratum in ("live_pro", "pro_human", "pro_human_early", "rust_live_calibrated") or bucket in ("live_pro", "pro_human"):
        return "live_pro_human"
    if stratum in ("living_mind", "external_speech") or bucket == "living_mind" or "oasst1" in src or "persona" in src:
        return "social_chat"
    return "inventory_arith"


def build_imatrix_calibration(
    clean_records: Sequence[Dict[str, Any]],
    *,
    decontam_index: Optional[DecontaminationIndex] = None,
    target_count: int = IMATRIX_TARGET_COUNT,
    target_tokens: int = IMATRIX_TARGET_TOKENS,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, Any]]:
    """Generate `target_count` (default 512) train-only calibration chunks × ~`target_tokens` (1024).

    Target mix (Plan §5):
      40% live/pro-human, 25% TTF errors, 15% long compaction, 10% social/chat, 10% inventory/arith.
    Strictly 0% bench data (every chunk re-checked against `DecontaminationIndex`).
    """
    index = decontam_index if decontam_index is not None else DecontaminationIndex(ROOT)
    rng = random.Random(seed)
    target_chars = int(target_tokens * 3.6)

    # Filter strictly clean texts and bucket them
    pools: Dict[str, List[str]] = {k: [] for k in IMATRIX_BUCKET_SHARES}
    all_clean_texts: List[str] = []
    leaks_blocked = 0

    for rec in clean_records:
        text = str(rec.get("text") or "").strip()
        if not text:
            texts = extract_record_texts(rec)
            text = "\n".join(texts).strip()
        if not text:
            continue
        if not index.check_record({"text": text})["ok"]:
            leaks_blocked += 1
            continue
        b = _classify_imatrix_bucket(rec)
        pools[b].append(text)
        all_clean_texts.append(text)

    for b in pools:
        rng.shuffle(pools[b])
    rng.shuffle(all_clean_texts)

    # Exact integer quotas summing to target_count (512 -> 205, 128, 77, 51, 51)
    quotas: Dict[str, int] = {}
    rem = target_count
    keys = list(IMATRIX_BUCKET_SHARES.keys())
    for k in keys[:-1]:
        q = int(round(target_count * IMATRIX_BUCKET_SHARES[k]))
        quotas[k] = q
        rem -= q
    quotas[keys[-1]] = max(0, rem)

    cursors: Dict[str, int] = {k: 0 for k in keys}
    fallback_cursor = 0
    achieved_counts: Counter[str] = Counter()
    backfilled_count = 0
    sequences: List[str] = []

    def _next_from_pool(bucket: str) -> Tuple[str, bool]:
        nonlocal fallback_cursor
        pool = pools[bucket]
        if pool:
            idx = cursors[bucket] % len(pool)
            cursors[bucket] += 1
            return pool[idx], False
        if not all_clean_texts:
            return "", True
        t = all_clean_texts[fallback_cursor % len(all_clean_texts)]
        fallback_cursor += 1
        return t, True

    if all_clean_texts:
        for bucket in keys:
            q = quotas[bucket]
            for _ in range(q):
                parts: List[str] = []
                cur_chars = 0
                used_fallback = False
                # Pack clean train texts up to ~1024 tokens (~3686 chars) without mid-line cuts
                while cur_chars < target_chars:
                    sample_t, fb = _next_from_pool(bucket)
                    if not sample_t:
                        break
                    if fb:
                        used_fallback = True
                    if cur_chars > 0 and cur_chars + len(sample_t) > int(target_chars * 1.35):
                        break
                    if len(sample_t) > int(target_chars * 1.4):
                        # Trim cleanly at a newline boundary near target_chars
                        cut = sample_t.rfind("\n", 0, int(target_chars * 1.15))
                        sample_t = sample_t[:cut] if cut > 200 else sample_t[:target_chars]
                    parts.append(sample_t)
                    cur_chars += len(sample_t) + 2
                    if len(parts) >= 24:
                        break

                seq = "\n\n".join(parts).strip()
                if seq:
                    sequences.append(seq)
                    if used_fallback:
                        backfilled_count += 1
                        achieved_counts["backfilled"] += 1
                    else:
                        achieved_counts[bucket] += 1

    # Final zero-leak verification on emitted calibration sequences
    final_leaks = sum(1 for seq in sequences if not index.check_record({"text": seq})["ok"])
    tok_lens = [estimate_tokens_fast(s) for s in sequences]
    mean_tok = round(sum(tok_lens) / max(1, len(tok_lens)), 1) if tok_lens else 0.0

    stats = {
        "target_count": target_count,
        "emitted_count": len(sequences),
        "target_tokens_per_seq": target_tokens,
        "mean_approx_tokens_per_seq": mean_tok,
        "target_quotas": quotas,
        "achieved_bucket_counts": dict(achieved_counts),
        "backfilled_sequences": backfilled_count,
        "leaks_blocked_before_emit": leaks_blocked,
        "post_emit_bench_leaks": final_leaks,
        "zero_bench_leak_verified": final_leaks == 0,
    }
    return sequences, stats


# ---------------------------------------------------------------------------
# 7. End-to-End Serialization Runner & CLI
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_serialization_pipeline(
    *,
    curated_sft: Sequence[Dict[str, Any]],
    dpo_candidates: Sequence[Dict[str, Any]] = (),
    out_dir: Path,
    decontam_index: Optional[DecontaminationIndex] = None,
    imatrix_count: int = IMATRIX_TARGET_COUNT,
    imatrix_tokens: int = IMATRIX_TARGET_TOKENS,
    max_live_repeat: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Serialize curated records into 3 SFT curriculum stages, midtrain, DPO pairs, and imatrix calibration."""
    t0 = time.time()
    index = decontam_index if decontam_index is not None else DecontaminationIndex(ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Three-Stage Curricular SFT Shards
    stage1, stage2, stage3, curriculum_stats = build_three_stage_curriculum(
        curated_sft,
        seed=seed,
        max_live_repeat=max_live_repeat,
    )
    _write_jsonl(out_dir / "stage1_foundations.jsonl", stage1)
    _write_jsonl(out_dir / "stage2_cf_pro_human_ttf.jsonl", stage2)
    _write_jsonl(out_dir / "stage3_live_living_mind.jsonl", stage3)

    # 2. Mid-Training 1.21.11 Shard
    midtrain = build_midtrain_records(curated_sft)
    _write_jsonl(out_dir / "midtrain_1_21_11.jsonl", midtrain)

    # 3. Verified DPO Pairs
    dpo_pairs, dpo_stats = build_verified_dpo_pairs(
        dpo_candidates,
        decontam_index=index,
    )
    _write_jsonl(out_dir / "dpo_verified_pairs.jsonl", dpo_pairs)

    # 4. 512-Sequence IMatrix Calibration File (0% bench data!)
    # Use serialized records across all 3 stages + midtrain (deduplicated by root/id)
    cal_pool: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for row in (*stage3, *stage2, *stage1, *midtrain):
        rid = str(row.get("id") or "")
        if rid and rid in seen_ids:
            continue
        if rid:
            seen_ids.add(rid)
        cal_pool.append(row)

    imatrix_seqs, imatrix_stats = build_imatrix_calibration(
        cal_pool,
        decontam_index=index,
        target_count=imatrix_count,
        target_tokens=imatrix_tokens,
        seed=seed,
    )
    imatrix_path = out_dir / "imatrix_calibration_512.txt"
    with imatrix_path.open("w", encoding="utf-8") as fh:
        for seq in imatrix_seqs:
            fh.write(seq.strip() + "\n\n")

    # Weight distribution summary across all SFT stages
    seg_chars_total: Counter[str] = Counter()
    for row in (*stage1, *stage2, *stage3):
        for k, v in (row.get("segment_char_counts") or {}).items():
            seg_chars_total[k] += int(v)

    report = {
        "schema_version": "omega_v7_1_serialization_report",
        "elapsed_sec": round(time.time() - t0, 3),
        "weight_table": {
            "context_and_replayed_and_masked": WEIGHT_CONTEXT,
            "think": WEIGHT_THINK,
            "say": WEIGHT_SAY,
            "say_critical_negotiation_or_refusal": WEIGHT_SAY_CRITICAL,
            "meta": WEIGHT_META,
            "q": WEIGHT_Q,
            "act": WEIGHT_ACT,
            "eot": WEIGHT_EOT,
            "corrective_turn_multiplier": CORRECTIVE_MULTIPLIER,
            "corrective_turn_weight_cap": CORRECTIVE_WEIGHT_CAP,
        },
        "curriculum": curriculum_stats,
        "midtrain_1_21_11": {
            "rows": len(midtrain),
            "approx_raw_tokens": sum(r["token_estimate"] for r in midtrain),
            "approx_sup_tokens": sum(r["sup_token_estimate"] for r in midtrain),
        },
        "dpo_verified_pairs": dpo_stats,
        "imatrix_calibration_512": imatrix_stats,
        "segment_char_distribution": dict(seg_chars_total),
        "outputs": {
            "stage1_foundations": str(out_dir / "stage1_foundations.jsonl"),
            "stage2_cf_pro_human_ttf": str(out_dir / "stage2_cf_pro_human_ttf.jsonl"),
            "stage3_live_living_mind": str(out_dir / "stage3_live_living_mind.jsonl"),
            "midtrain_1_21_11": str(out_dir / "midtrain_1_21_11.jsonl"),
            "dpo_verified_pairs": str(out_dir / "dpo_verified_pairs.jsonl"),
            "imatrix_calibration_512": str(imatrix_path),
        },
    }
    (out_dir / "serialization_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7.1 Curriculum & Differential-Loss Serializer"
    )
    ap.add_argument(
        "--curated-dir",
        type=Path,
        default=ROOT / "data" / "omega_v7" / "curated",
        help="Directory produced by curate_and_decontaminate.py",
    )
    ap.add_argument("--sft-input", type=Path, default=None, help="Explicit curated SFT JSONL path")
    ap.add_argument("--dpo-input", type=Path, default=None, help="Explicit curated DPO pairs JSONL path")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "omega_v7" / "serialized",
        help="Output directory for stage1..3, midtrain, dpo, imatrix, and serialization_report.json",
    )
    ap.add_argument("--imatrix-count", type=int, default=IMATRIX_TARGET_COUNT, help="Number of imatrix sequences (default 512)")
    ap.add_argument("--imatrix-tokens", type=int, default=IMATRIX_TARGET_TOKENS, help="Target tokens per imatrix sequence (default 1024)")
    ap.add_argument("--max-live-repeat", type=int, default=8, help="Max live oversampling cap in Stage 3")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = ap.parse_args(argv)

    sft_path = args.sft_input or (args.curated_dir / "curated_sft.jsonl")
    dpo_path = args.dpo_input or (args.curated_dir / "curated_dpo_pairs.jsonl")

    curated_sft = _read_jsonl(sft_path)
    dpo_candidates = _read_jsonl(dpo_path)

    report = run_serialization_pipeline(
        curated_sft=curated_sft,
        dpo_candidates=dpo_candidates,
        out_dir=args.out_dir,
        imatrix_count=args.imatrix_count,
        imatrix_tokens=args.imatrix_tokens,
        max_live_repeat=args.max_live_repeat,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
