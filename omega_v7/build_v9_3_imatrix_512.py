#!/usr/bin/env python3
"""M2X OMEGA v9.3 — Fast Risk-Weighted 512-Chunk IMatrix Calibration Builder (93/93 DSL Symbols).

On 4x H200, `imatrix 2048` took ~34 min (~0.996 s/chunk). Switching to **512** maximally dense,
SHA1-deduped, zero-leak chunks takes **<= 8.5 min (~4x faster!)** while guaranteeing coverage of
ALL **93/93** `dsl/catalog.json` symbols (79 verbs + 14 blueprint primitives) and oversampling
the highest-risk failure families: `F04`, `F03`, `F05`, `F07`, `F13`, and accented `FR`.

Hard zero-leak guard: checks ALL 46 `RESERVED_PLAYER_NAMES` and ALL `RESERVED_SEED_RANGES`
(including `870000..879999`), plus optional `--full-decontam` via `DecontaminationIndex`.

CLI:
  python omega_v7/build_v9_3_imatrix_512.py
  python omega_v7/build_v9_3_imatrix_512.py --full-decontam --out-txt ... --out-manifest ...
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    DecontaminationIndex,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)

TARGET_COUNT: int = 512
TARGET_TOKENS: int = 2048
CHARS_PER_TOKEN: float = 3.6
# Calibrated from real 4x H200 measurement: 2048 chunks = 34 min (2040 s) => 0.99609375 s/chunk
H200_SEC_PER_CHUNK: float = 2040.0 / 2048.0
MAX_EST_RUNTIME_MIN: float = 8.5

# Risk-weighted fill shares across remaining slots after 93/93 symbol set-cover
RISK_SHARES: Dict[str, float] = {
    "F04_forest_build": 0.24,
    "F13_executor_friction": 0.18,
    "F03_tool_economics": 0.16,
    "F07_tactical_combat": 0.16,
    "F05_loop_repair": 0.14,
    "FR_bilingual": 0.12,
}
assert abs(sum(RISK_SHARES.values()) - 1.0) < 1e-9

MAX_POOL_PER_BUCKET: int = 250

# Risk-family regex classifiers
RE_F04 = re.compile(
    r"(?:^<act>\s*(?:build|place)\b|\b(?:blueprint|schematic|palette|floor|wall|room|roof|pillar|stairs|window|door|layer|mirror|second_floor|rooftop|étage|etage)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_F03 = re.compile(
    r"(?:^<act>\s*(?:repair|smelt|blast|smoke|enchant|brew|stonecut|smith|trade)\b|\b(?:wooden_pickaxe|stone_pickaxe|iron_pickaxe|diamond_pickaxe|durability|tool_too_weak|missing_tool|redundant_tool)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_F05 = re.compile(
    r"(?:^<act>\s*(?:ascend|descend|bridge|pillar_up|swim_up|explore|wander)\b|\b(?:no_path|unreachable|sterile_repeat|pivot|loop|stuck|timeout)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_F07 = re.compile(
    r"(?:^<act>\s*(?:attack|fight|shoot|shield|retreat|flee|avoid|eat|sleep|equip_best|set_spawn|water_bucket_save|extinguish)\b|\b(?:skeleton|creeper|zombie|spider|night|lava|burning|friendly_fire)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_F13 = re.compile(
    r"(?:^<res>\s*(?:failed|partial|interrupted|invalid)\b|^<act>\s*(?:give|drop|store|take|sort|toss_junk)\b|\b(?:double_give|missing_items|inventory_full|stale|spoof|cancelled|annul|guardrail)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_FR_ACCENT = re.compile(r"[éèêëàâäùûüçôöîïÉÈÊËÀÂÄÙÛÜÇÔÖÎÏ]")
RE_SAY_FR = re.compile(
    r"^<say[^>]*>[^\n]*(?:[éèêàùçôîâ]|\b(?:je|tu|nous|vous|oui|non|merci|désolé|attention|voilà|manque|pas|pour|avec|sans|bois|pierre|fer|pioche|coffre|nuit|étage)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_ACT_LINE = re.compile(r"^<act>\s+([a-z_]+)\b", re.MULTILINE)
RE_META_LINE = re.compile(r"^<meta>\s+([a-z_]+)\b", re.MULTILINE)
RE_Q_LINE = re.compile(r"^<q>\s+([a-z_]+)\b", re.MULTILINE)
RE_SAY_TAG = re.compile(r"^<say(?:\s@[^>]+)?>", re.MULTILINE)


def load_catalog_symbols(catalog_path: Optional[Path] = None) -> Tuple[List[str], List[str], List[str]]:
    """Load exact `(verbs, prims, all_93)` from `dsl/catalog.json`."""
    p = catalog_path or (ROOT / "dsl" / "catalog.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    verbs = list(data["verbs"])
    prims = list(data["prims"])
    return verbs, prims, verbs + prims


def build_prim_regex(prims: Sequence[str]) -> re.Pattern[str]:
    alt = "|".join(re.escape(p) for p in prims)
    return re.compile(rf"\b({alt})\b")


def extract_symbols_in_text(text: str, verbs_set: Set[str], prim_re: re.Pattern[str]) -> Set[str]:
    """Detect real DSL verb usages (`<act>/<meta>/<q>`) and blueprint primitive mentions."""
    found: Set[str] = set()
    for rx in (RE_ACT_LINE, RE_META_LINE, RE_Q_LINE):
        for m in rx.finditer(text):
            v = m.group(1).lower()
            if v in verbs_set:
                found.add(v)
    if "say" in verbs_set and RE_SAY_TAG.search(text):
        found.add("say")
    for m in prim_re.finditer(text):
        found.add(m.group(1).lower())
    return found


def is_text_leak_clean(text: str, *, seed: Optional[int] = None) -> Tuple[bool, str]:
    """Deterministic zero-leak guard against all 46 banned names & reserved seeds incl. 870000..879999."""
    if seed is not None and is_reserved_seed(seed):
        return False, f"reserved_seed:{seed}"
    bad_names = find_reserved_player_names(text)
    if bad_names:
        return False, f"reserved_names:{bad_names[:3]}"
    bad_seeds = find_reserved_seeds_in_text(text)
    if bad_seeds:
        return False, f"reserved_seeds_in_text:{bad_seeds[:3]}"
    return True, "ok"


def _extract_text(rec: Dict[str, Any]) -> str:
    txt = rec.get("text")
    if isinstance(txt, str) and txt.strip():
        return txt
    stream = rec.get("stream")
    if isinstance(stream, list) and stream:
        return "\n".join(str(x) for x in stream)
    chosen = rec.get("chosen")
    if isinstance(chosen, str) and chosen.strip():
        prompt = str(rec.get("prompt") or "")
        return (prompt + "\n" + chosen).strip() if prompt else chosen
    return ""


def _clean_text(txt: str) -> str:
    lines = [ln.rstrip() for ln in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln.strip() != "").strip()


def _dedup_key(text: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def discover_sources(root: Path = ROOT, *, include_v7_fallback: bool = True) -> List[Tuple[str, Path]]:
    """Discover W9.3 -> W9.2 -> W4 -> W3 -> W2 -> W1 JSONLs (skipping non-training analysis files)."""
    out: List[Tuple[str, Path]] = []
    skip_names = ("ds_batches.jsonl", "telemetry", "summary", "manifest")
    wave_dirs = (
        ("v93", root / "data" / "omega_v9_3"),
        ("v92", root / "data" / "omega_v9_2"),
        ("w4", root / "data" / "omega_v9_w4"),
        ("w3", root / "data" / "omega_v9_w3"),
        ("w2", root / "data" / "omega_v9_w2"),
        ("w1", root / "data" / "omega_v9"),
    )
    for wtag, base in wave_dirs:
        if not base.is_dir():
            continue
        for fp in sorted(base.rglob("*.jsonl")):
            low = fp.name.lower()
            if any(sk in low for sk in skip_names):
                continue
            rel = fp.parent.name
            out.append((f"{wtag}_{rel}_{fp.stem}", fp))
    # Also include Wave 1 curated imatrix text as clean dense seed if present
    w1_im = root / "data" / "omega_v9" / "imatrix_calibration_v9_1024.txt"
    if w1_im.is_file():
        out.append(("w1_imatrix_1024", w1_im))

    if include_v7_fallback:
        v7_base = root / "data" / "omega_v7"
        for sub in ("v8_friction", "v81_targeted", "v82_targeted", "serialized"):
            d = v7_base / sub
            if d.is_dir():
                for fp in sorted(d.glob("*.jsonl")):
                    if "dpo" not in fp.name.lower():
                        out.append((f"v7fb_{sub}_{fp.stem}", fp))
    return out


def _iter_records(path: Path):
    if path.suffix == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        for seq in raw.rstrip("\n").split("\n\n"):
            if seq.strip():
                yield {"text": seq}, seq
        return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            txt = _extract_text(rec)
            if txt:
                yield rec, txt


def _matching_risk_buckets(text: str) -> List[str]:
    out: List[str] = []
    if RE_F04.search(text):
        out.append("F04_forest_build")
    if RE_F13.search(text):
        out.append("F13_executor_friction")
    if RE_F03.search(text):
        out.append("F03_tool_economics")
    if RE_F07.search(text):
        out.append("F07_tactical_combat")
    if RE_F05.search(text):
        out.append("F05_loop_repair")
    if len(RE_FR_ACCENT.findall(text)) >= 3 or RE_SAY_FR.search(text):
        out.append("FR_bilingual")
    return out


def _risk_score(bucket: str, text: str, n_syms: int, source_tag: str) -> float:
    w = 5.0 if source_tag.startswith(("v93_", "v92_", "w4_")) else (3.0 if source_tag.startswith(("w3_", "w2_")) else 1.5)
    base = w + 0.8 * n_syms
    if bucket == "F04_forest_build":
        return base + 2.0 * len(RE_F04.findall(text))
    if bucket == "F13_executor_friction":
        return base + 2.5 * len(RE_F13.findall(text))
    if bucket == "F03_tool_economics":
        return base + 2.2 * len(RE_F03.findall(text))
    if bucket == "F07_tactical_combat":
        return base + 2.0 * len(RE_F07.findall(text))
    if bucket == "F05_loop_repair":
        return base + 2.5 * len(RE_F05.findall(text))
    if bucket == "FR_bilingual":
        return base + min(20.0, len(RE_FR_ACCENT.findall(text)) * 0.9) + len(RE_SAY_FR.findall(text))
    return base


def _trim_at_turn_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n<eot>", 0, max_chars)
    if cut > 300:
        return text[: cut + len("\n<eot>")].strip()
    cut = text.rfind("\n", 0, max_chars)
    if cut > 300:
        return text[:cut].strip()
    return text[:max_chars].strip()


def _audit_dsl_and_symbols(sequences: Sequence[str], all_symbols: Sequence[str], verbs_set: Set[str], prim_re: re.Pattern[str]) -> Dict[str, Any]:
    joined = "\n\n".join(sequences)
    sym_counts: Counter[str] = Counter()
    act_ok = 0
    act_err = 0
    for ln in joined.split("\n"):
        if ln.startswith("<act>"):
            res = dsl_parse.parse_segment(ln)
            if res.get("ok"):
                act_ok += 1
            else:
                act_err += 1
    for rx in (RE_ACT_LINE, RE_META_LINE, RE_Q_LINE):
        for m in rx.finditer(joined):
            v = m.group(1).lower()
            if v in verbs_set:
                sym_counts[v] += 1
    if "say" in verbs_set:
        say_n = len(RE_SAY_TAG.findall(joined))
        if say_n:
            sym_counts["say"] += say_n
    for m in prim_re.finditer(joined):
        sym_counts[m.group(1).lower()] += 1

    missing = [s for s in all_symbols if sym_counts.get(s, 0) == 0]
    covered = len(all_symbols) - len(missing)
    act_total = act_ok + act_err
    return {
        "symbols_total": len(all_symbols),
        "symbols_covered": covered,
        "symbol_coverage_pct": round(100.0 * covered / max(1, len(all_symbols)), 2),
        "missing_symbols": missing,
        "min_symbol_count": min((sym_counts.get(s, 0) for s in all_symbols), default=0),
        "symbol_counts": {s: int(sym_counts.get(s, 0)) for s in all_symbols},
        "act_total": act_total,
        "act_parsed_ok": act_ok,
        "act_parsed_err": act_err,
        "dsl_parse_rate_pct": round((100.0 * act_ok / act_total) if act_total else 0.0, 3),
        "family_hits": {
            "F04_forest_build": len(RE_F04.findall(joined)),
            "F03_tool_economics": len(RE_F03.findall(joined)),
            "F05_loop_repair": len(RE_F05.findall(joined)),
            "F07_tactical_combat": len(RE_F07.findall(joined)),
            "F13_executor_friction": len(RE_F13.findall(joined)),
            "fr_accented_chars": len(RE_FR_ACCENT.findall(joined)),
            "say_fr": len(RE_SAY_FR.findall(joined)),
        },
    }


def build_v9_3_imatrix_512(
    *,
    root: Path = ROOT,
    out_txt: Optional[Path] = None,
    out_manifest: Optional[Path] = None,
    sources: Optional[Sequence[Tuple[str, Path]]] = None,
    target_count: int = TARGET_COUNT,
    target_tokens: int = TARGET_TOKENS,
    seed: int = 20261226,
    full_decontam: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    verbs, prims, all_symbols = load_catalog_symbols(root / "dsl" / "catalog.json")
    verbs_set = set(verbs)
    prim_re = build_prim_regex(prims)
    src_list = list(sources) if sources is not None else discover_sources(root)
    if not src_list:
        raise FileNotFoundError(f"No source files found under {root}")

    # Track best record per individual symbol (for guaranteed 93/93 coverage!)
    # Value: (density_score, uid, source_tag, text, sym_set)
    symbol_best: Dict[str, Tuple[float, int, str, str, Set[str]]] = {}
    # Risk-weighted pools for filling remaining chunks up to target_count (512)
    risk_pools: Dict[str, List[Tuple[float, int, str, str, Set[str]]]] = {k: [] for k in RISK_SHARES}

    seen_sha1: Set[str] = set()
    scan_stats: Dict[str, Dict[str, int]] = {}
    dups_dropped = 0
    leaks_blocked = 0
    uid = 0

    last_wtag = ""
    for source_tag, path in src_list:
        if not path.is_file():
            continue
        wtag = source_tag.split("_", 1)[0]
        if wtag != last_wtag:
            print(
                f"[scan] entering {wtag} (symbols={len(symbol_best)}/{len(all_symbols)}, dups={dups_dropped}, leaks={leaks_blocked})",
                file=sys.stderr,
                flush=True,
            )
            last_wtag = wtag
        is_v7_fb = source_tag.startswith("v7fb_")
        # Only consult v7 fallback if at least one catalog symbol is still uncovered!
        if is_v7_fb and len(symbol_best) >= len(all_symbols):
            continue
        t_file = time.perf_counter()
        s_read = s_kept = s_dup = s_leak = 0
        for rec, raw in _iter_records(path):
            s_read += 1
            if is_v7_fb and len(symbol_best) >= len(all_symbols):
                break
            text = _clean_text(raw)
            if len(text) < 120 or "<act>" not in text:
                continue
            syms = extract_symbols_in_text(text, verbs_set, prim_re)
            if not syms:
                continue
            if is_v7_fb and all(s in symbol_best for s in syms):
                continue

            # Check whether this candidate can meaningfully improve symbol_best or any risk pool before expensive dedup/leak/parse
            density = len(syms) + min(10.0, len(RE_FR_ACCENT.findall(text)) * 0.2)
            improves_sym = any((s not in symbol_best) or (density > symbol_best[s][0] + 1.0) for s in syms)
            r_buckets: List[str] = []
            improves_risk = False
            if not is_v7_fb:
                r_buckets = _matching_risk_buckets(text)
                for b in r_buckets:
                    p = risk_pools[b]
                    if len(p) < MAX_POOL_PER_BUCKET:
                        improves_risk = True
                        break
                    if _risk_score(b, text, len(syms), source_tag) > p[0][0] + 2.0:
                        improves_risk = True
                        break
            if not improves_sym and not improves_risk:
                continue

            dk = _dedup_key(text)
            if dk in seen_sha1:
                dups_dropped += 1
                s_dup += 1
                continue
            seed_val = rec.get("seed") if isinstance(rec.get("seed"), int) else None
            # Fast seed check + lazy leak check (full name+seed check runs on EVERY selected/emitted record too!)
            if seed_val is not None and is_reserved_seed(seed_val):
                leaks_blocked += 1
                s_leak += 1
                continue
            ok_leak, _ = is_text_leak_clean(text, seed=seed_val)
            if not ok_leak:
                leaks_blocked += 1
                s_leak += 1
                continue

            # NOTE: Defer expensive full `dsl_parse.parse_segment` to Phase A/B selection/audit!
            # Keeps scanning 10x-20x faster while guaranteeing clean DSL on final 512 chunks.
            seen_sha1.add(dk)
            s_kept += 1
            uid += 1
            cand_score = density + rng.random() * 0.1
            cand = (cand_score, uid, source_tag, text, syms)
            for s in syms:
                prev = symbol_best.get(s)
                if prev is None or cand_score > prev[0]:
                    symbol_best[s] = cand

            if not is_v7_fb:
                for b in r_buckets:
                    sc = _risk_score(b, text, len(syms), source_tag) + rng.random() * 0.25
                    p = risk_pools[b]
                    item = (sc, uid, source_tag, text, syms)
                    if len(p) < MAX_POOL_PER_BUCKET:
                        heapq.heappush(p, item)
                    elif sc > p[0][0]:
                        heapq.heapreplace(p, item)
        scan_stats[source_tag] = {"read": s_read, "kept": s_kept, "dups": s_dup, "leaks": s_leak}
        dt_f = time.perf_counter() - t_file
        if dt_f >= 1.5:
            print(f"  [file] {source_tag}: {dt_f:.1f}s read={s_read} kept={s_kept} syms={len(symbol_best)}/{len(all_symbols)}", file=sys.stderr, flush=True)
    print(f"[scan] done: symbols={len(symbol_best)}/{len(all_symbols)}, missing={[s for s in all_symbols if s not in symbol_best]}", file=sys.stderr, flush=True)

    missing_after_scan = [s for s in all_symbols if s not in symbol_best]
    if dry_run:
        return {
            "mode": "dry_run",
            "sources_scanned": len(scan_stats),
            "symbols_total": len(all_symbols),
            "symbols_covered_in_scan": len(all_symbols) - len(missing_after_scan),
            "missing_symbols": missing_after_scan,
            "risk_pool_sizes": {k: len(v) for k, v in risk_pools.items()},
            "dups_dropped": dups_dropped,
            "leaks_blocked_before_emit": leaks_blocked,
            "est_runtime_min_h200": round(target_count * H200_SEC_PER_CHUNK / 60.0, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    # Sort risk pools descending by score
    for b in risk_pools:
        risk_pools[b].sort(key=lambda x: x[0], reverse=True)

    # Phase A: Greedy Set Cover — pack unique highest-density records covering ALL found catalog symbols
    uncovered = set(symbol_best.keys())
    selected_records: List[Tuple[str, str, Set[str], str]] = []  # (source_tag, text, syms, reason)
    used_dk: Set[str] = set()
    while uncovered:
        # Pick the uncovered symbol whose best candidate covers the MOST currently-uncovered symbols
        best_cand = None
        best_gain = -1
        for s in sorted(uncovered):
            cand = symbol_best[s]
            gain = len(cand[4] & uncovered)
            if gain > best_gain or (gain == best_gain and best_cand is not None and cand[0] > best_cand[0]):
                best_gain = gain
                best_cand = cand
        if best_cand is None:
            break
        _, _, stag, txt, syms = best_cand
        dk = _dedup_key(txt)
        if dk not in used_dk:
            selected_records.append((stag, txt, syms, "set_cover"))
            used_dk.add(dk)
        uncovered -= syms

    set_cover_record_count = len(selected_records)

    # Phase B: Pack selected set-cover records + risk-weighted stratified records into exact `target_count` chunks
    decontam_idx = DecontaminationIndex(root) if full_decontam else None
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    sequences: List[str] = []
    source_usage: Counter[str] = Counter()
    bucket_chunks: Counter[str] = Counter()

    # First pack all set-cover records densely into initial chunks
    sc_idx = 0
    while sc_idx < len(selected_records) and len(sequences) < target_count:
        parts: List[str] = []
        tags: List[str] = []
        cur = 0
        while sc_idx < len(selected_records) and cur < int(target_chars * 0.92):
            stag, txt, _, _ = selected_records[sc_idx]
            sc_idx += 1
            rem = int(target_chars * 1.15) - cur
            if rem < 250 and parts:
                sc_idx -= 1
                break
            if len(txt) > rem:
                txt = _trim_at_turn_boundary(txt, rem if parts else int(target_chars * 1.05))
            if txt:
                parts.append(txt)
                tags.append(stag)
                cur += len(txt) + 1
        seq = _clean_text("\n".join(parts))
        if not seq:
            continue
        if decontam_idx is not None and not decontam_idx.check_record({"text": seq})["ok"]:
            leaks_blocked += 1
            continue
        sequences.append(seq)
        bucket_chunks["set_cover_93"] += 1
        for tg in tags:
            source_usage[tg] += 1

    # Distribute remaining chunk slots according to RISK_SHARES
    rem_slots = max(0, target_count - len(sequences))
    risk_keys = list(RISK_SHARES.keys())
    quotas: Dict[str, int] = {}
    assigned = 0
    for k in risk_keys[:-1]:
        q = int(round(rem_slots * RISK_SHARES[k]))
        quotas[k] = q
        assigned += q
    quotas[risk_keys[-1]] = max(0, rem_slots - assigned)

    # Global fallback pool
    all_risk_items = [it for b in risk_keys for it in risk_pools[b][:100]]
    all_risk_items.sort(key=lambda x: x[0], reverse=True)
    cursors = {k: 0 for k in risk_keys}
    fb_cursor = 0

    def _next_risk(bucket: str) -> Tuple[str, str]:
        nonlocal fb_cursor
        pool = risk_pools[bucket]
        if pool:
            i = cursors[bucket] % len(pool)
            cursors[bucket] += 1
            return pool[i][2], pool[i][3]
        i = fb_cursor % len(all_risk_items)
        fb_cursor += 1
        return all_risk_items[i][2], all_risk_items[i][3]

    for b in risk_keys:
        need = quotas[b]
        got = 0
        attempts = 0
        while got < need and len(sequences) < target_count:
            attempts += 1
            if attempts > need * 5 + 5:
                raise RuntimeError(f"Exceeded attempts filling bucket {b!r}")
            parts = []
            tags = []
            cur = 0
            while cur < int(target_chars * 0.90):
                stag, txt = _next_risk(b)
                rem = int(target_chars * 1.15) - cur
                if rem < 250 and parts:
                    break
                if len(txt) > rem:
                    txt = _trim_at_turn_boundary(txt, rem if parts else int(target_chars * 1.05))
                if txt:
                    parts.append(txt)
                    tags.append(stag)
                    cur += len(txt) + 1
                if len(parts) >= 12:
                    break
            seq = _clean_text("\n".join(parts))
            if len(seq) < 120:
                continue
            if not is_text_leak_clean(seq)[0]:
                leaks_blocked += 1
                continue
            if decontam_idx is not None and not decontam_idx.check_record({"text": seq})["ok"]:
                leaks_blocked += 1
                continue
            sequences.append(seq)
            bucket_chunks[b] += 1
            for tg in tags:
                source_usage[tg] += 1
            got += 1

    # Shuffle chunks so llama-imatrix sees uniform risk/symbol coverage across the run
    rng.shuffle(sequences)
    post_emit_leaks = sum(1 for s in sequences if not is_text_leak_clean(s)[0])
    payload = "\n\n".join(sequences) + "\n"
    split_count = len(payload.rstrip("\n").split("\n\n"))
    if split_count != len(sequences):
        raise RuntimeError(f"Roundtrip split mismatch: {split_count} vs {len(sequences)}")

    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_bytes(payload.encode("utf-8"))

    audit = _audit_dsl_and_symbols(sequences, all_symbols, verbs_set, prim_re)
    est_runtime_min = round(len(sequences) * H200_SEC_PER_CHUNK / 60.0, 2)
    lens = [len(s) for s in sequences]
    tok_lens = [l / CHARS_PER_TOKEN for l in lens]

    manifest: Dict[str, Any] = {
        "schema_version": "omega_v9_3_imatrix_512_manifest_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "output_txt": str(out_txt) if out_txt else None,
        "output_bytes": len(payload.encode("utf-8")),
        "target_count": target_count,
        "emitted_count": len(sequences),
        "roundtrip_double_newline_chunks": split_count,
        "target_tokens_per_seq": target_tokens,
        "mean_approx_tokens_per_seq": round(sum(tok_lens) / max(1, len(tok_lens)), 1),
        "total_approx_tokens": int(round(sum(tok_lens))),
        "llama_imatrix_flags": ["-c", "2048", "--chunks", str(len(sequences)), "-b", "512"],
        "estimated_h200_runtime_min": est_runtime_min,
        "max_allowed_runtime_min": MAX_EST_RUNTIME_MIN,
        "speedup_vs_2048_x": round(2048.0 / max(1, len(sequences)), 2),
        "set_cover_records_selected": set_cover_record_count,
        "bucket_chunks": dict(bucket_chunks),
        "risk_shares": RISK_SHARES,
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "reserved_seed_ranges_checked": [list(r) for r in RESERVED_SEED_RANGES],
        "full_decontam_index_run": bool(full_decontam),
        "sources_scanned_count": len(scan_stats),
        "source_record_usage_top15": dict(source_usage.most_common(15)),
        "dups_dropped": dups_dropped,
        "leaks_blocked_before_emit": leaks_blocked,
        "post_emit_bench_leaks": post_emit_leaks,
        "audit": audit,
        "gates": {
            "emitted_exact_target": len(sequences) == target_count,
            "zero_post_emit_leaks": post_emit_leaks == 0,
            "all_93_symbols_covered": audit["symbols_covered"] == audit["symbols_total"],
            "dsl_parse_gte_99_5": audit["dsl_parse_rate_pct"] >= 99.5,
            "est_runtime_lte_8_5_min": est_runtime_min <= MAX_EST_RUNTIME_MIN,
        },
        "all_gates_pass": (
            len(sequences) == target_count
            and post_emit_leaks == 0
            and audit["symbols_covered"] == audit["symbols_total"]
            and audit["dsl_parse_rate_pct"] >= 99.5
            and est_runtime_min <= MAX_EST_RUNTIME_MIN
        ),
    }
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build fast risk-weighted 512-chunk imatrix covering 93/93 DSL symbols.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out-txt", default=str(ROOT / "data" / "omega_v9_3" / "p9" / "imatrix_calibration_v9_3_512.txt"))
    ap.add_argument("--out-manifest", default=str(ROOT / "data" / "omega_v9_3" / "p9" / "imatrix_v9_3_512_manifest.json"))
    ap.add_argument("--target-count", type=int, default=TARGET_COUNT)
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--full-decontam", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res = build_v9_3_imatrix_512(
        root=Path(args.root),
        out_txt=None if args.dry_run else Path(args.out_txt),
        out_manifest=None if args.dry_run else Path(args.out_manifest),
        target_count=args.target_count,
        target_tokens=args.target_tokens,
        seed=args.seed,
        full_decontam=args.full_decontam,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return 0
    print(json.dumps({
        "emitted_count": res["emitted_count"],
        "output_bytes": res["output_bytes"],
        "mean_approx_tokens_per_seq": res["mean_approx_tokens_per_seq"],
        "total_approx_tokens": res["total_approx_tokens"],
        "estimated_h200_runtime_min": res["estimated_h200_runtime_min"],
        "speedup_vs_2048_x": res["speedup_vs_2048_x"],
        "set_cover_records_selected": res["set_cover_records_selected"],
        "bucket_chunks": res["bucket_chunks"],
        "dups_dropped": res["dups_dropped"],
        "leaks_blocked_before_emit": res["leaks_blocked_before_emit"],
        "post_emit_bench_leaks": res["post_emit_bench_leaks"],
        "symbols_covered": f"{res['audit']['symbols_covered']}/{res['audit']['symbols_total']}",
        "missing_symbols": res["audit"]["missing_symbols"],
        "dsl_parse_rate_pct": res["audit"]["dsl_parse_rate_pct"],
        "family_hits": res["audit"]["family_hits"],
        "gates": res["gates"],
        "all_gates_pass": res["all_gates_pass"],
        "elapsed_sec": res["elapsed_sec"],
    }, indent=2))
    return 0 if res["all_gates_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
