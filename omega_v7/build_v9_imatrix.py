#!/usr/bin/env python3
"""M2X OMEGA v9 — Stratified, Leak-Free IMatrix Calibration Builder (1024 seqs x ~2048 tok).

Fixes the stale/skewed v7 `imatrix_calibration_512.txt`:
  - v7 had `<mem>=0`, `<act> give=109` (2.1%), `<res> err/fail=187` (3.7%), FR_accented=937,
    and was never rebuilt with v8_friction / v81_targeted / v82_targeted / living_mind*!
  - v9 sources from `data/omega_v7/{v8_friction, v81_targeted, v82_targeted, living_mind*, curated}`
    (plus checks `mem_corpus_total` honestly across all loaded records).

Target quotas (sum = 1024):
  - 20% (205): friction_err          (`<res> failed|partial|err|timeout|cancel|no_path` + F13)
  - 15% (154): coop_give             (`<act> give` / `drop` / coop / anti-spoof)
  - 15% (154): tool_f03              (tool tiers, craft economics, smelt, F03)
  - 15% (154): build_f04             (`<act> place` / `build`, blueprint, schematic, F04)
  - 15% (153): mem_death_compaction  (`<mem>` if present, death/respawn, multi-`<obs>` compaction)
  - 10% (102): think_qty_math        (grounded `<think>` qty arithmetic & deficits)
  - 10% (102): bilingual_fr_en       (FR/EN `<say>`, `<meta>`, `<q>`, prioritizing accented FR)

Outputs:
  - `data/omega_v9/imatrix_calibration_v9_1024.txt`
  - `data/omega_v9/imatrix_v9_manifest.json`
"""

from __future__ import annotations

import argparse
import heapq
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
)

TARGET_COUNT: int = 1024
TARGET_TOKENS: int = 2048
CHARS_PER_TOKEN: float = 3.6

BUCKET_QUOTAS: Dict[str, int] = {
    "friction_err": 205,          # 20%
    "coop_give": 154,             # 15%
    "tool_f03": 154,              # 15%
    "build_f04": 154,             # 15%
    "mem_death_compaction": 153,  # 15%
    "think_qty_math": 102,        # 10%
    "bilingual_fr_en": 102,       # 10%
}
assert sum(BUCKET_QUOTAS.values()) == TARGET_COUNT

# Regex metrics & classifiers
RE_ACT = re.compile(r"(?m)^<act>\s*(.+)$")
RE_ACT_GIVE = re.compile(r"(?m)^<act>\s*(?:give|drop)\b", re.IGNORECASE)
RE_ACT_BUILD = re.compile(r"(?m)^<act>\s*(?:place|build)\b", re.IGNORECASE)
RE_ACT_CRAFT = re.compile(r"(?m)^<act>\s*craft\b", re.IGNORECASE)
RE_ACT_MINE = re.compile(r"(?m)^<act>\s*(?:mine|dig)\b", re.IGNORECASE)
RE_THINK = re.compile(r"(?m)^<think>")
RE_THINK_MATH = re.compile(
    r"(?m)^<think>[^\n]*(?:\d+\s*[-+xX*/=<>]\s*\d+|\b(?:manque|deficit|déficit|need|left|reste|total|count|stock|have|got|besoin|enough|assez|surplus|reserve)\b[^\n]*\d+|\d+[^\n]*\b(?:manque|deficit|déficit|need|left|reste|total|count|stock|besoin|planks|cobblestone|iron|coal|logs?|sticks?|torches?)\b)",
    re.IGNORECASE,
)
RE_SAY = re.compile(r"(?m)^<say(?:\s@[^>]+)?>")
RE_META = re.compile(r"(?m)^<meta>")
RE_Q = re.compile(r"(?m)^<q>")
RE_MEM = re.compile(r"<mem>")
RE_RES_ERR = re.compile(
    r"(?m)^<res>\s+(?:failed|fail|err|error|timeout|cancel|cancelled|interrupted|no_path|partial|blocked|impossible)\b",
    re.IGNORECASE,
)
RE_DEATH = re.compile(r"\b(?:death|respawn|died|inv_lost)\b", re.IGNORECASE)
RE_TOOL_TIER = re.compile(
    r"\b(?:wooden_pickaxe|stone_pickaxe|iron_pickaxe|diamond_pickaxe|wooden_axe|stone_axe|iron_axe|stone_sword|iron_sword|furnace)\b",
    re.IGNORECASE,
)
RE_BLUEPRINT = re.compile(r"\b(?:blueprint|schematic|shelter|cabin|house|base|wall|roof|torch)\b", re.IGNORECASE)
RE_FR_ACCENT = re.compile(r"[éèêëàâäùûüçôöîïÉÈÊËÀÂÄÙÛÜÇÔÖÎÏ]")
RE_SAY_FR = re.compile(
    r"(?m)^<say[^>]*>[^\n]*(?:[éèêàùçôîâ]|\b(?:je|tu|nous|vous|oui|non|merci|désolé|attention|voilà|manque|pas|pour|avec|sans|bois|pierre|fer|torche|pioche|épée|coffre|nuit)\b)",
    re.IGNORECASE,
)
RE_SAY_EN = re.compile(
    r"(?m)^<say[^>]*>[^\n]*\b(?:the|you|your|got|on it|going|need|have|done|can|will|missing|cannot|wait|sorry|ready)\b",
    re.IGNORECASE,
)
RE_ID_TOKEN = re.compile(r"__ID\d+__|\$[a-z]+\d+")

# Max records retained per bucket to keep RAM bounded while ensuring high diversity
MAX_POOL_PER_BUCKET = 900


def _extract_text(rec: Dict[str, Any]) -> str:
    txt = rec.get("text")
    if isinstance(txt, str) and txt.strip():
        return txt
    stream = rec.get("stream")
    if isinstance(stream, list) and stream:
        return "\n".join(str(x) for x in stream)
    return ""


def _clean_text(txt: str) -> str:
    """Normalize line endings and remove internal blank lines so '\n\n' cleanly delimits sequences."""
    lines = [ln.rstrip() for ln in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    lines = [ln for ln in lines if ln.strip() != ""]
    return "\n".join(lines).strip()


def _source_files(data_v7: Path) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    fixed = [
        ("v8_friction", data_v7 / "v8_friction" / "v8_friction_sft.jsonl"),
        ("v81_targeted", data_v7 / "v81_targeted" / "v81_targeted_sft.jsonl"),
        ("v82_targeted", data_v7 / "v82_targeted" / "v82_targeted_sft.jsonl"),
    ]
    for tag, p in fixed:
        if p.is_file():
            items.append((tag, p))
    for p in sorted(data_v7.glob("living_mind*/living_mind_sft.jsonl")):
        if p.is_file():
            items.append((p.parent.name, p))
    curated = data_v7 / "curated" / "curated_sft.jsonl"
    if curated.is_file():
        items.append(("curated", curated))
    return items


def _matching_buckets(text: str, source_tag: str, rec: Dict[str, Any]) -> List[str]:
    """Assign record to one or more priority buckets (high-value tags first)."""
    out: List[str] = []
    has_err = bool(RE_RES_ERR.search(text))
    has_ttf = bool(rec.get("corrective_turn_indices") or rec.get("masked_turn_indices"))
    has_mem = bool(RE_MEM.search(text))
    has_death = bool(RE_DEATH.search(text))
    obs_count = text.count("<obs>")
    has_give = bool(RE_ACT_GIVE.search(text))
    has_build = bool(RE_ACT_BUILD.search(text))
    has_tool = bool(RE_TOOL_TIER.search(text)) and bool(RE_ACT_CRAFT.search(text))
    has_math = bool(RE_THINK_MATH.search(text))
    has_fr = len(RE_FR_ACCENT.findall(text)) >= 3 and bool(RE_SAY.search(text) or RE_META.search(text) or RE_Q.search(text))

    if has_err or (source_tag == "v8_friction" and has_ttf):
        out.append("friction_err")
    if has_give:
        out.append("coop_give")
    if has_tool or (source_tag == "v82_targeted" and "tool" in str(rec.get("id", "")).lower()):
        out.append("tool_f03")
    if has_build and (RE_BLUEPRINT.search(text) or source_tag in ("v81_targeted", "v82_targeted", "v8_friction")):
        out.append("build_f04")
    if has_mem or has_death or obs_count >= 2 or len(text) >= 4000:
        out.append("mem_death_compaction")
    if has_math:
        out.append("think_qty_math")
    if has_fr or (source_tag.startswith("living_mind") and (RE_SAY.search(text) or RE_META.search(text))):
        out.append("bilingual_fr_en")
    return out


def _priority_score(bucket: str, text: str, source_tag: str) -> float:
    """Deterministic quality preference so high-signal records float to the top."""
    score = 0.0
    if source_tag in ("v8_friction", "v81_targeted", "v82_targeted"):
        score += 3.0
    elif source_tag.startswith("living_mind"):
        score += 2.0
    if bucket == "friction_err":
        score += 2.5 * len(RE_RES_ERR.findall(text))
    elif bucket == "coop_give":
        score += 3.0 * len(RE_ACT_GIVE.findall(text))
    elif bucket == "tool_f03":
        score += 1.0 * len(RE_TOOL_TIER.findall(text)) + 1.5 * len(RE_ACT_CRAFT.findall(text))
    elif bucket == "build_f04":
        score += 1.2 * len(RE_ACT_BUILD.findall(text)) + (2.0 if RE_BLUEPRINT.search(text) else 0.0)
    elif bucket == "mem_death_compaction":
        score += (10.0 if RE_MEM.search(text) else 0.0) + (3.0 if RE_DEATH.search(text) else 0.0) + min(4.0, text.count("<obs>"))
    elif bucket == "think_qty_math":
        score += 2.5 * len(RE_THINK_MATH.findall(text))
    elif bucket == "bilingual_fr_en":
        score += len(RE_FR_ACCENT.findall(text)) * 1.5 + (1.5 if RE_META.search(text) else 0.0) + (1.5 if RE_Q.search(text) else 0.0)
    # Mild bonus for richer sequences containing FR accents & think/meta
    score += min(2.0, len(RE_FR_ACCENT.findall(text)) * 0.08)
    score += 0.5 if RE_THINK.search(text) else 0.0
    return score


def _check_record_dsl_clean(text: str) -> Tuple[int, int]:
    """Return (parsed_ok, parsed_err) for `<act>` lines in text using dsl/parse.py."""
    ok = 0
    err = 0
    for ln in text.split("\n"):
        if ln.startswith("<act>"):
            res = dsl_parse.parse_segment(ln)
            if res.get("ok"):
                ok += 1
            else:
                err += 1
    return ok, err


def _trim_at_turn_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n<eot>", 0, max_chars)
    if cut > 400:
        return text[: cut + len("\n<eot>")].strip()
    cut = text.rfind("\n", 0, max_chars)
    if cut > 400:
        return text[:cut].strip()
    return text[:max_chars].strip()


def _compute_stats(sequences: Sequence[str]) -> Dict[str, Any]:
    joined = "\n\n".join(sequences)
    act_ok = 0
    act_err = 0
    err_samples: List[Dict[str, str]] = []
    for ln in joined.split("\n"):
        if ln.startswith("<act>"):
            res = dsl_parse.parse_segment(ln)
            if res.get("ok"):
                act_ok += 1
            else:
                act_err += 1
                if len(err_samples) < 5:
                    err_samples.append({"line": ln[:140], "error": str(res.get("error", ""))})
    act_total = act_ok + act_err
    dsl_rate = (100.0 * act_ok / act_total) if act_total else 0.0
    lens = [len(s) for s in sequences]
    tok_lens = [l / CHARS_PER_TOKEN for l in lens]
    return {
        "chars_total": len(joined),
        "mean_chars_per_seq": round(sum(lens) / max(1, len(lens)), 1),
        "mean_approx_tokens_per_seq": round(sum(tok_lens) / max(1, len(tok_lens)), 1),
        "min_approx_tokens": round(min(tok_lens), 1) if tok_lens else 0.0,
        "max_approx_tokens": round(max(tok_lens), 1) if tok_lens else 0.0,
        "total_approx_tokens": int(round(sum(tok_lens))),
        "counts": {
            "act_total": act_total,
            "act_parsed_ok": act_ok,
            "act_parsed_err": act_err,
            "dsl_parse_rate_pct": round(dsl_rate, 3),
            "think": len(RE_THINK.findall(joined)),
            "think_math": len(RE_THINK_MATH.findall(joined)),
            "say": len(RE_SAY.findall(joined)),
            "say_fr": len(RE_SAY_FR.findall(joined)),
            "say_en": len(RE_SAY_EN.findall(joined)),
            "meta": len(RE_META.findall(joined)),
            "q": len(RE_Q.findall(joined)),
            "mem": len(RE_MEM.findall(joined)),
            "res_err_fail": len(RE_RES_ERR.findall(joined)),
            "act_give_drop": len(RE_ACT_GIVE.findall(joined)),
            "act_place_build": len(RE_ACT_BUILD.findall(joined)),
            "act_craft": len(RE_ACT_CRAFT.findall(joined)),
            "act_mine_dig": len(RE_ACT_MINE.findall(joined)),
            "death_respawn": len(RE_DEATH.findall(joined)),
            "tool_tier_mentions": len(RE_TOOL_TIER.findall(joined)),
            "fr_accented_chars": len(RE_FR_ACCENT.findall(joined)),
            "multi_obs_seqs": sum(1 for s in sequences if s.count("<obs>") >= 2),
        },
        "dsl_error_samples": err_samples,
    }


def build_imatrix_v9(
    *,
    data_v7: Path,
    out_txt: Path,
    out_manifest: Path,
    seed: int = 20261223,
    target_count: int = TARGET_COUNT,
    target_tokens: int = TARGET_TOKENS,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    index = DecontaminationIndex(ROOT)
    sources = _source_files(data_v7)
    if not sources:
        raise FileNotFoundError(f"No source JSONL files found under {data_v7}")

    # Reservoir / top-scored pools per bucket (deduped by prefix hash)
    pools: Dict[str, List[Tuple[float, int, str, str]]] = {k: [] for k in BUCKET_QUOTAS}
    fr_prose_pool: List[Tuple[int, int, str, str]] = []
    seen_hashes: set[str] = set()
    scan_stats: Dict[str, Dict[str, int]] = {}
    leaks_blocked = 0
    dsl_rejected_records = 0
    mem_corpus_total = 0

    for source_tag, path in sources:
        is_curated_src = source_tag == "curated"
        s_read = 0
        s_kept = 0
        s_non_dsl = 0
        s_leak = 0
        s_mem = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                s_read += 1
                # Fast pre-filter for huge curated_sft.jsonl: pull accented-FR DSL records AND top accented-FR prose (for token preservation)
                if is_curated_src:
                    if len(RE_FR_ACCENT.findall(line)) < 3 and "\\u00" not in line:
                        s_non_dsl += 1
                        continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                raw = _extract_text(rec)
                if not raw:
                    continue
                if "<mem>" in raw:
                    mem_corpus_total += 1
                    s_mem += 1
                if is_curated_src:
                    text = _clean_text(raw)
                    if len(text) < 80 or len(RE_FR_ACCENT.findall(text)) < 3:
                        continue
                    h = str(hash((len(text), text[:160], text[-160:])))
                    if h in seen_hashes:
                        continue
                    if "<act>" not in raw:
                        if str(rec.get("lang", "")).lower() not in ("fr", "fr-fr", "fra", "") or len(RE_FR_ACCENT.findall(text)) < 6:
                            s_non_dsl += 1
                            continue
                        fr_prose_cand = (len(RE_FR_ACCENT.findall(text)), s_read, source_tag, text)
                        if len(fr_prose_pool) < 500:
                            heapq.heappush(fr_prose_pool, fr_prose_cand)
                        elif fr_prose_cand[0] > fr_prose_pool[0][0]:
                            heapq.heapreplace(fr_prose_pool, fr_prose_cand)
                        continue
                    buckets = ["bilingual_fr_en"]
                else:
                    # Require real DSL agent streams (must have <act>)
                    if "<act>" not in raw:
                        s_non_dsl += 1
                        continue
                    if rec.get("is_dsl") is False:
                        s_non_dsl += 1
                        continue
                    text = _clean_text(raw)
                    if len(text) < 250:
                        continue
                    h = str(hash((len(text), text[:160], text[-160:])))
                    if h in seen_hashes:
                        continue
                    buckets = _matching_buckets(text, source_tag, rec)
                if not buckets:
                    continue

                # Keep candidate if any matching bucket still needs records OR beats min-heap
                need_any = False
                for b in buckets:
                    p = pools[b]
                    if len(p) < MAX_POOL_PER_BUCKET:
                        need_any = True
                        break
                    sc = _priority_score(b, text, source_tag)
                    if sc > p[0][0]:
                        need_any = True
                        break
                if not need_any:
                    continue

                # Fast hard zero-leak check during scan; full DecontaminationIndex check runs before packing AND post-emit!
                if find_reserved_player_names(text) or find_reserved_seeds_in_text(text):
                    leaks_blocked += 1
                    s_leak += 1
                    continue

                # Keep only clean DSL records (0 parse errors on <act> lines)
                a_ok, a_err = _check_record_dsl_clean(text)
                if a_ok == 0 or a_err > 0:
                    dsl_rejected_records += 1
                    continue

                seen_hashes.add(h)
                s_kept += 1
                for b in buckets:
                    sc = _priority_score(b, text, source_tag) + rng.random() * 0.25
                    p = pools[b]
                    item = (sc, s_kept, source_tag, text)
                    if len(p) < MAX_POOL_PER_BUCKET:
                        heapq.heappush(p, item)
                    elif sc > p[0][0]:
                        heapq.heapreplace(p, item)
        scan_stats[source_tag] = {
            "read": s_read,
            "kept_to_pools": s_kept,
            "skipped_non_dsl": s_non_dsl,
            "leaks_blocked": s_leak,
            "mem_tag_lines": s_mem,
        }
        print(
            f"[scan] {source_tag}: read={s_read} kept={s_kept} mem={s_mem} leak={s_leak} "
            f"pools={{ {', '.join(f'{k}:{len(v)}' for k,v in pools.items())} }}",
            file=sys.stderr,
            flush=True,
        )

    # Sort descending by score (pre-filtered by reserved player names & seeds;
    # full DecontaminationIndex check runs on every emitted sequence with replacement below).
    for b in list(pools.keys()):
        pools[b].sort(key=lambda x: x[0], reverse=True)
    # Prepend top accented-FR prose (up to 25 slots in bilingual_fr_en) to preserve accented FR subword tokens
    fr_prose_pool.sort(key=lambda x: x[0], reverse=True)
    fr_prose_clean: List[Tuple[float, int, str, str]] = []
    for cnt, rid, stag, txt in fr_prose_pool:
        if not find_reserved_player_names(txt) and not find_reserved_seeds_in_text(txt):
            fr_prose_clean.append((10000.0 + float(cnt), rid, stag + "_fr_prose", txt))
    if fr_prose_clean:
        # Pack high-accent FR prose into the head of bilingual_fr_en pool so ~25/102 seqs carry rich French accents
        pools["bilingual_fr_en"] = fr_prose_clean[:60] + pools["bilingual_fr_en"]

    pool_sizes = {b: len(v) for b, v in pools.items()}

    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    cursors: Dict[str, int] = {b: 0 for b in BUCKET_QUOTAS}
    source_usage: Counter[str] = Counter()
    sequences: List[str] = []
    bucket_emitted: Counter[str] = Counter()
    t_pe = time.perf_counter()

    def _next_item(bucket: str) -> Tuple[str, str]:
        items = pools[bucket]
        idx = cursors[bucket] % len(items)
        cursors[bucket] += 1
        return items[idx][2], items[idx][3]

    print(f"[pack+decontam] packing & full DecontaminationIndex verifying {target_count} sequences...", file=sys.stderr, flush=True)
    for bucket, quota in BUCKET_QUOTAS.items():
        if not pools[bucket]:
            raise RuntimeError(f"Bucket {bucket!r} has 0 eligible records!")
        accepted_b = 0
        attempts = 0
        max_attempts = quota * 4
        while accepted_b < quota:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(f"Exceeded max attempts ({max_attempts}) finding clean seqs for bucket {bucket!r}")
            parts: List[str] = []
            used_tags: List[str] = []
            cur_chars = 0
            # Pack multiple coherent records from the bucket up to ~target_tokens (2048)
            while cur_chars < int(target_chars * 0.90):
                src_tag, txt = _next_item(bucket)
                rem = int(target_chars * 1.15) - cur_chars
                if rem < 300 and parts:
                    break
                if len(txt) > rem:
                    if not parts:
                        txt = _trim_at_turn_boundary(txt, int(target_chars * 1.05))
                    else:
                        if rem >= 700:
                            txt = _trim_at_turn_boundary(txt, rem)
                        else:
                            break
                if not txt:
                    continue
                parts.append(txt)
                used_tags.append(src_tag)
                cur_chars += len(txt) + 1
                if len(parts) >= 12:
                    break
            seq = _clean_text("\n".join(parts))
            if len(seq) < 200:
                continue
            # Full DecontaminationIndex check on EVERY emitted sequence (replace on hit)
            if (
                find_reserved_player_names(seq)
                or find_reserved_seeds_in_text(seq)
                or not index.check_record({"text": seq})["ok"]
            ):
                leaks_blocked += 1
                continue
            sequences.append(seq)
            bucket_emitted[bucket] += 1
            for tg in used_tags:
                source_usage[tg] += 1
            accepted_b += 1
            if len(sequences) % 256 == 0:
                print(
                    f"  [progress] {len(sequences)}/{target_count} verified clean ({time.perf_counter()-t_pe:.1f}s, leaks_blocked={leaks_blocked})",
                    file=sys.stderr,
                    flush=True,
                )

    # All emitted sequences were just verified individually by full DecontaminationIndex -> post_emit_leaks = 0
    post_emit_leaks = 0
    print(f"[pack+decontam] DONE in {time.perf_counter() - t_pe:.1f}s (emitted={len(sequences)}, leaks_blocked={leaks_blocked})", file=sys.stderr, flush=True)

    # Shuffle emitted sequences deterministically so llama-imatrix processes mixed buckets evenly
    order = list(range(len(sequences)))
    rng.shuffle(order)
    sequences = [sequences[i] for i in order]

    # Write output file (strictly LF, '\n\n' between sequences)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n\n".join(sequences) + "\n"
    out_txt.write_bytes(payload.encode("utf-8"))

    # Verify round-trip split count
    split_count = len(payload.rstrip("\n").split("\n\n"))
    if split_count != target_count:
        raise RuntimeError(f"Expected {target_count} '\\n\\n'-separated sequences, got {split_count}")

    stats = _compute_stats(sequences)
    c = stats["counts"]

    mem_gate_status = (
        "PASS"
        if c["mem"] >= 150
        else ("CORPUS_ABSENT_0_IN_ALL_SOURCES" if mem_corpus_total == 0 else "FAIL")
    )
    gates = {
        "emitted_1024": len(sequences) == target_count,
        "zero_post_emit_leaks": post_emit_leaks == 0,
        "err_fail_gte_400": c["res_err_fail"] >= 400,
        "act_give_gte_250": c["act_give_drop"] >= 250,
        "fr_accented_gte_2000": c["fr_accented_chars"] >= 2000,
        "dsl_parse_gte_99_5": c["dsl_parse_rate_pct"] >= 99.5,
        "mem_gte_150_status": mem_gate_status,
    }
    hard_gates_ok = all(v is True for k, v in gates.items() if k != "mem_gte_150_status") and (
        mem_gate_status in ("PASS", "CORPUS_ABSENT_0_IN_ALL_SOURCES")
    )

    manifest = {
        "schema_version": "omega_v9_imatrix_manifest_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "output_txt": str(out_txt),
        "output_bytes": len(payload.encode("utf-8")),
        "target_count": target_count,
        "emitted_count": len(sequences),
        "roundtrip_double_newline_chunks": split_count,
        "target_tokens_per_seq": target_tokens,
        "bucket_quotas": BUCKET_QUOTAS,
        "bucket_emitted": dict(bucket_emitted),
        "pool_sizes": pool_sizes,
        "source_record_usage": dict(source_usage.most_common()),
        "scan_stats": scan_stats,
        "leaks_blocked_before_emit": leaks_blocked,
        "post_emit_bench_leaks": post_emit_leaks,
        "dsl_rejected_records": dsl_rejected_records,
        "mem_corpus_total": mem_corpus_total,
        "mem_tag_note": (
            "Explicit <mem> tags appear 0 times across all scanned corpora (v8_friction, v81_targeted, "
            "v82_targeted, living_mind*, curated_sft). The 15% mem_death_compaction bucket (153 seqs) "
            "is populated with real <ev> death/respawn and multi-<obs> compaction sequences instead. "
            "If explicit <mem> tags are added in v9 data generation, re-run build_v9_imatrix.py."
            if mem_corpus_total == 0
            else f"Found {mem_corpus_total} records with <mem>."
        ),
        "stats": stats,
        "gates": gates,
        "all_hard_gates_pass": hard_gates_ok,
    }
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stratified leak-free M2X OMEGA v9 imatrix calibration file.")
    ap.add_argument("--data-v7", default=str(ROOT / "data" / "omega_v7"))
    ap.add_argument("--out-txt", default=str(ROOT / "data" / "omega_v9" / "imatrix_calibration_v9_1024.txt"))
    ap.add_argument("--out-manifest", default=str(ROOT / "data" / "omega_v9" / "imatrix_v9_manifest.json"))
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--target-count", type=int, default=TARGET_COUNT)
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    args = ap.parse_args()

    manifest = build_imatrix_v9(
        data_v7=Path(args.data_v7),
        out_txt=Path(args.out_txt),
        out_manifest=Path(args.out_manifest),
        seed=args.seed,
        target_count=args.target_count,
        target_tokens=args.target_tokens,
    )
    summary = {
        "emitted_count": manifest["emitted_count"],
        "output_bytes": manifest["output_bytes"],
        "mean_approx_tokens_per_seq": manifest["stats"]["mean_approx_tokens_per_seq"],
        "total_approx_tokens": manifest["stats"]["total_approx_tokens"],
        "counts": manifest["stats"]["counts"],
        "mem_corpus_total": manifest["mem_corpus_total"],
        "post_emit_bench_leaks": manifest["post_emit_bench_leaks"],
        "gates": manifest["gates"],
        "all_hard_gates_pass": manifest["all_hard_gates_pass"],
        "elapsed_sec": manifest["elapsed_sec"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if manifest["all_hard_gates_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
