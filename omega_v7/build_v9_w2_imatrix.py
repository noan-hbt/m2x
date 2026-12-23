#!/usr/bin/env python3
"""M2X OMEGA v9 Wave 2 — Pillar 9 Stratified 2,048-Seq IMatrix Calibration Builder.

Fuses:
  - Wave 1 (`data/omega_v9/p{1,2,3,4,5}/*.jsonl`, `data/omega_v9/mix/v9_sft_train.jsonl`,
    `data/omega_v9/imatrix_calibration_v9_1024.txt`)
  - Any available Wave 2 (`data/omega_v9_w2/p{1,2,3,4,5,7}/*.jsonl`)

Produces a deduplicated, stratified **2,048-seq** calibration file targeting `-c 2048 --chunks 2048`
oversampling: `<mem>`, `give`, `died`, `durability`, multi-story `build`, exact arithmetic,
`<compact>`, `FR`, `EN`, and malformed-DSL repairs.

Hard zero-leak guard: checks ALL 46 `RESERVED_PLAYER_NAMES` and ALL `RESERVED_SEED_RANGES`
(including `870000..879999`) on every record and every emitted sequence.
Optional `--full-decontam` additionally runs `DecontaminationIndex.check_record()` on every
emitted sequence (recommended for final pre-export build once all Wave 2 pillars finish).

CLI:
  python omega_v7/build_v9_w2_imatrix.py --dry-run
  python omega_v7/build_v9_w2_imatrix.py
  python omega_v7/build_v9_w2_imatrix.py --full-decontam --out-txt ... --out-manifest ...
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

TARGET_COUNT: int = 2048
TARGET_TOKENS: int = 2048
CHARS_PER_TOKEN: float = 3.6
MAX_POOL_PER_BUCKET: int = 1200

# 10 balanced buckets summing strictly to 2048
BUCKET_QUOTAS: Dict[str, int] = {
    "mem_recall": 205,        # 10%
    "coop_give": 246,         # 12%
    "death_respawn": 205,     # 10%
    "durability_tools": 205,  # 10%
    "multistory_build": 246,  # 12%
    "exact_arith": 205,       # 10%
    "compaction": 205,        # 10%
    "dsl_repair": 246,        # 12%
    "french": 143,            #  7%
    "english": 142,           #  7%
}
assert sum(BUCKET_QUOTAS.values()) == TARGET_COUNT

# Classifiers & counters
RE_ACT = re.compile(r"(?m)^<act>\s*(.+)$")
RE_MEM = re.compile(r"<mem>", re.IGNORECASE)
RE_GIVE = re.compile(r"(?m)^<act>\s*(?:give|drop)\b", re.IGNORECASE)
RE_DEATH = re.compile(r"\b(?:death|died|respawn|inv_lost)\b", re.IGNORECASE)
RE_DURAB = re.compile(r"\b(?:durability|durab|broken_tool|low_durability|worn_out)\b", re.IGNORECASE)
RE_TOOL = re.compile(
    r"\b(?:wooden_pickaxe|stone_pickaxe|iron_pickaxe|diamond_pickaxe|wooden_axe|stone_axe|iron_axe|stone_sword|iron_sword|shield|furnace)\b",
    re.IGNORECASE,
)
RE_STORY_BUILD = re.compile(
    r"(?:<act>\s*(?:place|build)\b|\b(?:story|multi[-_ ]?story|second_floor|2nd_floor|rooftop|floor\s*[123]|étage|etage|blueprint|schematic)\b)",
    re.IGNORECASE,
)
RE_STORY_ONLY = re.compile(r"\b(?:story|multi[-_ ]?story|second_floor|2nd_floor|rooftop|floor\s*[123]|étage|etage)\b", re.IGNORECASE)
RE_ARITH = re.compile(
    r"(?m)^<think>[^\n]*(?:\d+\s*[-+xX*/=<>]\s*\d+|\b(?:manque|deficit|déficit|need|left|reste|total|reserve|réserve|surplus|besoin|enough|assez)\b[^\n]*\d+|\d+[^\n]*\b(?:planks|cobblestone|iron|coal|logs?|sticks?|torches?|pierre|bois|fer)\b)",
    re.IGNORECASE,
)
RE_COMPACT = re.compile(r"(?:<compact>|compact(?:ion|ed)?\b)", re.IGNORECASE)
RE_REPAIR = re.compile(
    r"(?:^<res>\s*(?:failed|fail|err|error|invalid|timeout|cancel|cancelled|interrupted|no_path|partial|blocked|impossible)\b|\b(?:malformed|dsl_invalid|syntax_err|repair)\b)",
    re.IGNORECASE | re.MULTILINE,
)
RE_FR_ACCENT = re.compile(r"[éèêëàâäùûüçôöîïÉÈÊËÀÂÄÙÛÜÇÔÖÎÏ]")
RE_SAY_FR = re.compile(
    r"(?m)^<say[^>]*>[^\n]*(?:[éèêàùçôîâ]|\b(?:je|tu|nous|vous|oui|non|merci|désolé|attention|voilà|manque|pas|pour|avec|sans|bois|pierre|fer|pioche|coffre|nuit|étage)\b)",
    re.IGNORECASE,
)
RE_SAY_EN = re.compile(
    r"(?m)^<say[^>]*>[^\n]*\b(?:the|you|your|got|on it|going|need|have|done|can|will|missing|cannot|wait|sorry|ready|floor|build|shield|tool)\b",
    re.IGNORECASE,
)


def is_text_leak_clean(text: str, *, seed: Optional[int] = None) -> Tuple[bool, str]:
    """Fast deterministic zero-leak guard against all 46 reserved names & all reserved seed ranges."""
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
    # Fallback for DPO pairs (use chosen side only — never calibrate on rejected violations unless repair!)
    chosen = rec.get("chosen")
    if isinstance(chosen, str) and chosen.strip():
        prompt = str(rec.get("prompt") or "")
        return (prompt + "\n" + chosen).strip() if prompt else chosen
    return ""


def _clean_text(txt: str) -> str:
    lines = [ln.rstrip() for ln in txt.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    lines = [ln for ln in lines if ln.strip() != ""]
    return "\n".join(lines).strip()


def _dedup_key(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def discover_sources(root: Path = ROOT) -> List[Tuple[str, Path]]:
    """Discover all Wave 1 + available Wave 2 pillar JSONLs (and Wave 1 imatrix txt)."""
    out: List[Tuple[str, Path]] = []
    w2_base = root / "data" / "omega_v9_w2"
    for p in ("p1", "p2", "p3", "p4", "p5", "p7"):
        d = w2_base / p
        if d.is_dir():
            for fp in sorted(d.glob("*.jsonl")):
                out.append((f"w2_{p}_{fp.stem}", fp))

    w1_base = root / "data" / "omega_v9"
    for p in ("p1", "p2", "p3", "p4", "p5"):
        d = w1_base / p
        if d.is_dir():
            for fp in sorted(d.glob("*sft*.jsonl")):
                out.append((f"w1_{p}_{fp.stem}", fp))
    mix_sft = w1_base / "mix" / "v9_sft_train.jsonl"
    if mix_sft.is_file():
        out.append(("w1_mix_sft", mix_sft))
    w1_p7 = w1_base / "p7" / "audited_balanced_dpo.jsonl"
    if w1_p7.is_file():
        out.append(("w1_p7_dpo_chosen", w1_p7))
    w1_im = w1_base / "imatrix_calibration_v9_1024.txt"
    if w1_im.is_file():
        out.append(("w1_imatrix_1024", w1_im))
    return out


def _matching_buckets(text: str, source_tag: str) -> List[str]:
    out: List[str] = []
    if RE_MEM.search(text):
        out.append("mem_recall")
    if RE_GIVE.search(text):
        out.append("coop_give")
    if RE_DEATH.search(text):
        out.append("death_respawn")
    if RE_DURAB.search(text) or RE_TOOL.search(text):
        out.append("durability_tools")
    if RE_STORY_BUILD.search(text):
        out.append("multistory_build")
    if RE_ARITH.search(text):
        out.append("exact_arith")
    if RE_COMPACT.search(text) or text.count("<obs>") >= 2:
        out.append("compaction")
    if RE_REPAIR.search(text) or "repair" in source_tag.lower():
        out.append("dsl_repair")
    n_fr = len(RE_FR_ACCENT.findall(text))
    if n_fr >= 3 or RE_SAY_FR.search(text):
        out.append("french")
    if RE_SAY_EN.search(text) and n_fr < 4:
        out.append("english")
    return out


def _score_bucket(bucket: str, text: str, source_tag: str) -> float:
    s = 4.0 if source_tag.startswith("w2_") else (2.0 if source_tag.startswith("w1_p") else 1.0)
    if bucket == "mem_recall":
        s += 12.0 * len(RE_MEM.findall(text))
    elif bucket == "coop_give":
        s += 3.0 * len(RE_GIVE.findall(text))
    elif bucket == "death_respawn":
        s += 2.5 * len(RE_DEATH.findall(text))
    elif bucket == "durability_tools":
        s += 10.0 * len(RE_DURAB.findall(text)) + 0.8 * len(RE_TOOL.findall(text))
    elif bucket == "multistory_build":
        s += 6.0 * len(RE_STORY_ONLY.findall(text)) + 1.0 * len(RE_STORY_BUILD.findall(text))
    elif bucket == "exact_arith":
        s += 2.5 * len(RE_ARITH.findall(text))
    elif bucket == "compaction":
        s += 5.0 * len(RE_COMPACT.findall(text)) + min(4.0, text.count("<obs>"))
    elif bucket == "dsl_repair":
        s += 3.0 * len(RE_REPAIR.findall(text))
    elif bucket == "french":
        s += len(RE_FR_ACCENT.findall(text)) * 1.2 + 1.5 * len(RE_SAY_FR.findall(text))
    elif bucket == "english":
        s += 1.5 * len(RE_SAY_EN.findall(text))
    return s


def _trim_at_turn_boundary(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n<eot>", 0, max_chars)
    if cut > 350:
        return text[: cut + len("\n<eot>")].strip()
    cut = text.rfind("\n", 0, max_chars)
    if cut > 350:
        return text[:cut].strip()
    return text[:max_chars].strip()


def _iter_source_records(source_tag: str, path: Path):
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
            txt = _extract_text(rec)
            if txt:
                yield rec, txt


def _compute_stats(sequences: Sequence[str]) -> Dict[str, Any]:
    joined = "\n\n".join(sequences)
    act_ok = 0
    act_err = 0
    for ln in joined.split("\n"):
        if ln.startswith("<act>"):
            res = dsl_parse.parse_segment(ln)
            if res.get("ok"):
                act_ok += 1
            else:
                act_err += 1
    act_total = act_ok + act_err
    dsl_rate = (100.0 * act_ok / act_total) if act_total else 0.0
    lens = [len(s) for s in sequences]
    tok_lens = [l / CHARS_PER_TOKEN for l in lens]
    return {
        "mean_chars_per_seq": round(sum(lens) / max(1, len(lens)), 1),
        "mean_approx_tokens_per_seq": round(sum(tok_lens) / max(1, len(tok_lens)), 1),
        "total_approx_tokens": int(round(sum(tok_lens))),
        "counts": {
            "act_total": act_total,
            "act_parsed_ok": act_ok,
            "act_parsed_err": act_err,
            "dsl_parse_rate_pct": round(dsl_rate, 3),
            "mem": len(RE_MEM.findall(joined)),
            "give_drop": len(RE_GIVE.findall(joined)),
            "death_respawn": len(RE_DEATH.findall(joined)),
            "durability": len(RE_DURAB.findall(joined)),
            "story_mentions": len(RE_STORY_ONLY.findall(joined)),
            "arith_think": len(RE_ARITH.findall(joined)),
            "compact": len(RE_COMPACT.findall(joined)),
            "res_err_repair": len(RE_REPAIR.findall(joined)),
            "say_fr": len(RE_SAY_FR.findall(joined)),
            "say_en": len(RE_SAY_EN.findall(joined)),
            "fr_accented_chars": len(RE_FR_ACCENT.findall(joined)),
            "multi_obs_seqs": sum(1 for s in sequences if s.count("<obs>") >= 2),
        },
    }


def build_v9_w2_imatrix(
    *,
    root: Path = ROOT,
    out_txt: Optional[Path] = None,
    out_manifest: Optional[Path] = None,
    sources: Optional[Sequence[Tuple[str, Path]]] = None,
    seed: int = 20261224,
    target_count: int = TARGET_COUNT,
    target_tokens: int = TARGET_TOKENS,
    full_decontam: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    src_list = list(sources) if sources is not None else discover_sources(root)
    if not src_list:
        raise FileNotFoundError(f"No Wave 1 or Wave 2 source files found under {root}")

    pools: Dict[str, List[Tuple[float, int, str, str]]] = {k: [] for k in BUCKET_QUOTAS}
    seen_sha1: set[str] = set()
    scan_stats: Dict[str, Dict[str, int]] = {}
    corpus_totals = Counter()
    dups_dropped = 0
    leaks_blocked = 0
    uid = 0

    for source_tag, path in src_list:
        if not path.is_file():
            continue
        s_read = 0
        s_kept = 0
        s_dup = 0
        s_leak = 0
        for rec, raw in _iter_source_records(source_tag, path):
            s_read += 1
            text = _clean_text(raw)
            if len(text) < 120:
                continue
            dk = _dedup_key(text)
            if dk in seen_sha1:
                dups_dropped += 1
                s_dup += 1
                continue
            seed_val = rec.get("seed") if isinstance(rec.get("seed"), int) else None
            ok_leak, _ = is_text_leak_clean(text, seed=seed_val)
            if not ok_leak:
                leaks_blocked += 1
                s_leak += 1
                continue

            if RE_MEM.search(text):
                corpus_totals["mem_records"] += 1
            if RE_DURAB.search(text):
                corpus_totals["durability_records"] += 1
            if RE_COMPACT.search(text):
                corpus_totals["compact_records"] += 1
            if RE_STORY_ONLY.search(text):
                corpus_totals["story_records"] += 1

            buckets = _matching_buckets(text, source_tag)
            if not buckets:
                continue
            seen_sha1.add(dk)
            s_kept += 1
            for b in buckets:
                uid += 1
                sc = _score_bucket(b, text, source_tag) + rng.random() * 0.25
                item = (sc, uid, source_tag, text)
                p = pools[b]
                if len(p) < MAX_POOL_PER_BUCKET:
                    heapq.heappush(p, item)
                elif sc > p[0][0]:
                    heapq.heapreplace(p, item)
        scan_stats[source_tag] = {"read": s_read, "kept": s_kept, "dups_dropped": s_dup, "leaks_blocked": s_leak}

    # Build fallback pool from all non-empty buckets so absent tags (e.g. <mem> before W2 lands) don't crash
    fallback_pool: List[Tuple[float, int, str, str]] = []
    for b in ("compaction", "death_respawn", "dsl_repair", "durability_tools", "coop_give"):
        fallback_pool.extend(pools[b][:150])
    fallback_pool.sort(key=lambda x: x[0], reverse=True)

    pool_sizes = {b: len(v) for b, v in pools.items()}
    wave2_sources_found = [tag for tag, _ in src_list if tag.startswith("w2_")]

    if dry_run:
        return {
            "mode": "dry_run",
            "sources_scanned": len(scan_stats),
            "wave2_sources_found": wave2_sources_found,
            "reserved_player_names_count": len(RESERVED_PLAYER_NAMES),
            "reserved_seed_ranges": [list(r) for r in RESERVED_SEED_RANGES],
            "pool_sizes": pool_sizes,
            "corpus_totals": dict(corpus_totals),
            "dups_dropped": dups_dropped,
            "leaks_blocked_before_emit": leaks_blocked,
            "bucket_quotas": BUCKET_QUOTAS,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    for b in list(pools.keys()):
        pools[b].sort(key=lambda x: x[0], reverse=True)

    # Scale quotas proportionally only if caller requested custom target_count
    if target_count == TARGET_COUNT:
        quotas = dict(BUCKET_QUOTAS)
    else:
        raw_q = {k: max(1, int(round(v * target_count / TARGET_COUNT))) for k, v in BUCKET_QUOTAS.items()}
        diff = target_count - sum(raw_q.values())
        keys = list(raw_q.keys())
        idx_k = 0
        while diff != 0:
            k = keys[idx_k % len(keys)]
            if diff > 0:
                raw_q[k] += 1
                diff -= 1
            elif raw_q[k] > 1:
                raw_q[k] -= 1
                diff += 1
            idx_k += 1
        quotas = raw_q

    decontam_idx = DecontaminationIndex(root) if full_decontam else None
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    cursors: Dict[str, int] = {b: 0 for b in quotas}
    fb_cursor = 0
    bucket_emitted: Counter[str] = Counter()
    bucket_fallbacks: Counter[str] = Counter()
    source_usage: Counter[str] = Counter()
    sequences: List[str] = []

    def _next_from_bucket(bucket: str) -> Tuple[str, str, bool]:
        nonlocal fb_cursor
        items = pools[bucket]
        if items:
            i = cursors[bucket] % len(items)
            cursors[bucket] += 1
            return items[i][2], items[i][3], False
        if not fallback_pool:
            raise RuntimeError("All pools are empty!")
        i = fb_cursor % len(fallback_pool)
        fb_cursor += 1
        return fallback_pool[i][2], fallback_pool[i][3], True

    for bucket, quota in quotas.items():
        emitted_b = 0
        attempts = 0
        while emitted_b < quota:
            attempts += 1
            if attempts > quota * 5:
                raise RuntimeError(f"Exceeded max attempts for bucket {bucket!r}")
            parts: List[str] = []
            tags: List[str] = []
            used_fb = False
            cur_chars = 0
            while cur_chars < int(target_chars * 0.90):
                stag, txt, is_fb = _next_from_bucket(bucket)
                if is_fb:
                    used_fb = True
                rem = int(target_chars * 1.15) - cur_chars
                if rem < 250 and parts:
                    break
                if len(txt) > rem:
                    if not parts:
                        txt = _trim_at_turn_boundary(txt, int(target_chars * 1.05))
                    elif rem >= 600:
                        txt = _trim_at_turn_boundary(txt, rem)
                    else:
                        break
                if txt:
                    parts.append(txt)
                    tags.append(stag)
                    cur_chars += len(txt) + 1
                if len(parts) >= 12:
                    break
            seq = _clean_text("\n".join(parts))
            if len(seq) < 120:
                continue
            ok_leak, _ = is_text_leak_clean(seq)
            if not ok_leak:
                leaks_blocked += 1
                continue
            if decontam_idx is not None and not decontam_idx.check_record({"text": seq})["ok"]:
                leaks_blocked += 1
                continue
            sequences.append(seq)
            bucket_emitted[bucket] += 1
            if used_fb:
                bucket_fallbacks[bucket] += 1
            for tg in tags:
                source_usage[tg] += 1
            emitted_b += 1

    # Deterministic shuffle for even llama-imatrix chunk distribution
    rng.shuffle(sequences)

    # Final post-emit verification across all emitted sequences (names + ALL reserved seed ranges incl. 870000..879999)
    post_emit_leaks = sum(1 for s in sequences if not is_text_leak_clean(s)[0])
    payload = "\n\n".join(sequences) + "\n"
    split_count = len(payload.rstrip("\n").split("\n\n"))
    if split_count != target_count:
        raise RuntimeError(f"Expected {target_count} '\\n\\n'-separated sequences, got {split_count}")

    if out_txt is not None:
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_bytes(payload.encode("utf-8"))

    stats = _compute_stats(sequences)
    manifest: Dict[str, Any] = {
        "schema_version": "omega_v9_w2_imatrix_manifest_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seed": seed,
        "output_txt": str(out_txt) if out_txt else None,
        "output_bytes": len(payload.encode("utf-8")),
        "target_count": target_count,
        "emitted_count": len(sequences),
        "roundtrip_double_newline_chunks": split_count,
        "target_tokens_per_seq": target_tokens,
        "llama_imatrix_flags": ["-c", "2048", "--chunks", str(target_count), "-b", "512"],
        "wave2_sources_found": wave2_sources_found,
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "reserved_seed_ranges_checked": [list(r) for r in RESERVED_SEED_RANGES],
        "full_decontam_index_run": bool(full_decontam),
        "bucket_quotas": quotas,
        "bucket_emitted": dict(bucket_emitted),
        "bucket_fallbacks_used": dict(bucket_fallbacks),
        "pool_sizes": pool_sizes,
        "corpus_totals": dict(corpus_totals),
        "source_record_usage": dict(source_usage.most_common()),
        "scan_stats": scan_stats,
        "dups_dropped": dups_dropped,
        "leaks_blocked_before_emit": leaks_blocked,
        "post_emit_bench_leaks": post_emit_leaks,
        "stats": stats,
        "honesty_notes": {
            "mem_tag": (
                f"Explicit <mem> found in {corpus_totals['mem_records']} records; bucket uses compaction/death fallback until Wave 2 emits <mem>."
                if corpus_totals["mem_records"] == 0
                else f"Explicit <mem> found in {corpus_totals['mem_records']} records."
            ),
            "durability": (
                f"Explicit durability mentions found in {corpus_totals['durability_records']} records; bucket includes tool-tier economics until Wave 2 emits durability."
                if corpus_totals["durability_records"] == 0
                else f"Explicit durability mentions found in {corpus_totals['durability_records']} records."
            ),
        },
        "gates": {
            "emitted_exact_target": len(sequences) == target_count,
            "zero_post_emit_leaks": post_emit_leaks == 0,
            "dedup_active": True,
        },
    }
    if out_manifest is not None:
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stratified 2,048-seq Wave 2 imatrix calibration file.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out-txt", default=str(ROOT / "data" / "omega_v9_w2" / "p9" / "imatrix_calibration_v9_w2_preview.txt"))
    ap.add_argument("--out-manifest", default=str(ROOT / "data" / "omega_v9_w2" / "p9" / "imatrix_v9_w2_preview_manifest.json"))
    ap.add_argument("--target-count", type=int, default=TARGET_COUNT)
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--full-decontam", action="store_true", help="Run full DecontaminationIndex check on every emitted seq")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res = build_v9_w2_imatrix(
        root=Path(args.root),
        out_txt=None if args.dry_run else Path(args.out_txt),
        out_manifest=None if args.dry_run else Path(args.out_manifest),
        seed=args.seed,
        target_count=args.target_count,
        target_tokens=args.target_tokens,
        full_decontam=args.full_decontam,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
        return 0
    summary = {
        "emitted_count": res["emitted_count"],
        "output_bytes": res["output_bytes"],
        "mean_approx_tokens_per_seq": res["stats"]["mean_approx_tokens_per_seq"],
        "total_approx_tokens": res["stats"]["total_approx_tokens"],
        "wave2_sources_found": res["wave2_sources_found"],
        "reserved_player_names_checked": res["reserved_player_names_checked"],
        "dups_dropped": res["dups_dropped"],
        "leaks_blocked_before_emit": res["leaks_blocked_before_emit"],
        "post_emit_bench_leaks": res["post_emit_bench_leaks"],
        "counts": res["stats"]["counts"],
        "bucket_fallbacks_used": res["bucket_fallbacks_used"],
        "elapsed_sec": res["elapsed_sec"],
        "gates": res["gates"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if all(res["gates"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
