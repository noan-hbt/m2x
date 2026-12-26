#!/usr/bin/env python3
"""M2X OMEGA v9.3 — Fast Unified Mix Assembler & Scientific Pre-Colab Audit.

Combines:
  - Fresh continual-SFT rows:
      v9.3 P1..P5 counterfactual twins (5,600)
    + v9.2 P1..P5 breakthroughs incl. F04 Rust-verified (5,400)
    + W4 DSL-100 coverage set (1,020 -> 93/93 symbols)
    = 12,020 fresh rows
  - Stratified clean replay SFT:
      data/omega_v9_w3/mix/v9_w3_sft_train.jsonl (26,020)
    + curated_sft.jsonl targeted top-up for rare replay families (F11/F12/F13/F08)
    -> balanced via v9_2_replay_balancer.py (hard floors + >=33% replay, max 3x)
  - Fresh DPO/ORPO rows:
      v9.3 P1..P5 counterfactual pairs (5,600)
    + W4 DSL-100 DPO pairs (1,020)
    + v9.3 P7 swapped-role counterfactual twins (1,000)
    + deduplicated meta_orpo_v93_pool.jsonl historical/v9.2 rows (tagged is_replay=True)
    -> balanced via v9_2_replay_balancer.py (hard floors + >=35% replay,
       exact duplicate purge, zero-shortcut verification)
  - Val (600), Anchor (3,500)
  - RL bank (320 real-Rust: v9.3 200 CF + v9.2 120)
  - imatrix calibration (512 chunks, 93/93 DSL, 8.5 min H200)

Runs FULL `DecontaminationIndex` (incl. MinHash/LSH + auto-discovered `bench_omega_v5/`)
across 4 worker processes on every emitted row, plus family floors, DPO shortcut checks,
and 93/93 DSL coverage checks. Exits non-zero if ANY gate fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7.v9_2_replay_balancer import (  # noqa: E402
    DEFAULT_FAMILY_FLOORS,
    balance_records,
    classify_family,
)
from omega_v7.v9_3_pretrain_gate import (  # noqa: E402
    build_decontam_index,
    check_dpo_shortcuts,
    check_dsl_coverage,
    check_family_floors,
    collect_score_progression,
)

DATA = ROOT / "data"
OUT_MIX = DATA / "omega_v9_3" / "mix"

FRESH_SFT_SOURCES: Tuple[Tuple[str, Path], ...] = (
    ("v9_3_p1", DATA / "omega_v9_3" / "p1" / "p1_v93_sft.jsonl"),
    ("v9_3_p2", DATA / "omega_v9_3" / "p2" / "p2_v93_sft.jsonl"),
    ("v9_3_p3", DATA / "omega_v9_3" / "p3" / "p3_v93_sft.jsonl"),
    ("v9_3_p4", DATA / "omega_v9_3" / "p4" / "p4_v93_sft.jsonl"),
    ("v9_3_p5", DATA / "omega_v9_3" / "p5" / "p5_v93_sft.jsonl"),
    ("v9_2_p1", DATA / "omega_v9_2" / "p1" / "p1_v92_sft.jsonl"),
    ("v9_2_p2", DATA / "omega_v9_2" / "p2" / "p2_v92_sft.jsonl"),
    ("v9_2_p3", DATA / "omega_v9_2" / "p3" / "p3_v92_sft.jsonl"),
    ("v9_2_p4", DATA / "omega_v9_2" / "p4" / "p4_v92_sft.jsonl"),
    ("v9_2_p5", DATA / "omega_v9_2" / "p5" / "p5_v92_sft.jsonl"),
    ("w4_dsl100", DATA / "omega_v9_w4" / "dsl100" / "w4_dsl100_sft.jsonl"),
)

FRESH_DPO_SOURCES: Tuple[Tuple[str, Path], ...] = (
    ("v9_3_p1", DATA / "omega_v9_3" / "p1" / "p1_v93_dpo.jsonl"),
    ("v9_3_p2", DATA / "omega_v9_3" / "p2" / "p2_v93_dpo.jsonl"),
    ("v9_3_p3", DATA / "omega_v9_3" / "p3" / "p3_v93_dpo.jsonl"),
    ("v9_3_p4", DATA / "omega_v9_3" / "p4" / "p4_v93_dpo.jsonl"),
    ("v9_3_p5", DATA / "omega_v9_3" / "p5" / "p5_v93_dpo.jsonl"),
    ("w4_dsl100", DATA / "omega_v9_w4" / "dsl100" / "w4_dsl100_dpo.jsonl"),
)

META_ORPO_POOL = DATA / "omega_v9_3" / "p7" / "meta_orpo_v93_pool.jsonl"
REPLAY_SFT_POOL = DATA / "omega_v9_w3" / "mix" / "v9_w3_sft_train.jsonl"
CURATED_SFT_TOPUP = DATA / "omega_v7" / "curated" / "curated_sft.jsonl"
VAL_SRC = DATA / "omega_v9_w3" / "mix" / "v9_w3_sft_val.jsonl"
ANCHOR_SRC = DATA / "omega_v9_w3" / "mix" / "v9_w3_anchor.jsonl"
RL_V93_SRC = DATA / "omega_v9_3" / "p8" / "v93_rl_scenarios_200.jsonl"
RL_V92_SRC = DATA / "omega_v9_2" / "p8" / "v92_rl_scenarios.jsonl"
IMATRIX_SRC = DATA / "omega_v9_3" / "p9" / "imatrix_calibration_v9_3_512.txt"

_WORKER_IDX: Any = None


def _init_worker(root_str: str) -> None:
    global _WORKER_IDX
    p = Path(root_str)
    for sub in (str(p), str(p / "omega_v7"), str(p / "dsl")):
        if sub not in sys.path:
            sys.path.insert(0, sub)
    _WORKER_IDX, _ = build_decontam_index(root=p)


def _check_chunk(args: Tuple[str, List[Tuple[int, Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    split_name, items = args
    leaks: List[Dict[str, Any]] = []
    for i, rec in items:
        res = _WORKER_IDX.check_record(rec)
        if not res["ok"]:
            leaks.append({"split": split_name, "id": rec.get("id", i), "reasons": res["reasons"]})
    return leaks


def parallel_decontam_check(
    splits: Sequence[Tuple[str, Sequence[Dict[str, Any]]]],
    *,
    workers: int = 4,
    chunk_size: int = 512,
) -> Dict[str, Any]:
    idx_meta, has_v5 = build_decontam_index(root=ROOT)
    # Deduplicate identical record payloads before checking so upsampled rows are checked once
    tasks: List[Tuple[str, List[Tuple[int, Dict[str, Any]]]]] = []
    unique_checked = 0
    for split_name, rows in splits:
        seen_fp = set()
        buf: List[Tuple[int, Dict[str, Any]]] = []
        for i, rec in enumerate(rows):
            fp = hashlib.sha256(
                (str(rec.get("text") or "") + "\x00" + str(rec.get("prompt") or "") + "\x00" + str(rec.get("chosen") or "") + "\x00" + str(rec.get("rejected") or "")).encode("utf-8")
            ).digest()
            if fp in seen_fp:
                continue
            seen_fp.add(fp)
            unique_checked += 1
            buf.append((i, rec))
            if len(buf) >= chunk_size:
                tasks.append((split_name, buf))
                buf = []
        if buf:
            tasks.append((split_name, buf))

    all_leaks: List[Dict[str, Any]] = []
    n_workers = max(1, min(int(workers), len(tasks), max(1, (os.cpu_count() or 2) // 2)))
    if n_workers <= 1:
        _init_worker(str(ROOT))
        for t in tasks:
            all_leaks.extend(_check_chunk(t))
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(str(ROOT),)) as ex:
            for res in ex.map(_check_chunk, tasks):
                if res:
                    all_leaks.extend(res)

    reason_counts: Counter[str] = Counter()
    for lk in all_leaks:
        for r in lk["reasons"]:
            reason_counts[r.split(":", 1)[0]] += 1
    return {
        "ok": len(all_leaks) == 0,
        "bench_omega_v5_indexed": has_v5,
        "reserved_player_names_count": idx_meta.summary()["reserved_player_names_count"],
        "unique_records_checked": unique_checked,
        "total_leaks": len(all_leaks),
        "reason_counts": dict(reason_counts.most_common()),
        "leak_samples": all_leaks[:20],
        "workers_used": n_workers,
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _sft_sig(rec: Dict[str, Any]) -> str:
    return hashlib.sha256(str(rec.get("text") or "").encode("utf-8")).hexdigest()


def _dpo_sig(rec: Dict[str, Any]) -> str:
    key = str(rec.get("prompt") or "") + "\x00" + str(rec.get("chosen") or "") + "\x00" + str(rec.get("rejected") or "")
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _tag_dedup(
    rows: Sequence[Dict[str, Any]],
    *,
    tag: str,
    is_replay: bool,
    seen_sigs: set,
    sig_fn: Any,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    kept: List[Dict[str, Any]] = []
    stats = {"in": len(rows), "dup_dropped": 0, "kept": 0}
    for r in rows:
        sig = sig_fn(r)
        if sig in seen_sigs:
            stats["dup_dropped"] += 1
            continue
        seen_sigs.add(sig)
        obj = dict(r)
        obj["is_replay"] = bool(is_replay)
        obj.setdefault("source", tag)
        obj["mix_tag"] = tag
        if "family" not in obj or not str(obj.get("family") or "").strip():
            obj["family"] = classify_family(obj)
        kept.append(obj)
        stats["kept"] += 1
    return kept, stats


def _collect_set_cover_rows(
    existing_rows: Sequence[Dict[str, Any]],
    candidate_paths: Sequence[Path],
    seen_sigs: set,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Find minimal unique clean rows from `candidate_paths` to hit 93/93 DSL symbols."""
    import re
    cov0 = check_dsl_coverage(existing_rows)
    missing = set(cov0["missing_symbols"])
    print(f"[set-cover] initial missing ({len(missing)}): {sorted(missing)}", flush=True)
    picked: List[Dict[str, Any]] = []
    if not missing:
        return picked, []
    seg_re = re.compile(r"^<(?:act|q|meta|bp|blueprint)(?:\s[^>]+)?>\s*(.*)$", re.MULTILINE)
    sym_res = {s: re.compile(rf"\b{re.escape(s)}\b") for s in missing}
    for p in candidate_paths:
        if not missing or not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not missing:
                    break
                if not line.strip():
                    continue
                if not any(s in line for s in missing):
                    continue
                r = json.loads(line)
                txt = str(r.get("text") or "")
                seg_blob = "\n".join(seg_re.findall(txt))
                if not seg_blob:
                    continue
                cand_syms = [s for s in missing if sym_res[s].search(seg_blob)]
                if not cand_syms:
                    continue
                cov_r = check_dsl_coverage([r])
                sym_total = set(cov_r["missing_symbols"])
                hit = {s for s in missing if s not in sym_total}
                if not hit:
                    continue
                sig = _sft_sig(r)
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                obj = dict(r)
                obj["is_replay"] = True
                obj["mix_tag"] = "dsl93_set_cover"
                obj["family"] = classify_family(obj)
                picked.append(obj)
                missing -= hit
                print(f"[set-cover] +{sorted(hit)} from {obj.get('id')} (rem={len(missing)})", flush=True)
    return picked, sorted(missing)


def fresh_first_balance(
    fresh: Sequence[Dict[str, Any]],
    replay: Sequence[Dict[str, Any]],
    *,
    target_total: int,
    family_floors: Dict[str, float],
    replay_floor: float,
    max_upsample_factor: float = 3.0,
    seed: int = 20260903,
) -> Dict[str, Any]:
    """Keep 100% of `fresh` rows, satisfy ALL family floors and `replay_floor` at EXACT `target_total`.

    When keeping all `fresh` + floor-topup exceeds `target_total`, trims surplus rows from
    lower-priority fresh rows (`mix_tag` starting with `v9_2_` other than `v9_2_p2`) inside
    non-floored/over-floor families ONLY — NEVER dropping `v9_3_*`, `w4_dsl100`, `v9_2_p2`,
    or `dsl93_set_cover`!"""
    import math
    import random
    from collections import defaultdict

    rng = random.Random(int(seed))
    selected: List[Dict[str, Any]] = [dict(r) for r in fresh]
    fam_counts: Counter[str] = Counter(classify_family(r) for r in selected)
    rep_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in replay:
        obj = dict(r)
        obj["is_replay"] = True
        rep_by_fam[classify_family(obj)].append(obj)
    for fam in rep_by_fam:
        rng.shuffle(rep_by_fam[fam])

    fresh_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in fresh:
        fresh_by_fam[classify_family(r)].append(dict(r))

    eff_target = max(len(selected), int(target_total))
    max_up = max(1.0, float(max_upsample_factor))
    upsampled = 0
    used_rep_idx: Dict[str, int] = defaultdict(int)
    shortfalls: List[str] = []

    def _is_trimmable(r: Dict[str, Any]) -> bool:
        mt = str(r.get("mix_tag") or "")
        return mt.startswith("v9_2_") and mt != "v9_2_p2"

    # Pre-trim surplus trimmable rows if needed so floors fit inside eff_target
    deficits_sum = sum(max(0, int(math.ceil(eff_target * fl)) - fam_counts[fam]) for fam, fl in family_floors.items())
    overflow = (len(selected) + deficits_sum) - eff_target
    if overflow > 0:
        kept_after_trim: List[Dict[str, Any]] = []
        trimmable_idxs = [i for i, r in enumerate(selected) if _is_trimmable(r)]
        rng.shuffle(trimmable_idxs)
        drop_set = set()
        for i in trimmable_idxs:
            if overflow <= 0:
                break
            f = classify_family(selected[i])
            fl = family_floors.get(f, 0.0)
            min_keep = int(math.ceil(eff_target * fl)) if fl > 0.0 else 0
            if fam_counts[f] > min_keep:
                drop_set.add(i)
                fam_counts[f] -= 1
                overflow -= 1
        selected = [r for i, r in enumerate(selected) if i not in drop_set]
        # Recompute fresh_by_fam after trim
        fresh_by_fam = defaultdict(list)
        for r in selected:
            fresh_by_fam[classify_family(r)].append(r)

    # 1. Satisfy every family floor using replay rows FIRST, then bounded <=3x upsampling
    for fam, fl in sorted(family_floors.items()):
        need = int(math.ceil(eff_target * fl))
        have = fam_counts[fam]
        if have >= need:
            continue
        deficit = need - have
        avail_rep = rep_by_fam.get(fam, [])
        take_unique = min(deficit, len(avail_rep))
        for k in range(take_unique):
            selected.append(avail_rep[k])
            fam_counts[fam] += 1
        used_rep_idx[fam] = take_unique
        deficit -= take_unique

        if deficit > 0:
            uni = list(avail_rep) + list(fresh_by_fam.get(fam, []))
            if not uni:
                shortfalls.append(f"{fam}:{fam_counts[fam]}/{need}(empty)")
                continue
            max_extra = int(math.floor(len(uni) * (max_up - 1.0)))
            take_up = min(deficit, max_extra)
            for k in range(take_up):
                cp = dict(uni[k % len(uni)])
                cp["_upsample_copy"] = (k // len(uni)) + 1
                selected.append(cp)
                fam_counts[fam] += 1
                upsampled += 1
            if take_up < deficit:
                shortfalls.append(f"{fam}:{fam_counts[fam]}/{need}(cap_{max_up:.1f}x)")

    # 2. Fill remaining budget up to eff_target with unused replay rows
    leftover_rep: List[Dict[str, Any]] = []
    for fam, items in sorted(rep_by_fam.items()):
        leftover_rep.extend(items[used_rep_idx.get(fam, 0) :])
    rng.shuffle(leftover_rep)
    rem = max(0, eff_target - len(selected))
    if rem > 0 and leftover_rep:
        take = min(rem, len(leftover_rep))
        selected.extend(leftover_rep[:take])
        for r in leftover_rep[:take]:
            fam_counts[classify_family(r)] += 1

    # 3. Shuffle final order deterministically and validate against ACTUAL len(selected)
    rng.shuffle(selected)
    total = max(1, len(selected))
    rep_count = sum(1 for r in selected if r.get("is_replay"))
    fresh_count = len(selected) - rep_count
    rep_share = round(rep_count / total, 6)
    floors_met = {fam: (fam_counts[fam] / total + 1e-9 >= fl) for fam, fl in sorted(family_floors.items())}
    floors_met["replay"] = (rep_share + 1e-9 >= replay_floor)
    for fam, fl in sorted(family_floors.items()):
        if not floors_met[fam]:
            shortfalls.append(f"{fam}:{fam_counts[fam]}/{total}({fam_counts[fam]/total:.4f}<{fl:.4f})")
    if not floors_met["replay"]:
        shortfalls.append(f"replay:{rep_share:.4f}<{replay_floor:.4f}")
    if shortfalls:
        raise RuntimeError(f"fresh_first_balance failed: {shortfalls}")

    return {
        "records": selected,
        "report": {
            "schema_version": "omega_v9_3_fresh_first_balance_v2",
            "ok": True,
            "seed": seed,
            "output_count": len(selected),
            "fresh_kept": fresh_count,
            "fresh_share": round(fresh_count / total, 6),
            "replay_count": rep_count,
            "replay_share": rep_share,
            "upsampled_count": upsampled,
            "family_counts": dict(sorted(fam_counts.items())),
            "family_shares": {k: round(v / total, 6) for k, v in sorted(fam_counts.items())},
            "floors_met": floors_met,
            "shortfalls": [],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Build & audit unified M2X OMEGA v9.3 Colab Ultra mix.")
    ap.add_argument("--out-dir", type=Path, default=OUT_MIX)
    ap.add_argument("--target-sft", type=int, default=19000)
    ap.add_argument("--target-dpo", type=int, default=14500)
    ap.add_argument("--replay-floor-sft", type=float, default=0.33)
    ap.add_argument("--replay-floor-dpo", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--dry-balance-only", action="store_true")
    args = ap.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. SFT fresh + replay + targeted F11/F12/F13/F08 top-up from curated_sft.jsonl
    sft_seen: set = set()
    sft_fresh: List[Dict[str, Any]] = []
    sft_src_stats: Dict[str, Dict[str, int]] = {}
    for tag, p in FRESH_SFT_SOURCES:
        if not p.is_file():
            raise FileNotFoundError(f"Missing SFT source: {p}")
        kept, st = _tag_dedup(_load_jsonl(p), tag=tag, is_replay=False, seen_sigs=sft_seen, sig_fn=_sft_sig)
        sft_fresh.extend(kept)
        sft_src_stats[tag] = st

    # Greedy 93/93 DSL set-cover BEFORE adding replay sigs to sft_seen!
    # (Otherwise every row of REPLAY_SFT_POOL would already be in sft_seen and skipped!)
    sc_seen = set(sft_seen)
    sc_rows, sc_still_missing = _collect_set_cover_rows(
        sft_fresh, [REPLAY_SFT_POOL, CURATED_SFT_TOPUP], sc_seen
    )
    if sc_still_missing:
        print(f"[mix-warn] Set-cover still missing DSL symbols: {sc_still_missing}")
    sc_sigs = {_sft_sig(r) for r in sc_rows}
    sft_seen.update(sc_sigs)
    sft_fresh.extend(sc_rows)

    sft_replay, st_rep = _tag_dedup(
        _load_jsonl(REPLAY_SFT_POOL), tag="w1_w3_replay", is_replay=True, seen_sigs=sft_seen, sig_fn=_sft_sig
    )
    sft_src_stats["w1_w3_replay"] = st_rep

    topup_caps = {"F11": 2000, "F12": 1000, "F13": 2000, "F08": 1000, "F09": 600}
    topup_got: Counter[str] = Counter()
    topup_rows: List[Dict[str, Any]] = []
    if CURATED_SFT_TOPUP.is_file():
        with CURATED_SFT_TOPUP.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                if all(topup_got[k] >= v for k, v in topup_caps.items()):
                    break
                r = json.loads(line)
                fam = classify_family(r)
                if fam in topup_caps and topup_got[fam] < topup_caps[fam]:
                    sig = _sft_sig(r)
                    if sig in sft_seen:
                        continue
                    sft_seen.add(sig)
                    obj = dict(r)
                    obj["is_replay"] = True
                    obj["mix_tag"] = f"curated_topup_{fam}"
                    obj["family"] = fam
                    topup_rows.append(obj)
                    topup_got[fam] += 1
    sft_replay.extend(topup_rows)
    sft_src_stats["curated_topup"] = {"kept": len(topup_rows), "by_fam": dict(topup_got), "dsl93_set_cover": len(sc_rows), "dsl_still_missing": sc_still_missing}

    sft_bal_res = fresh_first_balance(
        sft_fresh,
        sft_replay,
        target_total=args.target_sft,
        family_floors=DEFAULT_FAMILY_FLOORS,
        replay_floor=args.replay_floor_sft,
        max_upsample_factor=3.0,
        seed=args.seed,
    )
    sft_balanced = sft_bal_res["records"]

    # 2. DPO/ORPO fresh + P7 twins + meta_orpo replay
    dpo_seen: set = set()
    dpo_fresh: List[Dict[str, Any]] = []
    dpo_src_stats: Dict[str, Dict[str, int]] = {}
    for tag, p in FRESH_DPO_SOURCES:
        if not p.is_file():
            raise FileNotFoundError(f"Missing DPO source: {p}")
        kept, st = _tag_dedup(_load_jsonl(p), tag=tag, is_replay=False, seen_sigs=dpo_seen, sig_fn=_dpo_sig)
        dpo_fresh.extend(kept)
        dpo_src_stats[tag] = st

    meta_rows = _load_jsonl(META_ORPO_POOL)
    p7_twins_raw: List[Dict[str, Any]] = []
    meta_hist_raw: List[Dict[str, Any]] = []
    for r in meta_rows:
        src = str(r.get("source") or "").lower()
        if src == "omega_v9_3_cf_twins" or "v9_3" in src or r.get("is_cf_twin"):
            p7_twins_raw.append(r)
        else:
            meta_hist_raw.append(r)

    twins_kept, st_tw = _tag_dedup(p7_twins_raw, tag="v9_3_p7_cf_twins", is_replay=False, seen_sigs=dpo_seen, sig_fn=_dpo_sig)
    dpo_fresh.extend(twins_kept)
    dpo_src_stats["v9_3_p7_cf_twins"] = st_tw

    dpo_replay, st_dr = _tag_dedup(meta_hist_raw, tag="meta_orpo_replay", is_replay=True, seen_sigs=dpo_seen, sig_fn=_dpo_sig)
    dpo_src_stats["meta_orpo_replay"] = st_dr

    dpo_bal_res = fresh_first_balance(
        dpo_fresh,
        dpo_replay,
        target_total=args.target_dpo,
        family_floors=DEFAULT_FAMILY_FLOORS,
        replay_floor=args.replay_floor_dpo,
        max_upsample_factor=3.0,
        seed=args.seed + 1,
    )
    dpo_balanced = dpo_bal_res["records"]

    # 3. Val, Anchor, RL bank (320 real-Rust: v9.3 200 CF + v9.2 120)
    val_seen: set = set()
    val_rows, st_val = _tag_dedup(_load_jsonl(VAL_SRC), tag="val", is_replay=True, seen_sigs=val_seen, sig_fn=_sft_sig)
    anc_seen: set = set()
    anc_rows, st_anc = _tag_dedup(_load_jsonl(ANCHOR_SRC), tag="anchor", is_replay=True, seen_sigs=anc_seen, sig_fn=_sft_sig)

    rl_seeds: set = set()
    rl_ids: set = set()
    rl_rows: List[Dict[str, Any]] = []
    rl_dups = 0
    for tag, p in (("v9_3_p8", RL_V93_SRC), ("v9_2_p8", RL_V92_SRC)):
        for r in _load_jsonl(p):
            sid = str(r.get("scenario_id") or "")
            sd = int(r.get("seed", -1))
            if sid in rl_ids or sd in rl_seeds:
                rl_dups += 1
                continue
            rl_ids.add(sid)
            rl_seeds.add(sd)
            obj = dict(r)
            obj["bank_tag"] = tag
            rl_rows.append(obj)

    # 4. Write Colab-ready mix files + imatrix
    paths = {
        "sft_raw": out_dir / "v9_3_sft_raw.jsonl",
        "sft_replay": out_dir / "v9_3_replay_sft.jsonl",
        "sft_balanced": out_dir / "v9_3_sft_balanced.jsonl",
        "dpo_raw": out_dir / "v9_3_dpo_raw.jsonl",
        "dpo_replay": out_dir / "v9_3_replay_dpo.jsonl",
        "dpo_balanced": out_dir / "v9_3_dpo_balanced.jsonl",
        "val": out_dir / "v9_sft_val.jsonl",
        "anchor": out_dir / "v9_anchor.jsonl",
        "rl_bank": out_dir / "v9_3_rl_bank.jsonl",
        "imatrix": out_dir / "imatrix_calibration_v9_512.txt",
    }
    _write_jsonl(paths["sft_raw"], sft_fresh)
    _write_jsonl(paths["sft_replay"], sft_replay)
    _write_jsonl(paths["sft_balanced"], sft_balanced)
    _write_jsonl(paths["dpo_raw"], dpo_fresh)
    _write_jsonl(paths["dpo_replay"], dpo_replay)
    _write_jsonl(paths["dpo_balanced"], dpo_balanced)
    _write_jsonl(paths["val"], val_rows)
    _write_jsonl(paths["anchor"], anc_rows)
    _write_jsonl(paths["rl_bank"], rl_rows)
    shutil.copy2(IMATRIX_SRC, paths["imatrix"])

    print(f"[mix] Wrote SFT={len(sft_balanced)} DPO={len(dpo_balanced)} val={len(val_rows)} anchor={len(anc_rows)} RL={len(rl_rows)}.")
    if args.dry_balance_only:
        cov = check_dsl_coverage(list(sft_balanced) + list(dpo_fresh) + list(rl_rows))
        fs = check_family_floors(sft_balanced)
        fd = check_family_floors(dpo_balanced)
        print(json.dumps({"sft_ok": fs["ok"], "sft_rep": fs["replay_share"], "sft_viol": fs["violations"], "dpo_ok": fd["ok"], "dpo_rep": fd["replay_share"], "dpo_viol": fd["violations"], "dsl": f"{cov['covered']}/{cov['total']}", "missing": cov["missing_symbols"], "set_cover_added": len(sc_rows)}, indent=2))
        return 0 if (fs["ok"] and fd["ok"] and cov["ok"]) else 1
    print(f"[mix] Running {args.workers}-proc full decontam...")

    # 5. Full parallel MinHash/LSH decontamination + gate checks on ALL emitted splits!
    imat_chunks = [
        {"id": f"imatrix_{i}", "text": c}
        for i, c in enumerate(paths["imatrix"].read_text(encoding="utf-8", errors="replace").split("\n\n"))
        if c.strip()
    ]
    decontam = parallel_decontam_check(
        [
            ("sft_balanced", sft_balanced),
            ("dpo_balanced", dpo_balanced),
            ("val", val_rows),
            ("anchor", anc_rows),
            ("rl_bank", rl_rows),
            ("imatrix", imat_chunks),
        ],
        workers=args.workers,
    )
    floors_sft = check_family_floors(sft_balanced)
    floors_dpo = check_family_floors(dpo_balanced)
    # Note: upsampled DPO duplicates from balance_records are intentional within <=3x cap; check raw uniqueness separately!
    shortcuts_raw = check_dpo_shortcuts(dpo_fresh + dpo_replay)
    shortcuts_bal = check_dpo_shortcuts(dpo_balanced)
    coverage = check_dsl_coverage(list(sft_balanced) + list(dpo_fresh) + list(rl_rows))

    gate_passed = bool(
        decontam["ok"]
        and floors_sft["ok"]
        and floors_dpo["ok"]
        and shortcuts_raw["ok"]
        and (0.40 <= shortcuts_bal["c_longer_frac"] <= 0.60)
        and (shortcuts_bal["think_parity_gap"] <= 0.15)
        and coverage["ok"]
    )
    collect_score_progression(out_dir=out_dir)

    gate_report = {
        "gate_passed": gate_passed,
        "decontamination": decontam,
        "sft_family_floors": floors_sft,
        "dpo_family_floors": floors_dpo,
        "dpo_shortcuts_raw": shortcuts_raw,
        "dpo_shortcuts_balanced": shortcuts_bal,
        "dsl_coverage": coverage,
    }
    (out_dir / "pretrain_gate_report.json").write_text(json.dumps(gate_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "schema": "m2x_omega_v9_3_mix_manifest_v2",
        "bench_omega_v5_indexed": decontam["bench_omega_v5_indexed"],
        "reserved_player_names_count": decontam["reserved_player_names_count"],
        "sft": {
            "fresh_count": len(sft_fresh),
            "replay_pool_count": len(sft_replay),
            "balanced_count": len(sft_balanced),
            "sources": sft_src_stats,
            "balancer_report": sft_bal_res["report"],
        },
        "dpo": {
            "fresh_count": len(dpo_fresh),
            "replay_pool_count": len(dpo_replay),
            "balanced_count": len(dpo_balanced),
            "sources": dpo_src_stats,
            "balancer_report": dpo_bal_res["report"],
        },
        "val": st_val,
        "anchor": st_anc,
        "rl_bank": {"count": len(rl_rows), "dups_dropped": rl_dups, "by_tag": dict(Counter(r["bank_tag"] for r in rl_rows))},
        "imatrix": {"path": str(paths["imatrix"]), "bytes": paths["imatrix"].stat().st_size, "chunks": len(imat_chunks)},
        "gate_passed": gate_passed,
        "gate_summary": {
            "decontam_leaks": decontam["total_leaks"],
            "unique_records_checked": decontam["unique_records_checked"],
            "sft_floors_ok": floors_sft["ok"],
            "sft_replay_share": floors_sft["replay_share"],
            "dpo_floors_ok": floors_dpo["ok"],
            "dpo_replay_share": floors_dpo["replay_share"],
            "dpo_raw_exact_dups": shortcuts_raw["exact_duplicates"],
            "dpo_bal_c_longer_frac": shortcuts_bal["c_longer_frac"],
            "dpo_bal_think_gap": shortcuts_bal["think_parity_gap"],
            "dpo_bal_upsampled_copies": shortcuts_bal["exact_duplicates"],
            "dsl_covered": f"{coverage['covered']}/{coverage['total']}",
            "dsl_missing": coverage["missing_symbols"],
        },
    }
    (out_dir / "v9_3_mix_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest["gate_summary"], indent=2, ensure_ascii=False))
    print(f"[mix] DONE gate_passed={gate_passed}")
    return 0 if gate_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
