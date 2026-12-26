#!/usr/bin/env python3
"""M2X OMEGA v9.2 — Stratified SFT/DPO Replay & Family-Quota Mix Balancer.

Prevents accidental starvation of critical families (e.g., `sft_v9_w3` overfitting
dropped `F07_tactical_combat` 52.8% -> 13.9%!). Enforces BOTH:
  1. Hard per-family floor quotas:
       F07 >= 10%, F11 >= 8%, F12 >= 8%, F13 >= 12%,
       F04 >= 10%, F01 >= 8%, F08 >= 8%, F09 >= 8%
     (sum = 72%, leaving 28% for F02/F03/F05/F06/F10/general).
  2. Orthogonal replay floor quota:
       replay >= 30% (swapping matching-family replay rows first so NO family
       floor is ever broken!).
  3. Bounded deterministic upsampling (`max_upsample_factor <= 3.0`) so rare
     families are never blindly repeated 20x.

Pure Python 3.12 stdlib only (zero torch/numpy dependency).

CLI:
  sim/.venv/Scripts/python.exe omega_v7/v9_2_replay_balancer.py \
    --input data/omega_v9_2/raw_sft.jsonl \
    --replay data/omega_v7/curated/curated_sft.jsonl \
    --out data/omega_v9_2/sft_balanced.jsonl \
    --out-report data/omega_v9_2/sft_balance_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_FAMILY_FLOORS: Dict[str, float] = {
    "F07": 0.10,  # tactical combat (dropped 52.8 -> 13.9% in sft_v9_w3!)
    "F11": 0.08,  # curiosity & autonomy
    "F12": 0.08,  # compound extreme
    "F13": 0.12,  # executor friction & recovery
    "F04": 0.10,  # forest build / blueprints
    "F01": 0.08,  # death memory & regather
    "F08": 0.08,  # long horizon & compaction
    "F09": 0.08,  # multiplayer coop & anti-spoof
}

DEFAULT_REPLAY_FLOOR: float = 0.30
DEFAULT_MAX_UPSAMPLE_FACTOR: float = 3.0
KNOWN_FAMILIES: Tuple[str, ...] = tuple(f"F{i:02d}" for i in range(1, 14)) + ("general",)

_FAMILY_CODE_RE = re.compile(r"\b(F(?:0[1-9]|1[0-3]))\b", re.IGNORECASE)

_FAMILY_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("F13", ("friction", "executor_friction", "server_refused", "no_path", "unreachable", "missing_items", "tool_too_weak", "interrupted", "recovery")),
    ("F12", ("compound", "extreme", "multi_obj", "compound_extreme")),
    ("F11", ("curiosity", "autonomy", "explore", "self_init", "bored", "discover")),
    ("F07", ("combat", "tactical", "creeper", "zombie", "skeleton", "spider", "mob_fight", "attack", "flee", "shield", "sword", "low_hp", "low-hp", "hp_crit", "twin_hp", "hurt", "hostile")),
    ("F09", ("coop", "multiplayer", "antispoof", "spoof", "stranger", "double_give", "give ", "share", "ally", "trade")),
    ("F01", ("death", "died", "post_death", "respawn", "regather", "lost_drop", "grave", "vie_")),
    ("F04", ("forest_build", "blueprint", "build ", "cabin", "shelter", "house", "roof", "wall", "timber", "planks")),
    ("F08", ("compact", "horizon", "long_horizon", "resume", "mem>", "project", "phase", "checkpoint")),
    ("F05", ("loop", "repair", "repeat", "sterile", "pivot", "craft_before_place", "retry")),
    ("F06", ("arith", "logistics", "reserve", "overgive", "count", "smelt", "furnace", "quota", "inventory_and_gear")),
    ("F03", ("tool_econ", "tool_upgrade", "pickaxe", "wooden_pick", "stone_pick", "iron_pick", "table_reuse", "redundant_craft")),
    ("F02", ("night", "dark", "torch", "sleep", "bed", "shelter_night")),
    ("F10", ("persona", "empathy", "maax", "cliche", "mood", "emotion", "comfort", "joke")),
)

_REPLAY_TAGS: Tuple[str, ...] = (
    "replay",
    "curated_sft",
    "curated_dpo",
    "anchor",
    "omega_v7",
    "v81_targeted",
    "v82_targeted",
)


class QuotaViolationError(ValueError):
    """Raised when `strict=True` and a hard family or replay quota cannot be met."""


def _extract_record_text(rec: Mapping[str, Any]) -> str:
    parts: List[str] = []
    for k in ("family", "benchmark_family", "dpo_family", "category", "source", "defect_kind", "task", "id"):
        v = rec.get(k)
        if v is not None:
            parts.append(str(v))
    for k in ("prompt", "text", "chosen", "completion"):
        v = rec.get(k)
        if v is not None:
            parts.append(str(v)[:600])
    if isinstance(rec.get("stream"), list):
        parts.extend(str(x) for x in rec["stream"][:12])
    return " ".join(parts)


_OBS_BOILERPLATE_RE = re.compile(r"body\s+hp\s+\d+/\d+|food\s+\d+/\d+", re.IGNORECASE)


def classify_family(rec: Mapping[str, Any]) -> str:
    """Deterministically map an SFT/DPO record to `F01..F13` or `'general'`."""
    for key in ("benchmark_family", "family", "dpo_family", "category", "source"):
        val = str(rec.get(key) or "").strip()
        if not val:
            continue
        m = _FAMILY_CODE_RE.search(val)
        if m:
            return m.group(1).upper()

    meta_blob = " ".join(
        str(rec.get(k) or "") for k in ("benchmark_family", "family", "dpo_family", "category", "source", "defect_kind", "id")
    ).lower()
    for fam, kws in _FAMILY_KEYWORDS:
        if any(kw in meta_blob for kw in kws):
            return fam

    full_low = _OBS_BOILERPLATE_RE.sub("", _extract_record_text(rec)).lower()
    m = _FAMILY_CODE_RE.search(full_low)
    if m:
        return m.group(1).upper()
    for fam, kws in _FAMILY_KEYWORDS:
        if any(kw in full_low for kw in kws):
            return fam
    return "general"


def is_replay_record(rec: Mapping[str, Any]) -> bool:
    """Return True if a record is marked as replay/anchor/curated baseline data."""
    if "is_replay" in rec:
        return bool(rec["is_replay"])
    if "replay" in rec and isinstance(rec["replay"], bool):
        return bool(rec["replay"])
    src = " ".join(str(rec.get(k) or "") for k in ("source", "origin", "split", "tier", "id")).lower()
    return any(tag in src for tag in _REPLAY_TAGS)


def _record_uid(rec: Mapping[str, Any], idx: int) -> str:
    rid = rec.get("id")
    if rid is not None and str(rid).strip():
        return str(rid).strip()
    raw = json.dumps(
        {k: rec.get(k) for k in ("prompt", "chosen", "text", "stream") if k in rec},
        sort_keys=True,
        ensure_ascii=False,
    )
    return f"h_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}_{idx}"


def validate_floors(family_floors: Mapping[str, float], replay_floor: float) -> Tuple[Dict[str, float], float]:
    clean: Dict[str, float] = {}
    for k, v in family_floors.items():
        fk = str(k).strip().upper()
        if fk == "GENERAL":
            fk = "general"
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            raise ValueError(f"Invalid floor for {k!r}: {v!r} (expected 0.0..1.0)")
        if fv > 0.0:
            clean[fk] = fv
    total_f = sum(clean.values())
    if total_f > 1.0 + 1e-9:
        raise ValueError(f"Sum of family floors ({total_f:.4f}) exceeds 1.0: {clean}")
    rf = float(replay_floor)
    if not math.isfinite(rf) or rf < 0.0 or rf > 1.0:
        raise ValueError(f"Invalid replay_floor: {replay_floor!r} (expected 0.0..1.0)")
    return clean, rf


def balance_records(
    records: Sequence[Dict[str, Any]],
    *,
    replay_records: Optional[Sequence[Dict[str, Any]]] = None,
    target_total: Optional[int] = None,
    family_floors: Optional[Mapping[str, float]] = None,
    replay_floor: float = DEFAULT_REPLAY_FLOOR,
    max_upsample_factor: float = DEFAULT_MAX_UPSAMPLE_FACTOR,
    seed: int = 20260902,
    strict: bool = True,
) -> Dict[str, Any]:
    """Stratified SFT/DPO mix balancer enforcing hard family + orthogonal replay floors.

    Returns `{"records": [...], "report": {...}}`.
    When `strict=True`, raises `QuotaViolationError` if ANY floor cannot be satisfied
    within `max_upsample_factor`.
    """
    floors, rf = validate_floors(
        DEFAULT_FAMILY_FLOORS if family_floors is None else family_floors,
        replay_floor,
    )
    max_up = max(1.0, float(max_upsample_factor))
    rng = random.Random(int(seed))

    # Build tagged unified pool preserving explicit replay flag
    pool: List[Tuple[str, str, bool, Dict[str, Any]]] = []
    seen_ids: set = set()
    for i, r in enumerate(records):
        uid = _record_uid(r, i)
        if uid in seen_ids:
            continue
        seen_ids.add(uid)
        fam = classify_family(r)
        rep = is_replay_record(r)
        pool.append((uid, fam, rep, dict(r)))
    if replay_records:
        off = len(records)
        for j, r in enumerate(replay_records):
            uid = _record_uid(r, off + j)
            if uid in seen_ids:
                continue
            seen_ids.add(uid)
            fam = classify_family(r)
            rec_copy = dict(r)
            rec_copy["is_replay"] = True
            pool.append((uid, fam, True, rec_copy))

    if not pool:
        if strict and (floors or rf > 0.0):
            raise QuotaViolationError("Empty input pool cannot satisfy non-zero quotas")
        return {
            "records": [],
            "report": {
                "schema_version": "omega_v9_2_replay_balance_v1",
                "ok": not (floors or rf > 0.0),
                "input_count": 0,
                "output_count": 0,
                "family_counts": {},
                "family_shares": {},
                "replay_count": 0,
                "replay_share": 0.0,
                "floors_met": {},
                "shortfalls": ["empty_pool"] if (floors or rf > 0.0) else [],
                "upsampled_count": 0,
            },
        }

    # Group pool by family
    by_fam: Dict[str, List[Tuple[str, str, bool, Dict[str, Any]]]] = defaultdict(list)
    for item in pool:
        by_fam[item[1]].append(item)
    for fam in by_fam:
        rng.shuffle(by_fam[fam])

    eff_target = int(target_total) if (target_total is not None and int(target_total) > 0) else len(pool)
    selected: List[Tuple[str, str, bool, Dict[str, Any]]] = []
    shortfalls: List[str] = []
    upsampled_count = 0
    selected_uids_counts: Counter = Counter()

    def _cap_for_fam(fam_items: Sequence[Any]) -> int:
        if not fam_items:
            return 0
        return max(len(fam_items), int(math.floor(len(fam_items) * max_up)))

    # 1. Allocate hard family floors (prioritizing replay rows inside each family when replay_floor > 0)
    fam_floor_targets: Dict[str, int] = {
        fam: int(math.ceil(eff_target * fl)) for fam, fl in floors.items()
    }
    fam_used_idx: Dict[str, int] = defaultdict(int)

    for fam in sorted(fam_floor_targets.keys()):
        need = fam_floor_targets[fam]
        avail = by_fam.get(fam, [])
        if not avail:
            shortfalls.append(f"{fam}:0/{need}(missing_in_pool)")
            continue
        # Order replay rows first inside family pool so replay quota gets satisfied cleanly
        fam_ordered = [x for x in avail if x[2]] + [x for x in avail if not x[2]]
        by_fam[fam] = fam_ordered
        cap = _cap_for_fam(fam_ordered)
        take = min(need, cap)
        if take < need:
            shortfalls.append(f"{fam}:{take}/{need}(capped_at_{max_up:.1f}x)")
        for k in range(take):
            uid, f, rep, rec = fam_ordered[k % len(fam_ordered)]
            copy_idx = k // len(fam_ordered)
            if copy_idx > 0:
                rec = dict(rec)
                rec["_upsample_copy"] = copy_idx
                upsampled_count += 1
            selected.append((uid, f, rep, rec))
            selected_uids_counts[uid] += 1
        fam_used_idx[fam] = take

    # 2. Fill remaining budget up to eff_target without breaking diversity
    rem_budget = max(0, eff_target - len(selected))
    if rem_budget > 0:
        leftover: List[Tuple[str, str, bool, Dict[str, Any]]] = []
        for fam, items in sorted(by_fam.items()):
            start_i = fam_used_idx.get(fam, 0)
            if start_i < len(items):
                leftover.extend(items[start_i:])
        # Prioritize replay items if we are currently below replay floor
        cur_replay = sum(1 for x in selected if x[2])
        need_replay_now = max(0, int(math.ceil(eff_target * rf)) - cur_replay)
        rep_left = [x for x in leftover if x[2]]
        non_left = [x for x in leftover if not x[2]]
        rng.shuffle(rep_left)
        rng.shuffle(non_left)
        chosen_rep = rep_left[: min(rem_budget, need_replay_now)]
        selected.extend(chosen_rep)
        rem_budget -= len(chosen_rep)
        if rem_budget > 0:
            rest = rep_left[len(chosen_rep) :] + non_left
            rng.shuffle(rest)
            take_rest = rest[:rem_budget]
            selected.extend(take_rest)
            rem_budget -= len(take_rest)

    # Track how many items of each family are strictly required for family floors
    eff_n_preview = max(1, len(selected))
    fam_counts_cur: Counter = Counter(x[1] for x in selected)
    rep_count_cur = sum(1 for x in selected if x[2])
    need_rep_total = int(math.ceil(eff_n_preview * rf))

    # 3. Enforce orthogonal replay floor >= replay_floor WITHOUT breaking any family floor!
    if rep_count_cur < need_rep_total:
        # Build unused replay reserve grouped by family (and overall), honoring max_upsample_factor
        unused_rep_by_fam: Dict[str, List[Tuple[str, str, bool, Dict[str, Any]]]] = defaultdict(list)
        all_rep_items = [x for x in pool if x[2]]
        for x in all_rep_items:
            if selected_uids_counts[x[0]] < max(1, int(math.floor(max_up))):
                unused_rep_by_fam[x[1]].append(x)

        def _can_drop(idx: int) -> bool:
            _, f, rep, _ = selected[idx]
            if rep:
                return False
            fl = floors.get(f, 0.0)
            if fl <= 0.0:
                return True
            min_keep = int(math.ceil(eff_n_preview * fl))
            return fam_counts_cur[f] - 1 >= min_keep

        # Pass A: swap non-replay surplus rows with matching-family replay rows (preserves family mix 100%)
        drop_candidates = [i for i in range(len(selected)) if not selected[i][2]]
        rng.shuffle(drop_candidates)
        for idx in drop_candidates:
            if rep_count_cur >= need_rep_total:
                break
            _, f, _, _ = selected[idx]
            cands = unused_rep_by_fam.get(f, [])
            if cands:
                rep_item = cands.pop()
                uid, rf_fam, _, r_rec = rep_item
                if selected_uids_counts[uid] > 0:
                    r_rec = dict(r_rec)
                    r_rec["_upsample_copy"] = selected_uids_counts[uid]
                    upsampled_count += 1
                selected[idx] = (uid, rf_fam, True, r_rec)
                selected_uids_counts[uid] += 1
                rep_count_cur += 1

        # Pass B: swap droppable surplus non-floor rows with ANY replay row (bounded by max_upsample_factor)
        if rep_count_cur < need_rep_total:
            any_rep_pool = [x for fam_l in unused_rep_by_fam.values() for x in fam_l]
            rng.shuffle(any_rep_pool)
            # Track per-item upsample budget
            rep_cursor = 0
            for idx in drop_candidates:
                if rep_count_cur >= need_rep_total:
                    break
                if not _can_drop(idx):
                    continue
                if not any_rep_pool:
                    break
                # Find next replay item under max_upsample_factor
                picked = None
                tries = 0
                while tries < len(any_rep_pool):
                    cand = any_rep_pool[rep_cursor % len(any_rep_pool)]
                    rep_cursor += 1
                    tries += 1
                    if selected_uids_counts[cand[0]] < max(1, int(math.floor(max_up))):
                        picked = cand
                        break
                if picked is None:
                    break
                _, old_f, _, _ = selected[idx]
                uid, new_f, _, r_rec = picked
                if selected_uids_counts[uid] > 0:
                    r_rec = dict(r_rec)
                    r_rec["_upsample_copy"] = selected_uids_counts[uid]
                    upsampled_count += 1
                selected[idx] = (uid, new_f, True, r_rec)
                selected_uids_counts[uid] += 1
                fam_counts_cur[old_f] -= 1
                fam_counts_cur[new_f] += 1
                rep_count_cur += 1

    # Shuffle final output deterministically
    rng.shuffle(selected)
    out_records = [x[3] for x in selected]
    out_n = len(out_records)
    fam_counts = dict(sorted(Counter(x[1] for x in selected).items()))
    fam_shares = {k: round(v / float(max(1, out_n)), 6) for k, v in fam_counts.items()}
    rep_count = sum(1 for x in selected if x[2])
    rep_share = round(rep_count / float(max(1, out_n)), 6)

    floors_met: Dict[str, bool] = {}
    for fam, fl in sorted(floors.items()):
        actual = fam_counts.get(fam, 0) / float(max(1, out_n))
        ok_f = actual + 1e-9 >= fl
        floors_met[fam] = ok_f
        if not ok_f and not any(s.startswith(f"{fam}:") for s in shortfalls):
            shortfalls.append(f"{fam}:{actual:.4f}<{fl:.4f}")
    rep_ok = (rep_count / float(max(1, out_n))) + 1e-9 >= rf
    floors_met["replay"] = rep_ok
    if not rep_ok:
        shortfalls.append(f"replay:{rep_share:.4f}<{rf:.4f}")

    all_ok = all(floors_met.values()) and not shortfalls
    report: Dict[str, Any] = {
        "schema_version": "omega_v9_2_replay_balance_v1",
        "ok": all_ok,
        "seed": int(seed),
        "input_count": len(pool),
        "output_count": out_n,
        "target_total": eff_target,
        "max_upsample_factor": max_up,
        "upsampled_count": upsampled_count,
        "family_floors": dict(sorted(floors.items())),
        "replay_floor": rf,
        "family_counts": fam_counts,
        "family_shares": fam_shares,
        "replay_count": rep_count,
        "replay_share": rep_share,
        "floors_met": floors_met,
        "shortfalls": shortfalls,
    }
    if strict and not all_ok:
        raise QuotaViolationError(f"Stratified quota check FAILED: shortfalls={shortfalls}")
    return {"records": out_records, "report": report}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9.2 Stratified SFT/DPO Replay & Family Balancer")
    ap.add_argument("--input", required=True, help="Primary SFT/DPO JSONL path")
    ap.add_argument("--replay", default="", help="Optional curated replay JSONL path")
    ap.add_argument("--out", required=True, help="Output balanced JSONL path")
    ap.add_argument("--out-report", default="", help="Optional audit JSON report path")
    ap.add_argument("--target-total", type=int, default=0, help="Desired output row count (0=input pool size)")
    ap.add_argument("--replay-floor", type=float, default=DEFAULT_REPLAY_FLOOR, help="Hard minimum replay fraction (default: 0.30)")
    ap.add_argument("--max-upsample", type=float, default=DEFAULT_MAX_UPSAMPLE_FACTOR, help="Max repeat factor per rare item (default: 3.0)")
    ap.add_argument("--seed", type=int, default=20260902)
    ap.add_argument("--no-strict", action="store_true", help="Emit report even if a floor has a shortfall")
    args = ap.parse_args(argv)

    primary = _load_jsonl(Path(args.input))
    replay = _load_jsonl(Path(args.replay)) if args.replay else None
    res = balance_records(
        primary,
        replay_records=replay,
        target_total=(args.target_total if args.target_total > 0 else None),
        replay_floor=float(args.replay_floor),
        max_upsample_factor=float(args.max_upsample),
        seed=int(args.seed),
        strict=(not args.no_strict),
    )
    _write_jsonl(Path(args.out), res["records"])
    if args.out_report:
        rp = Path(args.out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(res["report"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res["report"], indent=2, ensure_ascii=False))
    return 0 if res["report"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
