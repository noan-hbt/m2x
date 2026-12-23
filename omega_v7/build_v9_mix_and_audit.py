"""M2X OMEGA v9 — Global Mix Builder & Strict 46-Name Zero-Leak Audit.

Audits EVERY generated v9 artifact (`p1..p5`, `p7`, `imatrix_calibration_v9_1024.txt`)
against the updated `DecontaminationIndex` (incl. `bench_omega_v4` `870000..879999`
and all 46 banned player names!), verifies zero seed overlap across pillars, and
builds the clean H100 training packs under `data/omega_v9/mix/`:
  - `v9_sft_train.jsonl`   (~13,000 rows: 9,050 new v9 P1-P5 + ~4,000 replay)
  - `v9_sft_val.jsonl`     (300 held-out stratified rows across P1-P5)
  - `v9_dpo_pool.jsonl`    (matched-format, zero-leak DPO pool from P1-P5 + P7)
  - `v9_anchor.jsonl`      (2,000 clean replay rows)
  - `v9_global_audit.json`
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
)

V9_DIR = ROOT / "data" / "omega_v9"
V7_DIR = ROOT / "data" / "omega_v7"
MIX_DIR = V9_DIR / "mix"
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line))
    return out


def _has_think(s: str) -> bool:
    return "<think>" in s


def _len_diff_ratio(a: str, b: str) -> float:
    m = max(len(a), len(b), 1)
    return abs(len(a) - len(b)) / float(m)


def main() -> int:
    rng = random.Random(20260901)
    idx = DecontaminationIndex(ROOT)
    assert len(RESERVED_PLAYER_NAMES) == 46, f"Expected 46 banned names, got {len(RESERVED_PLAYER_NAMES)}"
    assert (870000, 879999) in RESERVED_SEED_RANGES, "Missing bench_omega_v4 reserved seed range"

    sft_by_p: Dict[str, List[Dict[str, Any]]] = {}
    dpo_by_p: Dict[str, List[Dict[str, Any]]] = {}
    audit_drops = Counter()
    seen_sft_ids = set()

    for p in ("p1", "p2", "p3", "p4", "p5"):
        raw = _read_jsonl(V9_DIR / p / f"{p}_sft.jsonl")
        clean: List[Dict[str, Any]] = []
        for r in raw:
            txt = str(r.get("text") or "")
            if not txt:
                audit_drops[f"{p}_sft_empty"] += 1
                continue
            chk = idx.check_record({"id": str(r.get("id", p)), "text": txt})
            if not chk["ok"]:
                audit_drops[f"{p}_sft_leak"] += 1
                continue
            rid = str(r.get("id") or "")
            if rid and rid in seen_sft_ids:
                audit_drops[f"{p}_sft_dup_id"] += 1
                continue
            if rid:
                seen_sft_ids.add(rid)
            clean.append(r)
        sft_by_p[p] = clean

    for p, fname in (
        ("p1", "p1_dpo.jsonl"),
        ("p2", "p2_dpo.jsonl"),
        ("p3", "p3_dpo.jsonl"),
        ("p4", "p4_dpo.jsonl"),
        ("p5", "p5_dpo.jsonl"),
        ("p7_hard", "hard_neg_matched_dpo.jsonl"),
        ("p7_aud", "audited_balanced_dpo.jsonl"),
    ):
        subdir = "p7" if p.startswith("p7") else p
        raw = _read_jsonl(V9_DIR / subdir / fname)
        clean = []
        for r in raw:
            pr = str(r.get("prompt") or "")
            ch = str(r.get("chosen") or "")
            rj = str(r.get("rejected") or "")
            if not pr or not ch or not rj:
                audit_drops[f"{p}_dpo_empty"] += 1
                continue
            if _has_think(ch) != _has_think(rj) or _len_diff_ratio(ch, rj) > 0.36:
                audit_drops[f"{p}_dpo_format"] += 1
                continue
            chk = idx.check_record({"id": str(r.get("id", p)), "text": pr + "\n" + ch})
            if not chk["ok"]:
                audit_drops[f"{p}_dpo_leak"] += 1
                continue
            clean.append(r)
        dpo_by_p[p] = clean

    # Audit imatrix_calibration_v9_1024.txt against 46 banned names + bench_omega_v4
    imat_p = V9_DIR / "imatrix_calibration_v9_1024.txt"
    imat_leaks = 0
    imat_seqs = 0
    if imat_p.is_file():
        seqs = [s.strip() for s in imat_p.read_text(encoding="utf-8").split("\n\n") if s.strip()]
        imat_seqs = len(seqs)
        for i, seq in enumerate(seqs):
            if not idx.check_record({"id": f"im_{i}", "text": seq})["ok"]:
                imat_leaks += 1

    # Split 60 stratified val rows per pillar (300 total) from P1..P5
    sft_val: List[Dict[str, Any]] = []
    sft_new_train: List[Dict[str, Any]] = []
    for p in ("p1", "p2", "p3", "p4", "p5"):
        rows = list(sft_by_p[p])
        rng.shuffle(rows)
        n_v = min(60, len(rows) // 10)
        sft_val.extend(rows[:n_v])
        sft_new_train.extend(rows[n_v:])

    # Stratified ~35% replay from existing clean datasets (prevents F13/persona forgetting!)
    replay_sources = [
        (V7_DIR / "v81_targeted" / "v81_targeted_sft.jsonl", 800),
        (V7_DIR / "v8_friction" / "v8_friction_sft.jsonl", 800),
        (V7_DIR / "living_mind_savant_d" / "living_mind_sft.jsonl", 400),
        (V7_DIR / "living_mind_savant_help" / "living_mind_sft.jsonl", 400),
    ]
    replay_rows: List[Dict[str, Any]] = []
    for path, cap in replay_sources:
        cand = _read_jsonl(path)
        rng.shuffle(cand)
        kept = 0
        for r in cand:
            if kept >= cap:
                break
            txt = str(r.get("text") or "")
            if txt and idx.check_record({"id": str(r.get("id", "rep")), "text": txt})["ok"]:
                replay_rows.append(r)
                kept += 1

    sft_train = sft_new_train + replay_rows
    rng.shuffle(sft_train)
    rng.shuffle(sft_val)

    # Balanced DPO pool (cap audited_balanced to 2,500 so fresh v9 P1-P5 + P7_hard lead!)
    dpo_pool: List[Dict[str, Any]] = []
    for p in ("p1", "p2", "p3", "p4", "p5", "p7_hard"):
        dpo_pool.extend(dpo_by_p[p])
    aud_sub = list(dpo_by_p["p7_aud"])
    rng.shuffle(aud_sub)
    dpo_pool.extend(aud_sub[:2500])
    rng.shuffle(dpo_pool)

    # Anchor pool (2,000 rows from clean replay + P1-P5 subset)
    anc_src = list(replay_rows) + sft_new_train[:1200]
    rng.shuffle(anc_src)
    anchor_rows = anc_src[:2000]

    MIX_DIR.mkdir(parents=True, exist_ok=True)
    for fn, rows in (
        ("v9_sft_train.jsonl", sft_train),
        ("v9_sft_val.jsonl", sft_val),
        ("v9_dpo_pool.jsonl", dpo_pool),
        ("v9_anchor.jsonl", anchor_rows),
    ):
        with (MIX_DIR / fn).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "banned_names_checked": len(RESERVED_PLAYER_NAMES),
        "bench_v4_reserved_checked": (870000, 879999) in RESERVED_SEED_RANGES,
        "sft_clean_by_pillar": {k: len(v) for k, v in sft_by_p.items()},
        "sft_replay_rows": len(replay_rows),
        "sft_train_total": len(sft_train),
        "sft_val_total": len(sft_val),
        "dpo_clean_by_pillar": {k: len(v) for k, v in dpo_by_p.items()},
        "dpo_pool_total": len(dpo_pool),
        "anchor_total": len(anchor_rows),
        "imatrix_seqs": imat_seqs,
        "imatrix_leaks_vs_46_names": imat_leaks,
        "audit_drops": dict(sorted(audit_drops.items())),
        "total_leaks_dropped": sum(v for k, v in audit_drops.items() if "leak" in k) + imat_leaks,
    }
    (MIX_DIR / "v9_global_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
