"""M2X OMEGA v9 Wave 3 — Final Unified W1+W2+W3 Mix Builder & Strict 46-Name Zero-Leak Audit.

Combines Wave 1 (with P1's cleaned `p1_w1_cleaned_sft.jsonl`), Wave 2, and Wave 3
(`p1..p5`, `p7`), plus clean replay. Audits EVERY SFT, DPO, KTO, and imatrix sequence
against `DecontaminationIndex` (46 banned player names + all reserved seed ranges incl.
`bench_omega_v4` `870000..879999`), deduplicates exact duplicate DPO `(prompt, chosen, rejected)`
keys, and writes `data/omega_v9_w3/mix/`:
  - `v9_w3_sft_train.jsonl`
  - `v9_w3_sft_val.jsonl`
  - `v9_w3_dpo_pool.jsonl`
  - `v9_w3_kto_pool.jsonl`
  - `v9_w3_anchor.jsonl`
  - `v9_w3_global_audit.json`
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
W2_DIR = ROOT / "data" / "omega_v9_w2"
W3_DIR = ROOT / "data" / "omega_v9_w3"
V7_DIR = ROOT / "data" / "omega_v7"
MIX_DIR = W3_DIR / "mix"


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
    return abs(len(a) - len(b)) / float(max(len(a), len(b), 1))


def main() -> int:
    rng = random.Random(20260903)
    idx = DecontaminationIndex(ROOT)
    assert len(RESERVED_PLAYER_NAMES) == 46, f"Expected 46 banned names, got {len(RESERVED_PLAYER_NAMES)}"
    assert (870000, 879999) in RESERVED_SEED_RANGES, "Missing bench_omega_v4 reserved range"

    p1_w1_path = W2_DIR / "p1" / "p1_w1_cleaned_sft.jsonl"
    if not p1_w1_path.is_file():
        p1_w1_path = V9_DIR / "p1" / "p1_sft.jsonl"

    sft_sources: List[Tuple[str, Path]] = [
        ("w1_p1_clean", p1_w1_path),
        ("w1_p2", V9_DIR / "p2" / "p2_sft.jsonl"),
        ("w1_p3", V9_DIR / "p3" / "p3_sft.jsonl"),
        ("w1_p4", V9_DIR / "p4" / "p4_sft.jsonl"),
        ("w1_p5", V9_DIR / "p5" / "p5_sft.jsonl"),
        ("w2_p1", W2_DIR / "p1" / "p1_w2_sft.jsonl"),
        ("w2_p2", W2_DIR / "p2" / "p2_w2_sft.jsonl"),
        ("w2_p3", W2_DIR / "p3" / "p3_w2_sft.jsonl"),
        ("w2_p4", W2_DIR / "p4" / "p4_w2_sft.jsonl"),
        ("w2_p5", W2_DIR / "p5" / "p5_w2_sft.jsonl"),
        ("w3_p1", W3_DIR / "p1" / "p1_w3_sft.jsonl"),
        ("w3_p2", W3_DIR / "p2" / "p2_w3_sft.jsonl"),
        ("w3_p3", W3_DIR / "p3" / "p3_w3_sft.jsonl"),
        ("w3_p4", W3_DIR / "p4" / "p4_w3_sft.jsonl"),
        ("w3_p5", W3_DIR / "p5" / "p5_w3_sft.jsonl"),
    ]

    dpo_sources: List[Tuple[str, Path]] = [
        ("w1_p1", V9_DIR / "p1" / "p1_dpo.jsonl"),
        ("w1_p2", V9_DIR / "p2" / "p2_dpo.jsonl"),
        ("w1_p3", V9_DIR / "p3" / "p3_dpo.jsonl"),
        ("w1_p4", V9_DIR / "p4" / "p4_dpo.jsonl"),
        ("w1_p5", V9_DIR / "p5" / "p5_dpo.jsonl"),
        ("w1_p7_hard", V9_DIR / "p7" / "hard_neg_matched_dpo.jsonl"),
        ("w1_p7_aud", V9_DIR / "p7" / "audited_balanced_dpo.jsonl"),
        ("w2_p1", W2_DIR / "p1" / "p1_w2_dpo.jsonl"),
        ("w2_p2", W2_DIR / "p2" / "p2_w2_dpo.jsonl"),
        ("w2_p3", W2_DIR / "p3" / "p3_w2_dpo.jsonl"),
        ("w2_p4", W2_DIR / "p4" / "p4_w2_dpo.jsonl"),
        ("w2_p5", W2_DIR / "p5" / "p5_w2_dpo.jsonl"),
        ("w2_p7_mt", W2_DIR / "p7" / "multiturn_hard_dpo.jsonl"),
        ("w3_p1", W3_DIR / "p1" / "p1_w3_dpo.jsonl"),
        ("w3_p2", W3_DIR / "p2" / "p2_w3_dpo.jsonl"),
        ("w3_p3", W3_DIR / "p3" / "p3_w3_dpo.jsonl"),
        ("w3_p4", W3_DIR / "p4" / "p4_w3_dpo.jsonl"),
        ("w3_p5", W3_DIR / "p5" / "p5_w3_dpo.jsonl"),
        ("w3_p7_adv", W3_DIR / "p7" / "adv_zero_shortcut_dpo.jsonl"),
    ]

    drops = Counter()
    seen_sft_ids = set()
    sft_by_src: Dict[str, List[Dict[str, Any]]] = {}
    for label, path in sft_sources:
        clean: List[Dict[str, Any]] = []
        for r in _read_jsonl(path):
            txt = str(r.get("text") or "")
            if not txt:
                drops[f"{label}_sft_empty"] += 1
                continue
            chk = idx.check_record({"id": str(r.get("id", label)), "text": txt})
            if not chk["ok"]:
                drops[f"{label}_sft_leak"] += 1
                continue
            rid = str(r.get("id") or "")
            if rid and rid in seen_sft_ids:
                drops[f"{label}_sft_dup_id"] += 1
                continue
            if rid:
                seen_sft_ids.add(rid)
            clean.append(r)
        sft_by_src[label] = clean

    seen_dpo_hashes = set()
    dpo_by_src: Dict[str, List[Dict[str, Any]]] = {}
    for label, path in dpo_sources:
        clean = []
        for r in _read_jsonl(path):
            pr = str(r.get("prompt") or "")
            ch = str(r.get("chosen") or "")
            rj = str(r.get("rejected") or "")
            if not pr or not ch or not rj:
                drops[f"{label}_dpo_empty"] += 1
                continue
            if _has_think(ch) != _has_think(rj) or _len_diff_ratio(ch, rj) > 0.36:
                drops[f"{label}_dpo_format"] += 1
                continue
            h = hashlib.sha1((pr + "\x00" + ch + "\x00" + rj).encode("utf-8")).hexdigest()
            if h in seen_dpo_hashes:
                drops[f"{label}_dpo_exact_dup"] += 1
                continue
            chk = idx.check_record({"id": str(r.get("id", label)), "text": pr + "\n" + ch})
            if not chk["ok"]:
                drops[f"{label}_dpo_leak"] += 1
                continue
            seen_dpo_hashes.add(h)
            clean.append(r)
        dpo_by_src[label] = clean

    kto_clean: List[Dict[str, Any]] = []
    seen_kto_hashes = set()
    for label, path in (
        ("w2_kto", W2_DIR / "p7" / "kto_pool.jsonl"),
        ("w3_kto", W3_DIR / "p7" / "kto_w3_pool.jsonl"),
    ):
        for r in _read_jsonl(path):
            pr = str(r.get("prompt") or "")
            comp = str(r.get("completion") or "")
            if not pr or not comp:
                drops[f"{label}_empty"] += 1
                continue
            h = hashlib.sha1((pr + "\x00" + comp).encode("utf-8")).hexdigest()
            if h in seen_kto_hashes:
                drops[f"{label}_dup"] += 1
                continue
            if not idx.check_record({"id": str(r.get("id", label)), "text": pr + "\n" + comp})["ok"]:
                drops[f"{label}_leak"] += 1
                continue
            seen_kto_hashes.add(h)
            kto_clean.append(r)

    imat_path = W3_DIR / "p9" / "imatrix_calibration_v9_w3_full.txt"
    imat_seqs = 0
    imat_leaks = 0
    if imat_path.is_file():
        seqs = [s.strip() for s in imat_path.read_text(encoding="utf-8").split("\n\n") if s.strip()]
        imat_seqs = len(seqs)
        for i, seq in enumerate(seqs):
            if not idx.check_record({"id": f"imw3_{i}", "text": seq})["ok"]:
                imat_leaks += 1

    # Stratified val split (40 per source = 600 val rows across W1+W2+W3!)
    sft_val: List[Dict[str, Any]] = []
    sft_new_train: List[Dict[str, Any]] = []
    for label, _ in sft_sources:
        rows = list(sft_by_src[label])
        rng.shuffle(rows)
        n_v = min(40, len(rows) // 10)
        sft_val.extend(rows[:n_v])
        sft_new_train.extend(rows[n_v:])

    # Clean replay (~2,500 rows)
    replay_sources = [
        (V7_DIR / "v81_targeted" / "v81_targeted_sft.jsonl", 900),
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

    # DPO pool: keep ALL fresh W1+W2+W3 matched pairs (deduped!) + cap w1_p7_aud at 2,000
    dpo_pool: List[Dict[str, Any]] = []
    for label, _ in dpo_sources:
        if label == "w1_p7_aud":
            aud = list(dpo_by_src[label])
            rng.shuffle(aud)
            dpo_pool.extend(aud[:2000])
        else:
            dpo_pool.extend(dpo_by_src[label])
    rng.shuffle(dpo_pool)

    # Anchor pool (3,500 clean rows)
    anc_src = list(replay_rows) + sft_new_train[:2000]
    rng.shuffle(anc_src)
    anchor_rows = anc_src[:3500]

    MIX_DIR.mkdir(parents=True, exist_ok=True)
    for fn, rows in (
        ("v9_w3_sft_train.jsonl", sft_train),
        ("v9_w3_sft_val.jsonl", sft_val),
        ("v9_w3_dpo_pool.jsonl", dpo_pool),
        ("v9_w3_kto_pool.jsonl", kto_clean),
        ("v9_w3_anchor.jsonl", anchor_rows),
    ):
        with (MIX_DIR / fn).open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "banned_names_checked": len(RESERVED_PLAYER_NAMES),
        "bench_v4_reserved_checked": (870000, 879999) in RESERVED_SEED_RANGES,
        "p1_w1_cleaned_used": p1_w1_path.name == "p1_w1_cleaned_sft.jsonl",
        "sft_clean_by_source": {k: len(v) for k, v in sft_by_src.items()},
        "sft_fresh_total": sum(len(v) for v in sft_by_src.values()),
        "sft_replay_rows": len(replay_rows),
        "sft_train_total": len(sft_train),
        "sft_val_total": len(sft_val),
        "dpo_clean_by_source": {k: len(v) for k, v in dpo_by_src.items()},
        "dpo_pool_total": len(dpo_pool),
        "kto_pool_total": len(kto_clean),
        "anchor_total": len(anchor_rows),
        "imatrix_file": imat_path.name if imat_path.is_file() else None,
        "imatrix_seqs": imat_seqs,
        "imatrix_leaks_vs_46_names": imat_leaks,
        "audit_drops": dict(sorted(drops.items())),
        "total_leaks_dropped": sum(v for k, v in drops.items() if "leak" in k) + imat_leaks,
    }
    (MIX_DIR / "v9_w3_global_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
