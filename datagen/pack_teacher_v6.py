"""Pack verified multi-teacher SFT + live Minecraft traces + DPO pairs for OVH/Colab Phase 2.

Combines:
  1. `data/teacher_v6/sim_sft_multi.jsonl` (Rust-verified multi-teacher SFT episodes)
  2. Converted live Minecraft 1.21.11 teacher logs (`results/live_Maax_*.txt`)
  3. `data/teacher_v6/sim_dpo_multi.jsonl` (DPO preference pairs)

Outputs:
  - `data/teacher_v6/teacher_sft.jsonl` (with exact `targets` spans, verified by `v5_gate.py`)
  - `data/teacher_v6/teacher_dpo.jsonl`

Usage:
    sim/.venv/Scripts/python.exe datagen/pack_teacher_v6.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "datagen"))
sys.path.insert(0, str(ROOT / "dsl"))

from teacher_live_proxy import convert_live_log_to_v6  # noqa: E402

MODEL_PREFIXES = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")


def compute_turn_spans(full_text: str, masked_indices: Sequence[int] = ()) -> List[List[int]]:
    masked = set(int(x) for x in (masked_indices or ()))
    spans: List[List[int]] = []
    pos = 0
    in_obs = False
    turn_start: Optional[int] = None
    turn_idx = 0
    for line in full_text.splitlines(keepends=True):
        s = line.strip()
        if s == "<obs>":
            in_obs = True
            turn_start = None
        elif s == "</obs>":
            in_obs = False
        elif not in_obs:
            if s.startswith(MODEL_PREFIXES):
                if turn_start is None:
                    turn_start = pos
                if s == "<eot>":
                    if turn_idx not in masked:
                        spans.append([turn_start, pos + len(line)])
                    turn_idx += 1
                    turn_start = None
            else:
                turn_start = None
        pos += len(line)
    return spans


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack teacher_v6 SFT + live traces + DPO for Phase 2 RL")
    ap.add_argument("--sim-sft", type=Path, default=ROOT / "data" / "teacher_v6" / "sim_sft_multi.jsonl")
    ap.add_argument("--sim-dpo", type=Path, default=ROOT / "data" / "teacher_v6" / "sim_dpo_multi.jsonl")
    ap.add_argument("--live-glob", default="live_Maax_*.txt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "teacher_v6")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_live = args.out_dir / "_live_converted_tmp.jsonl"
    if tmp_live.exists():
        tmp_live.unlink()

    # 1. Convert all live teacher logs from results/
    live_logs = sorted((ROOT / "results").glob(args.live_glob))
    live_eps = 0
    for lp in live_logs:
        if lp.stat().st_size < 500:
            continue
        st = convert_live_log_to_v6(lp, tmp_live, family=f"teacher_live_{lp.stem.split('_')[1].lower()}")
        live_eps += st["episodes_written"]

    # 2. Merge & deduplicate SFT records with exact `targets` spans
    seen_hashes = set()
    sft_rows: List[Dict[str, Any]] = []
    for src in (args.sim_sft, tmp_live):
        if not src.exists():
            continue
        with src.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                txt = str(obj.get("text") or "").strip()
                if not txt or "<eot>" not in txt:
                    continue
                if not txt.endswith("\n"):
                    txt += "\n"
                h = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                spans = compute_turn_spans(txt, obj.get("masked_turn_indices") or ())
                if not spans:
                    continue
                obj["text"] = txt
                obj["targets"] = spans
                sft_rows.append(obj)

    if tmp_live.exists():
        tmp_live.unlink()

    out_sft = args.out_dir / "teacher_sft.jsonl"
    with out_sft.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Deduplicate DPO pairs
    dpo_rows: List[Dict[str, Any]] = []
    seen_dpo = set()
    if args.sim_dpo.exists():
        with args.sim_dpo.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                key = hashlib.sha256(
                    (str(obj.get("prompt", "")) + "||" + str(obj.get("chosen", ""))).encode("utf-8")
                ).hexdigest()[:16]
                if key in seen_dpo:
                    continue
                seen_dpo.add(key)
                dpo_rows.append(obj)

    out_dpo = args.out_dir / "teacher_dpo.jsonl"
    with out_dpo.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "live_logs_scanned": len(live_logs),
                "live_episodes_added": live_eps,
                "teacher_sft_total": len(sft_rows),
                "teacher_dpo_total": len(dpo_rows),
                "out_sft": str(out_sft),
                "out_dpo": str(out_dpo),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
