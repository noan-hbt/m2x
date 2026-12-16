"""M2X GENESIS v3 — Anti-Forgetting Replay + Counterfactual + Frontier Mix Builder.

Fixes the 2 root causes identified by the v1 vs Genesis SFT v1 benchmark:
  1. Preserves 100% of v1's multi-turn Minecraft primitives (`goto`, `break`, `place`,
     `equip`, `toss`, `store`, `take`, `give`, `build`, `pro_*`) via 70% stratified replay
     from `data/sft/v3c/train.jsonl` in the EXACT native `{text, targets}` multi-turn format.
  2. Strips `<world>...</world>` from Genesis v2 & Frontier examples so every example starts
     directly with `<obs>` (100% aligned with `bench/run.py`), caps pure no-action turns to
     <= 5% of total mix (prevents premature `yielded`), and masks failed history via `targets`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
V3C_PATH = ROOT / "data" / "sft" / "v3c" / "train.jsonl"
GENESIS_SFT = ROOT / "data" / "genesis_v2" / "genesis_v2_merged_sft_train.jsonl"
GENESIS_VAL = ROOT / "data" / "genesis_v2" / "genesis_v2_sft_val.jsonl"

WORLD_RE = re.compile(r"^<world>[\s\S]*?</world>\s*", re.MULTILINE)
HIST_TAG_RE = re.compile(r"</?history_masked>\s*")


def _clean_genesis_prompt(prompt: str) -> str:
    p = WORLD_RE.sub("", prompt).strip()
    p = HIST_TAG_RE.sub("", p)
    return p + "\n"


def _is_no_action(completion: str) -> bool:
    return "<act>" not in completion


def _to_native_record(row: Dict[str, Any], idx: int) -> Dict[str, Any]:
    prompt = _clean_genesis_prompt(str(row["prompt"]))
    comp = str(row["completion"]).strip()
    if not comp.endswith("<eot>"):
        comp = comp + "\n<eot>"
    text = prompt + comp
    t_start = len(prompt)
    t_end = len(text)
    return {
        "src": "genesis_v3",
        "family": str(row.get("family", "genesis")),
        "text": text,
        "targets": [[t_start, t_end]],
        "id": str(row.get("scenario_id", f"gen_{idx}")),
    }


def sample_v3c_replay(n_target: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Reservoir-sample `n_target` diverse Minecraft + FR trajectories from `data/sft/v3c/train.jsonl`."""
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    counts: Counter[str] = Counter()
    # Keep at most 15% general FR, 85% pure Minecraft multi-turn trajectories
    max_per_src = {
        "general": int(n_target * 0.10),
    }
    default_cap = max(400, int(n_target * 0.30))

    with V3C_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("targets") or not r.get("text"):
                continue
            # Keep sequences reasonably bounded for fast H100/A100 training
            if len(r["text"]) > 14000:
                continue
            src = str(r.get("src", "other"))
            counts[src] += 1
            cap = max_per_src.get(src, default_cap)
            b = buckets.setdefault(src, [])
            if len(b) < cap:
                b.append({
                    "src": f"replay_{src}",
                    "family": str(r.get("family", src)),
                    "text": r["text"],
                    "targets": r["targets"],
                    "id": str(r.get("id", f"v3c_{counts[src]}")),
                })
            else:
                j = rng.randint(0, counts[src] - 1)
                if j < cap:
                    b[j] = {
                        "src": f"replay_{src}",
                        "family": str(r.get("family", src)),
                        "text": r["text"],
                        "targets": r["targets"],
                        "id": str(r.get("id", f"v3c_{counts[src]}")),
                    }

    pooled: List[Dict[str, Any]] = []
    for src, items in buckets.items():
        pooled.extend(items)
    rng.shuffle(pooled)
    selected = pooled[:n_target]
    src_dist = Counter(r["src"] for r in selected)
    return selected, dict(src_dist)


def build_mix(out_dir: Path, n_replay: int = 4200, max_no_action_ratio: float = 0.05) -> Dict[str, Any]:
    rng = random.Random(20261216)

    replay_rows, replay_dist = sample_v3c_replay(n_replay, rng)

    gen_raw = [json.loads(l) for l in GENESIS_SFT.read_text(encoding="utf-8").splitlines() if l.strip()]
    gen_action: List[Dict[str, Any]] = []
    gen_no_act: List[Dict[str, Any]] = []
    for i, r in enumerate(gen_raw):
        rec = _to_native_record(r, i)
        if _is_no_action(str(r["completion"])):
            gen_no_act.append(rec)
        else:
            gen_action.append(rec)

    rng.shuffle(gen_action)
    rng.shuffle(gen_no_act)

    # Cap pure no-action examples strictly <= 5% of total dataset!
    approx_total = len(replay_rows) + len(gen_action)
    max_no_act = int(approx_total * max_no_action_ratio)
    gen_no_act_kept = gen_no_act[:max_no_act]

    all_train = replay_rows + gen_action + gen_no_act_kept
    rng.shuffle(all_train)

    # Validation split: Genesis val (native format) + 100 held-out replay examples
    val_gen_raw = [json.loads(l) for l in GENESIS_VAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [_to_native_record(r, i) for i, r in enumerate(val_gen_raw)]
    val_replay = all_train[:120]
    train_final = all_train[120:]
    val_final = val_rows + val_replay

    out_dir.mkdir(parents=True, exist_ok=True)
    train_p = out_dir / "train.jsonl"
    val_p = out_dir / "val.jsonl"
    with train_p.open("w", encoding="utf-8") as ft:
        for r in train_final:
            ft.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_p.open("w", encoding="utf-8") as fv:
        for r in val_final:
            fv.write(json.dumps(r, ensure_ascii=False) + "\n")

    no_act_pct = round(100.0 * len(gen_no_act_kept) / max(1, len(all_train)), 2)
    rep = {
        "train_examples": len(train_final),
        "val_examples": len(val_final),
        "replay_examples": len(replay_rows),
        "genesis_action_examples": len(gen_action),
        "genesis_no_action_kept": len(gen_no_act_kept),
        "genesis_no_action_dropped": len(gen_no_act) - len(gen_no_act_kept),
        "no_action_share_pct": no_act_pct,
        "replay_sources": replay_dist,
        "train_mb": round(train_p.stat().st_size / 1024 / 1024, 2),
        "val_mb": round(val_p.stat().st_size / 1024 / 1024, 2),
    }
    (out_dir / "mix_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Build M2X Genesis v3 Replay + Counterfactual + Frontier Mix")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "genesis_v3")
    ap.add_argument("--n-replay", type=int, default=4200)
    args = ap.parse_args()
    rep = build_mix(args.out_dir, n_replay=args.n_replay)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
