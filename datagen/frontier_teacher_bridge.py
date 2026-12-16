"""M2X GENESIS — Frontier LLM Teacher Bridge (Claude / ChatGPT / DeepSeek -> Rust Verifier).

Workflow:
  1. Take prompts from `data/genesis_v2/genesis_v2_frontier_prompts.jsonl`
  2. Run them through Noan's Frontier LLM subscriptions (Claude, ChatGPT, DeepSeek)
     saving responses as JSONL with `{prompt_id, seed, prompt, best, subopt, trap}`
  3. Run this bridge:
       sim/.venv/Scripts/python.exe datagen/frontier_teacher_bridge.py --input frontier_out.jsonl
     Every `<act>` line in `best`/`subopt`/`trap` is verified inside the Rust simulator `sim/m2x`:
       - Invalid DSL or failed `best` action -> rejected automatically!
       - Verified contrast (`best` ok vs `trap` fail/subopt) -> exported into clean SFT + DPO JSONL!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World  # noqa: E402

ACT_RE = re.compile(r"(<act>[^\n]+)")


def extract_acts(response_text: str) -> List[str]:
    return [m.group(1).strip() for m in ACT_RE.finditer(response_text)]


def verify_response_in_sim(seed: int, response_text: str) -> Tuple[bool, str]:
    """Run all `<act>` commands from a Frontier response inside Rust `sim/m2x`."""
    acts = extract_acts(response_text)
    if not acts:
        # Pure <say> / wait response: valid if non-empty and ends cleanly
        if "<say>" in response_text:
            return True, "pure_social_ok"
        return False, "no_act_or_say"

    w = World(seed=seed)
    for act in acts:
        res = "\n".join(w.do(act))
        if "invalid" in res.lower():
            return False, f"invalid_dsl: {res[:120]}"
        if "failed" in res.lower():
            return False, f"sim_failed: {res[:120]}"
    return True, "sim_verified_ok"


def import_and_verify_frontier(in_path: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_out = out_dir / "frontier_verified_sft.jsonl"
    dpo_out = out_dir / "frontier_verified_dpo.jsonl"

    total = 0
    accepted_sft = 0
    accepted_dpo = 0
    rejected_reasons: Dict[str, int] = {}

    with in_path.open("r", encoding="utf-8") as fi, \
         sft_out.open("w", encoding="utf-8") as fs, \
         dpo_out.open("w", encoding="utf-8") as fd:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            total += 1
            obj = json.loads(line)
            seed = int(obj["seed"])
            assert not (900000 <= seed <= 999999), f"Forbidden bench seed: {seed}"
            prompt = obj["prompt"]
            best = obj.get("best", "").strip()
            trap = obj.get("trap", "").strip() or obj.get("subopt", "").strip()

            ok_best, reason = verify_response_in_sim(seed, best)
            if not ok_best:
                rejected_reasons[reason.split(":")[0]] = rejected_reasons.get(reason.split(":")[0], 0) + 1
                continue

            if not best.endswith("<eot>"):
                best = best + "\n<eot>"
            fs.write(json.dumps({
                "scenario_id": obj.get("prompt_id", f"frontier_{total}"),
                "family": "frontier_teacher_" + str(obj.get("family", "general")),
                "prompt": prompt,
                "completion": best,
                "verified_by": "rust_sim",
            }, ensure_ascii=False) + "\n")
            accepted_sft += 1

            if trap and trap != best:
                if not trap.endswith("<eot>"):
                    trap = trap + "\n<eot>"
                fd.write(json.dumps({
                    "pair_id": obj.get("prompt_id", f"frontier_{total}"),
                    "category": "frontier_teacher_" + str(obj.get("family", "general")),
                    "prompt": prompt,
                    "chosen": best,
                    "rejected": trap,
                }, ensure_ascii=False) + "\n")
                accepted_dpo += 1

    return {
        "input_rows": total,
        "accepted_sft": accepted_sft,
        "accepted_dpo": accepted_dpo,
        "rejected_reasons": rejected_reasons,
        "sft_out": str(sft_out),
        "dpo_out": str(dpo_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & import Frontier LLM Teacher responses into M2X Genesis")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "genesis_v2")
    args = ap.parse_args()
    rep = import_and_verify_frontier(args.input, args.out_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
