"""M2X GENESIS — Causal Sensitivity & Decision Invariance Benchmark (`bench/eval_causal_invariance.py`).

Evaluates any running `llama-server` endpoint (OpenAI-compatible `/v1/completions` or `/completion`)
on paired tests from `data/genesis_v2/genesis_v2_eval_causal_invariance.jsonl`:
  - Causal Sensitivity : does the model CHANGE its verb when 1 critical variable flips (8 -> 9 planks, 7 -> 8 cobble)?
  - Decision Invariance: does the model KEEP its verb when only irrelevant noise changes (distractor dirt/gravel, player name)?
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
VERB_RE = re.compile(r"<act>\s+(?:seq\[)?([a-z_]+)")


def query_llama_completion(url: str, prompt: str, max_tokens: int = 96) -> str:
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "stop": ["<eot>"],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("content", ""))


def extract_verb(text: str) -> str:
    m = VERB_RE.search(text)
    return m.group(1) if m else "none"


def evaluate_causal_invariance(
    url: str,
    eval_path: Path,
    max_tests: int = 40,
) -> Dict[str, Any]:
    rows = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sens = [r for r in rows if r["metric"] == "causal_sensitivity"][: max_tests // 2]
    inv = [r for r in rows if r["metric"] == "decision_invariance"][: max_tests // 2]

    sens_ok = 0
    for r in sens:
        va = extract_verb(query_llama_completion(url, r["prompt_a"]))
        vb = extract_verb(query_llama_completion(url, r["prompt_b"]))
        if va != vb and (va == r["expected_verb_a"] or vb == r["expected_verb_b"]):
            sens_ok += 1

    inv_ok = 0
    for r in inv:
        va = extract_verb(query_llama_completion(url, r["prompt_a"]))
        vb = extract_verb(query_llama_completion(url, r["prompt_b"]))
        if va == vb and va == r["expected_verb_a"]:
            inv_ok += 1

    return {
        "causal_sensitivity": f"{sens_ok}/{len(sens)}",
        "causal_sensitivity_pct": round(100.0 * sens_ok / max(1, len(sens)), 1),
        "decision_invariance": f"{inv_ok}/{len(inv)}",
        "decision_invariance_pct": round(100.0 * inv_ok / max(1, len(inv)), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Causal Sensitivity & Decision Invariance")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--eval-file", type=Path, default=ROOT / "data" / "genesis_v2" / "genesis_v2_eval_causal_invariance.jsonl")
    ap.add_argument("--max-tests", type=int, default=40)
    args = ap.parse_args()
    rep = evaluate_causal_invariance(args.url, args.eval_file, max_tests=args.max_tests)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
