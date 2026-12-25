#!/usr/bin/env python3
"""M2X OMEGA v9 Wave 3 — Standalone HTTP Greedy-Identity Speculative-Decoding Verifier.

Compares a baseline `llama-server` endpoint (no speculation) against a speculative endpoint
(`--spec-type ngram-mod` or `--spec-type ngram-cache`) across `N` (default `50`) frozen,
non-leaking prompts at `temperature=0.0`:
  - Exact string identity parity (lossless speculative decoding MUST match greedy 100%!)
  - Token-by-token prefix mismatch index on any divergence
  - Wall-clock latency (p50/p95 ms), decode tok/s, and net speedup ratio

Zero external dependencies (uses stdlib `urllib.request`). Does NOT launch any LLM!

CLI:
  python omega_v7/v9_w3_spec_verifier.py \
      --base-url http://127.0.0.1:8091 \
      --spec-url http://127.0.0.1:8092 \
      --prompts data/omega_v9/imatrix_calibration_v9_1024.txt \
      --num-prompts 50 --max-tokens 128 --out spec_verify_report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.decontamination import find_reserved_player_names, find_reserved_seeds_in_text  # noqa: E402


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _first_diff_pos(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def post_completion(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    stop: Optional[Sequence[str]] = None,
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    """Call llama-server `/completion` endpoint with greedy sampling & measure timing."""
    url = base_url.rstrip("/") + "/completion"
    body: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": int(max_tokens),
        "temperature": float(temperature),
        "top_k": 1 if temperature == 0.0 else 40,
        "cache_prompt": False,
        "stream": False,
    }
    if stop:
        body["stop"] = list(stop)
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    obj = json.loads(raw)
    content = str(obj.get("content", ""))
    tokens_pred = int(obj.get("tokens_predicted") or len(content.split()))
    timings = obj.get("timings") or {}
    pred_tps = float(timings.get("predicted_per_second") or (tokens_pred / max(1e-6, elapsed_ms / 1000.0)))
    return {
        "content": content,
        "tokens_predicted": tokens_pred,
        "elapsed_ms": elapsed_ms,
        "predicted_per_second": pred_tps,
        "draft_n": int(timings.get("draft_n", 0) or 0),
        "draft_n_accepted": int(timings.get("draft_n_accepted", 0) or 0),
    }


def load_non_leaking_prompts(
    source_path: Path,
    *,
    num_prompts: int = 50,
    max_prompt_chars: int = 1600,
) -> List[str]:
    """Load up to `num_prompts` prompts verified clean of all 46 banned names & reserved seeds."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing prompt file: {source_path}")
    raw = source_path.read_text(encoding="utf-8", errors="replace")
    if source_path.suffix == ".jsonl":
        chunks = []
        for ln in raw.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            txt = str(obj.get("prompt") or obj.get("text") or "").strip()
            if txt:
                chunks.append(txt)
    else:
        chunks = [c.strip() for c in raw.rstrip("\n").split("\n\n") if c.strip()]

    prompts: List[str] = []
    for c in chunks:
        if len(c) < 120:
            continue
        # Cut right before an assistant tag when possible so model completes a real turn
        cut = c.find("\n<think>")
        if cut < 80:
            cut = c.find("\n<act>")
        p = c[:cut].strip() if cut >= 80 else c[:max_prompt_chars].strip()
        if len(p) > max_prompt_chars:
            p = p[:max_prompt_chars].strip()
        if find_reserved_player_names(p) or find_reserved_seeds_in_text(p):
            continue
        prompts.append(p)
        if len(prompts) >= num_prompts:
            break
    if not prompts:
        raise RuntimeError(f"No clean non-leaking prompts found in {source_path}")
    return prompts


def verify_speculative_endpoints(
    base_url: str,
    spec_url: str,
    prompts: Sequence[str],
    *,
    max_tokens: int = 128,
    stop: Optional[Sequence[str]] = ("<eot>",),
    timeout_s: float = 60.0,
    min_speedup_gate: float = 1.6,
    caller: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run paired greedy-identity check comparing `base_url` vs `spec_url` across `prompts`."""
    fn = caller or post_completion
    exact_matches = 0
    mismatches: List[Dict[str, Any]] = []
    base_ms: List[float] = []
    spec_ms: List[float] = []
    base_tps: List[float] = []
    spec_tps: List[float] = []
    total_draft_n = 0
    total_draft_acc = 0

    for idx, prompt in enumerate(prompts):
        b = fn(base_url, prompt, max_tokens=max_tokens, temperature=0.0, stop=stop, timeout_s=timeout_s)
        s = fn(spec_url, prompt, max_tokens=max_tokens, temperature=0.0, stop=stop, timeout_s=timeout_s)
        base_ms.append(float(b["elapsed_ms"]))
        spec_ms.append(float(s["elapsed_ms"]))
        base_tps.append(float(b["predicted_per_second"]))
        spec_tps.append(float(s["predicted_per_second"]))
        total_draft_n += int(s.get("draft_n", 0))
        total_draft_acc += int(s.get("draft_n_accepted", 0))

        if b["content"] == s["content"]:
            exact_matches += 1
        else:
            pos = _first_diff_pos(b["content"], s["content"])
            mismatches.append({
                "index": idx,
                "first_diff_char": pos,
                "base_snippet": b["content"][max(0, pos - 24) : pos + 48],
                "spec_snippet": s["content"][max(0, pos - 24) : pos + 48],
            })

    n = len(prompts)
    base_total_ms = sum(base_ms)
    spec_total_ms = sum(spec_ms)
    speedup = base_total_ms / max(1e-6, spec_total_ms)
    parity_pct = 100.0 * exact_matches / max(1, n)
    accept_rate = (total_draft_acc / total_draft_n) if total_draft_n > 0 else None

    return {
        "schema_version": "omega_v9_w3_spec_verify_report_v1",
        "num_prompts": n,
        "exact_matches": exact_matches,
        "mismatch_count": len(mismatches),
        "greedy_parity_pct": round(parity_pct, 3),
        "lossless_parity_ok": len(mismatches) == 0,
        "wall_clock_speedup_x": round(speedup, 3),
        "min_speedup_gate_x": min_speedup_gate,
        "speedup_gate_ok": speedup >= min_speedup_gate,
        "promote_spec_ok": (len(mismatches) == 0) and (speedup >= min_speedup_gate),
        "base_latency_ms": {
            "mean": round(statistics.mean(base_ms), 2) if base_ms else 0.0,
            "p50": round(_percentile(base_ms, 50), 2),
            "p95": round(_percentile(base_ms, 95), 2),
            "total": round(base_total_ms, 2),
        },
        "spec_latency_ms": {
            "mean": round(statistics.mean(spec_ms), 2) if spec_ms else 0.0,
            "p50": round(_percentile(spec_ms, 50), 2),
            "p95": round(_percentile(spec_ms, 95), 2),
            "total": round(spec_total_ms, 2),
        },
        "base_tok_per_s_mean": round(statistics.mean(base_tps), 2) if base_tps else 0.0,
        "spec_tok_per_s_mean": round(statistics.mean(spec_tps), 2) if spec_tps else 0.0,
        "draft_acceptance_rate": round(accept_rate, 4) if accept_rate is not None else None,
        "mismatches": mismatches[:10],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify lossless greedy identity & speedup for speculative decoding.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--spec-url", required=True)
    ap.add_argument("--prompts", required=True, help="JSONL or \\n\\n-separated txt of non-leaking prompts")
    ap.add_argument("--num-prompts", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--min-speedup", type=float, default=1.6)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    prompts = load_non_leaking_prompts(Path(args.prompts), num_prompts=args.num_prompts)
    rep = verify_speculative_endpoints(
        args.base_url,
        args.spec_url,
        prompts,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        min_speedup_gate=args.min_speedup,
    )
    txt = json.dumps(rep, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if rep["lossless_parity_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
