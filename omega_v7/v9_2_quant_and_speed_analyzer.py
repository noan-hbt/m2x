#!/usr/bin/env python3
"""M2X OMEGA v9.2 — Pillar 9 Quantization, Speculative Speed & Live Profile Analyzer.

Runs 10 sequential `opencode-go/deepseek-v4.1-flash-fast` batches (max_workers=1,
stdin=subprocess.DEVNULL, isolated runner dir `data/omega_v9_2/.opencode_runner_ds_p9`)
producing structured technical analysis for:
  - Live `llama-server --spec-type ngram-mod` vs `ngram-cache` flags
  - KV-cache `f16` / `q8_0` / `q4_0` quantization error tradeoffs
  - F04 blueprint token repetition caching
  - `Q4_K_M_sens_Q6K` vs `Q5_K_M` vs `Q6_K` vs `Q8_0` latency/memory matrix
  - Consumer GPU tiering (4/6/8/12 GB)
  - imatrix weighting for F04 / F07 / F13
  - Speculative acceptance threshold tuning & DE1 live viewer settings

Synthesizes ready-to-run `llama-server` live launch profiles (`4gb_fast`, `6gb_balanced`,
`8gb_q8_turbo`, `de1_live_viewer`) with exact zero-OOM VRAM budgets into:
  `data/omega_v9_2/p9/v9_2_live_profiles.json`

Rules: NO git commit, NO cloud GPU spend, NO local MC/LLM, NO frozen bench*/ edits.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "omega_v7") not in sys.path:
    sys.path.insert(0, str(ROOT / "omega_v7"))

DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p9"
OUT_DIR = ROOT / "data" / "omega_v9_2" / "p9"
BATCHES_JSONL = OUT_DIR / "ds_batches.jsonl"
PROFILES_JSON = OUT_DIR / "v9_2_live_profiles.json"

# Verified Ministral-3-3B model weights (GiB) & KV constants (train_omega_v7.py:141, pipeline_v81.log)
MINISTRAL_3B_WEIGHT_GIB: Dict[str, float] = {
    "Q8_0": 3.40,
    "Q6_K": 2.63,
    "Q5_K_M": 2.30,
    "Q4_K_M_sens_Q6K": 2.174,
    "Q4_K_M": 2.00,
}

# Verified KV cache @ 4096 tokens, FP16 = 416 MiB = 0.40625 GiB (26L * 8 KV heads * 128 hd * 2 * 2 bytes)
KV_FP16_GIB_PER_4K: float = 416.0 / 1024.0
KV_DTYPE_BYTES_MULT: Dict[str, float] = {
    "f16": 1.00,
    "q8_0": 0.53125,  # 34 bytes / 64 bytes
    "q4_0": 0.28125,  # 18 bytes / 64 bytes
}

# Base CUDA runtime + compute graph scratch (scales mildly with ctx & parallel slots)
CUDA_RUNTIME_OVERHEAD_GIB: float = 0.28

# 10 distinct DeepSeek v4.1 flash fast analysis batches
DS_BATCH_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "B01_spec_ngram_mod_vs_cache",
        "Analyze llama-server speculative decoding `--spec-type ngram-mod` vs `--spec-type ngram-cache` "
        "for a single-stream Minecraft agent (Ministral-3-3B Q8_0/Q6_K, DSL `<obs>/<think>/<say>/<act>/<eot>`). "
        "Return ONLY valid JSON: {\"batch_id\":\"B01_spec_ngram_mod_vs_cache\",\"winner_live\":\"...\","
        "\"recommended_flags\":{\"ngram_mod\":[...],\"ngram_cache\":[...]},\"tradeoffs\":[...],\"pitfalls\":[...]}.",
    ),
    (
        "B02_kv_cache_quant_tradeoffs",
        "Analyze llama-server KV cache quantization `f16` vs `q8_0` vs `q4_0` (`--cache-type-k`/`-ctk`, `--cache-type-v`/`-ctv`) "
        "for Ministral-3-3B Minecraft DSL at 4096 and 8192 context where exact coords `(x,y,z)` and item counts matter. "
        "Return ONLY valid JSON: {\"batch_id\":\"B02_kv_cache_quant_tradeoffs\",\"default_k\":\"...\",\"default_v\":\"...\","
        "\"error_risk_by_dtype\":{\"f16\":\"...\",\"q8_0\":\"...\",\"q4_0\":\"...\"},\"safe_long_horizon_rule\":\"...\"}.",
    ),
    (
        "B03_f04_blueprint_rep_caching",
        "Design token repetition caching strategies for Minecraft F04 forest-build blueprints (`<act> place`, `layer`, `mirror`, "
        "`torch`, repeated coords/material names) under llama-server `ngram-mod` speculative decoding. "
        "Return ONLY valid JSON: {\"batch_id\":\"B03_f04_blueprint_rep_caching\",\"est_act_hit_rate\":0.0,"
        "\"prompt_ordering_tips\":[...],\"cache_key_patterns\":[...],\"expected_speedup_range\":\"...\"}.",
    ),
    (
        "B04_mixed_vs_uniform_matrix",
        "Compare `Q4_K_M_sens_Q6K` (2.17 GiB, down/o/embd/output Q6_K, bulk Q4_K) vs `Q5_K_M` (2.30 GiB) vs "
        "`Q6_K` (2.63 GiB) vs `Q8_0` (3.40 GiB) for serving rl_w3_r1 (46.42% bench_v3) on consumer GPUs & V100S. "
        "Return ONLY valid JSON: {\"batch_id\":\"B04_mixed_vs_uniform_matrix\",\"ranking_quality\":[...],"
        "\"ranking_4gb_value\":[...],\"latency_notes\":[...],\"when_to_avoid_q4km\":\"...\"}.",
    ),
    (
        "B05_consumer_gpu_tiering",
        "Define safe consumer GPU deployment tiers for 4GB, 6GB, 8GB, and 12GB VRAM serving Ministral-3-3B M2X agent "
        "(rl_w3_r1) with 4K-8K context and zero OOM risk. "
        "Return ONLY valid JSON: {\"batch_id\":\"B05_consumer_gpu_tiering\",\"tiers\":{"
        "\"4gb\":{\"quant\":\"...\",\"ctx\":4096,\"kv\":\"...\",\"headroom_note\":\"...\"},"
        "\"6gb\":{\"quant\":\"...\",\"ctx\":4096,\"kv\":\"...\",\"headroom_note\":\"...\"},"
        "\"8gb\":{\"quant\":\"...\",\"ctx\":8192,\"kv\":\"...\",\"headroom_note\":\"...\"},"
        "\"12gb\":{\"quant\":\"...\",\"ctx\":8192,\"kv\":\"...\",\"headroom_note\":\"...\"}}}.",
    ),
    (
        "B06_imatrix_f04_weights",
        "Recommend imatrix calibration oversampling weights & sequence patterns for Minecraft F04 forest build "
        "(craft-before-place, blueprint dimensions, torch lighting, `dsl_invalid` prevention) at `-c 2048 --chunks 2048`. "
        "Return ONLY valid JSON: {\"batch_id\":\"B06_imatrix_f04_weights\",\"recommended_share_pct\":0,"
        "\"critical_tokens\":[...],\"must_include_patterns\":[...],\"failure_mode_prevented\":\"...\"}.",
    ),
    (
        "B07_imatrix_f07_weights",
        "Recommend imatrix calibration oversampling weights & sequence patterns for Minecraft F07 tactical combat "
        "(night skeleton/creeper pressure, `equip_best`, shield/retreat, food saturation timing, friendly-fire guard) "
        "for 4-bit/mixed quantization. Return ONLY valid JSON: {\"batch_id\":\"B07_imatrix_f07_weights\","
        "\"recommended_share_pct\":0,\"critical_tokens\":[...],\"must_include_patterns\":[...],\"failure_mode_prevented\":\"...\"}.",
    ),
    (
        "B08_imatrix_f13_weights",
        "Recommend imatrix calibration oversampling weights & sequence patterns for Minecraft F13 executor friction "
        "(`no_path`, zero-pickup, stale-inv, unreachable table, `double_give` & `tool_too_weak` avoidance) for mixed quant. "
        "Return ONLY valid JSON: {\"batch_id\":\"B08_imatrix_f13_weights\",\"recommended_share_pct\":0,"
        "\"critical_tokens\":[...],\"must_include_patterns\":[...],\"failure_mode_prevented\":\"...\"}.",
    ),
    (
        "B09_spec_acceptance_tuning",
        "Tune speculative decoding acceptance parameters (`--draft-max`, `--draft-min`, `--draft-p-min`) and fallback "
        "policy when draft acceptance drops below 0.45 during freeform French `<say>` or `<think>` turns. "
        "Return ONLY valid JSON: {\"batch_id\":\"B09_spec_acceptance_tuning\",\"draft_max\":0,\"draft_min\":0,"
        "\"draft_p_min\":0.0,\"fallback_threshold\":0.45,\"fallback_action\":\"...\",\"gbnf_notes\":\"...\"}.",
    ),
    (
        "B10_de1_live_profile_tuning",
        "Recommend production `llama-server` live-viewer flags for DE1 (V100S 32GB or RTX-class GPU) serving "
        "Ministral-3-3B `rl_w3_r1` Q8_0 with live viewer SSE streaming, health checks, and `--spec-type ngram-mod`. "
        "Return ONLY valid JSON: {\"batch_id\":\"B10_de1_live_profile_tuning\",\"ctx\":8192,\"parallel\":1,"
        "\"batch_size\":512,\"ubatch_size\":256,\"flash_attn\":\"on\",\"health_checks\":[...],\"notes\":[...]}.",
    ),
)


def compute_vram_budget(
    *,
    quant: str,
    ctx: int,
    kv_k: str,
    kv_v: str,
    parallel: int = 1,
    gpu_vram_gb: float,
    batch_size: int = 512,
    spec_extra_gb: float = 0.0,
) -> Dict[str, Any]:
    """Deterministic VRAM budget estimator for Ministral-3-3B on llama-server (GiB)."""
    if quant not in MINISTRAL_3B_WEIGHT_GIB:
        raise ValueError(f"Unknown quant {quant!r}; choose from {sorted(MINISTRAL_3B_WEIGHT_GIB)}")
    if kv_k not in KV_DTYPE_BYTES_MULT or kv_v not in KV_DTYPE_BYTES_MULT:
        raise ValueError(f"Unsupported KV dtype: k={kv_k!r}, v={kv_v!r}")

    weights_gib = MINISTRAL_3B_WEIGHT_GIB[quant]
    kv_mult = 0.5 * (KV_DTYPE_BYTES_MULT[kv_k] + KV_DTYPE_BYTES_MULT[kv_v])
    total_ctx_slots = float(ctx) * float(max(1, parallel))
    kv_gib = KV_FP16_GIB_PER_4K * (total_ctx_slots / 4096.0) * kv_mult
    compute_buf_gib = 0.14 + 0.08 * (float(batch_size) / 512.0) + 0.04 * max(0, parallel - 1)
    total_gib = weights_gib + kv_gib + compute_buf_gib + CUDA_RUNTIME_OVERHEAD_GIB + float(spec_extra_gb)
    headroom_gib = float(gpu_vram_gb) - total_gib
    return {
        "gpu_vram_gib": round(float(gpu_vram_gb), 2),
        "weights_gib": round(weights_gib, 3),
        "kv_cache_gib": round(kv_gib, 3),
        "compute_buffer_gib": round(compute_buf_gib, 3),
        "cuda_overhead_gib": round(CUDA_RUNTIME_OVERHEAD_GIB, 3),
        "spec_extra_gib": round(float(spec_extra_gb), 3),
        "total_estimated_gib": round(total_gib, 3),
        "safety_headroom_gib": round(headroom_gib, 3),
        "oom_safe": headroom_gib >= 0.45,
    }


def _build_profile_cli(
    *,
    model_path: str,
    ctx: int,
    kv_k: str,
    kv_v: str,
    parallel: int,
    batch_size: int,
    ubatch_size: int,
    port: int,
    spec_type: str = "ngram-mod",
    draft_max: int = 16,
    draft_min: int = 2,
    draft_p_min: float = 0.5,
    extra_flags: Sequence[str] = (),
) -> List[str]:
    cmd = [
        "llama-server",
        "-m", model_path,
        "-ngl", "99",
        "-c", str(ctx),
        "-np", str(parallel),
        "-b", str(batch_size),
        "-ub", str(ubatch_size),
        "-fa", "on",
        "-ctk", kv_k,
        "-ctv", kv_v,
        "--spec-type", spec_type,
        "--draft-max", str(draft_max),
        "--draft-min", str(draft_min),
        "--draft-p-min", str(draft_p_min),
        "--temp", "0.0",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    cmd.extend(extra_flags)
    return cmd


def build_live_profiles(
    *,
    model_prefix: str = "m2x_omega_v9_rl_w3_r1",
    ds_insights: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build 4 production zero-OOM `llama-server` live launch profiles with `--spec-type ngram-mod`."""
    specs = [
        {
            "name": "4gb_fast",
            "gpu_tier": "4GB consumer GPU (GTX 1650 / RTX 3050 4GB)",
            "gpu_vram_gib": 4.0,
            "quant": "Q4_K_M_sens_Q6K",
            "ctx": 4096,
            "kv_k": "q8_0",
            "kv_v": "q8_0",
            "parallel": 1,
            "batch_size": 512,
            "ubatch_size": 256,
            "port": 8091,
            "draft_max": 12,
            "draft_min": 2,
            "draft_p_min": 0.55,
            "extra_flags": [],
            "notes": "Mixed Q4_K bulk + Q6_K down/o/embd/output beats plain Q4_K_M quality drop while leaving >0.9 GiB headroom on 4 GB.",
        },
        {
            "name": "6gb_balanced",
            "gpu_tier": "6GB consumer GPU (RTX 2060 / 3060 Laptop 6GB)",
            "gpu_vram_gib": 6.0,
            "quant": "Q6_K",
            "ctx": 4096,
            "kv_k": "f16",
            "kv_v": "f16",
            "parallel": 1,
            "batch_size": 512,
            "ubatch_size": 256,
            "port": 8091,
            "draft_max": 16,
            "draft_min": 2,
            "draft_p_min": 0.50,
            "extra_flags": [],
            "notes": "Q6_K with exact FP16 KV preserves coordinates & inventory arithmetic with >2.0 GiB headroom.",
        },
        {
            "name": "8gb_q8_turbo",
            "gpu_tier": "8GB consumer GPU (RTX 3070 / 4060 8GB)",
            "gpu_vram_gib": 8.0,
            "quant": "Q8_0",
            "ctx": 8192,
            "kv_k": "f16",
            "kv_v": "f16",
            "parallel": 1,
            "batch_size": 1024,
            "ubatch_size": 512,
            "port": 8091,
            "draft_max": 16,
            "draft_min": 2,
            "draft_p_min": 0.50,
            "extra_flags": ["--cont-batching"],
            "notes": "Full Q8_0 quality at 8K context (F08/F12 long horizon) + FP16 KV + ngram-mod turbo decode.",
        },
        {
            "name": "de1_live_viewer",
            "gpu_tier": "DE1 production server (V100S 32GB / L4 24GB)",
            "gpu_vram_gib": 24.0,
            "quant": "Q8_0",
            "ctx": 8192,
            "kv_k": "f16",
            "kv_v": "f16",
            "parallel": 2,
            "batch_size": 1024,
            "ubatch_size": 512,
            "port": 8093,
            "draft_max": 16,
            "draft_min": 2,
            "draft_p_min": 0.50,
            "extra_flags": ["--cont-batching", "--metrics", "--slots"],
            "notes": "Production DE1 live viewer profile: full Q8_0 + 2x8K slots + FP16 KV + ngram-mod + metrics/slots health endpoint.",
        },
    ]

    profiles: Dict[str, Any] = {}
    all_oom_safe = True
    for sp in specs:
        model_path = f"models/{model_prefix}-{sp['quant']}.gguf"
        budget = compute_vram_budget(
            quant=sp["quant"],
            ctx=sp["ctx"],
            kv_k=sp["kv_k"],
            kv_v=sp["kv_v"],
            parallel=sp["parallel"],
            gpu_vram_gb=sp["gpu_vram_gib"],
            batch_size=sp["batch_size"],
            spec_extra_gb=0.0,
        )
        if not budget["oom_safe"]:
            all_oom_safe = False
        cli = _build_profile_cli(
            model_path=model_path,
            ctx=sp["ctx"],
            kv_k=sp["kv_k"],
            kv_v=sp["kv_v"],
            parallel=sp["parallel"],
            batch_size=sp["batch_size"],
            ubatch_size=sp["ubatch_size"],
            port=sp["port"],
            spec_type="ngram-mod",
            draft_max=sp["draft_max"],
            draft_min=sp["draft_min"],
            draft_p_min=sp["draft_p_min"],
            extra_flags=sp["extra_flags"],
        )
        profiles[sp["name"]] = {
            "gpu_tier": sp["gpu_tier"],
            "quant": sp["quant"],
            "model_path": model_path,
            "ctx": sp["ctx"],
            "parallel": sp["parallel"],
            "kv_cache": {"k": sp["kv_k"], "v": sp["kv_v"]},
            "speculative_decoding": {
                "spec_type": "ngram-mod",
                "draft_max": sp["draft_max"],
                "draft_min": sp["draft_min"],
                "draft_p_min": sp["draft_p_min"],
                "extra_vram_gib": 0.0,
            },
            "vram_budget": budget,
            "cli_args": cli,
            "cli_shell": " ".join(cli),
            "notes": sp["notes"],
        }

    # Quant comparison summary table
    quant_matrix = []
    for qname, w_gib in MINISTRAL_3B_WEIGHT_GIB.items():
        b4 = compute_vram_budget(quant=qname, ctx=4096, kv_k="q8_0", kv_v="q8_0", gpu_vram_gb=4.0)
        b6 = compute_vram_budget(quant=qname, ctx=4096, kv_k="f16", kv_v="f16", gpu_vram_gb=6.0)
        quant_matrix.append({
            "quant": qname,
            "weights_gib": w_gib,
            "vram_4k_q8kv_gib": b4["total_estimated_gib"],
            "fits_4gb_q8kv": b4["oom_safe"],
            "vram_4k_fp16kv_gib": b6["total_estimated_gib"],
            "fits_6gb_fp16kv": b6["oom_safe"],
        })

    return {
        "schema_version": "omega_v9_2_live_profiles_v1",
        "owner": "pillar_9_v9_2",
        "baseline_model": "rl_w3_r1 (46.42% bench_v3)",
        "ds_model": DS_MODEL,
        "ds_batches_completed": len(ds_insights or []),
        "all_profiles_oom_safe": all_oom_safe,
        "kv_dtype_bytes_mult": KV_DTYPE_BYTES_MULT,
        "quant_memory_matrix": quant_matrix,
        "profiles": profiles,
        "ds_batch_analyses": list(ds_insights or []),
    }


def load_completed_batches(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    done: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return done
    for line in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            bid = obj.get("batch_id")
            if isinstance(bid, str) and bid:
                done[bid] = obj
        except Exception:
            continue
    return done


def run_ds_batches(
    *,
    runner_dir: Path = DS_RUNNER_DIR,
    model: str = DS_MODEL,
    batches_jsonl: Path = BATCHES_JSONL,
    timeout_s: float = 90.0,
    max_batches: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run 10 distinct DeepSeek v4.1 flash fast batches strictly sequentially (max_workers=1)."""
    from subq_factory import SubqClient  # local import so pure-math tests have zero subprocess risk

    batches_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_map = load_completed_batches(batches_jsonl)
    targets = list(DS_BATCH_PROMPTS[:max_batches]) if max_batches is not None else list(DS_BATCH_PROMPTS)

    pending = [(bid, prompt) for bid, prompt in targets if bid not in done_map]
    if not pending:
        print(f"[ds] all {len(targets)} batches already cached in {batches_jsonl}", flush=True)
        return [done_map[bid] for bid, _ in targets if bid in done_map]

    # Strictly max_workers=1 (RAM SAFETY) & stdin=subprocess.DEVNULL inside SubqClient!
    client = SubqClient(
        model=model,
        runner_dir=runner_dir,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        max_session_turns=10,
        timeout_s=timeout_s,
        max_retries=2,
        breaker_threshold=4,
        breaker_cooldown_s=15.0,
        delete_old_sessions=True,
    )
    try:
        for i, (bid, prompt) in enumerate(pending, start=1):
            t0 = time.monotonic()
            print(f"[ds {i}/{len(pending)}] running {bid} ({model})...", flush=True)
            try:
                resp = client.generate_json(prompt)
                resp["batch_id"] = bid
                resp["_meta"] = {
                    "model": model,
                    "status": "ok",
                    "elapsed_s": round(time.monotonic() - t0, 2),
                }
            except Exception as exc:
                resp = {
                    "batch_id": bid,
                    "_meta": {
                        "model": model,
                        "status": "error",
                        "error": str(exc)[:300],
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    },
                }
            with batches_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(resp, ensure_ascii=False) + "\n")
            done_map[bid] = resp
            print(f"  -> {bid}: {resp['_meta']['status']} ({resp['_meta']['elapsed_s']}s)", flush=True)
    finally:
        client.close()

    return [done_map[bid] for bid, _ in targets if bid in done_map]


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9.2 Pillar 9 Quant & Speed Analyzer")
    ap.add_argument("--run-ds-batches", action="store_true", help="Run 10 sequential DeepSeek v4.1 flash fast batches")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--out", default=str(PROFILES_JSON))
    ap.add_argument("--batches-jsonl", default=str(BATCHES_JSONL))
    ap.add_argument("--runner-dir", default=str(DS_RUNNER_DIR))
    ap.add_argument("--model", default=DS_MODEL)
    ap.add_argument("--model-prefix", default="m2x_omega_v9_rl_w3_r1")
    args = ap.parse_args()

    b_path = Path(args.batches_jsonl)
    if args.run_ds_batches:
        insights = run_ds_batches(
            runner_dir=Path(args.runner_dir),
            model=args.model,
            batches_jsonl=b_path,
            timeout_s=args.timeout,
            max_batches=args.max_batches,
        )
    else:
        dmap = load_completed_batches(b_path)
        insights = [dmap[bid] for bid, _ in DS_BATCH_PROMPTS if bid in dmap]

    payload = build_live_profiles(model_prefix=args.model_prefix, ds_insights=insights)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ok_cnt = sum(1 for x in insights if (x.get("_meta") or {}).get("status") == "ok")
    print(json.dumps({
        "out": str(out_p),
        "all_profiles_oom_safe": payload["all_profiles_oom_safe"],
        "profiles": {
            k: {
                "quant": v["quant"],
                "ctx": v["ctx"],
                "parallel": v["parallel"],
                "total_gib": v["vram_budget"]["total_estimated_gib"],
                "headroom_gib": v["vram_budget"]["safety_headroom_gib"],
                "oom_safe": v["vram_budget"]["oom_safe"],
                "spec_type": v["speculative_decoding"]["spec_type"],
            }
            for k, v in payload["profiles"].items()
        },
        "ds_batches_total": len(insights),
        "ds_batches_ok": ok_cnt,
    }, indent=2))
    return 0 if payload["all_profiles_oom_safe"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
