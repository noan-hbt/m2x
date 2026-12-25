#!/usr/bin/env python3
"""M2X OMEGA v9 Wave 3 — Mixed-Precision Sensitive-Layer GGUF Recipe Generator.

Uses exact GGML effective bits-per-weight (bpw) and real model tensor geometry to build
`llama-quantize --tensor-type` selective mixed-precision recipes keeping quant-sensitive
projections (`down_proj` / `ffn_down`, `o_proj` / `attn_output`, `token_embd`, `output` /
`lm_head` — flagged by `v9_w2_qat_lora.py` 6-sigma analysis) at `Q6_K` or `Q8_0`, while
compressing bulk `q/k/v/gate/up` weights to `Q4_K` / `IQ4_XS`.

Target: ~2.25 GB on Ministral-3-3B (fits 4 GB consumer GPUs including 4K KV cache!) while
eliminating the `dpo_v81` Q4_K_M `-5.21 pp` collapse (`F03 41.7->8.3%`, `dsl_invalid 6->17`).

CLI:
  python omega_v7/v9_w3_mixed_quant_recipe.py --out data/omega_v9_w3/p9/mixed_quant_recipes.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Effective GGML bits-per-weight (payload + block scales/mins)
GGML_BPW: Dict[str, float] = {
    "F16": 16.0,
    "Q8_0": 8.50,
    "Q6_K": 6.5625,
    "Q5_K": 5.50,
    "Q5_K_M": 5.65,
    "Q4_K": 4.50,
    "Q4_K_M": 4.80,
    "IQ4_XS": 4.25,
}

# Exact verified architectures (Ministral-3-3B matches pipeline_v81.log 3.429B & Q8_0=3.40 GB / Q6_K=2.63 GB)
MODEL_ARCHITECTURES: Dict[str, Dict[str, Any]] = {
    "ministral-3-3b": {
        "hf_id": "mistralai/Ministral-3-3B-Base-2512",
        "layers": 26,
        "hidden": 3072,
        "q_dim": 4096,
        "kv_dim": 1024,  # 8 kv_heads * 128 head_dim
        "ffn": 9216,
        "vocab": 131072,
        "tied_lm_head": True,
        "kv_gb_4k_fp16": 0.406,  # 416 MiB (train_omega_v7.py:141)
        "kv_gb_4k_q8": 0.215,
        "runtime_overhead_gb": 0.28,
        "observed_gguf_gb": {"Q8_0": 3.40, "Q6_K": 2.63, "Q5_K_M": 2.30, "Q4_K_M": 2.00},
    },
    "qwen3-4b": {
        "hf_id": "Qwen/Qwen3-4B-Base",
        "layers": 36,
        "hidden": 2560,
        "q_dim": 4096,
        "kv_dim": 1024,  # 8 kv_heads * 128 head_dim
        "ffn": 9728,
        "vocab": 151936,
        "tied_lm_head": True,
        "kv_gb_4k_fp16": 0.563,  # 576 MiB (train_omega_v7.py:153)
        "kv_gb_4k_q8": 0.298,
        "runtime_overhead_gb": 0.30,
        "observed_gguf_gb": {},
    },
}

# llama.cpp regex `--tensor-type` recipes (order matters in llama-quantize: specific rules win)
MIXED_RECIPE_DEFS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "m2x_q4km_sens_q6k",
        "description": "Balanced ~2.25 GB sweet spot for 4 GB GPUs: bulk Q4_K, down/o/embd/output at Q6_K.",
        "base_quant": "Q4_K_M",
        "imatrix_required": True,
        "role_dtypes": {
            "token_embd": "Q6_K",
            "output": "Q6_K",
            "attn_q": "Q4_K",
            "attn_k": "Q4_K",
            "attn_v": "Q5_K",
            "attn_output": "Q6_K",
            "ffn_gate": "Q4_K",
            "ffn_up": "Q4_K",
            "ffn_down": "Q6_K",
        },
        "edge_layer_boost": None,
        "tensor_type_rules": [
            ("token_embd\\.weight", "Q6_K"),
            ("output\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.attn_output\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.ffn_down\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.attn_v\\.weight", "Q5_K"),
        ],
    },
    {
        "id": "m2x_q4km_sens_q8_io8",
        "description": "DSL-sharp mixed recipe: bulk Q4_K, sensitive attn_output/ffn_down at Q6_K, embd/output at Q8_0.",
        "base_quant": "Q4_K_M",
        "imatrix_required": True,
        "role_dtypes": {
            "token_embd": "Q8_0",
            "output": "Q8_0",
            "attn_q": "Q4_K",
            "attn_k": "Q4_K",
            "attn_v": "Q6_K",
            "attn_output": "Q6_K",
            "ffn_gate": "Q4_K",
            "ffn_up": "Q4_K",
            "ffn_down": "Q6_K",
        },
        "edge_layer_boost": {"first_n": 2, "last_n": 2, "dtype": "Q6_K"},
        "tensor_type_rules": [
            ("token_embd\\.weight", "Q8_0"),
            ("output\\.weight", "Q8_0"),
            ("blk\\.[0-9]+\\.attn_output\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.ffn_down\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.attn_v\\.weight", "Q6_K"),
        ],
    },
    {
        "id": "m2x_iq4xs_sens_q6k",
        "description": "Ultra-compact ~2.12 GB for tight 4 GB laptops: bulk IQ4_XS, sensitive down/o/embd/output at Q6_K.",
        "base_quant": "IQ4_XS",
        "imatrix_required": True,
        "role_dtypes": {
            "token_embd": "Q6_K",
            "output": "Q6_K",
            "attn_q": "IQ4_XS",
            "attn_k": "IQ4_XS",
            "attn_v": "Q5_K",
            "attn_output": "Q6_K",
            "ffn_gate": "IQ4_XS",
            "ffn_up": "IQ4_XS",
            "ffn_down": "Q6_K",
        },
        "edge_layer_boost": None,
        "tensor_type_rules": [
            ("token_embd\\.weight", "Q6_K"),
            ("output\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.attn_output\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.ffn_down\\.weight", "Q6_K"),
            ("blk\\.[0-9]+\\.attn_v\\.weight", "Q5_K"),
        ],
    },
    {
        "id": "m2x_q5km_sens_q8_io8",
        "description": "High-fidelity ~2.60 GB (alternative to plain Q6_K): bulk Q5_K, down/o/embd/output at Q8_0.",
        "base_quant": "Q5_K_M",
        "imatrix_required": True,
        "role_dtypes": {
            "token_embd": "Q8_0",
            "output": "Q8_0",
            "attn_q": "Q5_K",
            "attn_k": "Q5_K",
            "attn_v": "Q6_K",
            "attn_output": "Q8_0",
            "ffn_gate": "Q5_K",
            "ffn_up": "Q5_K",
            "ffn_down": "Q8_0",
        },
        "edge_layer_boost": None,
        "tensor_type_rules": [
            ("token_embd\\.weight", "Q8_0"),
            ("output\\.weight", "Q8_0"),
            ("blk\\.[0-9]+\\.attn_output\\.weight", "Q8_0"),
            ("blk\\.[0-9]+\\.ffn_down\\.weight", "Q8_0"),
            ("blk\\.[0-9]+\\.attn_v\\.weight", "Q6_K"),
        ],
    },
)


def layer_role_params(arch: Dict[str, Any]) -> Dict[str, int]:
    """Compute exact parameter counts by tensor role for a GQA SwiGLU causal LM."""
    h = int(arch["hidden"])
    qd = int(arch["q_dim"])
    kvd = int(arch["kv_dim"])
    ffn = int(arch["ffn"])
    v = int(arch["vocab"])
    n_l = int(arch["layers"])
    params = {
        "token_embd": v * h,
        "output": 0 if arch["tied_lm_head"] else v * h,
        "attn_q": n_l * (h * qd),
        "attn_k": n_l * (h * kvd),
        "attn_v": n_l * (h * kvd),
        "attn_output": n_l * (qd * h),
        "ffn_gate": n_l * (h * ffn),
        "ffn_up": n_l * (h * ffn),
        "ffn_down": n_l * (ffn * h),
    }
    return params


def estimate_recipe_size_vram(arch_key: str, recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate exact GGUF file size (GiB) and 4K-context VRAM footprint."""
    arch = MODEL_ARCHITECTURES[arch_key]
    params = layer_role_params(arch)
    n_l = int(arch["layers"])
    role_dtypes = recipe["role_dtypes"]
    edge = recipe.get("edge_layer_boost")

    total_params = sum(params.values())
    total_bits = 0.0
    per_role_mb: Dict[str, float] = {}

    for role, pcount in params.items():
        if pcount == 0:
            continue
        dt = role_dtypes[role]
        bpw = GGML_BPW[dt]
        if edge and role.startswith(("attn_", "ffn_")):
            n_edge = min(n_l, int(edge["first_n"]) + int(edge["last_n"]))
            frac_edge = n_edge / float(n_l)
            e_bpw = max(bpw, GGML_BPW[edge["dtype"]])
            eff_bpw = (1.0 - frac_edge) * bpw + frac_edge * e_bpw
        else:
            eff_bpw = bpw
        bits = pcount * eff_bpw
        total_bits += bits
        per_role_mb[role] = round(bits / 8.0 / (1024 ** 2), 1)

    # Small allowance for RMSNorm F32 vectors + GGUF metadata (~12-20 MiB)
    overhead_gib = 0.016
    weights_gib = total_bits / 8.0 / (1024 ** 3) + overhead_gib
    avg_bpw = total_bits / float(max(1, total_params))
    vram_fp16_kv_4k = weights_gib + float(arch["kv_gb_4k_fp16"]) + float(arch["runtime_overhead_gb"])
    vram_q8_kv_4k = weights_gib + float(arch["kv_gb_4k_q8"]) + float(arch["runtime_overhead_gb"])

    return {
        "total_params_b": round(total_params / 1e9, 3),
        "avg_bpw": round(avg_bpw, 3),
        "estimated_gguf_gib": round(weights_gib, 3),
        "est_vram_4k_fp16_kv_gib": round(vram_fp16_kv_4k, 3),
        "est_vram_4k_q8_kv_gib": round(vram_q8_kv_4k, 3),
        "fits_4gb_fp16_kv": vram_fp16_kv_4k <= 3.95,
        "fits_4gb_q8_kv": vram_q8_kv_4k <= 3.95,
        "fits_6gb_fp16_kv": vram_fp16_kv_4k <= 5.85,
        "per_role_mib": per_role_mb,
    }


def build_llama_quantize_args(
    recipe: Dict[str, Any],
    *,
    arch_key: str,
    f16_gguf: str = "model-F16.tmp.gguf",
    out_gguf: str = "model-mixed.gguf",
    imatrix_gguf: str = "v9_w3_2048.imatrix.gguf",
) -> List[str]:
    """Emit exact `llama-quantize` CLI args using `--tensor-type` regex overrides."""
    arch = MODEL_ARCHITECTURES[arch_key]
    cmd = ["llama-quantize"]
    if recipe.get("imatrix_required", True):
        cmd.extend(["--imatrix", imatrix_gguf])

    rules: List[Tuple[str, str]] = list(recipe["tensor_type_rules"])
    edge = recipe.get("edge_layer_boost")
    if edge:
        n_l = int(arch["layers"])
        edge_ids = sorted(set(list(range(int(edge["first_n"]))) + list(range(max(0, n_l - int(edge["last_n"])), n_l))))
        pat = "|".join(str(i) for i in edge_ids)
        rules.append((f"blk\\.({pat})\\.(attn_q|attn_k|ffn_gate|ffn_up)\\.weight", str(edge["dtype"])))

    for rx, dt in rules:
        cmd.extend(["--tensor-type", f"{rx}={dt}"])
    cmd.extend([f16_gguf, out_gguf, str(recipe["base_quant"])])
    return cmd


def generate_all_recipes() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "schema_version": "omega_v9_w3_mixed_quant_recipes_v1",
        "owner": "pillar_9_wave3",
        "motivation": (
            "Fixes dpo_v81 Q4_K_M -5.21 pp collapse (45.46->40.38%, F03 41.7->8.3%, dsl_invalid 6->17) "
            "by keeping 6-sigma outlier-sensitive projections (down_proj, o_proj, token_embd, output) "
            "at Q6_K/Q8_0 while quantizing bulk q/k/v/gate/up to Q4_K/IQ4_XS."
        ),
        "ggml_bpw_assumptions": GGML_BPW,
        "architectures": {},
    }
    for arch_key, arch in MODEL_ARCHITECTURES.items():
        # Include uniform reference rows alongside mixed recipes
        refs = {}
        for ref_q in ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"):
            p = sum(layer_role_params(arch).values())
            gb = p * GGML_BPW[ref_q] / 8.0 / (1024 ** 3) + 0.016
            refs[ref_q] = {
                "estimated_gguf_gib": round(gb, 3),
                "observed_gguf_gb": arch["observed_gguf_gb"].get(ref_q),
                "est_vram_4k_fp16_kv_gib": round(gb + arch["kv_gb_4k_fp16"] + arch["runtime_overhead_gb"], 3),
            }
        recipes_out = []
        for r in MIXED_RECIPE_DEFS:
            est = estimate_recipe_size_vram(arch_key, r)
            cli = build_llama_quantize_args(
                r,
                arch_key=arch_key,
                out_gguf=f"{arch_key}-{r['id']}.gguf",
            )
            recipes_out.append({
                "id": r["id"],
                "description": r["description"],
                "base_quant": r["base_quant"],
                "imatrix_required": r["imatrix_required"],
                "role_dtypes": r["role_dtypes"],
                "edge_layer_boost": r["edge_layer_boost"],
                "estimate": est,
                "llama_quantize_cmd": cli,
            })
        out["architectures"][arch_key] = {
            "hf_id": arch["hf_id"],
            "layers": arch["layers"],
            "tied_lm_head": arch["tied_lm_head"],
            "total_params_b": round(sum(layer_role_params(arch).values()) / 1e9, 3),
            "uniform_references": refs,
            "mixed_recipes": recipes_out,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate selective mixed-precision GGUF recipes.")
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent.parent / "data" / "omega_v9_w3" / "p9" / "mixed_quant_recipes.json"),
    )
    args = ap.parse_args()
    data = generate_all_recipes()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    summary = {
        k: {
            "total_params_b": v["total_params_b"],
            "recipes": {
                r["id"]: {
                    "gguf_gib": r["estimate"]["estimated_gguf_gib"],
                    "avg_bpw": r["estimate"]["avg_bpw"],
                    "vram_4k_fp16_gib": r["estimate"]["est_vram_4k_fp16_kv_gib"],
                    "fits_4gb_fp16": r["estimate"]["fits_4gb_fp16_kv"],
                    "fits_4gb_q8kv": r["estimate"]["fits_4gb_q8_kv"],
                }
                for r in v["mixed_recipes"]
            },
        }
        for k, v in data["architectures"].items()
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
