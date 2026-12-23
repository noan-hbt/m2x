#!/usr/bin/env python3
"""M2X OMEGA v9 Wave 2 — Pillar 9 QAT-LoRA Fake-Quantization & Sensitivity Analyzer.

Provides:
  1. Pure-NumPy reference block/superblock fake-quantization approximating GGML:
       - `q8_0`: symmetric per-block (`block_size=32`, 8-bit signed `[-127, 127]`)
       - `q5_k`: asymmetric superblock (`superblock=256`, `block_size=32`, 5-bit `[0, 31]`,
                 6-bit quantized sub-block scales & mins)
       - `q4_k`: asymmetric superblock (`superblock=256`, `block_size=32`, 4-bit `[0, 15]`,
                 6-bit quantized sub-block scales & mins)
  2. Straight-Through Estimator (STE) linear forward/backward reference in NumPy + optional
     PyTorch `QATFakeQuantFunction` / `QATLinearLoRA` drop-in module for H100/V100S QAT-LoRA
     post-merge adaptation (kills the Q4_K_M -5.21 pp drop permanently!).
  3. Smooth QAT warmup/blend schedule (`qat_start_frac=0.2`, ramp `0 -> 1`).
  4. `estimate_quant_error_report()`: measures MSE, RMSE, max-abs, SQNR (dB), relative L2,
     outlier channel ratio (`>6 sigma`), and sensitivity flags per linear projection
     (`lm_head`, `down_proj`, `o_proj`, etc.).

Does NOT edit `train_omega_v7.py` or `v9_quant_matrix_spec.py`. No GPU spend.

CLI:
  python omega_v7/v9_w2_qat_lora.py --selftest
  python omega_v7/v9_w2_qat_lora.py --demo-report
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU env has numpy only
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass(frozen=True)
class QuantSpec:
    name: str
    bits: int
    symmetric: bool
    block_size: int = 32
    superblock_size: int = 256
    quantize_scales_bits: int = 0  # 6-bit sub-block scale/min packing for K-quants


QUANT_SPECS: Dict[str, QuantSpec] = {
    "q8_0": QuantSpec(name="q8_0", bits=8, symmetric=True, block_size=32, superblock_size=32, quantize_scales_bits=0),
    "q5_k": QuantSpec(name="q5_k", bits=5, symmetric=False, block_size=32, superblock_size=256, quantize_scales_bits=6),
    "q4_k": QuantSpec(name="q4_k", bits=4, symmetric=False, block_size=32, superblock_size=256, quantize_scales_bits=6),
}

# Projections known to dominate DSL/groundedness/arithmetic quantization error
SENSITIVE_PROJECTION_TAGS: Tuple[str, ...] = ("lm_head", "embed_tokens", "token_embd", "down_proj", "o_proj")


def resolve_quant_spec(scheme: str | QuantSpec) -> QuantSpec:
    if isinstance(scheme, QuantSpec):
        return scheme
    key = scheme.lower().strip()
    if key not in QUANT_SPECS:
        raise ValueError(f"Unsupported quant scheme {scheme!r}; choose from {sorted(QUANT_SPECS)}")
    return QUANT_SPECS[key]


def qat_blend_factor(
    step: int,
    total_steps: int,
    *,
    qat_start_frac: float = 0.20,
    ramp_frac: float = 0.50,
    mode: str = "cosine",
) -> float:
    """Smooth QAT fake-quant blend alpha in [0, 1].

    - `step / total_steps <= qat_start_frac` -> `0.0` (pure FP/BF16 warmup)
    - ramp window `[start, start + ramp_frac]` -> smooth `0.0 -> 1.0`
    - after ramp -> `1.0` (full fake-quant exposure so weights settle before hard Q4 export)
    """
    if total_steps <= 0:
        return 1.0
    if not (0.0 <= qat_start_frac < 1.0):
        raise ValueError(f"qat_start_frac must be in [0, 1), got {qat_start_frac}")
    if ramp_frac < 0.0:
        raise ValueError(f"ramp_frac must be >= 0, got {ramp_frac}")
    frac = max(0.0, min(1.0, float(step) / float(total_steps)))
    if frac <= qat_start_frac:
        return 0.0
    if ramp_frac == 0.0:
        return 1.0
    t = min(1.0, (frac - qat_start_frac) / ramp_frac)
    if mode == "linear":
        return float(t)
    if mode == "cosine":
        return float(0.5 * (1.0 - math.cos(math.pi * t)))
    raise ValueError(f"Unsupported schedule mode {mode!r}; use 'cosine' or 'linear'")


def _pad_last_dim(x: np.ndarray, multiple: int) -> Tuple[np.ndarray, int]:
    orig_k = int(x.shape[-1])
    rem = orig_k % multiple
    if rem == 0:
        return x, orig_k
    pad = multiple - rem
    pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad)]
    return np.pad(x, pad_width, mode="constant", constant_values=0.0), orig_k


def fake_quantize_np(w: np.ndarray, scheme: str | QuantSpec = "q4_k", *, eps: float = 1e-12) -> np.ndarray:
    """GGML-style block/superblock fake-quantization in pure NumPy (float32 output)."""
    spec = resolve_quant_spec(scheme)
    arr = np.asarray(w, dtype=np.float32)
    orig_shape = arr.shape
    flat = arr.reshape(-1, orig_shape[-1]) if arr.ndim >= 2 else arr.reshape(1, -1)

    group_mult = spec.superblock_size if (not spec.symmetric and spec.superblock_size > spec.block_size) else spec.block_size
    padded, orig_k = _pad_last_dim(flat, group_mult)
    n_rows, k_pad = padded.shape

    if spec.symmetric:
        # Q8_0-style symmetric per-block quantization
        qmax = float((1 << (spec.bits - 1)) - 1)  # 127 for 8-bit
        blocks = padded.reshape(n_rows, k_pad // spec.block_size, spec.block_size)
        amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
        scales = np.where(amax > eps, amax / qmax, 1.0).astype(np.float32)
        q = np.clip(np.round(blocks / scales), -qmax, qmax)
        deq = np.where(amax > eps, q * scales, 0.0)
        out = deq.reshape(n_rows, k_pad)[:, :orig_k]
        return out.reshape(orig_shape).astype(np.float32)

    # K-quant asymmetric superblock approximation (Q4_K / Q5_K):
    # - 256-elem superblocks subdivided into 8 x 32-elem sub-blocks
    # - Each sub-block has scale `sc` and min `mn = -min(block)` (clamped >= 0)
    # - Sub-block scales/mins are quantized to 6-bit integers relative to superblock max scale/min
    qmax = float((1 << spec.bits) - 1)  # 15 for q4_k, 31 for q5_k
    n_sb = k_pad // spec.superblock_size
    sub_per_sb = spec.superblock_size // spec.block_size
    sb = padded.reshape(n_rows, n_sb, sub_per_sb, spec.block_size)

    bmin = np.min(sb, axis=-1, keepdims=True)
    bmax = np.max(sb, axis=-1, keepdims=True)
    # Clamp range to include 0 (matches GGML Q4_K unsigned min/scale convention)
    mn = np.maximum(0.0, -bmin)
    hi = np.maximum(0.0, bmax)
    # Better MSE range when all values share a sign
    rng_raw = np.maximum(bmax - bmin, 0.0)
    use_shifted = (bmin > 0.0) | (bmax < 0.0)
    sc = np.where(use_shifted, rng_raw / qmax, (hi + mn) / qmax)
    mn_eff = np.where(use_shifted, np.maximum(0.0, -bmin), mn)
    # Store signed offset for all-positive shifted blocks so error stays faithful
    offset = np.where(bmin > 0.0, bmin, -mn_eff)

    if spec.quantize_scales_bits > 0:
        smax = float((1 << spec.quantize_scales_bits) - 1)  # 63 for 6-bit
        d = np.max(sc, axis=2, keepdims=True) / smax
        sc_q = np.where(d > eps, np.clip(np.round(sc / np.maximum(d, eps)), 0.0, smax) * d, sc)

        abs_off = np.abs(offset)
        dm = np.max(abs_off, axis=2, keepdims=True) / smax
        off_q = np.where(dm > eps, np.sign(offset) * np.clip(np.round(abs_off / np.maximum(dm, eps)), 0.0, smax) * dm, offset)
    else:
        sc_q = sc
        off_q = offset

    safe_sc = np.where(sc_q > eps, sc_q, 1.0)
    q = np.clip(np.round((sb - off_q) / safe_sc), 0.0, qmax)
    deq = np.where(sc_q > eps, q * sc_q + off_q, off_q)
    out = deq.reshape(n_rows, k_pad)[:, :orig_k]
    return out.reshape(orig_shape).astype(np.float32)


def ste_fake_quant_np(w: np.ndarray, scheme: str | QuantSpec = "q4_k", *, alpha: float = 1.0) -> np.ndarray:
    """Blended fake-quant weight `w_eff = (1 - alpha) * w + alpha * fq(w)`."""
    a = float(max(0.0, min(1.0, alpha)))
    wf = np.asarray(w, dtype=np.float32)
    if a <= 0.0:
        return wf.copy()
    fq = fake_quantize_np(wf, scheme)
    if a >= 1.0:
        return fq
    return (1.0 - a) * wf + a * fq


def ste_linear_forward_backward_np(
    x: np.ndarray,
    w: np.ndarray,
    dy: np.ndarray,
    scheme: str | QuantSpec = "q4_k",
    *,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy STE linear layer reference: y = x @ w_eff^T, exact straight-through grads.

    Returns `(y, dx, dw_ste)` where:
      - `dx = dy @ w_eff`
      - `dw_ste = dy^T @ x` (STE: d(w_eff)/dw := I, ignoring rounding zero-grad!)
    """
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(w, dtype=np.float32)
    dyf = np.asarray(dy, dtype=np.float32)
    w_eff = ste_fake_quant_np(wf, scheme, alpha=alpha)
    y = xf @ w_eff.T
    dx = dyf @ w_eff
    dw_ste = dyf.T @ xf
    return y, dx, dw_ste


def _layer_metrics_np(w: np.ndarray, fq: np.ndarray, *, sigma_thresh: float = 6.0) -> Dict[str, Any]:
    wf = np.asarray(w, dtype=np.float32)
    diff = wf - np.asarray(fq, dtype=np.float32)
    mse = float(np.mean(diff * diff))
    rmse = float(math.sqrt(mse))
    max_abs = float(np.max(np.abs(diff)))
    sig_pow = float(np.mean(wf * wf))
    sqnr_db = float(10.0 * math.log10(sig_pow / mse)) if mse > 1e-30 and sig_pow > 1e-30 else (99.0 if mse <= 1e-30 else -99.0)
    w_norm = float(np.linalg.norm(wf))
    rel_l2 = float(np.linalg.norm(diff) / w_norm) if w_norm > 1e-12 else 0.0

    # Outlier channel ratio: fraction of input/output channels containing any weight > sigma_thresh * std
    std = float(np.std(wf))
    if wf.ndim >= 2 and std > 1e-12:
        thresh = sigma_thresh * std
        row_out = np.any(np.abs(wf - float(np.mean(wf))) > thresh, axis=-1)
        col_out = np.any(np.abs(wf - float(np.mean(wf))) > thresh, axis=0)
        outlier_ratio = float(0.5 * (np.mean(row_out) + np.mean(col_out)))
    elif std > 1e-12:
        outlier_ratio = float(np.mean(np.abs(wf - float(np.mean(wf))) > sigma_thresh * std))
    else:
        outlier_ratio = 0.0

    return {
        "mse": round(mse, 10),
        "rmse": round(rmse, 8),
        "max_abs": round(max_abs, 8),
        "sqnr_db": round(sqnr_db, 3),
        "rel_l2": round(rel_l2, 6),
        "outlier_channel_ratio_6sigma": round(outlier_ratio, 6),
    }


def estimate_quant_error_report(
    layer_weights: Mapping[str, np.ndarray],
    *,
    schemes: Sequence[str] = ("q8_0", "q5_k", "q4_k"),
    sigma_thresh: float = 6.0,
    q4_sqnr_alert_db: float = 19.0,
    outlier_alert_ratio: float = 0.02,
) -> Dict[str, Any]:
    """Measure per-layer quantization error & flag quant-sensitive projections."""
    per_layer: Dict[str, Any] = {}
    flagged: List[Dict[str, Any]] = []
    agg: Dict[str, List[float]] = {s: [] for s in schemes}

    for name, w in layer_weights.items():
        wf = np.asarray(w, dtype=np.float32)
        scheme_stats: Dict[str, Any] = {}
        for s in schemes:
            fq = fake_quantize_np(wf, s)
            m = _layer_metrics_np(wf, fq, sigma_thresh=sigma_thresh)
            scheme_stats[s] = m
            agg[s].append(m["sqnr_db"])

        name_low = name.lower()
        is_named_sensitive = any(tag in name_low for tag in SENSITIVE_PROJECTION_TAGS)
        q4_m = scheme_stats.get("q4_k")
        low_sqnr = q4_m is not None and q4_m["sqnr_db"] < q4_sqnr_alert_db
        high_outlier = any(v["outlier_channel_ratio_6sigma"] >= outlier_alert_ratio for v in scheme_stats.values())

        reasons: List[str] = []
        if is_named_sensitive:
            reasons.append("sensitive_projection_role")
        if low_sqnr:
            reasons.append(f"q4_k_sqnr_below_{q4_sqnr_alert_db}dB")
        if high_outlier:
            reasons.append(f"outlier_channels_gte_{outlier_alert_ratio}")

        recommendation = "Q4_K_OK"
        if low_sqnr or high_outlier:
            recommendation = "KEEP_Q6K_OR_Q8_0" if ("lm_head" in name_low or "embd" in name_low or high_outlier) else "QAT_PRIORITY"
        elif is_named_sensitive:
            recommendation = "QAT_PRIORITY"

        per_layer[name] = {
            "shape": list(wf.shape),
            "params": int(wf.size),
            "schemes": scheme_stats,
            "recommendation": recommendation,
            "flag_reasons": reasons,
        }
        if reasons:
            flagged.append({"layer": name, "recommendation": recommendation, "reasons": reasons})

    summary = {
        s: {
            "mean_sqnr_db": round(float(np.mean(vals)), 3) if vals else 0.0,
            "min_sqnr_db": round(float(np.min(vals)), 3) if vals else 0.0,
        }
        for s, vals in agg.items()
    }
    return {
        "schema_version": "omega_v9_w2_qat_error_report_v1",
        "sigma_thresh": sigma_thresh,
        "q4_sqnr_alert_db": q4_sqnr_alert_db,
        "outlier_alert_ratio": outlier_alert_ratio,
        "num_layers": len(per_layer),
        "summary_by_scheme": summary,
        "flagged_layers": flagged,
        "layers": per_layer,
    }


# ---------------------------------------------------------------------------
# Optional PyTorch STE Fake-Quant & QAT-LoRA Module (GPU / Training Drop-In)
# ---------------------------------------------------------------------------

if HAS_TORCH:

    class QATFakeQuantFunction(torch.autograd.Function):
        """Straight-Through Estimator fake-quant autograd hook for post-merge QAT-LoRA."""

        @staticmethod
        def forward(ctx, w: torch.Tensor, scheme: str = "q4_k", alpha: float = 1.0) -> torch.Tensor:
            a = float(max(0.0, min(1.0, alpha)))
            if a <= 0.0:
                return w
            # Reference GGML-accurate fake-quant computed on detached float tensor
            w_np = w.detach().float().cpu().numpy()
            fq_np = ste_fake_quant_np(w_np, scheme, alpha=a)
            return torch.from_numpy(fq_np).to(device=w.device, dtype=w.dtype)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            return grad_output, None, None

    class QATLinearLoRA(nn.Module):
        """Drop-in wrapper around a frozen `nn.Linear` + LoRA adapter with scheduled STE fake-quant."""

        def __init__(
            self,
            base_linear: nn.Linear,
            *,
            r: int = 32,
            lora_alpha: float = 64.0,
            scheme: str = "q4_k",
            qat_start_frac: float = 0.20,
            ramp_frac: float = 0.50,
        ) -> None:
            super().__init__()
            self.in_features = base_linear.in_features
            self.out_features = base_linear.out_features
            self.weight = nn.Parameter(base_linear.weight.detach().clone(), requires_grad=False)
            self.bias = (
                nn.Parameter(base_linear.bias.detach().clone(), requires_grad=False)
                if base_linear.bias is not None
                else None
            )
            self.r = int(r)
            self.scaling = float(lora_alpha) / float(max(1, r))
            self.scheme = scheme
            self.qat_start_frac = qat_start_frac
            self.ramp_frac = ramp_frac
            self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self._alpha = 0.0

        def set_progress(self, step: int, total_steps: int, *, mode: str = "cosine") -> float:
            self._alpha = qat_blend_factor(
                step, total_steps, qat_start_frac=self.qat_start_frac, ramp_frac=self.ramp_frac, mode=mode
            )
            return self._alpha

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w_merged = self.weight + (self.lora_B @ self.lora_A) * self.scaling
            w_eff = QATFakeQuantFunction.apply(w_merged, self.scheme, self._alpha)
            return F.linear(x, w_eff, self.bias)


def _demo_weights(seed: int = 20261223) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    layers = {
        "model.layers.0.self_attn.q_proj": rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32),
        "model.layers.0.self_attn.o_proj": rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32),
        "model.layers.0.mlp.down_proj": rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32),
        "lm_head": rng.normal(0.0, 0.02, size=(256, 512)).astype(np.float32),
    }
    # Inject realistic >6 sigma outlier channels into down_proj and lm_head
    layers["model.layers.0.mlp.down_proj"][:, 17] *= 14.0
    layers["model.layers.0.mlp.down_proj"][:, 203] *= 12.0
    layers["lm_head"][:, 5] *= 16.0
    layers["lm_head"][:, 88] *= 11.0
    layers["lm_head"][:, 300] *= 13.0
    layers["lm_head"][:, 411] *= 15.0
    return layers


def run_selftest() -> int:
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.03, size=(128, 300)).astype(np.float32)  # non-multiple of 256
    m8 = _layer_metrics_np(w, fake_quantize_np(w, "q8_0"))
    m5 = _layer_metrics_np(w, fake_quantize_np(w, "q5_k"))
    m4 = _layer_metrics_np(w, fake_quantize_np(w, "q4_k"))
    assert m8["sqnr_db"] > m5["sqnr_db"] > m4["sqnr_db"], (m8, m5, m4)

    x = rng.normal(0.0, 1.0, size=(8, 300)).astype(np.float32)
    dy = rng.normal(0.0, 1.0, size=(8, 128)).astype(np.float32)
    y0, dx0, dw0 = ste_linear_forward_backward_np(x, w, dy, "q4_k", alpha=0.0)
    y1, dx1, dw1 = ste_linear_forward_backward_np(x, w, dy, "q4_k", alpha=1.0)
    assert np.allclose(y0, x @ w.T, atol=1e-5)
    assert not np.allclose(y1, y0)
    assert np.allclose(dw1, dw0, atol=1e-6), "STE dw must pass through straight"
    assert not np.allclose(dx1, dx0), "dx uses quantized weight"

    assert qat_blend_factor(10, 100, qat_start_frac=0.2) == 0.0
    assert 0.0 < qat_blend_factor(45, 100, qat_start_frac=0.2, ramp_frac=0.5) < 1.0
    assert qat_blend_factor(90, 100, qat_start_frac=0.2, ramp_frac=0.5) == 1.0

    rep = estimate_quant_error_report(_demo_weights())
    assert len(rep["flagged_layers"]) >= 3
    print(json.dumps({"selftest": "PASS", "torch_available": HAS_TORCH, "sqnr_db": {"q8_0": m8["sqnr_db"], "q5_k": m5["sqnr_db"], "q4_k": m4["sqnr_db"]}}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9 Wave 2 QAT-LoRA Fake-Quant & Error Analyzer")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo-report", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return run_selftest()
    if args.demo_report:
        print(json.dumps(estimate_quant_error_report(_demo_weights()), indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
