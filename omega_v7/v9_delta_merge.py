"""M2X OMEGA v9 — Effective-Weight Delta-Space LoRA Merger.

Merges multiple compatible (or even mixed-rank!) LoRA adapters in full-rank
effective-weight delta space:

    dW_k = (alpha_k / r_k) * (B_k @ A_k)

NEVER averages A_k and B_k tensors separately (which introduces spurious
cross-terms B_i @ A_j).

Supported merge methods:
  - `delta_linear` : exact weighted average W_0 + sum_k w_k * dW_k
                     (mathematically identical to merging each adapter into HF
                     weights first and linearly averaging the HF checkpoints!)
  - `task_arith`   : W_0 + dW_ref + scale * sum_k w_k * (dW_k - dW_ref)
  - `ties`         : Yadav et al. (2023) Trim -> Elect Sign -> Disjoint Mean
  - `dare`         : Yu et al. (2024) Drop-And-REscale (with optional TIES)

Pure NumPy core math works without PyTorch for fast local unit testing;
safetensors / PyTorch I/O automatically activates on GPU nodes (H100).

CLI example:
  python omega_v7/v9_delta_merge.py \
    --base-model /workspace/models/ministral_3b_text \
    --loras rl_r1,rl_r2,dpo_onpol \
    --base-lora dpo_v81_lora \
    --weights 0.35,0.45,0.20 \
    --method ties --scale 0.8 --density 0.5 \
    --out-dir /workspace/runs/omega_v9/merged/ties_v9
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_LORA_A_RE = re.compile(r"^(?P<prefix>.+)\.lora_A(?:\.[^.]+)?\.weight$")
_LORA_B_RE = re.compile(r"^(?P<prefix>.+)\.lora_B(?:\.[^.]+)?\.weight$")


def normalize_weights(weights: Optional[Sequence[float]], n: int) -> List[float]:
    if n <= 0:
        raise ValueError("Need at least one adapter")
    if weights is None:
        return [1.0 / float(n)] * n
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}")
    vals = [float(w) for w in weights]
    if any(w < 0.0 for w in vals):
        raise ValueError(f"Weights must be non-negative: {vals}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"Weights must sum to > 0: {vals}")
    return [w / total for w in vals]


def _normalize_hf_key(lora_prefix: str) -> str:
    """Convert PEFT adapter prefix to canonical HF `*.weight` tensor key."""
    key = lora_prefix
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    if not key.endswith(".weight"):
        key = f"{key}.weight"
    return key


def extract_lora_pairs(
    lora_sd: Dict[str, np.ndarray],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Pair every `lora_A` / `lora_B` tensor in an adapter state dict by HF key."""
    a_map: Dict[str, np.ndarray] = {}
    b_map: Dict[str, np.ndarray] = {}
    for k, arr in lora_sd.items():
        ma = _LORA_A_RE.match(k)
        if ma:
            a_map[_normalize_hf_key(ma.group("prefix"))] = np.asarray(arr, dtype=np.float32)
            continue
        mb = _LORA_B_RE.match(k)
        if mb:
            b_map[_normalize_hf_key(mb.group("prefix"))] = np.asarray(arr, dtype=np.float32)
    keys = sorted(set(a_map.keys()) | set(b_map.keys()))
    pairs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k in keys:
        if k not in a_map or k not in b_map:
            raise ValueError(f"Unpaired LoRA tensor for key {k!r}: has_A={k in a_map}, has_B={k in b_map}")
        pairs[k] = (a_map[k], b_map[k])
    return pairs


def compute_lora_delta_dict(
    lora_sd: Dict[str, np.ndarray],
    *,
    lora_alpha: float,
    r: int,
    use_rslora: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute exact full-rank effective delta matrices `dW = scaling * (B @ A)`."""
    if r <= 0:
        raise ValueError(f"LoRA rank r must be > 0, got {r}")
    scaling = float(lora_alpha) / (float(r) ** 0.5 if use_rslora else float(r))
    pairs = extract_lora_pairs(lora_sd)
    deltas: Dict[str, np.ndarray] = {}
    for hf_key, (mat_a, mat_b) in pairs.items():
        if mat_b.ndim != 2 or mat_a.ndim != 2 or mat_b.shape[1] != mat_a.shape[0]:
            raise ValueError(
                f"Shape mismatch for {hf_key}: B={mat_b.shape}, A={mat_a.shape}"
            )
        deltas[hf_key] = (mat_b @ mat_a) * np.float32(scaling)
    return deltas


def _trim_top_density(tau: np.ndarray, density: float) -> np.ndarray:
    """Keep top-`density` fraction of elements by absolute magnitude; zero the rest."""
    d = float(density)
    if d >= 1.0:
        return tau.copy()
    if d <= 0.0:
        return np.zeros_like(tau, dtype=np.float32)
    flat = np.abs(tau).ravel()
    k = max(1, int(round(d * flat.size)))
    if k >= flat.size:
        return tau.copy()
    # Exact kth largest threshold via np.partition (O(N))
    thresh = float(np.partition(flat, flat.size - k)[flat.size - k])
    if thresh <= 0.0:
        return np.zeros_like(tau, dtype=np.float32)
    mask = np.abs(tau) >= thresh
    # If ties pushed kept count above k, break ties deterministically keeping exact top k
    if int(mask.sum()) > k:
        strict_mask = np.abs(tau) > thresh
        need = k - int(strict_mask.sum())
        tie_idx = np.flatnonzero((np.abs(tau) == thresh).ravel())
        out_flat = np.zeros_like(tau, dtype=np.float32).ravel()
        strict_flat = strict_mask.ravel()
        out_flat[strict_flat] = tau.ravel()[strict_flat]
        if need > 0:
            chosen = tie_idx[:need]
            out_flat[chosen] = tau.ravel()[chosen]
        return out_flat.reshape(tau.shape)
    return np.where(mask, tau, np.float32(0.0)).astype(np.float32, copy=False)


def _ties_combine(
    task_vectors: Sequence[np.ndarray],
    weights: Sequence[float],
    density: float,
) -> np.ndarray:
    trimmed = [_trim_top_density(tv, density) for tv in task_vectors]
    weighted_sum = np.zeros_like(trimmed[0], dtype=np.float32)
    for w, tv in zip(weights, trimmed):
        weighted_sum += np.float32(w) * tv
    elected_sign = np.sign(weighted_sum)  # -1, 0, or +1

    num = np.zeros_like(weighted_sum, dtype=np.float32)
    den = np.zeros_like(weighted_sum, dtype=np.float32)
    for w, tv in zip(weights, trimmed):
        agree = (np.sign(tv) == elected_sign) & (elected_sign != 0.0)
        wf = np.float32(w)
        num += np.where(agree, wf * tv, np.float32(0.0))
        den += np.where(agree, wf, np.float32(0.0))
    return np.where(den > 0.0, num / np.maximum(den, np.float32(1e-12)), np.float32(0.0)).astype(np.float32)


def _dare_drop_rescale(
    tau: np.ndarray,
    density: float,
    rng: np.random.Generator,
) -> np.ndarray:
    d = float(density)
    if d >= 1.0:
        return tau.copy()
    if d <= 0.0:
        raise ValueError(f"DARE density must be in (0, 1], got {density}")
    mask = rng.random(tau.shape) < d
    return np.where(mask, tau / np.float32(d), np.float32(0.0)).astype(np.float32)


def merge_tensor_deltas(
    deltas: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
    *,
    method: str = "delta_linear",
    base_delta: Optional[np.ndarray] = None,
    scale: float = 1.0,
    density: float = 0.5,
    seed: int = 42,
    ties_after_dare: bool = False,
) -> np.ndarray:
    """Merge a list of same-shaped effective weight deltas `dW_k` in float32."""
    if not deltas:
        raise ValueError("deltas must be non-empty")
    ref_shape = deltas[0].shape
    arrs = [np.asarray(d, dtype=np.float32) for d in deltas]
    for idx, a in enumerate(arrs[1:], start=1):
        if a.shape != ref_shape:
            raise ValueError(f"Delta shape mismatch at index {idx}: {a.shape} != {ref_shape}")

    norm_w = normalize_weights(weights, len(arrs))
    ref = (
        np.asarray(base_delta, dtype=np.float32)
        if base_delta is not None
        else np.zeros(ref_shape, dtype=np.float32)
    )
    if ref.shape != ref_shape:
        raise ValueError(f"base_delta shape mismatch: {ref.shape} != {ref_shape}")

    mode = str(method).lower().strip()
    if mode == "delta_linear":
        merged = np.zeros(ref_shape, dtype=np.float32)
        for w, a in zip(norm_w, arrs):
            merged += np.float32(w) * a
        return merged

    task_vecs = [a - ref for a in arrs]
    if mode == "task_arith":
        comb = np.zeros(ref_shape, dtype=np.float32)
        for w, tv in zip(norm_w, task_vecs):
            comb += np.float32(w) * tv
        return ref + np.float32(scale) * comb

    if mode == "ties":
        comb = _ties_combine(task_vecs, norm_w, density=density)
        return ref + np.float32(scale) * comb

    if mode == "dare":
        rng = np.random.default_rng(int(seed))
        rescaled = [_dare_drop_rescale(tv, density=density, rng=rng) for tv in task_vecs]
        if ties_after_dare:
            comb = _ties_combine(rescaled, norm_w, density=1.0)
        else:
            comb = np.zeros(ref_shape, dtype=np.float32)
            for w, tv in zip(norm_w, rescaled):
                comb += np.float32(w) * tv
        return ref + np.float32(scale) * comb

    raise ValueError(f"Unknown delta merge method {method!r}; expected one of delta_linear, task_arith, ties, dare")


def merge_delta_dicts(
    delta_dicts: Sequence[Dict[str, np.ndarray]],
    weights: Optional[Sequence[float]] = None,
    *,
    method: str = "delta_linear",
    base_delta_dict: Optional[Dict[str, np.ndarray]] = None,
    scale: float = 1.0,
    density: float = 0.5,
    seed: int = 42,
    ties_after_dare: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Merge multiple `{hf_key: dW}` dicts in exact effective-weight space."""
    if not delta_dicts:
        raise ValueError("delta_dicts must be non-empty")
    norm_w = normalize_weights(weights, len(delta_dicts))
    all_keys = sorted(set().union(*(d.keys() for d in delta_dicts)))
    if base_delta_dict:
        all_keys = sorted(set(all_keys) | set(base_delta_dict.keys()))

    merged: Dict[str, np.ndarray] = {}
    norms: List[float] = []
    for k_idx, k in enumerate(all_keys):
        ref_arr = base_delta_dict.get(k) if base_delta_dict else None
        shape_hint = ref_arr.shape if ref_arr is not None else next(d[k].shape for d in delta_dicts if k in d)
        per_adapter = [
            d[k] if k in d else np.zeros(shape_hint, dtype=np.float32)
            for d in delta_dicts
        ]
        m = merge_tensor_deltas(
            per_adapter,
            weights=norm_w,
            method=method,
            base_delta=ref_arr,
            scale=scale,
            density=density,
            seed=int(seed) + k_idx,
            ties_after_dare=ties_after_dare,
        )
        merged[k] = m
        norms.append(float(np.linalg.norm(m)))

    stats = {
        "method": str(method).lower().strip(),
        "n_adapters": len(delta_dicts),
        "weights": [round(w, 6) for w in norm_w],
        "scale": float(scale),
        "density": float(density),
        "seed": int(seed),
        "ties_after_dare": bool(ties_after_dare),
        "n_tensors": len(merged),
        "mean_delta_l2": round(float(np.mean(norms)), 6) if norms else 0.0,
        "max_delta_l2": round(float(np.max(norms)), 6) if norms else 0.0,
    }
    return merged, stats


def _load_tensor_file_numpy(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".safetensors":
        try:
            from safetensors import safe_open  # type: ignore

            out: Dict[str, np.ndarray] = {}
            with safe_open(str(path), framework="np") as f:
                for k in f.keys():
                    out[k] = np.asarray(f.get_tensor(k), dtype=np.float32)
            return out
        except Exception:
            import torch  # type: ignore
            from safetensors.torch import load_file  # type: ignore

            sd = load_file(str(path), device="cpu")
            return {k: v.detach().to(torch.float32).numpy() for k, v in sd.items()}

    import torch  # type: ignore

    sd = torch.load(str(path), map_location="cpu", weights_only=True)
    return {k: v.detach().to(torch.float32).numpy() for k, v in sd.items()}


def load_lora_adapter_delta(adapter_dir: Path) -> Dict[str, np.ndarray]:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sf = adapter_dir / "adapter_model.safetensors"
    bn = adapter_dir / "adapter_model.bin"
    if sf.is_file():
        sd = _load_tensor_file_numpy(sf)
    elif bn.is_file():
        sd = _load_tensor_file_numpy(bn)
    else:
        raise FileNotFoundError(f"Missing adapter_model.(safetensors|bin) in {adapter_dir}")
    return compute_lora_delta_dict(
        sd,
        lora_alpha=float(cfg.get("lora_alpha", cfg.get("r", 1))),
        r=int(cfg["r"]),
        use_rslora=bool(cfg.get("use_rslora", False)),
    )


def apply_deltas_to_hf_model(
    base_model_dir: Path,
    merged_deltas: Dict[str, np.ndarray],
    out_dir: Path,
    *,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply merged float32 effective deltas onto base HF checkpoint (single or sharded)."""
    import torch  # type: ignore
    from safetensors.torch import load_file, save_file  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = base_model_dir / "model.safetensors.index.json"
    applied = 0

    def _apply_shard(shard_sd: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal applied
        out_sd: Dict[str, Any] = {}
        for k, t in shard_sd.items():
            if k in merged_deltas:
                orig_dtype = t.dtype
                delta_t = torch.from_numpy(merged_deltas[k]).to(dtype=torch.float32)
                out_sd[k] = (t.to(torch.float32) + delta_t).to(dtype=orig_dtype)
                applied += 1
            else:
                out_sd[k] = t
        return out_sd

    if idx_path.is_file():
        idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(idx_obj["weight_map"].values()))
        for sf_name in shard_files:
            sd = load_file(str(base_model_dir / sf_name), device="cpu")
            save_file(_apply_shard(sd), str(out_dir / sf_name), metadata={"format": "pt"})
        shutil.copy2(idx_path, out_dir / idx_path.name)
    else:
        sf_path = base_model_dir / "model.safetensors"
        if not sf_path.is_file():
            raise FileNotFoundError(f"Expected model.safetensors or index JSON in {base_model_dir}")
        sd = load_file(str(sf_path), device="cpu")
        save_file(_apply_shard(sd), str(out_dir / sf_path.name), metadata={"format": "pt"})

    # Copy configs / tokenizer artifacts cleanly
    skip = {"model.safetensors", "model.safetensors.index.json", "delta_merge_manifest.json"}
    for item in base_model_dir.iterdir():
        if item.is_file() and item.name not in skip and not item.name.endswith(".safetensors"):
            shutil.copy2(item, out_dir / item.name)

    manifest = {
        **(stats or {}),
        "base_model_dir": str(base_model_dir),
        "out_dir": str(out_dir),
        "applied_tensors": applied,
        "expected_tensors": len(merged_deltas),
    }
    if applied != len(merged_deltas):
        missing = sorted(set(merged_deltas.keys()) - set())[:5]
        manifest["warning"] = f"applied {applied}/{len(merged_deltas)} delta tensors (sample: {missing})"
    (out_dir / "delta_merge_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _parse_csv_paths(spec: str) -> List[Path]:
    return [Path(x.strip()) for x in str(spec or "").split(",") if x.strip()]


def _parse_csv_floats(spec: str) -> Optional[List[float]]:
    parts = [x.strip() for x in str(spec or "").split(",") if x.strip()]
    return [float(x) for x in parts] if parts else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9 Effective-Weight Delta-Space LoRA Merger")
    ap.add_argument("--base-model", type=Path, required=True, help="Base HF model directory")
    ap.add_argument("--loras", required=True, help="Comma-separated LoRA adapter directories")
    ap.add_argument("--base-lora", type=Path, default=None, help="Optional reference LoRA for task vectors (dW_k - dW_ref)")
    ap.add_argument("--weights", default="", help="Comma-separated merge weights (auto-normalized)")
    ap.add_argument("--method", default="delta_linear", choices=("delta_linear", "task_arith", "ties", "dare"))
    ap.add_argument("--scale", type=float, default=1.0, help="Task vector scaling factor lambda")
    ap.add_argument("--density", type=float, default=0.5, help="Keep fraction for TIES trim or DARE survival")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for DARE")
    ap.add_argument("--ties-after-dare", action="store_true", help="Apply TIES sign consensus after DARE drop-rescale")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output merged HF checkpoint directory")
    args = ap.parse_args(argv)

    lora_paths = _parse_csv_paths(args.loras)
    weights = _parse_csv_floats(args.weights)
    delta_dicts = [load_lora_adapter_delta(p) for p in lora_paths]
    base_dd = load_lora_adapter_delta(args.base_lora) if args.base_lora else None
    merged_deltas, stats = merge_delta_dicts(
        delta_dicts,
        weights=weights,
        method=args.method,
        base_delta_dict=base_dd,
        scale=args.scale,
        density=args.density,
        seed=args.seed,
        ties_after_dare=args.ties_after_dare,
    )
    stats["lora_dirs"] = [str(p) for p in lora_paths]
    stats["base_lora"] = str(args.base_lora) if args.base_lora else None
    manifest = apply_deltas_to_hf_model(args.base_model, merged_deltas, args.out_dir, stats=stats)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
