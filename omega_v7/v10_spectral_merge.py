"""M2X OMEGA v10 — Streaming TIES / DARE-SLERP Spectral HF Checkpoint Merger.

Wraps `omega_v7/v10_p8_algo_innovations.py::ties_dare_merge_state_dicts` for full
HF `safetensors` checkpoints, streaming tensor-by-tensor so peak host RAM stays low
(~12-16 GB on 90 GB L40S VMs even for 4-way merges).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from omega_v7.v10_p8_algo_innovations import ties_dare_merge_state_dicts


def _find_safetensor_shards(model_dir: Path) -> Dict[str, Path]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
        return {k: model_dir / v for k, v in wm.items()}
    single = model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"No model.safetensors found in {model_dir}")
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def _load_tensor(shards: Dict[str, Path], key: str) -> torch.Tensor:
    with safe_open(str(shards[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def merge_hf_checkpoints(
    base_dir: Path,
    model_dirs: List[Path],
    weights: List[float],
    out_dir: Path,
    *,
    method: str = "ties_dare_slerp",
    density: float = 0.50,
    dare_density: float = 0.80,
    scale: float = 0.85,
    slerp_alpha: float = 0.50,
    spectral_preserve: bool = True,
) -> Dict[str, object]:
    t0 = time.time()
    mode_map = {
        "ties_dare_slerp": "ties_dare_slerp",
        "ties": "ties",
        "dare": "dare",
        "slerp": "slerp",
        "delta_linear": "linear_soup",
        "linear_soup": "linear_soup",
    }
    mode = mode_map.get(method, "ties_dare_slerp")
    if len(model_dirs) != len(weights):
        raise ValueError(f"models ({len(model_dirs)}) != weights ({len(weights)})")

    base_shards = _find_safetensor_shards(base_dir)
    spec_shards = [_find_safetensor_shards(d) for d in model_dirs]
    keys = list(base_shards.keys())

    merged_sd: Dict[str, torch.Tensor] = {}
    n_float = 0
    n_verbatim = 0
    for key in keys:
        bt = _load_tensor(base_shards, key)
        if not bt.is_floating_point() or any(key not in s for s in spec_shards):
            merged_sd[key] = bt
            n_verbatim += 1
            continue
        orig_dtype = bt.dtype
        spec_list = [{key: _load_tensor(s, key)} for s in spec_shards]
        out_one, _ = ties_dare_merge_state_dicts(
            spec_list,
            base_sd={key: bt},
            weights=weights,
            mode=mode,
            density=density,
            dare_density=dare_density,
            slerp_alpha=slerp_alpha,
            scale=scale,
            spectral_preserve=(spectral_preserve and bt.ndim == 2 and bt.numel() <= 16_777_216),
        )
        merged_sd[key] = out_one[key].to(dtype=orig_dtype).contiguous()
        n_float += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(merged_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for fname in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "tekken.json",
    ):
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    manifest = {
        "method": method,
        "mode": mode,
        "base_model": str(base_dir),
        "models": [str(d) for d in model_dirs],
        "weights": list(weights),
        "density": density,
        "dare_density": dare_density,
        "scale": scale,
        "slerp_alpha": slerp_alpha,
        "tensors_merged": n_float,
        "tensors_verbatim": n_verbatim,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X v10 Streaming TIES/DARE-SLERP HF Merger")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--models", required=True, help="Comma-separated HF model dirs")
    ap.add_argument("--weights", required=True, help="Comma-separated floats")
    ap.add_argument("--method", default="ties_dare_slerp")
    ap.add_argument("--density", type=float, default=0.50)
    ap.add_argument("--dare-density", type=float, default=0.80)
    ap.add_argument("--scale", type=float, default=0.85)
    ap.add_argument("--slerp-t", type=float, default=0.50)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    model_dirs = [Path(x.strip()) for x in args.models.split(",") if x.strip()]
    weights = [float(x.strip()) for x in args.weights.split(",") if x.strip()]
    m = merge_hf_checkpoints(
        Path(args.base_model),
        model_dirs,
        weights,
        Path(args.out_dir),
        method=args.method,
        density=args.density,
        dare_density=args.dare_density,
        scale=args.scale,
        slerp_alpha=args.slerp_t,
    )
    print(f"[v10-spectral-merge] OK {args.out_dir} ({m['mode']}, {m['tensors_merged']} tensors, {m['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
