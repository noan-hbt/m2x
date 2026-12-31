"""FP32 Linear Adapter Soup for M2X-LUMEN (`lumen_adapters.pt`)."""
from __future__ import annotations

import argparse
import pathlib
from typing import List, Sequence

import torch


def build_adapter_soup(paths: Sequence[pathlib.Path], weights: Sequence[float], out_path: pathlib.Path) -> None:
    if len(paths) != len(weights) or not paths:
        raise ValueError("Provide matching non-empty --adapters and --weights")
    w_sum = sum(float(w) for w in weights)
    if w_sum <= 0.0:
        raise ValueError("Weights must sum to > 0")
    norm_w = [float(w) / w_sum for w in weights]

    acc: dict[str, torch.Tensor] = {}
    for p, w in zip(paths, norm_w):
        sd = torch.load(str(p), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
            sd = sd["state_dict"]
        for k, v in sd.items():
            t = v.detach().float() * w
            if k in acc:
                acc[k] = acc[k] + t
            else:
                acc[k] = t.clone()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(acc, str(out_path))
    print(f"[adapter_soup] wrote {len(acc)} FP32 tensors to {out_path} from {len(paths)} checkpoints (weights={[round(x, 3) for x in norm_w]})")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args(argv)
    build_adapter_soup(args.adapters, args.weights, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
