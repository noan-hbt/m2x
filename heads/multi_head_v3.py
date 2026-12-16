"""M2X v3 — Multi-Head Auxiliary Pack (5 orthogonal heads on shared hidden state).

Heads:
  1. wake_head        : 4-class router (SILENT / ACT_FAST / THINK / SPEAK)
  2. value_head       : [success_prob, survival_prob] in [0, 1] (Best-of-N & GRPO critic)
  3. uncertainty_head : [epistemic_unc, action_fail_risk] in [0, 1] (INV-P / VPC calibration)
  4. surprise_head    : [shock, novelty] in [0, 1]
                        - shock   : immediate reflex HALT / interrupt on danger or unexpected failure
                        - novelty : epistemic surprise feeding F10 curiosity & M4 memory pinning
  5. mtp_head         : Multi-Token Prediction (k=2 future DSL tokens on compact DSL vocab,
                        ~3 MB instead of ~400 MB on full 131k vocab)

Design constraints:
  - PyTorch training module (`M2XMultiHeadPack`) with homoscedastic uncertainty loss weighting
    (Kendall et al.) so the 5 heads auto-balance gradients and do not interfere.
  - Pure-Python / optional-NumPy lightweight runtime (`LightweightMultiHeadRuntime`) that loads
    exported `.json` / `.npz` weights (< 2 MB) and runs in < 1 ms on CPU-only / 4 GB GPU rigs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

WAKE_MODES = ("SILENT", "ACT_FAST", "THINK", "SPEAK")

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    HAS_TORCH = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


@dataclass
class MultiHeadDecision:
    wake_mode: str
    wake_probs: Dict[str, float]
    success_prob: float
    survival_prob: float
    value_score: float
    epistemic_unc: float
    action_fail_risk: float
    shock: float
    novelty: float
    force_halt: bool
    pin_m4: bool
    replay_priority: float
    mtp_top_ids: List[List[int]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def fuse_head_outputs(
    wake_probs: Sequence[float],
    success_prob: float,
    survival_prob: float,
    epistemic_unc: float,
    action_fail_risk: float,
    shock: float,
    novelty: float,
    mtp_top_ids: Optional[List[List[int]]] = None,
    shock_halt_threshold: float = 0.75,
    unc_think_threshold: float = 0.65,
    pin_novelty_threshold: float = 0.65,
) -> MultiHeadDecision:
    """Fuse the 5 head predictions into a single coherent runtime decision."""
    probs_map = {WAKE_MODES[i]: round(float(wake_probs[i]), 4) for i in range(len(WAKE_MODES))}
    best_idx = max(range(len(WAKE_MODES)), key=lambda i: wake_probs[i])
    mode = WAKE_MODES[best_idx]

    force_halt = shock >= shock_halt_threshold
    if force_halt:
        mode = "THINK" if epistemic_unc >= unc_think_threshold else "ACT_FAST"
    elif mode == "ACT_FAST" and (epistemic_unc >= unc_think_threshold or action_fail_risk >= 0.70):
        mode = "THINK"

    value_score = 0.60 * success_prob + 0.40 * survival_prob
    pin_m4 = (novelty >= pin_novelty_threshold) or (shock >= 0.70)
    replay_priority = min(1.0, 0.50 * shock + 0.30 * novelty + 0.20 * epistemic_unc)

    return MultiHeadDecision(
        wake_mode=mode,
        wake_probs=probs_map,
        success_prob=round(float(success_prob), 4),
        survival_prob=round(float(survival_prob), 4),
        value_score=round(float(value_score), 4),
        epistemic_unc=round(float(epistemic_unc), 4),
        action_fail_risk=round(float(action_fail_risk), 4),
        shock=round(float(shock), 4),
        novelty=round(float(novelty), 4),
        force_halt=bool(force_halt),
        pin_m4=bool(pin_m4),
        replay_priority=round(float(replay_priority), 4),
        mtp_top_ids=mtp_top_ids or [],
    )


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(xs: Sequence[float]) -> List[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _silu(x: float) -> float:
    return x * _sigmoid(x)


def _mlp_forward_py(
    x: Sequence[float],
    w1: Sequence[Sequence[float]],
    b1: Sequence[float],
    w2: Sequence[Sequence[float]],
    b2: Sequence[float],
) -> List[float]:
    """2-layer SiLU MLP in pure Python (or NumPy fast-path if available)."""
    if np is not None:
        xv = np.asarray(x, dtype=np.float32)
        h = np.asarray(w1, dtype=np.float32) @ xv + np.asarray(b1, dtype=np.float32)
        h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
        out = np.asarray(w2, dtype=np.float32) @ h + np.asarray(b2, dtype=np.float32)
        return [float(v) for v in out.tolist()]

    h = []
    for row, bias in zip(w1, b1):
        acc = bias
        for a, b in zip(row, x):
            acc += a * b
        h.append(_silu(acc))
    out = []
    for row, bias in zip(w2, b2):
        acc = bias
        for a, b in zip(row, h):
            acc += a * b
        out.append(acc)
    return out


class LightweightMultiHeadRuntime:
    """CPU-friendly (< 1 ms) inference runtime for exported M2X multi-head weights.

    Works with zero PyTorch dependency (pure stdlib fallback, NumPy fast-path).
    """

    def __init__(self, weights: Dict[str, Any]):
        self.hidden_dim: int = int(weights["hidden_dim"])
        self.dsl_vocab_size: int = int(weights["dsl_vocab_size"])
        self.mtp_steps: int = int(weights.get("mtp_steps", 2))
        self.heads: Dict[str, Any] = weights["heads"]

    @classmethod
    def load(cls, path: Path) -> "LightweightMultiHeadRuntime":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def predict(self, hidden_vec: Sequence[float], top_k_mtp: int = 3) -> MultiHeadDecision:
        if len(hidden_vec) != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {len(hidden_vec)}")

        def run_head(name: str) -> List[float]:
            hd = self.heads[name]
            return _mlp_forward_py(hidden_vec, hd["w1"], hd["b1"], hd["w2"], hd["b2"])

        wake_probs = _softmax(run_head("wake"))
        val_raw = run_head("value")
        unc_raw = run_head("uncertainty")
        surp_raw = run_head("surprise")

        mtp_top_ids: List[List[int]] = []
        for k in range(self.mtp_steps):
            key = f"mtp_{k}"
            if key in self.heads:
                logits = run_head(key)
                ranked = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
                mtp_top_ids.append(ranked[:top_k_mtp])

        return fuse_head_outputs(
            wake_probs=wake_probs,
            success_prob=_sigmoid(val_raw[0]),
            survival_prob=_sigmoid(val_raw[1]),
            epistemic_unc=_sigmoid(unc_raw[0]),
            action_fail_risk=_sigmoid(unc_raw[1]),
            shock=_sigmoid(surp_raw[0]),
            novelty=_sigmoid(surp_raw[1]),
            mtp_top_ids=mtp_top_ids,
        )


if HAS_TORCH:

    class _MLPHead(nn.Module):
        def __init__(self, in_dim: int, mid_dim: int, out_dim: int):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, mid_dim)
            self.fc2 = nn.Linear(mid_dim, out_dim)

        def forward(self, h: "torch.Tensor") -> "torch.Tensor":
            return self.fc2(F.silu(self.fc1(h)))

        def export_dict(self) -> Dict[str, Any]:
            return {
                "w1": self.fc1.weight.detach().cpu().float().tolist(),
                "b1": self.fc1.bias.detach().cpu().float().tolist(),
                "w2": self.fc2.weight.detach().cpu().float().tolist(),
                "b2": self.fc2.bias.detach().cpu().float().tolist(),
            }

    class M2XMultiHeadPack(nn.Module):
        """5 orthogonal heads attached to the last hidden state of Ministral-3-3B (or any trunk)."""

        def __init__(
            self,
            hidden_dim: int = 3072,
            dsl_vocab_size: int = 256,
            mtp_steps: int = 2,
        ):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.dsl_vocab_size = dsl_vocab_size
            self.mtp_steps = mtp_steps

            self.wake_head = _MLPHead(hidden_dim, 128, len(WAKE_MODES))
            self.value_head = _MLPHead(hidden_dim, 128, 2)
            self.uncertainty_head = _MLPHead(hidden_dim, 64, 2)
            self.surprise_head = _MLPHead(hidden_dim, 128, 2)
            self.mtp_heads = nn.ModuleList(
                [_MLPHead(hidden_dim, 192, dsl_vocab_size) for _ in range(mtp_steps)]
            )
            # Kendall homoscedastic uncertainty log-variances for automatic loss balancing (5 tasks)
            self.log_vars = nn.Parameter(torch.zeros(5))

        def param_count(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def forward(self, hidden: "torch.Tensor") -> Dict[str, Any]:
            return {
                "wake_logits": self.wake_head(hidden),
                "value_logits": self.value_head(hidden),
                "uncertainty_logits": self.uncertainty_head(hidden),
                "surprise_logits": self.surprise_head(hidden),
                "mtp_logits": [head(hidden) for head in self.mtp_heads],
            }

        def compute_loss(
            self,
            hidden: "torch.Tensor",
            targets: Dict[str, "torch.Tensor"],
        ) -> Tuple["torch.Tensor", Dict[str, float]]:
            """Auto-balanced multi-head loss (supports partial/missing targets per batch)."""
            out = self.forward(hidden)
            losses: List[Tuple[int, "torch.Tensor"]] = []
            metrics: Dict[str, float] = {}

            if "wake_label" in targets:
                l_wake = F.cross_entropy(out["wake_logits"], targets["wake_label"])
                losses.append((0, l_wake))
                metrics["loss_wake"] = float(l_wake.detach().item())

            if "value_target" in targets:
                l_val = F.binary_cross_entropy_with_logits(out["value_logits"], targets["value_target"])
                losses.append((1, l_val))
                metrics["loss_value"] = float(l_val.detach().item())

            if "uncertainty_target" in targets:
                l_unc = F.binary_cross_entropy_with_logits(
                    out["uncertainty_logits"], targets["uncertainty_target"]
                )
                losses.append((2, l_unc))
                metrics["loss_uncertainty"] = float(l_unc.detach().item())

            if "surprise_target" in targets:
                l_surp = F.binary_cross_entropy_with_logits(
                    out["surprise_logits"], targets["surprise_target"]
                )
                losses.append((3, l_surp))
                metrics["loss_surprise"] = float(l_surp.detach().item())

            if "mtp_targets" in targets and len(self.mtp_heads) > 0:
                mtp_t = targets["mtp_targets"]  # [B, mtp_steps]
                l_mtp = sum(
                    F.cross_entropy(out["mtp_logits"][k], mtp_t[:, k], ignore_index=-100)
                    for k in range(min(self.mtp_steps, mtp_t.shape[1]))
                ) / float(self.mtp_steps)
                losses.append((4, l_mtp))
                metrics["loss_mtp"] = float(l_mtp.detach().item())

            if not losses:
                zero = hidden.sum() * 0.0
                return zero, metrics

            total = hidden.new_tensor(0.0)
            for idx, l_task in losses:
                lv = torch.clamp(self.log_vars[idx], -4.0, 4.0)
                total = total + torch.exp(-lv) * l_task + 0.5 * lv

            metrics["loss_total"] = float(total.detach().item())
            return total, metrics

        def export_lightweight(self, out_path: Path) -> Path:
            payload: Dict[str, Any] = {
                "hidden_dim": self.hidden_dim,
                "dsl_vocab_size": self.dsl_vocab_size,
                "mtp_steps": self.mtp_steps,
                "param_count": self.param_count(),
                "heads": {
                    "wake": self.wake_head.export_dict(),
                    "value": self.value_head.export_dict(),
                    "uncertainty": self.uncertainty_head.export_dict(),
                    "surprise": self.surprise_head.export_dict(),
                },
            }
            for k, head in enumerate(self.mtp_heads):
                payload["heads"][f"mtp_{k}"] = head.export_dict()
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload), encoding="utf-8")
            return out_path
