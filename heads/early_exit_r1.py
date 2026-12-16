"""M2X-R1 (Phase R0.3) — Early Exit Action Gate for Layers [8, 18, 26].

Applies Early Exit specifically to the structured Action Decoder (NOT autoregressive
text decoding), avoiding missing KV-cache states while cutting up to 69% of backbone
layer compute on simple reflex/routine Minecraft decisions (huge win for CPU & 4 GB GPU).

Each exit layer attaches:
  - RMSNorm
  - Lightweight action projection + calibrated confidence head
  - Risk-of-error gate: exits early only when confidence >= threshold AND error_risk <= max_risk
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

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
class EarlyExitResult:
    exit_layer: int
    layers_executed: int
    total_layers: int
    compute_saved_pct: float
    confidence: float
    error_risk: float
    action_logits: Optional[object] = None


if HAS_TORCH:

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * self.weight


    class ExitBranchR1(nn.Module):
        """One intermediate exit attached to layer L of the Transformer."""

        def __init__(self, hidden_dim: int, num_actions: int, bottleneck: int = 256):
            super().__init__()
            self.norm = _RMSNorm(hidden_dim)
            self.proj = nn.Linear(hidden_dim, bottleneck)
            self.action_head = nn.Linear(bottleneck, num_actions)
            self.conf_head = nn.Linear(bottleneck, 1)
            self.risk_head = nn.Linear(bottleneck, 1)

        def forward(self, h: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            z = F.silu(self.proj(self.norm(h)))
            return (
                self.action_head(z),
                torch.sigmoid(self.conf_head(z)).squeeze(-1),
                torch.sigmoid(self.risk_head(z)).squeeze(-1),
            )


    class EarlyExitActionControllerR1(nn.Module):
        """Manages intermediate exits (e.g. layers 8, 18, 26) with distillation + calibration loss."""

        def __init__(
            self,
            hidden_dim: int = 3072,
            num_actions: int = 24,
            exit_layers: Sequence[int] = (8, 18, 26),
            total_layers: int = 26,
            conf_thresholds: Optional[Dict[int, float]] = None,
            max_error_risk: float = 0.20,
        ):
            super().__init__()
            self.exit_layers = tuple(sorted(exit_layers))
            self.total_layers = total_layers
            self.max_error_risk = max_error_risk
            self.conf_thresholds = conf_thresholds or {
                8: 0.90,
                18: 0.78,
                26: 0.0,
            }
            self.branches = nn.ModuleDict(
                {str(l): ExitBranchR1(hidden_dim, num_actions) for l in self.exit_layers}
            )

        def check_exit(self, layer_idx: int, hidden: "torch.Tensor") -> Optional[EarlyExitResult]:
            """Evaluate exit at `layer_idx` (1-indexed). Returns EarlyExitResult if confident enough."""
            key = str(layer_idx)
            if key not in self.branches:
                return None
            logits, conf, risk = self.branches[key](hidden)
            c_val = float(conf.mean().item())
            r_val = float(risk.mean().item())
            thresh = self.conf_thresholds.get(layer_idx, 0.85)
            is_final = layer_idx >= self.exit_layers[-1]
            if is_final or (c_val >= thresh and r_val <= self.max_error_risk):
                saved = max(0.0, 100.0 * (1.0 - layer_idx / float(self.total_layers)))
                return EarlyExitResult(
                    exit_layer=layer_idx,
                    layers_executed=layer_idx,
                    total_layers=self.total_layers,
                    compute_saved_pct=round(saved, 1),
                    confidence=round(c_val, 4),
                    error_risk=round(r_val, 4),
                    action_logits=logits,
                )
            return None

        def compute_distillation_loss(
            self,
            layer_hiddens: Dict[int, "torch.Tensor"],
            target_actions: "torch.Tensor",
            temperature: float = 2.0,
        ) -> Tuple["torch.Tensor", Dict[str, float]]:
            """Joint CE + final-layer KL distillation + confidence/risk calibration loss."""
            final_layer = self.exit_layers[-1]
            final_logits, _, _ = self.branches[str(final_layer)](layer_hiddens[final_layer])
            teacher_probs = F.softmax(final_logits.detach() / temperature, dim=-1)

            total = final_logits.new_tensor(0.0)
            metrics: Dict[str, float] = {}
            for l in self.exit_layers:
                if l not in layer_hiddens:
                    continue
                logits, conf, risk = self.branches[str(l)](layer_hiddens[l])
                ce = F.cross_entropy(logits, target_actions)
                correct = (logits.argmax(dim=-1) == target_actions).float()
                cal_conf = F.mse_loss(conf, correct)
                cal_risk = F.mse_loss(risk, 1.0 - correct)
                loss_l = ce + 0.3 * cal_conf + 0.3 * cal_risk
                if l != final_layer:
                    kl = F.kl_div(
                        F.log_softmax(logits / temperature, dim=-1),
                        teacher_probs,
                        reduction="batchmean",
                    ) * (temperature ** 2)
                    loss_l = loss_l + 0.5 * kl
                total = total + loss_l
                metrics[f"loss_exit_{l}"] = float(loss_l.detach().item())

            metrics["loss_early_exit_total"] = float(total.detach().item())
            return total, metrics
