"""M2X-R1 (Phase R0.4) — Mixture of LoRA Experts (MoLE).

Preserves the frozen Ministral-3-3B weights intact while adding K lightweight LoRA
experts selected dynamically by a learned router:

    y = W(x) + sum_{i in top_k} g_i(x) * (alpha / r) * B_i(A_i(x))

Includes:
  - Switch-style load balancing auxiliary loss (prevents router collapse)
  - Router z-loss (stabilizes logits in fp16/bf16)
  - Optional shared generalist expert (always active) + specialized routed experts
  - Supports per-observation (batch-1 friendly!) or per-token routing
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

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


if HAS_TORCH:

    class MoLELinear(nn.Module):
        """Drop-in wrapper around a frozen nn.Linear adding K routed LoRA experts."""

        def __init__(
            self,
            base_linear: nn.Linear,
            num_experts: int = 8,
            rank: int = 32,
            alpha: float = 64.0,
            top_k: int = 1,
            dropout: float = 0.05,
            shared_expert: bool = True,
            route_mode: str = "observation",  # "observation" (fast batch-1) | "token"
        ):
            super().__init__()
            self.base_linear = base_linear
            for p in self.base_linear.parameters():
                p.requires_grad = False

            in_f = base_linear.in_features
            out_f = base_linear.out_features
            self.num_experts = num_experts
            self.rank = rank
            self.scaling = alpha / float(rank)
            self.top_k = min(top_k, num_experts)
            self.route_mode = route_mode
            self.drop = nn.Dropout(dropout)

            # Router
            self.router = nn.Linear(in_f, num_experts, bias=False)

            # Routed experts: A [E, r, in_f], B [E, out_f, r] (B zero-init -> exact base preservation at step 0)
            self.lora_A = nn.Parameter(torch.empty(num_experts, rank, in_f))
            self.lora_B = nn.Parameter(torch.zeros(num_experts, out_f, rank))
            for e in range(num_experts):
                nn.init.kaiming_uniform_(self.lora_A[e], a=math.sqrt(5))

            self.shared_expert = shared_expert
            if shared_expert:
                self.shared_A = nn.Parameter(torch.empty(rank // 2, in_f))
                self.shared_B = nn.Parameter(torch.zeros(out_f, rank // 2))
                nn.init.kaiming_uniform_(self.shared_A, a=math.sqrt(5))

            self.last_aux_loss: Optional["torch.Tensor"] = None
            self.last_expert_usage: Optional["torch.Tensor"] = None

        def trainable_param_count(self) -> int:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            """x: [B, T, in_f] or [B, in_f]"""
            base_out = self.base_linear(x)
            was_2d = x.ndim == 2
            x3 = x.unsqueeze(1) if was_2d else x  # [B, T, in_f]
            bsz, seq_len, _ = x3.shape

            # Routing logits
            if self.route_mode == "observation":
                route_in = x3.mean(dim=1)  # [B, in_f]
                router_logits = self.router(route_in)  # [B, E]
                probs = F.softmax(router_logits, dim=-1)
                top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [B, K]
                top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-9)

                # Load-balancing + z-loss
                one_hot = F.one_hot(top_idx[:, 0], self.num_experts).float()
                f_i = one_hot.mean(dim=0)
                p_i = probs.mean(dim=0)
                bal_loss = self.num_experts * torch.sum(f_i * p_i)
                z_loss = torch.mean(torch.logsumexp(router_logits, dim=-1) ** 2)
                self.last_aux_loss = bal_loss + 0.01 * z_loss
                self.last_expert_usage = f_i.detach()

                xd = self.drop(x3)
                delta = torch.zeros_like(base_out if not was_2d else base_out.unsqueeze(1))
                for b in range(bsz):
                    for k in range(self.top_k):
                        e = int(top_idx[b, k].item())
                        w = top_vals[b, k]
                        h = F.linear(xd[b], self.lora_A[e])
                        delta[b] = delta[b] + w * self.scaling * F.linear(h, self.lora_B[e])
            else:
                router_logits = self.router(x3)  # [B, T, E]
                probs = F.softmax(router_logits, dim=-1)
                top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)
                top_vals = top_vals / (top_vals.sum(dim=-1, keepdim=True) + 1e-9)

                one_hot = F.one_hot(top_idx[..., 0], self.num_experts).float()
                f_i = one_hot.mean(dim=(0, 1))
                p_i = probs.mean(dim=(0, 1))
                bal_loss = self.num_experts * torch.sum(f_i * p_i)
                z_loss = torch.mean(torch.logsumexp(router_logits, dim=-1) ** 2)
                self.last_aux_loss = bal_loss + 0.01 * z_loss
                self.last_expert_usage = f_i.detach()

                xd = self.drop(x3)
                # Vectorized expert evaluation for small batch/seq
                all_h = torch.einsum("bti,eri->bter", xd, self.lora_A)
                all_out = torch.einsum("bter,eor->bteo", all_h, self.lora_B) * self.scaling
                mask = torch.zeros_like(probs)
                mask.scatter_(-1, top_idx, top_vals)
                delta = torch.einsum("bteo,bte->bto", all_out, mask)

            if self.shared_expert:
                xd = self.drop(x3)
                sh = F.linear(F.linear(xd, self.shared_A), self.shared_B) * self.scaling
                delta = delta + sh

            if was_2d:
                delta = delta.squeeze(1)
            return base_out + delta


    def collect_mole_aux_loss(module: nn.Module) -> Tuple["torch.Tensor", Dict[str, float]]:
        """Sum load-balancing + z-loss across all MoLELinear layers in a model."""
        losses = []
        for m in module.modules():
            if isinstance(m, MoLELinear) and m.last_aux_loss is not None:
                losses.append(m.last_aux_loss)
        if not losses:
            zero = torch.tensor(0.0)
            return zero, {"mole_aux_loss": 0.0, "mole_layers": 0}
        total = torch.stack(losses).mean()
        return total, {"mole_aux_loss": float(total.detach().item()), "mole_layers": len(losses)}
