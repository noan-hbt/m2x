"""M2X-LUMEN World-State Slot Cross-Attention & Differential Attention (Squad S1).

Implements:
- `RMSNorm`: FP32-stable root mean square layer normalization.
- `WorldStateSlotProjector`: projects `[B, 32, 32]` structured world-state slots
  with learned 5-band slot-type embeddings + slot positional embeddings into `d_model`.
- `WorldStateSlotCrossAttention`: zero-init gated (`gamma=0.0`, `tanh(0)==0`)
  cross-attention over structured world-state slots preserving exact step-0 identity.
- `DifferentialAttention`: Ye et al. (2024) differential attention
  `softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))` with per-head
  RMSNorm to cancel stale `<obs>` attention noise.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SLOT_COUNT: int = 32
SLOT_DIM: int = 32
NUM_SLOT_BANDS: int = 5

# Contract slot bands from lumen/CONTRACTS.md:
#   0..7   inventory / equipped tool / durability
#   8..15  opened chests / furnaces + freshness timestamps
#   16..21 local 3D geometry (height, water/lava adj, shelter, reach)
#   22..25 vitals (HP, food, O2, fire, time-of-day) & nearby threats
#   26..31 players, authority (owner/ally/intruder), active/cancelled tasks
SLOT_BAND_RANGES: Tuple[Tuple[int, int, str], ...] = (
    (0, 8, "inventory"),
    (8, 16, "chests"),
    (16, 22, "geometry_3d"),
    (22, 26, "vitals_threats"),
    (26, 32, "authority_orders"),
)


def slot_index_to_band(idx: int) -> int:
    """Map a canonical world-state slot index `0..31` to its band id `0..4`."""
    if idx < 0:
        raise ValueError(f"Slot index must be non-negative, got {idx}")
    for band_id, (start, end, _name) in enumerate(SLOT_BAND_RANGES):
        if start <= idx < end:
            return band_id
    return NUM_SLOT_BANDS - 1


def build_slot_band_ids(slot_count: int = SLOT_COUNT) -> torch.Tensor:
    """Return int64 tensor `[slot_count]` mapping each slot index to its band id."""
    return torch.tensor(
        [slot_index_to_band(i) for i in range(slot_count)],
        dtype=torch.long,
    )


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * rms).to(input_dtype)
        return normed * self.weight.to(input_dtype)


class WorldStateSlotProjector(nn.Module):
    """Projects `[B, 32, 32]` world-state slots into `d_model` with 5-band embeddings."""

    def __init__(
        self,
        slot_dim: int = SLOT_DIM,
        d_model: int = 3072,
        slot_count: int = SLOT_COUNT,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.d_model = int(d_model)
        self.slot_count = int(slot_count)

        self.in_proj = nn.Linear(self.slot_dim, self.d_model)
        self.act = nn.SiLU()
        self.out_proj = nn.Linear(self.d_model, self.d_model)

        # Learned embeddings for the 5 semantic slot bands + individual slot positions.
        self.band_embed = nn.Embedding(NUM_SLOT_BANDS, self.d_model)
        self.slot_pos_embed = nn.Embedding(self.slot_count, self.d_model)
        self.norm = RMSNorm(self.d_model)
        self.dropout = nn.Dropout(float(dropout))

        self.register_buffer(
            "band_ids",
            build_slot_band_ids(self.slot_count),
            persistent=True,
        )
        self.register_buffer(
            "slot_positions",
            torch.arange(self.slot_count, dtype=torch.long),
            persistent=True,
        )

    def forward(self, state_slots: torch.Tensor) -> torch.Tensor:
        """Project raw world-state slots `[..., S, slot_dim]` -> `[..., S, d_model]`."""
        unbatched = state_slots.ndim == 2
        if unbatched:
            slots = state_slots.unsqueeze(0)
        elif state_slots.ndim == 3:
            slots = state_slots
        else:
            raise ValueError(
                f"Expected state_slots of shape [B, S, {self.slot_dim}] or [S, {self.slot_dim}], "
                f"got {tuple(state_slots.shape)}"
            )

        _b, s_len, s_dim = slots.shape
        if s_dim != self.slot_dim:
            raise ValueError(
                f"Expected state_slots last dim == {self.slot_dim}, got {s_dim}"
            )
        if s_len > self.slot_count:
            raise ValueError(
                f"Received {s_len} slots, exceeding configured slot_count={self.slot_count}"
            )

        target_dtype = self.in_proj.weight.dtype
        target_device = self.in_proj.weight.device
        x = slots.to(device=target_device, dtype=target_dtype)

        h = self.out_proj(self.act(self.in_proj(x)))
        band_emb = self.band_embed(self.band_ids[:s_len]).unsqueeze(0)
        pos_emb = self.slot_pos_embed(self.slot_positions[:s_len]).unsqueeze(0)
        h = self.norm(h + band_emb + pos_emb)
        h = self.dropout(h)

        return h.squeeze(0) if unbatched else h


class WorldStateSlotCrossAttention(nn.Module):
    """Zero-initialized gated cross-attention injecting structured world-state slots.

    `gamma` is initialized to exact `0.0` so `tanh(gamma) == 0.0` and step-0 forward
    is bit-for-bit identity with the base hidden states.
    """

    def __init__(
        self,
        d_model: int,
        slot_dim: int = SLOT_DIM,
        num_heads: int = 8,
        slot_count: int = SLOT_COUNT,
        dropout: float = 0.0,
        projector: WorldStateSlotProjector | None = None,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )
        self.d_model = int(d_model)
        self.slot_dim = int(slot_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.slot_count = int(slot_count)

        self.projector = (
            projector
            if projector is not None
            else WorldStateSlotProjector(
                slot_dim=self.slot_dim,
                d_model=self.d_model,
                slot_count=self.slot_count,
                dropout=dropout,
            )
        )
        self.q_norm = RMSNorm(self.d_model)
        self.kv_norm = RMSNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_dropout = nn.Dropout(float(dropout))

        # Hard zero-init residual gate: tanh(0.0) == 0.0 => exact step-0 identity.
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        state_slots: torch.Tensor | None = None,
        *,
        slot_mask: torch.Tensor | None = None,
        slots_already_projected: bool = False,
    ) -> torch.Tensor:
        """Cross-attend hidden states `[B, T, D]` over `state_slots` `[B, S, slot_dim]`."""
        if state_slots is None:
            return hidden_states

        if state_slots.ndim == 2:
            state_slots = state_slots.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)

        bsz, seq_len, _ = hidden_states.shape
        if slots_already_projected:
            slot_tokens = state_slots.to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )
        else:
            slot_tokens = self.projector(state_slots).to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )

        s_len = slot_tokens.shape[1]
        q_in = self.q_norm(hidden_states)
        kv_in = self.kv_norm(slot_tokens)

        q = self.q_proj(q_in).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, s_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, s_len, self.num_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-2, -1)) * scale

        if slot_mask is not None:
            # slot_mask: [B, S] with truthy / >0 meaning valid slot.
            valid = slot_mask.to(device=scores.device, dtype=torch.bool)
            if valid.ndim == 1:
                valid = valid.unsqueeze(0).expand(bsz, -1)
            mask_4d = valid[:, None, None, :]
            # Guard against all-masked rows producing NaN in softmax.
            any_valid = mask_4d.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~mask_4d, -1e9)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = torch.where(any_valid, attn_weights, torch.zeros_like(attn_weights))
        else:
            attn_weights = F.softmax(scores, dim=-1)

        attn_weights = self.attn_dropout(attn_weights.to(hidden_states.dtype))
        ctx = torch.matmul(attn_weights, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        attn_out = self.o_proj(ctx)

        gate = torch.tanh(self.gamma).to(device=hidden_states.device, dtype=hidden_states.dtype)
        return hidden_states + gate * attn_out


class DifferentialAttention(nn.Module):
    """Differential Attention (v1: Ye et al. 2024; v2: Diff Transformer V2, 2026).

    Computes:
        `(softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V`
    - `version=1` (default, strict backwards-compat): shared exponential `lambda`
      + per-head `RMSNorm` scaled by `(1 - lambda_init)`.
    - `version=2` (Diff Transformer V2, recommended for Phase 3 v2): token-specific,
      head-wise projected `lambda = sigmoid(lambda_proj(x))` with NO post-diff
      per-head `RMSNorm` (eliminating late-stage instability and simplifying SDPA/Flash).
    Designed to cancel common-mode / stale `<obs>` noise across long multi-turn contexts.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        lambda_init: float = 0.2,
        head_dim: int | None = None,
        dropout: float = 0.0,
        causal: bool = True,
        version: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.lambda_init = float(lambda_init)
        self.causal = bool(causal)
        self.version = int(version)
        if self.version not in (1, 2):
            raise ValueError(f"DifferentialAttention version must be 1 or 2, got {self.version}")

        if head_dim is None:
            if self.d_model % self.num_heads != 0:
                raise ValueError(
                    f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
                )
            head_dim = self.d_model // self.num_heads
        self.head_dim = int(head_dim)
        if self.head_dim < 2 or self.head_dim % 2 != 0:
            raise ValueError(
                f"DifferentialAttention requires even head_dim >= 2, got {self.head_dim}"
            )
        self.sub_head_dim = self.head_dim // 2
        self.inner_dim = self.num_heads * self.head_dim

        self.q_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, self.d_model, bias=False)

        if self.version == 2:
            # Diff Transformer V2: token-specific, head-wise projected lambda via sigmoid;
            # NO per-head RMSNorm after subtraction.
            self.lambda_proj: nn.Linear | None = nn.Linear(self.d_model, self.num_heads, bias=True)
            nn.init.zeros_(self.lambda_proj.weight)
            lam_clamped = min(max(self.lambda_init, 1e-4), 1.0 - 1e-4)
            init_bias = math.log(lam_clamped / (1.0 - lam_clamped))
            nn.init.constant_(self.lambda_proj.bias, init_bias)
            self.lambda_q1 = None
            self.lambda_k1 = None
            self.lambda_q2 = None
            self.lambda_k2 = None
            self.head_norm: RMSNorm | None = None
        else:
            # V1: learnable re-parameterized lambda = exp(q1.k1) - exp(q2.k2) + lambda_init.
            # Pairwise-equal init ensures exact lambda == lambda_init at step 0 while
            # preserving non-zero gradients into all four lambda parameters immediately.
            self.lambda_proj = None
            q_init = torch.empty(self.sub_head_dim).normal_(mean=0.0, std=0.1)
            k_init = torch.empty(self.sub_head_dim).normal_(mean=0.0, std=0.1)
            self.lambda_q1 = nn.Parameter(q_init.clone())
            self.lambda_k1 = nn.Parameter(k_init.clone())
            self.lambda_q2 = nn.Parameter(q_init.clone())
            self.lambda_k2 = nn.Parameter(k_init.clone())
            self.head_norm = RMSNorm(self.head_dim)

        self.attn_dropout = nn.Dropout(float(dropout))

    def current_lambda(self, hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        """Compute learnable cancellation coefficient `lambda` in FP32.

        - v1: scalar tensor `[]`
        - v2: `[B, H, Q, 1]` when `hidden_states` given, else `[H]` from bias.
        """
        if self.version == 2:
            assert self.lambda_proj is not None
            if hidden_states is None:
                return torch.sigmoid(self.lambda_proj.bias.to(torch.float32))
            lam_in = hidden_states.to(
                device=self.lambda_proj.weight.device, dtype=self.lambda_proj.weight.dtype
            )
            lam_logits = self.lambda_proj(lam_in).to(torch.float32)  # [B, Q, H]
            return torch.sigmoid(lam_logits).transpose(1, 2).unsqueeze(-1)  # [B, H, Q, 1]

        assert (
            self.lambda_q1 is not None
            and self.lambda_k1 is not None
            and self.lambda_q2 is not None
            and self.lambda_k2 is not None
        )
        q1 = self.lambda_q1.to(torch.float32)
        k1 = self.lambda_k1.to(torch.float32)
        q2 = self.lambda_q2.to(torch.float32)
        k2 = self.lambda_k2.to(torch.float32)
        dot1 = torch.sum(q1 * k1).clamp(-20.0, 20.0)
        dot2 = torch.sum(q2 * k2).clamp(-20.0, 20.0)
        lam1 = torch.exp(dot1)
        lam2 = torch.exp(dot2)
        return lam1 - lam2 + float(self.lambda_init)

    @staticmethod
    def _build_causal_allow(
        q_len: int,
        kv_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return bool `[q_len, kv_len]` causal mask (`True` = attend), supporting `q_len != kv_len`."""
        k_pos = torch.arange(kv_len, device=device, dtype=torch.long)
        if q_len <= kv_len:
            past_len = kv_len - q_len
            q_pos = torch.arange(past_len, kv_len, device=device, dtype=torch.long)
        else:
            q_pos = torch.arange(q_len, device=device, dtype=torch.long)
        return k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        kv_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        is_causal: bool | None = None,
    ) -> torch.Tensor:
        """Apply differential self- or cross-attention to `[B, T, d_model]` via SDPA."""
        bsz, q_len, _ = hidden_states.shape
        kv_src = hidden_states if kv_states is None else kv_states
        kv_len = kv_src.shape[1]
        device = hidden_states.device
        use_causal = (self.causal and kv_states is None) if is_causal is None else bool(is_causal)

        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, 2, self.sub_head_dim)
        k = self.k_proj(kv_src).view(bsz, kv_len, self.num_heads, 2, self.sub_head_dim)
        v = self.v_proj(kv_src).view(bsz, kv_len, self.num_heads, self.head_dim).transpose(1, 2)

        q1 = q[:, :, :, 0, :].transpose(1, 2)  # [B, H, Q, d]
        q2 = q[:, :, :, 1, :].transpose(1, 2)  # [B, H, Q, d]
        k1 = k[:, :, :, 0, :].transpose(1, 2)  # [B, H, S, d]
        k2 = k[:, :, :, 1, :].transpose(1, 2)  # [B, H, S, d]

        scale = 1.0 / math.sqrt(self.sub_head_dim)
        dropout_p = float(self.attn_dropout.p) if self.training else 0.0

        sdpa_mask: torch.Tensor | None = None
        use_sdpa_causal = False
        row_has_valid: torch.Tensor | None = None

        if attention_mask is None:
            if use_causal:
                if q_len == kv_len:
                    use_sdpa_causal = True
                elif q_len == 1:
                    # Single incremental decode token attends to all cached keys 0..kv_len-1.
                    use_sdpa_causal = False
                else:
                    sdpa_mask = self._build_causal_allow(q_len, kv_len, device)[None, None, :, :]
        elif attention_mask.ndim == 2:
            # Standard HF padding mask: [B, S] (or broadcast [1, S]) with 1=keep, 0=mask.
            m_bsz, m_len = attention_mask.shape
            if m_len == kv_len:
                key_keep = attention_mask.to(device=device, dtype=torch.bool)
            elif m_len > kv_len:
                key_keep = attention_mask[:, :kv_len].to(device=device, dtype=torch.bool)
            else:
                pad_past = torch.ones((m_bsz, kv_len - m_len), device=device, dtype=torch.bool)
                key_keep = torch.cat(
                    [pad_past, attention_mask.to(device=device, dtype=torch.bool)], dim=1
                )
            if key_keep.shape[0] == 1 and bsz > 1:
                key_keep = key_keep.expand(bsz, -1)

            if use_causal:
                causal_allow = self._build_causal_allow(q_len, kv_len, device)[None, None, :, :]
                allow = causal_allow & key_keep[:, None, None, :]
            else:
                allow = key_keep[:, None, None, :].expand(bsz, 1, q_len, kv_len)

            # Guard all-masked left-pad rows without leaking future tokens or causing SDPA NaNs.
            row_has_valid = allow.any(dim=-1, keepdim=True)
            safe_allow = allow.clone()
            safe_allow[..., 0:1] = safe_allow[..., 0:1] | (~row_has_valid)
            sdpa_mask = safe_allow
        elif attention_mask.ndim == 4:
            m = attention_mask
            if m.shape[-2] > q_len:
                m = m[:, :, -q_len:, :]
            if m.shape[-1] > kv_len:
                m = m[:, :, :, :kv_len]

            if m.dtype == torch.bool:
                allow = m.to(device=device)
                if use_causal:
                    causal_allow = self._build_causal_allow(q_len, kv_len, device)[None, None, :, :]
                    allow = allow & causal_allow
                row_has_valid = allow.any(dim=-1, keepdim=True)
                safe_allow = allow.clone()
                safe_allow[..., 0:1] = safe_allow[..., 0:1] | (~row_has_valid)
                sdpa_mask = safe_allow
            else:
                # Compute finfo threshold and unmasked predicate BEFORE casting m to q1.dtype
                # so fp16 finfo.min (-65504) is never misclassified as unmasked in fp32!
                m_dev = m.to(device=device)
                finfo_half = float(torch.finfo(m_dev.dtype).min) * 0.5
                is_unmasked = torch.isfinite(m_dev) & (m_dev > finfo_half)
                if use_causal:
                    causal_allow = self._build_causal_allow(q_len, kv_len, device)[None, None, :, :]
                    is_unmasked = is_unmasked & causal_allow
                row_has_valid = is_unmasked.any(dim=-1, keepdim=True)
                add_mask = m_dev.to(dtype=q1.dtype)
                safe_mask = torch.where(
                    is_unmasked,
                    add_mask,
                    torch.full_like(add_mask, float("-inf")),
                )
                zero_col = torch.zeros_like(safe_mask[..., 0:1])
                safe_mask[..., 0:1] = torch.where(row_has_valid, safe_mask[..., 0:1], zero_col)
                sdpa_mask = safe_mask
        else:
            raise ValueError(
                f"Unsupported attention_mask shape {tuple(attention_mask.shape)}; expected 2D or 4D"
            )

        out1 = F.scaled_dot_product_attention(
            q1,
            k1,
            v,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            is_causal=use_sdpa_causal,
            scale=scale,
        )
        out2 = F.scaled_dot_product_attention(
            q2,
            k2,
            v,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            is_causal=use_sdpa_causal,
            scale=scale,
        )
        if self.version == 2:
            lam = self.current_lambda(hidden_states).to(device=out1.device, dtype=torch.float32)
            out_fp32 = out1.to(torch.float32) - lam * out2.to(torch.float32)
            if row_has_valid is not None:
                out_fp32 = torch.where(row_has_valid, out_fp32, torch.zeros_like(out_fp32))
            # Diff Transformer V2: NO post-diff per-head RMSNorm (prevents late-stage instability).
            out = out_fp32.to(dtype=out1.dtype)
        else:
            lam = self.current_lambda().to(device=out1.device, dtype=torch.float32)
            out_fp32 = out1.to(torch.float32) - lam * out2.to(torch.float32)
            if row_has_valid is not None:
                out_fp32 = torch.where(row_has_valid, out_fp32, torch.zeros_like(out_fp32))
            assert self.head_norm is not None
            out = self.head_norm(out_fp32).to(dtype=out1.dtype) * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.inner_dim)
        return self.o_proj(out)


__all__ = [
    "SLOT_COUNT",
    "SLOT_DIM",
    "NUM_SLOT_BANDS",
    "SLOT_BAND_RANGES",
    "slot_index_to_band",
    "build_slot_band_ids",
    "RMSNorm",
    "WorldStateSlotProjector",
    "WorldStateSlotCrossAttention",
    "DifferentialAttention",
]
