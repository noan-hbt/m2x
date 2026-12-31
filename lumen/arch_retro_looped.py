"""M2X-LUMEN Retro-Looped Recurrent Transformer Wrapper (Squad S1).

Retrofits a pretrained causal Transformer backbone (e.g., Ministral-3-3B with
26 layers split into Prelude `0..6`, Recurrent Core `6..20`, Coda `20..26`) into
an adaptive-compute looped architecture with:
- Input-Injection Gate `h_in = RMSNorm(h + alpha_r * h_prelude)` for recurrent passes `r >= 1`
  (`r == 0` fixed `0.0`, `inject_norm` skipped so step-0 identity `< 1e-6` holds)
- Zero-init per-loop step embeddings `e_r`
- Post-core per-loop `LoopLoRA` (`B=0` zero-init so step-0 delta is exact `0`)
- Zero-init gated `WorldStateSlotCrossAttention` (`gamma=0.0`, `tanh(0)==0`)
- Zero-init gated `DifferentialAttention` (for canceling stale `<obs>` noise)
- Strictly causal per-token PonderNet `AdaptiveHaltingGate` (per-position `lam_r`, RMSNorm + KL prior aux loss)
- Parallel `MTP4Head` (`t+2, t+3, t+4` multi-token prediction, optional sequential low-VRAM CE)
- Optional **COCONUT** continuous latent thought mode (`enable_coconut=True`)
- `LoopedKVCache` keyed by `(loop_iter, layer_idx)` for exact incremental decoding
- Full `gradient_checkpointing_enable` / `gradient_checkpointing_disable` support

Hard step-0 invariant:
  At initialization with `max_loops=1` and `state_slots=None` (and `coconut_latent_steps=0`),
  `RetroLoopedWrapper(backbone, config)` reproduces `backbone(input_ids)` logits with
  `max_abs_diff < 1e-6` (exact bit-for-bit identity on deterministic CPU/GPU runs).
"""

from __future__ import annotations

import inspect
import math
import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from lumen.arch_mtp4 import MTP4Head, compute_mtp_loss
from lumen.arch_state_slots import (
    SLOT_COUNT,
    SLOT_DIM,
    DifferentialAttention,
    RMSNorm,
    WorldStateSlotCrossAttention,
)


@dataclass
class RetroLoopedConfig:
    """Configuration for `RetroLoopedWrapper` matching `lumen/CONTRACTS.md`."""

    num_layers: int = 26
    prelude_end: int = 6
    core_end: int = 20
    max_loops: int = 4
    d_model: int = 3072
    lora_r: int = 16
    slot_count: int = SLOT_COUNT
    slot_dim: int = SLOT_DIM
    mtp_steps: int = 3

    # Additional architecture knobs with clean defaults.
    lora_alpha: float = 16.0
    slot_num_heads: int = 8
    diff_num_heads: int = 8
    diff_lambda_init: float = 0.2
    diff_attn_version: int = 1
    halting_prior_p: float = 0.5
    halting_kl_weight: float = 0.01
    halting_entropy_weight: float = 0.0
    deep_supervision_weight: float = 0.0
    alpha_init: float = 0.5
    use_loop_lora: bool = True
    use_uploop_gates: bool = False
    use_state_slots: bool = True
    use_diff_attn: bool = True
    use_mtp: bool = True
    tie_mtp_lm_head: bool = True
    enable_coconut: bool = False
    coconut_latent_steps: int = 0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if not (0 <= self.prelude_end < self.core_end <= self.num_layers):
            raise ValueError(
                f"Invalid layer split: need 0 <= prelude_end ({self.prelude_end}) "
                f"< core_end ({self.core_end}) <= num_layers ({self.num_layers})"
            )
        if self.max_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {self.max_loops}")
        if self.d_model < 2:
            raise ValueError(f"d_model must be >= 2, got {self.d_model}")
        if self.lora_r < 1:
            raise ValueError(f"lora_r must be >= 1, got {self.lora_r}")
        if self.mtp_steps < 0:
            raise ValueError(f"mtp_steps must be >= 0, got {self.mtp_steps}")
        if not (0.0 < self.halting_prior_p < 1.0):
            raise ValueError(
                f"halting_prior_p must lie in (0, 1), got {self.halting_prior_p}"
            )
        if self.diff_attn_version not in (1, 2):
            raise ValueError(
                f"diff_attn_version must be 1 or 2, got {self.diff_attn_version}"
            )
        if self.halting_entropy_weight < 0.0:
            raise ValueError(
                f"halting_entropy_weight must be >= 0, got {self.halting_entropy_weight}"
            )
        if self.deep_supervision_weight < 0.0:
            raise ValueError(
                f"deep_supervision_weight must be >= 0, got {self.deep_supervision_weight}"
            )
        if self.coconut_latent_steps < 0:
            raise ValueError(
                f"coconut_latent_steps must be >= 0, got {self.coconut_latent_steps}"
            )
        if self.coconut_latent_steps > 0:
            self.enable_coconut = True


class _LoopScopedKVCacheView:
    """HF `Cache`-compatible view scoped to one `loop_iter` on `LoopedKVCache`."""

    def __init__(self, parent: "LoopedKVCache", loop_iter: int) -> None:
        self._parent = parent
        self._loop_iter = int(loop_iter)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        **extra: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        merged = cache_kwargs if cache_kwargs is not None else kwargs
        return self._parent.update(
            key_states,
            value_states,
            layer_idx=layer_idx,
            loop_iter=self._loop_iter,
            cache_kwargs=merged,
        )

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._parent.get_seq_length(layer_idx=layer_idx, loop_iter=self._loop_iter)

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx=layer_idx)

    def get_max_length(self) -> int | None:
        return None

    def get_max_cache_shape(self) -> int | None:
        return None

    @property
    def seen_tokens(self) -> int:
        return self.get_seq_length(0)

    def __len__(self) -> int:
        return len(self._parent)


class LoopedKVCache:
    """KV cache keyed by `(loop_iter, layer_idx)` for Retro-Looped incremental decoding.

    Prevents recurrent core iterations `r = 0..R-1` from appending `R` times into
    one layer's `DynamicCache`, keeps RoPE positions exact across decode steps, and
    caches per-loop `DifferentialAttention` KV states. Because `AdaptiveHaltingGate`
    is strictly per-token causal, zero halting pool state needs to be cached or rewound.
    """

    def __init__(self) -> None:
        self._kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._diff_kv: dict[int, torch.Tensor] = {}

    def shallow_clone(self) -> "LoopedKVCache":
        """Return a shallow copy so speculative or COCONUT latent passes do not mutate caller's cache."""
        cloned = LoopedKVCache()
        cloned._kv = dict(self._kv)
        cloned._diff_kv = dict(self._diff_kv)
        return cloned

    def view(self, loop_iter: int) -> _LoopScopedKVCacheView:
        return _LoopScopedKVCacheView(self, loop_iter)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        loop_iter: int = 0,
        cache_kwargs: dict[str, Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        **extra: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs, kwargs, extra
        key = (int(loop_iter), int(layer_idx))
        if key in self._kv:
            prev_k, prev_v = self._kv[key]
            k_full = torch.cat([prev_k, key_states], dim=-2)
            v_full = torch.cat([prev_v, value_states], dim=-2)
        else:
            k_full = key_states
            v_full = value_states
        self._kv[key] = (k_full, v_full)
        return k_full, v_full

    def get(
        self,
        loop_iter: int,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self._kv.get((int(loop_iter), int(layer_idx)))

    def get_seq_length(self, layer_idx: int = 0, loop_iter: int = 0) -> int:
        entry = self._kv.get((int(loop_iter), int(layer_idx)))
        if entry is not None:
            return int(entry[0].shape[-2])
        for (_r, _l), (k_t, _v_t) in self._kv.items():
            return int(k_t.shape[-2])
        return 0

    def get_usable_length(
        self,
        new_seq_length: int,
        layer_idx: int = 0,
        loop_iter: int = 0,
    ) -> int:
        return self.get_seq_length(layer_idx=layer_idx, loop_iter=loop_iter)

    def get_max_length(self) -> int | None:
        return None

    def get_max_cache_shape(self) -> int | None:
        return None

    @property
    def seen_tokens(self) -> int:
        return self.get_seq_length(layer_idx=0, loop_iter=0)

    def update_diff_states(
        self,
        loop_iter: int,
        normed_states: torch.Tensor,
    ) -> torch.Tensor:
        r = int(loop_iter)
        if r in self._diff_kv:
            full = torch.cat([self._diff_kv[r], normed_states], dim=1)
        else:
            full = normed_states
        self._diff_kv[r] = full
        return full

    def keys(self) -> list[tuple[int, int]]:
        return sorted(self._kv.keys())

    def __len__(self) -> int:
        return len(self._kv)

    def __contains__(self, key: tuple[int, int]) -> bool:
        return key in self._kv


class LoopLoRA(nn.Module):
    """Post-core per-loop low-rank residual adapter with exact `B=0` zero initialization.

    For loop index `r`:
        `delta(x, r) = ((x @ A_r^T) @ B_r^T) * (alpha / r_rank)`
    Because `B_r == 0` at initialization:
    - Step-0 forward delta is strictly `0.0`.
    - Step-0 backward gradient w.r.t. `B_r` is immediately non-zero.
    """

    def __init__(
        self,
        d_model: int,
        r: int = 16,
        *,
        alpha: float = 16.0,
        num_loops: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        self.num_loops = int(num_loops)

        self.lora_A = nn.Parameter(torch.empty(self.num_loops, self.r, self.d_model))
        self.lora_B = nn.Parameter(torch.zeros(self.num_loops, self.d_model, self.r))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.d_model)
        nn.init.uniform_(self.lora_A, -bound, bound)
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        idx = min(max(int(loop_idx), 0), self.num_loops - 1)
        a_w = self.lora_A[idx].to(device=x.device, dtype=x.dtype)
        b_w = self.lora_B[idx].to(device=x.device, dtype=x.dtype)
        return F.linear(F.linear(x, a_w), b_w) * self.scaling


class AdaptiveHaltingGate(nn.Module):
    """Strictly causal per-token PonderNet halting distribution & KL prior."""

    def __init__(
        self,
        d_model: int,
        prior_p: float = 0.5,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.prior_p = float(prior_p)
        self.norm = RMSNorm(self.d_model)
        self.proj = nn.Linear(self.d_model, 1)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.proj.bias, float(init_bias))

    @staticmethod
    def _extract_valid_weights(
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Extract `[B, T, 1]` FP32 valid-token mask from 2D or 4D `attention_mask`."""
        if attention_mask is None:
            return None
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        if attention_mask.ndim == 2:
            m2 = attention_mask
            if m2.shape[1] > seq_len:
                m2 = m2[:, -seq_len:]
            elif m2.shape[1] < seq_len:
                pad = torch.ones((m2.shape[0], seq_len - m2.shape[1]), device=m2.device, dtype=m2.dtype)
                m2 = torch.cat([pad, m2], dim=1)
            valid = (m2 > 0).to(device=device, dtype=torch.float32)
            if valid.shape[0] == 1 and bsz > 1:
                valid = valid.expand(bsz, -1)
            return valid.unsqueeze(-1)

        if attention_mask.ndim == 4:
            m = attention_mask[:, 0, :, :]  # [B_m, Q, KV]
            if m.shape[1] > seq_len:
                m = m[:, -seq_len:, :]
            q_len = int(m.shape[1])
            kv_len = int(m.shape[2])

            if m.dtype == torch.bool:
                unmasked = m.to(device=device)
            else:
                finfo_half = float(torch.finfo(m.dtype).min) * 0.5
                unmasked = (torch.isfinite(m) & (m > finfo_half)).to(device=device)

            if kv_len >= q_len:
                offset = kv_len - q_len
                if q_len == 1:
                    valid_bool = unmasked[:, 0, offset:]  # [B_m, 1]
                else:
                    # On 4D safe causal masks where NaN-guard unmasks (q=0, k=0) on left-pad
                    # rows, key k is valid iff unmasked on the last query row m[:, -1, k].
                    # If the last row is completely masked (e.g. raw -inf right-padded mask),
                    # fall back safely to the causal diagonal.
                    last_row_keys = unmasked[:, -1, offset:]  # [B_m, q_len]
                    diag_keys = torch.diagonal(unmasked, offset=offset, dim1=-2, dim2=-1)
                    last_has_valid = last_row_keys.any(dim=-1, keepdim=True)
                    valid_bool = torch.where(last_has_valid, last_row_keys, diag_keys)
            else:
                valid_bool = unmasked.any(dim=-1)

            valid = valid_bool.to(device=device, dtype=torch.float32)
            if valid.shape[1] < seq_len:
                pad = torch.ones((valid.shape[0], seq_len - valid.shape[1]), device=device, dtype=torch.float32)
                valid = torch.cat([pad, valid], dim=1)
            if valid.shape[0] == 1 and bsz > 1:
                valid = valid.expand(bsz, -1)
            return valid.unsqueeze(-1)

        raise ValueError(
            f"Unsupported attention_mask shape {tuple(attention_mask.shape)}; expected 2D or 4D"
        )

    def _truncated_geometric_prior(
        self,
        num_loops: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        steps = torch.arange(num_loops, device=device, dtype=torch.float32)
        p = self.prior_p
        raw = ((1.0 - p) ** steps) * p
        q = raw / raw.sum().clamp(min=1e-12)
        return q.to(dtype=dtype)

    def forward(
        self,
        core_states: Sequence[torch.Tensor],
        *,
        attention_mask: torch.Tensor | None = None,
        kv_cache: LoopedKVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly causal per-token PonderNet halting distribution.

        Returns:
            `(halting_probs [B, R], expected_loops [B], kl_loss [], token_halting_probs [B, T, R])`
            where `halting_probs`, `expected_loops`, and `kl_loss` are FP32 masked means
            over valid tokens while `token_halting_probs[:, t, :]` depends strictly on
            token position `t` (zero future-token or cross-token leakage).
        """
        del kv_cache  # Per-token causal halting requires zero KV-cache state.
        num_loops = len(core_states)
        if num_loops < 1:
            raise ValueError("core_states must contain at least 1 loop tensor")

        ref = core_states[0]
        bsz, seq_len, _ = ref.shape
        device = ref.device
        dtype = ref.dtype

        if num_loops == 1:
            token_halting_probs = torch.ones((bsz, seq_len, 1), device=device, dtype=dtype)
            halting_probs = torch.ones((bsz, 1), device=device, dtype=dtype)
            expected_loops = torch.ones((bsz,), device=device, dtype=dtype)
            kl_loss = torch.zeros((), device=device, dtype=dtype)
            return halting_probs, expected_loops, kl_loss, token_halting_probs

        rem = torch.ones((bsz, seq_len, 1), device=device, dtype=torch.float32)
        probs_list: list[torch.Tensor] = []

        for r in range(num_loops - 1):
            normed = self.norm(core_states[r])
            proj_in = normed.to(device=self.proj.weight.device, dtype=self.proj.weight.dtype)
            logit = self.proj(proj_in).to(device=device, dtype=torch.float32)  # [B, T, 1]
            lam = torch.sigmoid(logit).clamp(1e-5, 1.0 - 1e-5)
            p_r = rem * lam
            probs_list.append(p_r)
            rem = rem * (1.0 - lam)

        probs_list.append(rem)
        token_probs_fp32 = torch.cat(probs_list, dim=-1)  # [B, T, R], sums strictly to 1.0
        token_probs_fp32 = token_probs_fp32 / token_probs_fp32.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        step_indices = torch.arange(1, num_loops + 1, device=device, dtype=torch.float32).view(1, 1, -1)
        token_expected_loops = (token_probs_fp32 * step_indices).sum(dim=-1, keepdim=True)  # [B, T, 1]

        prior_q = self._truncated_geometric_prior(
            num_loops, device=device, dtype=torch.float32
        ).view(1, 1, -1)
        kl_per_token = (
            token_probs_fp32
            * (torch.log(token_probs_fp32.clamp(min=1e-8)) - torch.log(prior_q.clamp(min=1e-8)))
        ).sum(dim=-1, keepdim=True)  # [B, T, 1]

        w = self._extract_valid_weights(ref, attention_mask)
        if w is None:
            halting_probs_fp32 = token_probs_fp32.mean(dim=1)  # [B, R]
            expected_loops_fp32 = token_expected_loops.mean(dim=1).squeeze(-1)  # [B]
            kl_loss_fp32 = kl_per_token.mean().clamp(min=0.0)
        else:
            w_sum_b = w.sum(dim=1)  # [B, 1]
            has_valid_b = w_sum_b > 0.0
            masked_probs = (token_probs_fp32 * w).sum(dim=1) / w_sum_b.clamp(min=1.0)
            halting_probs_fp32 = torch.where(has_valid_b, masked_probs, token_probs_fp32.mean(dim=1))

            masked_el = (token_expected_loops * w).sum(dim=1) / w_sum_b.clamp(min=1.0)
            expected_loops_fp32 = torch.where(
                has_valid_b, masked_el, token_expected_loops.mean(dim=1)
            ).squeeze(-1)

            total_valid = w.sum()
            kl_loss_fp32 = torch.where(
                total_valid > 0.0,
                (kl_per_token * w).sum() / total_valid.clamp(min=1.0),
                (kl_per_token * 0.0).sum(),
            ).clamp(min=0.0)

        return (
            halting_probs_fp32.to(dtype=dtype),
            expected_loops_fp32.to(dtype=dtype),
            kl_loss_fp32.to(dtype=dtype),
            token_probs_fp32.to(dtype=dtype),
        )


def _unwrap_model_wrappers(model: nn.Module) -> nn.Module:
    """Unwrap DDP / torch.compile / PeftModel WITHOUT detaching in-place LoRA hooks."""
    cur: Any = model
    for _ in range(6):
        prev = cur
        if hasattr(cur, "_orig_mod") and isinstance(cur._orig_mod, nn.Module):
            cur = cur._orig_mod
        elif hasattr(cur, "module") and isinstance(cur.module, nn.Module) and not hasattr(cur, "layers"):
            cur = cur.module
        elif callable(getattr(cur, "get_base_model", None)):
            nxt = cur.get_base_model()
            if isinstance(nxt, nn.Module) and nxt is not cur:
                cur = nxt
        elif hasattr(cur, "base_model") and isinstance(cur.base_model, nn.Module):
            bm = cur.base_model
            inner_bm = getattr(bm, "model", None)
            if isinstance(inner_bm, nn.Module) and inner_bm is not cur:
                cur = inner_bm
            elif bm is not cur:
                cur = bm
        if cur is prev:
            break
    return cur


def _has_transformer_layers(obj: Any) -> bool:
    if obj is None:
        return False
    return any(getattr(obj, attr, None) is not None for attr in ("layers", "blocks", "h"))


def _resolve_backbone_parts(backbone: nn.Module) -> dict[str, Any]:
    """Introspect Mistral3ForConditionalGeneration, PeftModel, MistralForCausalLM, or flat backbones."""
    inner = _unwrap_model_wrappers(backbone)

    model_attr = getattr(inner, "model", None)
    model_lm = getattr(model_attr, "language_model", None) if model_attr is not None else None
    model_lm_inner = getattr(model_lm, "model", None) if model_lm is not None else None
    direct_lm = getattr(inner, "language_model", None)
    direct_lm_inner = getattr(direct_lm, "model", None) if direct_lm is not None else None
    decoder_attr = inner.get_decoder() if callable(getattr(inner, "get_decoder", None)) else None

    candidates = (
        model_lm_inner,
        model_lm,
        direct_lm_inner,
        direct_lm,
        model_attr,
        decoder_attr,
        inner,
    )
    container: Any = inner
    for cand in candidates:
        if _has_transformer_layers(cand):
            container = cand
            break

    embed_tokens = (
        getattr(container, "embed_tokens", None)
        or getattr(container, "tok_embeddings", None)
        or getattr(container, "wte", None)
    )
    layers = (
        getattr(container, "layers", None)
        or getattr(container, "blocks", None)
        or getattr(container, "h", None)
    )
    norm = (
        getattr(container, "norm", None)
        or getattr(container, "ln_f", None)
        or getattr(container, "final_layernorm", None)
    )
    lm_head = (
        getattr(inner, "lm_head", None)
        or getattr(direct_lm, "lm_head", None)
        or getattr(model_lm, "lm_head", None)
        or getattr(container, "lm_head", None)
        or (
            inner.get_output_embeddings()
            if callable(getattr(inner, "get_output_embeddings", None))
            else None
        )
        or getattr(backbone, "lm_head", None)
    )
    rotary_emb = getattr(container, "rotary_emb", None)

    missing = [
        name
        for name, obj in (
            ("embed_tokens", embed_tokens),
            ("layers", layers),
            ("norm", norm),
            ("lm_head", lm_head),
        )
        if obj is None
    ]
    if missing:
        raise ValueError(
            f"Backbone missing required attributes {missing}; expected Mistral3/Ministral-style "
            "`model.language_model.*`, `model.{embed_tokens,layers,norm}` + `lm_head`, PeftModel, "
            "or flat equivalents."
        )

    vocab_size: int | None = None
    head_base = getattr(lm_head, "base_layer", lm_head)
    if hasattr(head_base, "out_features"):
        vocab_size = int(head_base.out_features)
    elif hasattr(lm_head, "out_features"):
        vocab_size = int(lm_head.out_features)
    elif hasattr(head_base, "weight") and isinstance(head_base.weight, torch.Tensor):
        vocab_size = int(head_base.weight.shape[0])
    elif hasattr(lm_head, "weight") and isinstance(lm_head.weight, torch.Tensor):
        vocab_size = int(lm_head.weight.shape[0])
    else:
        for cfg_owner in (inner, backbone):
            cfg = getattr(cfg_owner, "config", None)
            if cfg is None:
                continue
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "vocab_size"):
                vocab_size = int(text_cfg.vocab_size)
                break
            if hasattr(cfg, "vocab_size"):
                vocab_size = int(cfg.vocab_size)
                break
    if vocab_size is None:
        raise ValueError("Unable to infer vocab_size from backbone.lm_head or backbone.config")

    return {
        "container": container,
        "embed_tokens": embed_tokens,
        "layers": layers,
        "norm": norm,
        "lm_head": lm_head,
        "rotary_emb": rotary_emb,
        "vocab_size": vocab_size,
    }


def _inspect_layer_kwargs(layer: nn.Module) -> tuple[set[str], bool]:
    """Return `(accepted_param_names, accepts_var_kwargs)` for a decoder layer."""
    sig = inspect.signature(layer.forward)
    names: set[str] = set()
    has_var_kw = False
    for pname, param in sig.parameters.items():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
        else:
            names.add(pname)
    return names, has_var_kw


def _build_4d_causal_attention_mask(
    attention_mask: torch.Tensor,
    *,
    q_len: int,
    kv_len: int,
    cache_position: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build native PyTorch 4D additive causal+padding mask `[B, 1, Q, KV]`.

    Safe across transformers>=4.51 (no `_update_causal_mask`), left-padded batches
    (unmasks key 0 on all-masked pad rows so eager/SDPA never emit NaNs and never
    leak future tokens), and incremental KV-cache decoding (`q_len != kv_len`).
    """
    if attention_mask.ndim == 4:
        m = attention_mask.to(device=device)
        if m.shape[-2] > q_len:
            m = m[:, :, -q_len:, :]
        if m.shape[-1] > kv_len:
            m = m[:, :, :, :kv_len]
        if m.dtype == torch.bool:
            min_val = torch.finfo(dtype).min
            row_valid = m.any(dim=-1, keepdim=True)
            safe = m.clone()
            safe[..., 0:1] = safe[..., 0:1] | (~row_valid)
            return torch.where(
                safe,
                torch.zeros((), device=device, dtype=dtype),
                torch.full((), min_val, device=device, dtype=dtype),
            )
        if m.dtype != dtype:
            finfo_half = float(torch.finfo(m.dtype).min) * 0.5
            is_unmasked = torch.isfinite(m) & (m > finfo_half)
            use_neg_inf = bool(torch.isinf(m).any().item())
            masked_val = float("-inf") if use_neg_inf else float(torch.finfo(dtype).min)
            return torch.where(
                is_unmasked,
                m.to(dtype=dtype),
                torch.full((), masked_val, device=device, dtype=dtype),
            )
        return m

    if attention_mask.ndim != 2:
        raise ValueError(
            f"Unsupported attention_mask shape {tuple(attention_mask.shape)}; expected 2D or 4D"
        )

    bsz, m_len = attention_mask.shape
    if m_len == kv_len:
        key_valid = attention_mask.to(device=device, dtype=torch.bool)
    elif m_len > kv_len:
        key_valid = attention_mask[:, :kv_len].to(device=device, dtype=torch.bool)
    else:
        pad_past = torch.ones((bsz, kv_len - m_len), device=device, dtype=torch.bool)
        key_valid = torch.cat(
            [pad_past, attention_mask.to(device=device, dtype=torch.bool)], dim=1
        )

    key_pos = torch.arange(kv_len, device=device, dtype=torch.long)
    q_pos = cache_position.to(device=device, dtype=torch.long)
    allow_causal = key_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [Q, KV]
    allow = allow_causal[None, None, :, :] & key_valid[:, None, None, :]  # [B, 1, Q, KV]

    # Guard all-masked left-pad rows against NaN in eager/SDPA without leaking future tokens:
    # key 0 is always <= q_pos, and real tokens never attend to padded key 0.
    row_has_valid = allow.any(dim=-1, keepdim=True)
    safe_allow = allow.clone()
    safe_allow[..., 0:1] = safe_allow[..., 0:1] | (~row_has_valid)

    min_dtype = torch.finfo(dtype).min
    return torch.where(
        safe_allow,
        torch.zeros((), device=device, dtype=dtype),
        torch.full((), min_dtype, device=device, dtype=dtype),
    )


def _extend_attention_mask_for_latent(
    cur_mask: torch.Tensor | None,
    bsz: int,
) -> torch.Tensor | None:
    """Append one valid causal latent token to a 2D or 4D attention mask."""
    if cur_mask is None:
        return None
    if cur_mask.ndim == 2:
        one_col = torch.ones((cur_mask.shape[0], 1), device=cur_mask.device, dtype=cur_mask.dtype)
        return torch.cat([cur_mask, one_col], dim=1)
    if cur_mask.ndim == 4:
        b_m, h_m, q_len, kv_len = cur_mask.shape
        if cur_mask.dtype == torch.bool:
            # Past queries cannot attend to the new future latent token.
            false_col = torch.zeros((b_m, h_m, q_len, 1), device=cur_mask.device, dtype=torch.bool)
            expanded_cols = torch.cat([cur_mask, false_col], dim=-1)
            # New latent query inherits valid-key mask from last row and attends to itself.
            last_row_keys = cur_mask[:, :, -1:, :]
            self_true = torch.ones((b_m, h_m, 1, 1), device=cur_mask.device, dtype=torch.bool)
            new_row = torch.cat([last_row_keys, self_true], dim=-1)
            return torch.cat([expanded_cols, new_row], dim=-2)

        use_neg_inf = bool(torch.isinf(cur_mask).any().item())
        masked_val = float("-inf") if use_neg_inf else float(torch.finfo(cur_mask.dtype).min)
        masked_col = torch.full(
            (b_m, h_m, q_len, 1),
            masked_val,
            device=cur_mask.device,
            dtype=cur_mask.dtype,
        )
        expanded_cols = torch.cat([cur_mask, masked_col], dim=-1)
        last_row_keys = cur_mask[:, :, -1:, :]
        self_zero = torch.zeros((b_m, h_m, 1, 1), device=cur_mask.device, dtype=cur_mask.dtype)
        new_row = torch.cat([last_row_keys, self_zero], dim=-1)
        return torch.cat([expanded_cols, new_row], dim=-2)

    raise ValueError(
        f"Unsupported attention_mask shape {tuple(cur_mask.shape)}; expected 2D or 4D"
    )


class _CoconutLatentAdapter(nn.Module):
    """Zero-init residual adapter mapping final hidden states to continuous thought embeddings."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(d_model, d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.fc2(self.act(self.fc1(self.norm(z))))


class RetroLoopedWrapper(nn.Module):
    """Wraps any standard Transformer backbone into M2X-LUMEN's Retro-Looped architecture."""

    def __init__(self, backbone: nn.Module, config: RetroLoopedConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.config = config

        parts = _resolve_backbone_parts(backbone)
        # Store backbone submodule references outside self._modules so state_dict() has
        # ZERO duplicate keys or shared storages (safetensors-safe & deepcopy-safe).
        object.__setattr__(
            self,
            "_backbone_refs",
            {
                "container": parts["container"],
                "embed_tokens": parts["embed_tokens"],
                "layers": parts["layers"],
                "norm": parts["norm"],
                "lm_head": parts["lm_head"],
                "rotary_emb": parts["rotary_emb"],
            },
        )
        self.vocab_size = int(parts["vocab_size"])

        actual_layers = len(self._layers)
        if actual_layers != config.num_layers:
            raise ValueError(
                f"Backbone has {actual_layers} layers, but RetroLoopedConfig specifies "
                f"num_layers={config.num_layers}"
            )

        self._layer_specs = [_inspect_layer_kwargs(layer) for layer in self._layers]
        self.gradient_checkpointing: bool = False
        self._gradient_checkpointing_kwargs: dict[str, Any] = {"use_reentrant": False}

        # Input-Injection Gate (applied on recurrent passes r >= 1; r == 0 is fixed 0.0).
        self.inject_norm = RMSNorm(config.d_model)
        self.alpha_r = nn.Parameter(
            torch.full((max(0, config.max_loops - 1),), float(config.alpha_init))
        )
        self.step_embeddings = nn.Parameter(
            torch.zeros(config.max_loops, 1, 1, config.d_model)
        )

        # Optional post-core per-loop LoRA (exact B=0 zero-init, 2 tensors total).
        self.loop_lora: LoopLoRA | None = (
            LoopLoRA(
                d_model=config.d_model,
                r=config.lora_r,
                alpha=config.lora_alpha,
                num_loops=config.max_loops,
            )
            if config.use_loop_lora
            else None
        )

        # Optional UpLoop hidden-wise residual refinement gates (Ant Group, 2026).
        # Applied on recurrent passes r >= 1: `h = h + sigmoid(g_r) * (h_core - h)`
        # so subsequent loops act as progressive refinements rather than redundant rewrites.
        self.uploop_gates: nn.Parameter | None = (
            nn.Parameter(torch.full((max(0, config.max_loops - 1), config.d_model), -2.0))
            if config.use_uploop_gates and config.max_loops > 1
            else None
        )

        # Optional World-State Slot Cross-Attention (gamma=0.0 zero-init).
        self.slot_cross_attn: WorldStateSlotCrossAttention | None = (
            WorldStateSlotCrossAttention(
                d_model=config.d_model,
                slot_dim=config.slot_dim,
                num_heads=config.slot_num_heads,
                slot_count=config.slot_count,
                dropout=config.dropout,
            )
            if config.use_state_slots
            else None
        )

        # Optional Differential Attention refinement with zero-init residual gate.
        if config.use_diff_attn:
            self.diff_norm: RMSNorm | None = RMSNorm(config.d_model)
            self.diff_attn: DifferentialAttention | None = DifferentialAttention(
                d_model=config.d_model,
                num_heads=config.diff_num_heads,
                lambda_init=config.diff_lambda_init,
                dropout=config.dropout,
                causal=True,
                version=config.diff_attn_version,
            )
            self.diff_gamma: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.diff_norm = None
            self.diff_attn = None
            self.diff_gamma = None

        # PonderNet adaptive halting gate.
        self.halting_gate = AdaptiveHaltingGate(
            d_model=config.d_model,
            prior_p=config.halting_prior_p,
        )

        # Parallel MTP-4 head predicting t+2, t+3, t+4.
        if config.use_mtp and config.mtp_steps > 0:
            self.mtp_head: MTP4Head | None = MTP4Head(
                d_model=config.d_model,
                vocab_size=self.vocab_size,
                num_extra_heads=config.mtp_steps,
                tied_lm_head=self._lm_head if config.tie_mtp_lm_head else None,
                dropout=config.dropout,
            )
        else:
            self.mtp_head = None

        # Optional COCONUT continuous latent feedback adapter (instantiated ONLY if enabled).
        self.coconut_adapter: _CoconutLatentAdapter | None = (
            _CoconutLatentAdapter(config.d_model) if config.enable_coconut else None
        )

    @property
    def _container(self) -> Any:
        return self._backbone_refs["container"]

    @property
    def _embed_tokens(self) -> nn.Module:
        return self._backbone_refs["embed_tokens"]

    @property
    def _layers(self) -> Any:
        return self._backbone_refs["layers"]

    @property
    def _norm(self) -> nn.Module:
        return self._backbone_refs["norm"]

    @property
    def _lm_head(self) -> nn.Module:
        return self._backbone_refs["lm_head"]

    @property
    def _rotary_emb(self) -> nn.Module | None:
        return self._backbone_refs["rotary_emb"]

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(
            self.gradient_checkpointing
            or getattr(self.backbone, "is_gradient_checkpointing", False)
            or getattr(self.backbone, "gradient_checkpointing", False)
            or getattr(self._container, "gradient_checkpointing", False)
        )

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Enable non-reentrant gradient checkpointing on wrapper & backbone."""
        kw = dict(gradient_checkpointing_kwargs) if gradient_checkpointing_kwargs is not None else {}
        kw.setdefault("use_reentrant", False)
        if kw.get("use_reentrant", False) is True:
            embed_weight = getattr(self._embed_tokens, "weight", None)
            if isinstance(embed_weight, torch.Tensor) and not embed_weight.requires_grad:
                warnings.warn(
                    "gradient_checkpointing_enable(use_reentrant=True) requested while "
                    "embed_tokens.weight.requires_grad is False; reentrant checkpointing "
                    "may drop gradients on frozen-embedding inputs. Prefer use_reentrant=False "
                    "or call backbone.enable_input_require_grads().",
                    UserWarning,
                    stacklevel=2,
                )
        self.gradient_checkpointing = True
        self._gradient_checkpointing_kwargs = kw
        enable_fn = getattr(self.backbone, "gradient_checkpointing_enable", None)
        if callable(enable_fn):
            try:
                enable_fn(gradient_checkpointing_kwargs=kw)
            except TypeError:
                enable_fn()

    def gradient_checkpointing_disable(self) -> None:
        """Disable gradient checkpointing on wrapper & backbone."""
        self.gradient_checkpointing = False
        disable_fn = getattr(self.backbone, "gradient_checkpointing_disable", None)
        if callable(disable_fn):
            disable_fn()

    def get_effective_alpha_r(self) -> list[float]:
        """Return effective per-loop `alpha_r` list of length `max_loops` (`r=0` is fixed `0.0`)."""
        vals = [0.0]
        if self.alpha_r.numel() > 0:
            vals.extend(float(x) for x in self.alpha_r.detach().cpu().tolist())
        return vals[: self.config.max_loops]

    def _prepare_layer_mask(
        self,
        attention_mask: torch.Tensor | None,
        hidden_states: torch.Tensor,
        cache_position: torch.Tensor,
        *,
        kv_len: int,
        past_key_values: Any = None,
    ) -> torch.Tensor | None:
        if attention_mask is None:
            return None

        q_len = int(hidden_states.shape[1])
        update_fn = getattr(self._container, "_update_causal_mask", None)
        if callable(update_fn) and attention_mask.ndim == 2:
            try:
                updated = update_fn(
                    attention_mask,
                    hidden_states,
                    cache_position,
                    past_key_values,
                    False,
                )
                if updated is None:
                    # Only accept None if there are no masked tokens; otherwise build 4D mask.
                    if bool(attention_mask.all().item()):
                        return None
                elif isinstance(updated, torch.Tensor) and updated.ndim == 4:
                    return updated
            except TypeError:
                pass

        return _build_4d_causal_attention_mask(
            attention_mask,
            q_len=q_len,
            kv_len=kv_len,
            cache_position=cache_position,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    def _call_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        *,
        layer_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        position_embeddings: Any,
        layer_cache: Any = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        layer = self._layers[layer_idx]
        accepted, has_var_kw = self._layer_specs[layer_idx]
        kwargs: dict[str, Any] = {}
        if layer_mask is not None and ("attention_mask" in accepted or has_var_kw):
            kwargs["attention_mask"] = layer_mask
        if "position_ids" in accepted or has_var_kw:
            kwargs["position_ids"] = position_ids
        if "cache_position" in accepted or has_var_kw:
            kwargs["cache_position"] = cache_position
        if position_embeddings is not None and ("position_embeddings" in accepted or has_var_kw):
            kwargs["position_embeddings"] = position_embeddings
        if layer_cache is not None:
            if "cache" in accepted:
                kwargs["cache"] = layer_cache
            elif "past_key_values" in accepted:
                kwargs["past_key_values"] = layer_cache
            elif "past_key_value" in accepted:
                kwargs["past_key_value"] = layer_cache
            elif has_var_kw:
                kwargs["past_key_values"] = layer_cache
        if use_cache and ("use_cache" in accepted or has_var_kw):
            kwargs["use_cache"] = True

        out = layer(hidden_states, **kwargs)
        if isinstance(out, tuple):
            return out[0]
        return out

    def _run_layers_range(
        self,
        start: int,
        end: int,
        hidden_states: torch.Tensor,
        *,
        layer_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        cache_position: torch.Tensor,
        position_embeddings: Any,
        layer_cache: Any = None,
        use_cache: bool = False,
        use_ckpt: bool = False,
    ) -> torch.Tensor:
        h = hidden_states
        for idx in range(start, end):
            if use_ckpt:
                def _layer_fn(
                    inp: torch.Tensor,
                    _idx: int = idx,
                ) -> torch.Tensor:
                    return self._call_layer(
                        _idx,
                        inp,
                        layer_mask=layer_mask,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        layer_cache=None,
                        use_cache=False,
                    )

                h = torch.utils.checkpoint.checkpoint(
                    _layer_fn,
                    h,
                    **self._gradient_checkpointing_kwargs,
                )
            else:
                h = self._call_layer(
                    idx,
                    h,
                    layer_mask=layer_mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    layer_cache=layer_cache,
                    use_cache=use_cache,
                )
        return h

    def _compute_position_embeddings(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        kv_len: int,
    ) -> Any:
        """Invoke `rotary_emb(x, position_ids)` with legacy `rotary_emb(x, seq_len=...)` fallback."""
        rotary = self._rotary_emb
        if rotary is None:
            return None
        try:
            sig = inspect.signature(rotary.forward)
            param_names = list(sig.parameters.keys())
            if "position_ids" in param_names:
                return rotary(hidden_states, position_ids)
            if "seq_len" in param_names and "position_ids" not in param_names:
                return rotary(hidden_states, seq_len=int(kv_len))
        except (TypeError, ValueError):
            pass
        try:
            return rotary(hidden_states, position_ids)
        except TypeError:
            return rotary(hidden_states, seq_len=int(kv_len))

    def _forward_embeddings(
        self,
        hidden_states: torch.Tensor,
        *,
        state_slots: torch.Tensor | None,
        num_loops: int,
        attention_mask: torch.Tensor | None,
        slot_mask: torch.Tensor | None,
        kv_cache: LoopedKVCache | None = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        return_last_core: bool = False,
    ) -> tuple[Any, ...]:
        """Run Prelude -> Recurrent Core (1..num_loops) -> Coda -> Final Norm."""
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        past_len = kv_cache.get_seq_length() if kv_cache is not None else 0

        if cache_position is None:
            cache_pos_1d = torch.arange(
                past_len, past_len + seq_len, device=device, dtype=torch.long
            )
        else:
            cache_pos_1d = cache_position.to(device=device, dtype=torch.long)
            if cache_pos_1d.ndim != 1 or cache_pos_1d.shape[0] != seq_len:
                raise ValueError(
                    f"cache_position must be 1D of length {seq_len}, got {tuple(cache_pos_1d.shape)}"
                )

        position_ids = cache_pos_1d.unsqueeze(0).expand(bsz, -1)
        kv_len = past_len + seq_len
        if cache_pos_1d.numel() > 0:
            kv_len = max(kv_len, int(cache_pos_1d.max().item()) + 1)
        if attention_mask is not None and attention_mask.ndim == 2:
            kv_len = max(kv_len, int(attention_mask.shape[1]))
        position_embeddings = self._compute_position_embeddings(
            hidden_states, position_ids, kv_len
        )

        prelude_cache = kv_cache.view(0) if kv_cache is not None else None
        layer_mask = self._prepare_layer_mask(
            attention_mask,
            hidden_states,
            cache_pos_1d,
            kv_len=kv_len,
            past_key_values=prelude_cache,
        )
        use_ckpt = self.training and self.is_gradient_checkpointing and (not use_cache) and (kv_cache is None)

        # 1. Prelude (computed once; uses loop_iter=0 KV slice).
        h_prelude = self._run_layers_range(
            0,
            self.config.prelude_end,
            hidden_states,
            layer_mask=layer_mask,
            position_ids=position_ids,
            cache_position=cache_pos_1d,
            position_embeddings=position_embeddings,
            layer_cache=prelude_cache,
            use_cache=use_cache,
            use_ckpt=use_ckpt,
        )

        # Pre-project state slots once across all loops for efficiency.
        projected_slots: torch.Tensor | None = None
        if self.slot_cross_attn is not None and state_slots is not None:
            slots_batched = (
                state_slots.unsqueeze(0).expand(bsz, -1, -1)
                if state_slots.ndim == 2
                else state_slots
            )
            projected_slots = self.slot_cross_attn.projector(slots_batched)

        # 2. Recurrent Core executed `num_loops` times.
        h = h_prelude
        core_states: list[torch.Tensor] = []
        max_step_idx = self.step_embeddings.shape[0] - 1

        for r in range(num_loops):
            if r == 0:
                # Pass 0 takes h_prelude directly (alpha_0 == 0.0 fixed, inject_norm skipped)
                # so max_loops=1 preserves exact step-0 identity with the unwrapped backbone.
                h_in = h
            else:
                if self.alpha_r.numel() > 0:
                    alpha_idx = min(r - 1, self.alpha_r.shape[0] - 1)
                    alpha_val = self.alpha_r[alpha_idx].to(device=h.device, dtype=h.dtype)
                else:
                    alpha_val = torch.tensor(
                        float(self.config.alpha_init), device=h.device, dtype=h.dtype
                    )
                h_in = self.inject_norm(h + alpha_val * h_prelude)

            step_emb = self.step_embeddings[min(r, max_step_idx)].to(
                device=h_in.device, dtype=h_in.dtype
            )
            h_in = h_in + step_emb

            core_cache = kv_cache.view(r) if kv_cache is not None else None
            h_core = self._run_layers_range(
                self.config.prelude_end,
                self.config.core_end,
                h_in,
                layer_mask=layer_mask,
                position_ids=position_ids,
                cache_position=cache_pos_1d,
                position_embeddings=position_embeddings,
                layer_cache=core_cache,
                use_cache=use_cache,
                use_ckpt=use_ckpt,
            )

            if self.loop_lora is not None:
                h_core = h_core + self.loop_lora(h_core, r)

            if r >= 1 and self.uploop_gates is not None:
                g_idx = min(r - 1, self.uploop_gates.shape[0] - 1)
                g_vec = torch.sigmoid(self.uploop_gates[g_idx]).to(
                    device=h_core.device, dtype=h_core.dtype
                )
                h_core = h + g_vec * (h_core - h)

            if self.slot_cross_attn is not None and projected_slots is not None:
                if use_ckpt:
                    slot_mod = self.slot_cross_attn

                    def _slot_fn(inp: torch.Tensor, slots_in: torch.Tensor) -> torch.Tensor:
                        return slot_mod(
                            inp,
                            slots_in,
                            slot_mask=slot_mask,
                            slots_already_projected=True,
                        )

                    h_core = torch.utils.checkpoint.checkpoint(
                        _slot_fn,
                        h_core,
                        projected_slots,
                        **self._gradient_checkpointing_kwargs,
                    )
                else:
                    h_core = self.slot_cross_attn(
                        h_core,
                        projected_slots,
                        slot_mask=slot_mask,
                        slots_already_projected=True,
                    )

            if (
                self.diff_attn is not None
                and self.diff_norm is not None
                and self.diff_gamma is not None
            ):
                if use_ckpt:
                    diff_norm_mod = self.diff_norm
                    diff_attn_mod = self.diff_attn

                    def _diff_fn(inp: torch.Tensor) -> torch.Tensor:
                        return diff_attn_mod(
                            diff_norm_mod(inp),
                            attention_mask=attention_mask,
                        )

                    diff_out = torch.utils.checkpoint.checkpoint(
                        _diff_fn,
                        h_core,
                        **self._gradient_checkpointing_kwargs,
                    )
                else:
                    normed_core = self.diff_norm(h_core)
                    if kv_cache is not None:
                        cached_kv = kv_cache.update_diff_states(r, normed_core)
                        diff_out = self.diff_attn(
                            normed_core,
                            kv_states=cached_kv,
                            attention_mask=attention_mask,
                            is_causal=True,
                        )
                    else:
                        diff_out = self.diff_attn(
                            normed_core,
                            attention_mask=attention_mask,
                        )
                diff_gate = torch.tanh(self.diff_gamma).to(
                    device=h_core.device, dtype=h_core.dtype
                )
                h_core = h_core + diff_gate * diff_out

            h = h_core
            core_states.append(h_core)

        # 3. Strictly causal per-token PonderNet halting combination across loops.
        halting_probs, expected_loops, halting_kl, token_halting_probs = self.halting_gate(
            core_states,
            attention_mask=attention_mask,
        )
        if num_loops == 1:
            h_core_out = core_states[0]
        else:
            h_core_out = torch.zeros_like(core_states[0])
            for r in range(num_loops):
                w_r = token_halting_probs[:, :, r : r + 1]
                h_core_out = h_core_out + w_r * core_states[r]

        # 4. Coda (uses loop_iter=0 KV slice) + Final Norm.
        coda_cache = kv_cache.view(0) if kv_cache is not None else None
        h_coda = self._run_layers_range(
            self.config.core_end,
            self.config.num_layers,
            h_core_out,
            layer_mask=layer_mask,
            position_ids=position_ids,
            cache_position=cache_pos_1d,
            position_embeddings=position_embeddings,
            layer_cache=coda_cache,
            use_cache=use_cache,
            use_ckpt=use_ckpt,
        )
        h_final = self._norm(h_coda)
        if return_last_core:
            h_last_coda = self._run_layers_range(
                self.config.core_end,
                self.config.num_layers,
                core_states[-1],
                layer_mask=layer_mask,
                position_ids=position_ids,
                cache_position=cache_pos_1d,
                position_embeddings=position_embeddings,
                layer_cache=None,
                use_cache=False,
                use_ckpt=use_ckpt,
            )
            h_last_final = self._norm(h_last_coda)
            return h_final, halting_probs, expected_loops, halting_kl, token_halting_probs, h_last_final
        return h_final, halting_probs, expected_loops, halting_kl, token_halting_probs

    def compute_halting_entropy(self, token_halting_probs: torch.Tensor) -> torch.Tensor:
        """Mean entropy over loop distribution `[B, T, R]` (higher = less loop collapse)."""
        p = token_halting_probs.to(torch.float32).clamp(min=1e-8)
        return -(p * torch.log(p)).sum(dim=-1).mean()

    def _compute_last_loop_deep_sup(
        self,
        h_seq: torch.Tensor,
        *,
        state_slots: torch.Tensor | None,
        slot_mask: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        num_loops: int,
        labels: torch.Tensor,
        already_normed: bool = True,
    ) -> torch.Tensor:
        """Direct deep supervision on unhalted deeper loop state after passing through Coda.

        Prevents PonderNet early-exit collapse when `r >= 1` adapters start at zero-init,
        while staying aligned with the frozen Coda + `lm_head` representation space.
        """
        del state_slots, slot_mask, attention_mask, num_loops
        h_proj = h_seq if already_normed else self._norm(h_seq)
        ds_logits = self._lm_head(h_proj)
        shift_logits = ds_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        if not bool((shift_labels != -100).any().item()):
            return ds_logits.sum() * 0.0
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=-100,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        state_slots: torch.Tensor | None = None,
        max_loops: int | None = None,
        attention_mask: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        slot_mask: torch.Tensor | None = None,
        coconut_latent_steps: int | None = None,
        labels: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        return_mtp_logits: bool | None = None,
        past_key_values: LoopedKVCache | None = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass returning exact `lumen/CONTRACTS.md` contract keys.

        Returns:
            `{
                "logits": Tensor [B, T (+ coconut_steps), V],
                "halting_probs": Tensor [B, R],
                "token_halting_probs": Tensor [B, T (+ coconut_steps), R],
                "expected_loops": Tensor [B],
                "mtp_logits": list[Tensor] (empty when return_mtp_logits=False),
                "aux_losses": dict[str, Tensor],
            }`
            plus optional `"past_key_values"` (when `use_cache=True` or `past_key_values` given),
            `"hidden_states"` (when `return_hidden_states=True`), and `"coconut_latents"`.
        """
        if input_ids is None and inputs_embeds is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided")

        num_loops = self.config.max_loops if max_loops is None else int(max_loops)
        if num_loops < 1:
            raise ValueError(f"max_loops must be >= 1, got {num_loops}")

        latent_steps = (
            self.config.coconut_latent_steps
            if coconut_latent_steps is None
            else int(coconut_latent_steps)
        )
        if latent_steps < 0:
            raise ValueError(
                f"coconut_latent_steps must be >= 0, got {latent_steps}"
            )
        if latent_steps > 0 and self.coconut_adapter is None:
            raise ValueError(
                "coconut_latent_steps > 0 requires RetroLoopedConfig(enable_coconut=True)"
            )

        cache_active = bool(use_cache or past_key_values is not None)
        kv_cache: LoopedKVCache | None = None
        if cache_active:
            if past_key_values is None:
                kv_cache = LoopedKVCache()
            elif isinstance(past_key_values, LoopedKVCache):
                kv_cache = past_key_values
            else:
                raise TypeError(
                    "RetroLoopedWrapper requires `past_key_values` to be a `LoopedKVCache` "
                    f"(got {type(past_key_values).__name__}) so R=1..4 loops do not collide in KV cache."
                )

        h_seq = self._embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        cur_mask = attention_mask
        cur_cache_pos = cache_position

        # Optional COCONUT continuous latent thought loop: feeds final hidden states
        # directly back as continuous embeddings before decoding. When a populated
        # LoopedKVCache is active, each thought step runs against a shallow clone of
        # kv_cache so cached prefix context is preserved without mutating caller's cache.
        latent_vectors: list[torch.Tensor] = []
        if latent_steps > 0:
            assert self.coconut_adapter is not None
            bsz = h_seq.shape[0]
            has_past_kv = kv_cache is not None and kv_cache.get_seq_length() > 0
            for _ in range(latent_steps):
                thought_cache = kv_cache.shallow_clone() if (has_past_kv and kv_cache is not None) else None
                h_thought, _hp, _el, _kl, _thp = self._forward_embeddings(
                    h_seq,
                    state_slots=state_slots,
                    num_loops=num_loops,
                    attention_mask=cur_mask,
                    slot_mask=slot_mask,
                    kv_cache=thought_cache,
                    use_cache=has_past_kv,
                    cache_position=cur_cache_pos,
                )
                z_next = self.coconut_adapter(h_thought[:, -1:, :])
                latent_vectors.append(z_next)
                h_seq = torch.cat([h_seq, z_next], dim=1)
                cur_mask = _extend_attention_mask_for_latent(cur_mask, bsz)
                if cur_cache_pos is not None:
                    next_pos = cur_cache_pos[-1:] + 1
                    cur_cache_pos = torch.cat([cur_cache_pos, next_pos], dim=0)

        want_deep_sup = (
            float(self.config.deep_supervision_weight) > 0.0
            and num_loops >= 2
            and labels is not None
        )
        fwd_out = self._forward_embeddings(
            h_seq,
            state_slots=state_slots,
            num_loops=num_loops,
            attention_mask=cur_mask,
            slot_mask=slot_mask,
            kv_cache=kv_cache,
            use_cache=cache_active,
            cache_position=cur_cache_pos,
            return_last_core=want_deep_sup,
        )
        if want_deep_sup:
            h_final, halting_probs, expected_loops, halting_kl, token_halting_probs, last_core_state = fwd_out
        else:
            h_final, halting_probs, expected_loops, halting_kl, token_halting_probs = fwd_out
            last_core_state = None

        logits = self._lm_head(h_final)
        emit_mtp_logits = True if return_mtp_logits is None else bool(return_mtp_logits)
        tied_head = self._lm_head if self.config.tie_mtp_lm_head else None

        weighted_halting_kl = halting_kl * float(self.config.halting_kl_weight)
        halting_entropy = self.compute_halting_entropy(token_halting_probs)
        halting_ent_w = float(self.config.halting_entropy_weight)
        aux_losses: dict[str, torch.Tensor] = {
            "halting_kl": halting_kl,
            "weighted_halting_kl": weighted_halting_kl,
            "halting_entropy": halting_entropy,
        }
        total_aux = weighted_halting_kl
        if halting_ent_w > 0.0 and num_loops > 1:
            # Subtract entropy bonus (bounded so KL remains positive overall) to fight r=0 collapse.
            total_aux = total_aux - halting_ent_w * halting_entropy.to(dtype=total_aux.dtype)

        aligned_labels: torch.Tensor | None = None
        if labels is not None:
            if latent_steps > 0 and labels.shape[1] == logits.shape[1] - latent_steps:
                pad_ignore = torch.full(
                    (labels.shape[0], latent_steps),
                    -100,
                    device=labels.device,
                    dtype=labels.dtype,
                )
                aligned_labels = torch.cat([labels, pad_ignore], dim=1)
            else:
                aligned_labels = labels

        if want_deep_sup and last_core_state is not None and aligned_labels is not None:
            ds_loss = self._compute_last_loop_deep_sup(
                last_core_state,
                state_slots=state_slots,
                slot_mask=slot_mask,
                attention_mask=cur_mask,
                num_loops=num_loops,
                labels=aligned_labels,
            )
            aux_losses["deep_sup_loss"] = ds_loss
            total_aux = total_aux + float(self.config.deep_supervision_weight) * ds_loss.to(dtype=total_aux.dtype)

        if self.mtp_head is not None:
            if emit_mtp_logits:
                mtp_logits = self.mtp_head(h_final, lm_head=tied_head)
                if aligned_labels is not None:
                    mtp_loss = compute_mtp_loss(mtp_logits, aligned_labels)
                    aux_losses["mtp_loss"] = mtp_loss
                    total_aux = total_aux + mtp_loss
            else:
                mtp_logits = []
                if aligned_labels is not None:
                    mtp_loss = self.mtp_head.compute_loss_sequential(
                        h_final,
                        aligned_labels,
                        lm_head=tied_head,
                    )
                    aux_losses["mtp_loss"] = mtp_loss
                    total_aux = total_aux + mtp_loss
        else:
            mtp_logits = []

        aux_losses["total_aux"] = total_aux

        result: dict[str, Any] = {
            "logits": logits,
            "halting_probs": halting_probs,
            "token_halting_probs": token_halting_probs,
            "expected_loops": expected_loops,
            "mtp_logits": mtp_logits,
            "aux_losses": aux_losses,
        }
        if cache_active and kv_cache is not None:
            result["past_key_values"] = kv_cache
        if return_hidden_states:
            result["hidden_states"] = h_final
        if latent_vectors:
            result["coconut_latents"] = torch.cat(latent_vectors, dim=1)
        return result


__all__ = [
    "RetroLoopedConfig",
    "LoopedKVCache",
    "LoopLoRA",
    "AdaptiveHaltingGate",
    "RetroLoopedWrapper",
]
