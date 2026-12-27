"""Offline unit tests for M2X-LUMEN Core Architecture (Squad S1).

Tests:
- `lumen/arch_state_slots.py`
- `lumen/arch_mtp4.py`
- `lumen/arch_retro_looped.py`

Run offline with unittest or pytest, e.g.:
  python -B -m unittest lumen/test_lumen_arch.py -v
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

# Ensure repo root is on sys.path when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from lumen.arch_mtp4 import MTP4Head, compute_mtp_loss, speculative_verify_draft
from lumen.arch_retro_looped import (
    AdaptiveHaltingGate,
    LoopLoRA,
    LoopedKVCache,
    RetroLoopedConfig,
    RetroLoopedWrapper,
    _build_4d_causal_attention_mask,
)
from lumen.arch_state_slots import (
    NUM_SLOT_BANDS,
    SLOT_COUNT,
    SLOT_DIM,
    DifferentialAttention,
    RMSNorm,
    WorldStateSlotCrossAttention,
    WorldStateSlotProjector,
    slot_index_to_band,
)


# ---------------------------------------------------------------------------
# Synthetic Tiny Backbones (Flat & Ministral-style HF Layout)
# ---------------------------------------------------------------------------


class _TinyCausalLayer(nn.Module):
    """Minimal deterministic causal Transformer block for fast CPU tests."""

    def __init__(self, d_model: int, num_heads: int = 4, layer_idx: int = 0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.layer_idx = layer_idx

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn1 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.ffn2 = nn.Linear(2 * d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_value: object | None = None,
    ) -> torch.Tensor:
        bsz, q_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, q_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)
        kv_len = k.shape[-2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if q_len > 1:
            k_pos = torch.arange(kv_len, device=x.device)
            past_len = kv_len - q_len
            q_pos = torch.arange(past_len, kv_len, device=x.device)
            causal = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
            scores = scores.masked_fill(causal[None, None, :, :], -1e9)
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                key_keep = attention_mask.to(device=x.device, dtype=torch.bool)
                scores = scores.masked_fill(~key_keep[:, None, None, :kv_len], -1e9)
            elif attention_mask.ndim == 4:
                if attention_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attention_mask.to(x.device), -1e9)
                else:
                    add_m = attention_mask.to(device=x.device, dtype=scores.dtype)
                    finfo_half = float(torch.finfo(add_m.dtype).min) * 0.5
                    masked = (~torch.isfinite(add_m)) | (add_m <= finfo_half)
                    scores = scores.masked_fill(masked, -1e9)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, dim)
        x = x + self.o_proj(out)
        x = x + self.ffn2(F.silu(self.ffn1(self.norm2(x))))
        return x


class _TinyFlatBackbone(nn.Module):
    """Flat layout: `embed_tokens`, `layers`, `norm`, `lm_head`."""

    def __init__(self, vocab_size: int = 96, d_model: int = 64, num_layers: int = 6) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_TinyCausalLayer(d_model, layer_idx=i) for i in range(num_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        return self.lm_head(self.norm(h))


class _TinyRotaryEmb(nn.Module):
    """Stub rotary embedding matching HF Mistral/Ministral `(cos, sin)` interface."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pos = position_ids.to(dtype=x.dtype).unsqueeze(-1)
        freq = torch.linspace(0.01, 0.1, self.d_model, device=x.device, dtype=x.dtype)
        angles = pos * freq
        return torch.cos(angles), torch.sin(angles)


class _TinyMinistralDecoderLayer(nn.Module):
    """HF Ministral-style layer accepting `position_ids`, `position_embeddings`, `past_key_value`, `cache_position`."""

    def __init__(self, d_model: int, layer_idx: int = 0) -> None:
        super().__init__()
        self.core = _TinyCausalLayer(d_model, layer_idx=layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_key_value: object | None = None,
        cache_position: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor]:
        if position_embeddings is not None:
            cos, _sin = position_embeddings
            hidden_states = hidden_states + 0.01 * cos
        out = self.core(
            hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
        )
        return (out,)


class _TinyMinistralInnerModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.rotary_emb = _TinyRotaryEmb(d_model)
        self.layers = nn.ModuleList(
            [_TinyMinistralDecoderLayer(d_model, layer_idx=i) for i in range(num_layers)]
        )
        self.norm = RMSNorm(d_model)


class _TinyMinistralBackbone(nn.Module):
    """HF Ministral-3-3B style layout: `model.{embed_tokens,rotary_emb,layers,norm}` + `lm_head`."""

    def __init__(self, vocab_size: int = 96, d_model: int = 64, num_layers: int = 6) -> None:
        super().__init__()
        self.model = _TinyMinistralInnerModel(vocab_size, d_model, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids)
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = self.model.rotary_emb(h, pos_ids)
        for layer in self.model.layers:
            (h,) = layer(
                h,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
            )
        return self.lm_head(self.model.norm(h))


class _TinyMistral3CompositeModel(nn.Module):
    """Matches Mistral3ForConditionalGeneration.model wrapping `language_model`."""

    def __init__(self, vocab_size: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.language_model = _TinyMinistralInnerModel(vocab_size, d_model, num_layers)


class _TinyMistral3ConditionalBackbone(nn.Module):
    """Mistral3ForConditionalGeneration layout: `model.language_model.*` + `lm_head`."""

    def __init__(self, vocab_size: int = 96, d_model: int = 64, num_layers: int = 6) -> None:
        super().__init__()
        self.model = _TinyMistral3CompositeModel(vocab_size, d_model, num_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lm = self.model.language_model
        h = lm.embed_tokens(input_ids)
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        pos_emb = lm.rotary_emb(h, pos_ids)
        for layer in lm.layers:
            (h,) = layer(
                h,
                attention_mask=attention_mask,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
            )
        return self.lm_head(lm.norm(h))


class _TinyPeftLoraLinear(nn.Module):
    """Minimal in-place PEFT LoRA wrapper around nn.Linear."""

    def __init__(self, base_layer: nn.Linear, r: int = 4) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False)
        nn.init.normal_(self.lora_A.weight, std=0.05)
        nn.init.normal_(self.lora_B.weight, std=0.05)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.base_layer(x) + self.lora_B(self.lora_A(x))


class _TinyPeftBaseContainer(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model


class _TinyPeftModel(nn.Module):
    """Mock PeftModel exposing `get_base_model()` and `base_model.model` with in-place LoRA hooks."""

    def __init__(self, base: _TinyMistral3ConditionalBackbone, r: int = 4) -> None:
        super().__init__()
        # Inject in-place LoRA wrappers into every layer's qkv projection.
        self.lora_hooks: list[_TinyPeftLoraLinear] = []
        for layer in base.model.language_model.layers:
            wrapped = _TinyPeftLoraLinear(layer.core.qkv, r=r)
            layer.core.qkv = wrapped
            self.lora_hooks.append(wrapped)
        self.base_model = _TinyPeftBaseContainer(base)

    def get_base_model(self) -> nn.Module:
        return self.base_model.model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.base_model.model(input_ids, attention_mask=attention_mask)


def _make_small_config(
    *,
    num_layers: int = 6,
    prelude_end: int = 2,
    core_end: int = 4,
    max_loops: int = 4,
    d_model: int = 64,
    lora_r: int = 8,
    mtp_steps: int = 3,
    coconut_latent_steps: int = 0,
) -> RetroLoopedConfig:
    return RetroLoopedConfig(
        num_layers=num_layers,
        prelude_end=prelude_end,
        core_end=core_end,
        max_loops=max_loops,
        d_model=d_model,
        lora_r=lora_r,
        slot_count=SLOT_COUNT,
        slot_dim=SLOT_DIM,
        slot_num_heads=4,
        diff_num_heads=4,
        mtp_steps=mtp_steps,
        coconut_latent_steps=coconut_latent_steps,
    )


# ---------------------------------------------------------------------------
# Unit Test Suite
# ---------------------------------------------------------------------------


class TestLumenCoreArch(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_default_config_matches_contracts(self) -> None:
        cfg = RetroLoopedConfig()
        self.assertEqual(cfg.num_layers, 26)
        self.assertEqual(cfg.prelude_end, 6)
        self.assertEqual(cfg.core_end, 20)
        self.assertEqual(cfg.max_loops, 4)
        self.assertEqual(cfg.d_model, 3072)
        self.assertEqual(cfg.lora_r, 16)
        self.assertEqual(cfg.slot_count, 32)
        self.assertEqual(cfg.slot_dim, 32)
        self.assertEqual(cfg.mtp_steps, 3)

    def test_step0_bit_identity_flat_backbone(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=96, d_model=64, num_layers=6).eval()
        cfg = _make_small_config()
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()

        input_ids = torch.randint(0, 96, (2, 10))
        with torch.no_grad():
            base_logits = backbone(input_ids)
            out_no_slots = wrapper(input_ids, state_slots=None, max_loops=1)
            slots = torch.randn(2, SLOT_COUNT, SLOT_DIM)
            out_with_slots = wrapper(input_ids, state_slots=slots, max_loops=1)

        diff_no_slots = (out_no_slots["logits"] - base_logits).abs().max().item()
        diff_with_slots = (out_with_slots["logits"] - base_logits).abs().max().item()
        self.assertLess(diff_no_slots, 1e-6)
        self.assertLess(diff_with_slots, 1e-6)

        # Contract keys check.
        expected_keys = {
            "logits",
            "halting_probs",
            "token_halting_probs",
            "expected_loops",
            "mtp_logits",
            "aux_losses",
        }
        self.assertEqual(set(out_no_slots.keys()), expected_keys)
        self.assertEqual(out_no_slots["token_halting_probs"].shape, (2, 10, 1))
        self.assertTrue(torch.allclose(out_no_slots["expected_loops"], torch.ones(2)))

    def test_step0_bit_identity_ministral_style_backbone(self) -> None:
        backbone = _TinyMinistralBackbone(vocab_size=112, d_model=64, num_layers=6).eval()
        cfg = _make_small_config()
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()

        input_ids = torch.randint(0, 112, (2, 9))
        attn_mask = torch.ones((2, 9), dtype=torch.long)
        attn_mask[1, -2:] = 0

        with torch.no_grad():
            base_logits = backbone(input_ids, attention_mask=attn_mask)
            out = wrapper(
                input_ids,
                state_slots=None,
                max_loops=1,
                attention_mask=attn_mask,
            )

        max_diff = (out["logits"] - base_logits).abs().max().item()
        self.assertLess(max_diff, 1e-6)
        self.assertEqual(out["logits"].shape, (2, 9, 112))
        self.assertEqual(len(out["mtp_logits"]), 3)

    def test_loops_r1_to_r4_and_extrapolation_shapes(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=80, d_model=64, num_layers=6)
        cfg = _make_small_config(max_loops=4, mtp_steps=3)
        wrapper = RetroLoopedWrapper(backbone, cfg)

        bsz, seq_len = 3, 12
        input_ids = torch.randint(0, 80, (bsz, seq_len))
        slots = torch.randn(bsz, SLOT_COUNT, SLOT_DIM)

        for r in (1, 2, 3, 4, 6):
            out = wrapper(input_ids, state_slots=slots, max_loops=r)
            self.assertEqual(out["logits"].shape, (bsz, seq_len, 80))
            self.assertEqual(out["halting_probs"].shape, (bsz, r))
            self.assertEqual(out["expected_loops"].shape, (bsz,))
            self.assertEqual(len(out["mtp_logits"]), 3)
            for m_logits in out["mtp_logits"]:
                self.assertEqual(m_logits.shape, (bsz, seq_len, 80))

            # Halting distribution invariants.
            hp = out["halting_probs"]
            self.assertTrue(torch.all(hp >= 0.0))
            self.assertTrue(torch.allclose(hp.sum(dim=-1), torch.ones(bsz), atol=1e-5))
            el = out["expected_loops"]
            self.assertTrue(torch.all(el >= 1.0 - 1e-5))
            self.assertTrue(torch.all(el <= float(r) + 1e-5))
            kl = out["aux_losses"]["halting_kl"]
            self.assertTrue(torch.isfinite(kl))
            self.assertGreaterEqual(kl.item(), 0.0)
            if r == 1:
                self.assertAlmostEqual(kl.item(), 0.0, places=6)

    def test_gradient_flow_into_all_lumen_modules(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        cfg = _make_small_config(max_loops=4, mtp_steps=3)
        wrapper = RetroLoopedWrapper(backbone, cfg)

        bsz, seq_len = 2, 10
        input_ids = torch.randint(0, 64, (bsz, seq_len))
        labels = torch.randint(0, 64, (bsz, seq_len))
        slots = torch.randn(bsz, SLOT_COUNT, SLOT_DIM)

        # Phase 1: Step-0 backward (with zero-init gates B=0, gamma=0, diff_gamma=0).
        out = wrapper(input_ids, state_slots=slots, max_loops=3, labels=labels)
        ntp_loss = F.cross_entropy(
            out["logits"][:, :-1, :].reshape(-1, 64),
            labels[:, 1:].reshape(-1),
        )
        loss = ntp_loss + out["aux_losses"]["total_aux"]
        loss.backward()

        assert wrapper.loop_lora is not None
        assert wrapper.slot_cross_attn is not None
        assert wrapper.diff_gamma is not None
        assert wrapper.diff_attn is not None
        assert wrapper.mtp_head is not None

        self.assertIsNotNone(wrapper.loop_lora.lora_B.grad)
        self.assertGreater(wrapper.loop_lora.lora_B.grad[:3].abs().sum().item(), 0.0)
        self.assertIsNotNone(wrapper.alpha_r.grad)
        # alpha_r parameterizes active loops r >= 1 (shape [max_loops - 1]): r=1 -> [0], r=2 -> [1].
        self.assertEqual(tuple(wrapper.alpha_r.shape), (cfg.max_loops - 1,))
        self.assertGreater(wrapper.alpha_r.grad[:2].abs().sum().item(), 0.0)
        self.assertIsNotNone(wrapper.step_embeddings.grad)
        self.assertGreater(wrapper.step_embeddings.grad[:3].abs().sum().item(), 0.0)
        self.assertIsNotNone(wrapper.halting_gate.proj.weight.grad)
        self.assertGreater(wrapper.halting_gate.proj.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(wrapper.slot_cross_attn.gamma.grad)
        self.assertGreater(wrapper.slot_cross_attn.gamma.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(wrapper.diff_gamma.grad)
        self.assertGreater(wrapper.diff_gamma.grad.abs().sum().item(), 0.0)
        for block in wrapper.mtp_head.blocks:
            self.assertIsNotNone(block.fc1.weight.grad)
            self.assertGreater(block.fc1.weight.grad.abs().sum().item(), 0.0)

        # Phase 2: After 1 optimizer step (non-zero gates), internal LoRA-A, SlotCrossAttn,
        # SlotProjector (including 5-band embeddings), and DifferentialAttention all get grads.
        wrapper.zero_grad()
        with torch.no_grad():
            wrapper.loop_lora.lora_B.fill_(0.05)
            wrapper.slot_cross_attn.gamma.fill_(0.25)
            wrapper.diff_gamma.fill_(0.25)

        out2 = wrapper(input_ids, state_slots=slots, max_loops=3, labels=labels)
        loss2 = (
            F.cross_entropy(
                out2["logits"][:, :-1, :].reshape(-1, 64),
                labels[:, 1:].reshape(-1),
            )
            + out2["aux_losses"]["total_aux"]
        )
        loss2.backward()

        self.assertGreater(wrapper.loop_lora.lora_A.grad[:3].abs().sum().item(), 0.0)
        self.assertGreater(wrapper.slot_cross_attn.q_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(wrapper.slot_cross_attn.k_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(wrapper.slot_cross_attn.v_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(
            wrapper.slot_cross_attn.projector.band_embed.weight.grad.abs().sum().item(), 0.0
        )
        self.assertGreater(wrapper.diff_attn.q_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(wrapper.diff_attn.k_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(wrapper.diff_attn.v_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(wrapper.diff_attn.lambda_q1.grad.abs().sum().item(), 0.0)
        self.assertGreater(wrapper.diff_attn.lambda_q2.grad.abs().sum().item(), 0.0)

    def test_world_state_slot_bands_and_gamma_sensitivity(self) -> None:
        # Verify exact 5-band partitioning from CONTRACTS.md.
        expected_bands = (
            [0] * 8  # 0..7 inventory
            + [1] * 8  # 8..15 chests
            + [2] * 6  # 16..21 3D geometry
            + [3] * 4  # 22..25 vitals/threats
            + [4] * 6  # 26..31 authority/orders
        )
        self.assertEqual(len(expected_bands), SLOT_COUNT)
        self.assertEqual([slot_index_to_band(i) for i in range(SLOT_COUNT)], expected_bands)

        proj = WorldStateSlotProjector(slot_dim=SLOT_DIM, d_model=64)
        self.assertEqual(proj.band_embed.num_embeddings, NUM_SLOT_BANDS)
        self.assertEqual(proj.band_ids.tolist(), expected_bands)

        # Standalone cross-attention sensitivity.
        cross = WorldStateSlotCrossAttention(d_model=64, slot_dim=SLOT_DIM, num_heads=4)
        self.assertEqual(cross.gamma.item(), 0.0)
        h = torch.randn(2, 8, 64)
        slots_a = torch.randn(2, SLOT_COUNT, SLOT_DIM)
        slots_b = torch.randn(2, SLOT_COUNT, SLOT_DIM) * 3.0 + 1.5

        with torch.no_grad():
            out_a0 = cross(h, slots_a)
            out_b0 = cross(h, slots_b)
        self.assertEqual((out_a0 - h).abs().max().item(), 0.0)
        self.assertEqual((out_a0 - out_b0).abs().max().item(), 0.0)

        with torch.no_grad():
            cross.gamma.fill_(0.6)
            out_a1 = cross(h, slots_a)
            out_b1 = cross(h, slots_b)
        self.assertGreater((out_a1 - out_b1).abs().max().item(), 1e-3)

        # All-masked slot row must remain finite (no NaN from softmax(-inf)).
        slot_mask = torch.ones((2, SLOT_COUNT), dtype=torch.bool)
        slot_mask[1, :] = False
        out_masked = cross(h, slots_a, slot_mask=slot_mask)
        self.assertTrue(torch.isfinite(out_masked).all())

        # End-to-end wrapper sensitivity once gamma != 0.
        backbone = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6).eval()
        wrapper = RetroLoopedWrapper(backbone, _make_small_config()).eval()
        assert wrapper.slot_cross_attn is not None
        input_ids = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            wrapper.slot_cross_attn.gamma.fill_(0.5)
            logits_a = wrapper(input_ids, state_slots=slots_a, max_loops=2)["logits"]
            logits_b = wrapper(input_ids, state_slots=slots_b, max_loops=2)["logits"]
        self.assertGreater((logits_a - logits_b).abs().max().item(), 1e-3)

    def test_differential_attention_lambda_causality_and_grad(self) -> None:
        diff_attn = DifferentialAttention(d_model=64, num_heads=4, lambda_init=0.2, causal=True)
        self.assertAlmostEqual(diff_attn.current_lambda().item(), 0.2, places=6)

        x = torch.randn(2, 10, 64, requires_grad=True)
        out1 = diff_attn(x)
        self.assertEqual(out1.shape, x.shape)

        # Causality check: perturbing tokens [6..9] must not alter outputs [0..5].
        x_pert = x.detach().clone()
        x_pert[:, 6:, :] += 5.0
        with torch.no_grad():
            out_clean = diff_attn(x.detach())
            out_pert = diff_attn(x_pert)
        self.assertLess((out_clean[:, :6, :] - out_pert[:, :6, :]).abs().max().item(), 1e-6)
        self.assertGreater((out_clean[:, 6:, :] - out_pert[:, 6:, :]).abs().max().item(), 1e-3)

        # Gradient flow into lambda parameters & head RMSNorm.
        out1.pow(2).mean().backward()
        self.assertIsNotNone(x.grad)
        for p_name in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
            grad = getattr(diff_attn, p_name).grad
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().sum().item(), 0.0)
        self.assertGreater(diff_attn.head_norm.weight.grad.abs().sum().item(), 0.0)

    def test_mtp4_shift_loss_ignore_index_and_heads(self) -> None:
        bsz, seq_len, vocab = 2, 8, 24
        target_ids = torch.randint(0, vocab, (bsz, seq_len))

        # Construct synthetic oracle logits aligned to shifts +2, +3, +4.
        oracle_logits: list[torch.Tensor] = []
        for shift in (2, 3, 4):
            logits = torch.full((bsz, seq_len, vocab), -10.0)
            for b in range(bsz):
                for t in range(seq_len - shift):
                    logits[b, t, target_ids[b, t + shift]] = 10.0
            oracle_logits.append(logits)

        loss_oracle = compute_mtp_loss(oracle_logits, target_ids, weights=(0.3, 0.2, 0.1))
        self.assertLess(loss_oracle.item(), 1e-3)

        # Corrupting targets by rolling breaks alignment and raises loss strongly.
        wrong_targets = (target_ids + 1) % vocab
        loss_wrong = compute_mtp_loss(oracle_logits, wrong_targets, weights=(0.3, 0.2, 0.1))
        self.assertGreater(loss_wrong.item(), 5.0)

        # ignore_index=-100 masking: all masked -> exact finite 0.0 (never NaN).
        all_ignored = torch.full_like(target_ids, -100)
        loss_ignored = compute_mtp_loss(oracle_logits, all_ignored)
        self.assertTrue(torch.isfinite(loss_ignored))
        self.assertEqual(loss_ignored.item(), 0.0)

        # Short sequence edge case (T=2 <= shift for all heads).
        short_logits = [torch.randn(1, 2, vocab, requires_grad=True) for _ in range(3)]
        short_targets = torch.randint(0, vocab, (1, 2))
        short_loss = compute_mtp_loss(short_logits, short_targets)
        self.assertTrue(torch.isfinite(short_loss))
        self.assertEqual(short_loss.item(), 0.0)

        # Standalone MTP4Head (untied & tied) + greedy draft prediction.
        lm_head = nn.Linear(64, vocab, bias=False)
        head_tied = MTP4Head(64, vocab, num_extra_heads=3, tied_lm_head=lm_head)
        head_untied = MTP4Head(64, vocab, num_extra_heads=3, share_output_head=False)
        h = torch.randn(bsz, seq_len, 64)
        base_logits = lm_head(h)

        out_tied = head_tied(h)
        out_untied = head_untied(h)
        self.assertEqual(len(out_tied), 3)
        self.assertEqual(len(out_untied), 3)
        drafts = head_tied.predict_draft_tokens(h, base_logits=base_logits)
        self.assertEqual(drafts.shape, (bsz, 4))

    def test_speculative_verify_draft_exact_lossless(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=48, d_model=32, num_layers=2).eval()
        prefix = torch.tensor([[3, 7, 11, 5]], dtype=torch.long)

        # Compute ground-truth autoregressive greedy next 5 tokens.
        greedy_truth: list[int] = []
        seq = prefix.clone()
        with torch.no_grad():
            for _ in range(5):
                nxt = int(backbone(seq)[0, -1, :].argmax(dim=-1).item())
                greedy_truth.append(nxt)
                seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)

        calls = {"n": 0}

        def target_fn(ids: torch.Tensor) -> torch.Tensor:
            calls["n"] += 1
            return backbone(ids)

        # Case A: Perfect 4-token draft -> 4 accepted + 1 bonus = 5 tokens in 1 forward!
        res_all = speculative_verify_draft(target_fn, greedy_truth[:4], prefix_ids=prefix)
        self.assertEqual(calls["n"], 1)
        self.assertTrue(res_all["all_accepted"])
        self.assertEqual(res_all["accepted_count"], 4)
        self.assertEqual(res_all["acceptance_rate"], 1.0)
        self.assertEqual(res_all["tokens_per_forward"], 5.0)
        self.assertEqual(res_all["emitted_tokens"], greedy_truth[:5])
        self.assertIsNone(res_all["rejection_index"])

        # Case B: Partial acceptance (first 2 match, 3rd wrong) -> emits 2 + exact correction.
        partial_draft = [greedy_truth[0], greedy_truth[1], (greedy_truth[2] + 1) % 48, 0]
        res_part = speculative_verify_draft(target_fn, partial_draft, prefix_ids=prefix)
        self.assertFalse(res_part["all_accepted"])
        self.assertEqual(res_part["accepted_count"], 2)
        self.assertEqual(res_part["rejection_index"], 2)
        self.assertEqual(res_part["tokens_per_forward"], 3.0)
        self.assertEqual(res_part["emitted_tokens"], greedy_truth[:3])

        # Case C: Zero match -> emits exact 1st greedy token (lossless fallback).
        bad_draft = [(greedy_truth[0] + 1) % 48, 1, 2, 3]
        res_zero = speculative_verify_draft(target_fn, bad_draft, prefix_ids=prefix)
        self.assertEqual(res_zero["accepted_count"], 0)
        self.assertEqual(res_zero["rejection_index"], 0)
        self.assertEqual(res_zero["tokens_per_forward"], 1.0)
        self.assertEqual(res_zero["emitted_tokens"], [greedy_truth[0]])

        # Case D: prefix_ids=None mode (caller supplies draft-only verification logits).
        def draft_only_fn(draft_ids: torch.Tensor) -> torch.Tensor:
            # 4 logits predicting [10, 20, 30, 40] + 1 bonus logit predicting 41.
            v = torch.full((1, 5, 48), -5.0)
            for idx, tok in enumerate((10, 20, 30, 40, 41)):
                v[0, idx, tok] = 5.0
            return v

        res_noprefix = speculative_verify_draft(draft_only_fn, [10, 20, 30, 40])
        self.assertTrue(res_noprefix["all_accepted"])
        self.assertEqual(res_noprefix["emitted_tokens"], [10, 20, 30, 40, 41])

    def test_coconut_continuous_latent_mode(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        cfg = _make_small_config(max_loops=2, mtp_steps=3, coconut_latent_steps=2)
        wrapper = RetroLoopedWrapper(backbone, cfg)

        bsz, seq_len = 2, 7
        input_ids = torch.randint(0, 64, (bsz, seq_len))
        labels = torch.randint(0, 64, (bsz, seq_len))
        attn_mask = torch.ones((bsz, seq_len), dtype=torch.long)

        out = wrapper(
            input_ids,
            max_loops=2,
            attention_mask=attn_mask,
            labels=labels,
        )
        self.assertEqual(out["logits"].shape, (bsz, seq_len + 2, 64))
        self.assertIn("coconut_latents", out)
        self.assertEqual(out["coconut_latents"].shape, (bsz, 2, 64))
        self.assertEqual(out["mtp_logits"][0].shape, (bsz, seq_len + 2, 64))

        # Backprop through continuous latent thoughts into coconut_adapter & embeddings.
        loss = out["logits"][:, -1, :].pow(2).mean() + out["aux_losses"]["total_aux"]
        loss.backward()
        assert wrapper.coconut_adapter is not None
        self.assertIsNotNone(wrapper.coconut_adapter.fc2.weight.grad)
        self.assertGreater(wrapper.coconut_adapter.fc2.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(backbone.embed_tokens.weight.grad)
        self.assertGreater(backbone.embed_tokens.weight.grad.abs().sum().item(), 0.0)

    def test_mistral3_conditional_and_peft_layouts(self) -> None:
        # 1. Mistral3ForConditionalGeneration (`model.language_model.*` + `lm_head`).
        m3 = _TinyMistral3ConditionalBackbone(vocab_size=96, d_model=64, num_layers=6).eval()
        cfg = _make_small_config(max_loops=3)
        wrapper_m3 = RetroLoopedWrapper(m3, cfg).eval()

        input_ids = torch.randint(0, 96, (2, 8))
        attn_mask = torch.ones((2, 8), dtype=torch.long)
        attn_mask[1, -2:] = 0
        with torch.no_grad():
            base_logits = m3(input_ids, attention_mask=attn_mask)
            out_m3 = wrapper_m3(input_ids, max_loops=1, attention_mask=attn_mask)
        self.assertLess((out_m3["logits"] - base_logits).abs().max().item(), 1e-6)

        # 2. PeftModel wrapping Mistral3ForConditionalGeneration without detaching LoRA hooks!
        m3_for_peft = _TinyMistral3ConditionalBackbone(vocab_size=96, d_model=64, num_layers=6)
        peft_backbone = _TinyPeftModel(m3_for_peft, r=4).eval()
        wrapper_peft = RetroLoopedWrapper(peft_backbone, cfg).eval()

        for hook in peft_backbone.lora_hooks:
            hook.calls = 0
        with torch.no_grad():
            peft_base_logits = peft_backbone(input_ids, attention_mask=attn_mask)
            for hook in peft_backbone.lora_hooks:
                hook.calls = 0
            out_peft = wrapper_peft(input_ids, max_loops=1, attention_mask=attn_mask)
        self.assertLess((out_peft["logits"] - peft_base_logits).abs().max().item(), 1e-6)
        # Every layer's in-place LoRA hook MUST have been invoked!
        self.assertTrue(all(h.calls == 1 for h in peft_backbone.lora_hooks))

        # Backprop through wrapper_peft must deliver non-zero gradients to PEFT LoRA weights.
        wrapper_peft.train()
        out_train = wrapper_peft(input_ids, max_loops=2, attention_mask=attn_mask)
        out_train["logits"].pow(2).mean().backward()
        for hook in peft_backbone.lora_hooks:
            self.assertIsNotNone(hook.lora_B.weight.grad)
            self.assertGreater(hook.lora_B.weight.grad.abs().sum().item(), 0.0)

    def test_unique_state_dict_storages_safetensors_safe_and_deepcopy(self) -> None:
        backbone = _TinyMistral3ConditionalBackbone(vocab_size=96, d_model=64, num_layers=6).eval()
        cfg = _make_small_config(max_loops=4)
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()

        sd = wrapper.state_dict()
        # No duplicate _container / _layers / _embed_tokens / _norm / _lm_head / _rotary_emb keys.
        forbidden_prefixes = (
            "_container.",
            "_embed_tokens.",
            "_layers.",
            "_norm.",
            "_lm_head.",
            "_rotary_emb.",
        )
        for k in sd.keys():
            self.assertFalse(k.startswith(forbidden_prefixes), f"Duplicate key in state_dict: {k}")

        # Safetensors invariant: ZERO shared storage pointers across state_dict entries.
        seen_ptrs: dict[tuple[int, int], str] = {}
        for k, tensor in sd.items():
            if tensor.numel() == 0:
                continue
            key_ptr = (tensor.data_ptr(), int(tensor.storage_offset()))
            self.assertNotIn(
                key_ptr,
                seen_ptrs,
                f"Shared tensor storage between {k} and {seen_ptrs.get(key_ptr)}",
            )
            seen_ptrs[key_ptr] = k

        # copy.deepcopy must preserve exact internal references to the copied backbone.
        cloned = copy.deepcopy(wrapper)
        self.assertIsNot(cloned.backbone, wrapper.backbone)
        self.assertIs(cloned._layers, cloned.backbone.model.language_model.layers)
        self.assertIsNot(cloned._layers, wrapper._layers)
        input_ids = torch.randint(0, 96, (2, 6))
        with torch.no_grad():
            y_orig = wrapper(input_ids, max_loops=2)["logits"]
            y_clone = cloned(input_ids, max_loops=2)["logits"]
        self.assertLess((y_orig - y_clone).abs().max().item(), 1e-6)
        # Mutating clone must not affect original.
        with torch.no_grad():
            cloned.alpha_r.fill_(9.0)
            y_orig_after = wrapper(input_ids, max_loops=2)["logits"]
        self.assertEqual((y_orig - y_orig_after).abs().max().item(), 0.0)

    def test_left_pad_4d_neg_inf_and_2d_zero_nan_zero_leak(self) -> None:
        diff = DifferentialAttention(d_model=64, num_heads=4, lambda_init=0.2, causal=True)
        bsz, seq_len = 2, 6
        x = torch.randn(bsz, seq_len, 64, requires_grad=True)

        # Case A: 2D left-padding [0, 0, 1, 1, 1, 1] for sample 0, [1, 1, 1, 1, 1, 1] for sample 1.
        mask_2d = torch.tensor(
            [[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]],
            dtype=torch.long,
        )
        out_2d = diff(x, attention_mask=mask_2d)
        self.assertTrue(torch.isfinite(out_2d).all())
        # All-masked left-pad rows [0, 1] of sample 0 must output exact zero (no NaN, no leak).
        self.assertEqual(out_2d[0, :2, :].abs().max().item(), 0.0)

        # Perturbing real/future tokens [2..5] must NOT leak into left-pad rows [0..1],
        # and perturbing [4..5] must NOT leak into [0..3].
        x_pert = x.detach().clone()
        x_pert[:, 4:, :] += 7.5
        with torch.no_grad():
            o_clean = diff(x.detach(), attention_mask=mask_2d)
            o_pert = diff(x_pert, attention_mask=mask_2d)
        self.assertLess((o_clean[:, :4, :] - o_pert[:, :4, :]).abs().max().item(), 1e-6)
        self.assertEqual(o_pert[0, :2, :].abs().max().item(), 0.0)

        # Backward through 2D left-pad must have zero NaNs.
        out_2d.pow(2).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

        # Case B: 4D literal -inf additive mask with all -inf rows on left-pad [0, 1].
        mask_4d = torch.full((bsz, 1, seq_len, seq_len), float("-inf"))
        for b in range(bsz):
            for q in range(seq_len):
                for k in range(q + 1):
                    if mask_2d[b, q] == 1 and mask_2d[b, k] == 1:
                        mask_4d[b, 0, q, k] = 0.0
        # Verify rows 0, 1 of sample 0 are truly all -inf.
        self.assertTrue(torch.isinf(mask_4d[0, 0, 0]).all())
        self.assertTrue(torch.isinf(mask_4d[0, 0, 1]).all())

        x2 = x.detach().clone().requires_grad_(True)
        out_4d = diff(x2, attention_mask=mask_4d)
        self.assertTrue(torch.isfinite(out_4d).all())
        self.assertEqual(out_4d[0, :2, :].abs().max().item(), 0.0)
        # Real tokens [2..5] must match 2D mask output within FP32 tolerance.
        self.assertLess((out_4d[0, 2:, :] - o_clean[0, 2:, :]).abs().max().item(), 1e-5)
        out_4d.pow(2).sum().backward()
        self.assertTrue(torch.isfinite(x2.grad).all())

        # Case C: End-to-end RetroLoopedWrapper at step-0 (diff_gamma=0) with 4D -inf & 2D left-pad.
        backbone = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        wrapper = RetroLoopedWrapper(backbone, _make_small_config(max_loops=2))
        input_ids = torch.randint(0, 64, (bsz, seq_len))
        out_w2d = wrapper(input_ids, max_loops=2, attention_mask=mask_2d)
        out_w4d = wrapper(input_ids, max_loops=2, attention_mask=mask_4d)
        self.assertTrue(torch.isfinite(out_w2d["logits"]).all())
        self.assertTrue(torch.isfinite(out_w4d["logits"]).all())
        out_w4d["logits"].pow(2).mean().backward()
        for name, p in wrapper.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"NaN/Inf grad in {name}")

    def test_differential_attention_lambda_clamp_and_q_ne_kv(self) -> None:
        diff = DifferentialAttention(d_model=64, num_heads=4, lambda_init=0.2, causal=True)
        # Extreme lambda weights must clamp dot product to [-20, 20] without exp overflow.
        with torch.no_grad():
            diff.lambda_q1.fill_(100.0)
            diff.lambda_k1.fill_(100.0)
            diff.lambda_q2.fill_(-100.0)
            diff.lambda_k2.fill_(100.0)
        lam = diff.current_lambda()
        self.assertTrue(torch.isfinite(lam))
        self.assertAlmostEqual(lam.item(), math.exp(20.0) - math.exp(-20.0) + 0.2, delta=1e2)

        # q_len != kv_len causal masking parity against full sequence.
        diff2 = DifferentialAttention(d_model=64, num_heads=4, lambda_init=0.2, causal=True).eval()
        x = torch.randn(2, 6, 64)
        with torch.no_grad():
            full_out = diff2(x)
            chunk_out = diff2(x[:, 4:, :], kv_states=x, is_causal=True)
            step_out = diff2(x[:, 5:6, :], kv_states=x, is_causal=True)
        self.assertLess((full_out[:, 4:, :] - chunk_out).abs().max().item(), 1e-5)
        self.assertLess((full_out[:, 5:6, :] - step_out).abs().max().item(), 1e-5)

    def test_layer_masks_without_update_causal_mask_and_446_style(self) -> None:
        # Case A: transformers >= 4.51 style (NO _update_causal_mask, layers accept **kwargs
        # and require 4D float mask + 1D cache_position + position_ids + position_embeddings).
        recorded_451: list[dict[str, object]] = []

        class _Strict451Layer(nn.Module):
            def __init__(self, d_model: int) -> None:
                super().__init__()
                self.core = _TinyCausalLayer(d_model)

            def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> tuple[torch.Tensor]:
                mask = kwargs.get("attention_mask")
                assert isinstance(mask, torch.Tensor) and mask.ndim == 4 and mask.is_floating_point()
                cpos = kwargs.get("cache_position")
                assert isinstance(cpos, torch.Tensor) and cpos.ndim == 1
                pids = kwargs.get("position_ids")
                assert isinstance(pids, torch.Tensor) and pids.ndim == 2
                assert kwargs.get("position_embeddings") is not None
                recorded_451.append({"mask_shape": tuple(mask.shape), "cpos_ndim": cpos.ndim})
                return (self.core(hidden_states, attention_mask=mask),)

        class _Strict451Backbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(64, 64)
                self.model.rotary_emb = _TinyRotaryEmb(64)
                self.model.layers = nn.ModuleList([_Strict451Layer(64) for _ in range(6)])
                self.model.norm = RMSNorm(64)
                self.lm_head = nn.Linear(64, 64, bias=False)

        bb_451 = _Strict451Backbone().eval()
        wrapper_451 = RetroLoopedWrapper(bb_451, _make_small_config(max_loops=2)).eval()
        ids = torch.randint(0, 64, (2, 7))
        mask_2d = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        with torch.no_grad():
            out_451 = wrapper_451(ids, max_loops=2, attention_mask=mask_2d)
        self.assertTrue(torch.isfinite(out_451["logits"]).all())
        self.assertGreater(len(recorded_451), 0)
        self.assertEqual(recorded_451[0]["mask_shape"], (2, 1, 7, 7))
        self.assertEqual(recorded_451[0]["cpos_ndim"], 1)

        # Case B: transformers 4.46-4.50 style (_update_causal_mask asserting 1D cache_position).
        update_calls = {"n": 0}

        class _Inner446(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(64, 64)
                self.rotary_emb = _TinyRotaryEmb(64)
                self.layers = nn.ModuleList([_Strict451Layer(64) for _ in range(6)])
                self.norm = RMSNorm(64)

            def _update_causal_mask(
                self,
                attention_mask: torch.Tensor,
                input_tensor: torch.Tensor,
                cache_position: torch.Tensor,
                past_key_values: object,
                output_attentions: bool,
            ) -> torch.Tensor:
                assert cache_position.ndim == 1, f"Expected 1D cache_position, got {cache_position.shape}"
                update_calls["n"] += 1
                bsz_u, q_u = input_tensor.shape[0], input_tensor.shape[1]
                return torch.zeros((bsz_u, 1, q_u, q_u), dtype=input_tensor.dtype, device=input_tensor.device)

        class _Backbone446(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = _Inner446()
                self.lm_head = nn.Linear(64, 64, bias=False)

        bb_446 = _Backbone446().eval()
        wrapper_446 = RetroLoopedWrapper(bb_446, _make_small_config(max_loops=2)).eval()
        with torch.no_grad():
            out_446 = wrapper_446(ids, max_loops=2, attention_mask=mask_2d)
        self.assertEqual(update_calls["n"], 1)
        self.assertTrue(torch.isfinite(out_446["logits"]).all())

    def test_gradient_checkpointing_hook_invocations_and_parity(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        cfg = _make_small_config(max_loops=2, mtp_steps=3)
        wrapper = RetroLoopedWrapper(backbone, cfg)
        with torch.no_grad():
            assert wrapper.slot_cross_attn is not None and wrapper.diff_gamma is not None
            wrapper.slot_cross_attn.gamma.fill_(0.2)
            wrapper.diff_gamma.fill_(0.2)

        input_ids = torch.randint(0, 64, (2, 8))
        slots = torch.randn(2, SLOT_COUNT, SLOT_DIM)
        labels = torch.randint(0, 64, (2, 8))

        # Reference (GC off) gradients.
        wrapper.train()
        out_ref = wrapper(input_ids, state_slots=slots, max_loops=2, labels=labels)
        loss_ref = (
            F.cross_entropy(out_ref["logits"][:, :-1, :].reshape(-1, 64), labels[:, 1:].reshape(-1))
            + out_ref["aux_losses"]["total_aux"]
        )
        loss_ref.backward()
        ref_alpha_grad = wrapper.alpha_r.grad.detach().clone()
        ref_gamma_grad = wrapper.slot_cross_attn.gamma.grad.detach().clone()

        # Enable GC and count torch.utils.checkpoint.checkpoint invocations.
        wrapper.zero_grad()
        wrapper.gradient_checkpointing_enable()
        self.assertTrue(wrapper.is_gradient_checkpointing)

        orig_ckpt = torch.utils.checkpoint.checkpoint
        calls = {"n": 0}

        def _counting_ckpt(*args: object, **kwargs: object) -> object:
            calls["n"] += 1
            self.assertIs(kwargs.get("use_reentrant"), False)
            try:
                return orig_ckpt(*args, **kwargs)
            except ModuleNotFoundError as exc:
                # Stripped offline torch wheel may lack optional sympy required by torch._dynamo
                # inside PyTorch 2.x non-reentrant checkpoint; fallback keeps call/arg & grad checks exact.
                if exc.name == "sympy":
                    fn = args[0]
                    return fn(*args[1:])  # type: ignore[operator]
                raise

        with mock.patch("torch.utils.checkpoint.checkpoint", side_effect=_counting_ckpt):
            out_gc = wrapper(input_ids, state_slots=slots, max_loops=2, labels=labels)
            loss_gc = (
                F.cross_entropy(out_gc["logits"][:, :-1, :].reshape(-1, 64), labels[:, 1:].reshape(-1))
                + out_gc["aux_losses"]["total_aux"]
            )
            loss_gc.backward()

        # Prelude(2) + 2*(Core(2) + SlotXAttn(1) + DiffAttn(1)) + Coda(2) = 12 checkpoint calls!
        self.assertEqual(calls["n"], 12)
        self.assertLess((wrapper.alpha_r.grad - ref_alpha_grad).abs().max().item(), 1e-5)
        self.assertLess((wrapper.slot_cross_attn.gamma.grad - ref_gamma_grad).abs().max().item(), 1e-5)

        wrapper.gradient_checkpointing_disable()
        self.assertFalse(wrapper.is_gradient_checkpointing)

        # Also honor backbone.is_gradient_checkpointing = True.
        backbone.is_gradient_checkpointing = True
        self.assertTrue(wrapper.is_gradient_checkpointing)

    def test_looped_kv_cache_incremental_decode_parity(self) -> None:
        backbone = _TinyMinistralBackbone(vocab_size=64, d_model=64, num_layers=6).eval()
        cfg = _make_small_config(max_loops=3, mtp_steps=3)
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()

        # Activate ALL recurrent modules INCLUDING non-zero halting_gate.proj.weight!
        # Strictly causal per-token PonderNet halting guarantees exact incremental parity.
        with torch.no_grad():
            assert wrapper.loop_lora is not None
            assert wrapper.slot_cross_attn is not None
            assert wrapper.diff_gamma is not None
            wrapper.step_embeddings.normal_(std=0.05)
            wrapper.loop_lora.lora_B.normal_(std=0.05)
            wrapper.slot_cross_attn.gamma.fill_(0.3)
            wrapper.diff_gamma.fill_(0.3)
            wrapper.halting_gate.proj.weight.normal_(std=0.5)

        input_ids = torch.randint(0, 64, (2, 7))
        slots = torch.randn(2, SLOT_COUNT, SLOT_DIM)

        with torch.no_grad():
            # Full forward pass (reference).
            full_r1 = wrapper(input_ids, state_slots=slots, max_loops=1)
            full_r3 = wrapper(input_ids, state_slots=slots, max_loops=3)

            # Incremental decode for R=1: prefill 4 tokens, then decode 3 tokens one by one.
            out_prefill_1 = wrapper(input_ids[:, :4], state_slots=slots, max_loops=1, use_cache=True)
            kv1 = out_prefill_1["past_key_values"]
            self.assertIsInstance(kv1, LoopedKVCache)
            self.assertFalse(hasattr(kv1, "update_halting_pool"))
            logits_inc_1 = [out_prefill_1["logits"]]
            for pos in range(4, 7):
                step = wrapper(
                    input_ids[:, pos : pos + 1],
                    state_slots=slots,
                    max_loops=1,
                    past_key_values=kv1,
                    use_cache=True,
                )
                logits_inc_1.append(step["logits"])
            cat_1 = torch.cat(logits_inc_1, dim=1)
            self.assertLess((cat_1 - full_r1["logits"]).abs().max().item(), 1e-5)

            # Incremental decode for R=3: prefill 4 tokens, then decode 3 tokens one by one.
            out_prefill_3 = wrapper(input_ids[:, :4], state_slots=slots, max_loops=3, use_cache=True)
            kv3 = out_prefill_3["past_key_values"]
            logits_inc_3 = [out_prefill_3["logits"]]
            for pos in range(4, 7):
                step = wrapper(
                    input_ids[:, pos : pos + 1],
                    state_slots=slots,
                    max_loops=3,
                    past_key_values=kv3,
                    use_cache=True,
                )
                logits_inc_3.append(step["logits"])
            cat_3 = torch.cat(logits_inc_3, dim=1)

        self.assertLess((cat_3 - full_r3["logits"]).abs().max().item(), 1e-5)
        # Verify KV cache stores distinct (loop_iter, layer_idx) entries and NEVER appends R times!
        for r in range(3):
            for core_layer in range(cfg.prelude_end, cfg.core_end):
                self.assertIn((r, core_layer), kv3)
                k_cached, _v_cached = kv3.get(r, core_layer)
                self.assertEqual(k_cached.shape[-2], 7)

    def test_coconut_4d_mask_and_default_zero_unused_params(self) -> None:
        # 1. Default config has enable_coconut=False -> NO coconut_adapter (DDP safe).
        bb_def = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        cfg_def = _make_small_config(max_loops=3, mtp_steps=3)
        self.assertFalse(cfg_def.enable_coconut)
        wrapper_def = RetroLoopedWrapper(bb_def, cfg_def)
        self.assertIsNone(wrapper_def.coconut_adapter)
        self.assertFalse(any("coconut_adapter" in k for k in wrapper_def.state_dict()))

        # Calling coconut_latent_steps > 0 when enable_coconut=False raises ValueError.
        ids = torch.randint(0, 64, (2, 6))
        with self.assertRaises(ValueError):
            wrapper_def(ids, coconut_latent_steps=1)

        # With non-zero zero-init gates and max_loops == cfg.max_loops, EVERY parameter
        # receives a non-zero gradient (zero dead alpha_r[0], zero unused coconut_adapter!).
        with torch.no_grad():
            assert wrapper_def.loop_lora is not None
            assert wrapper_def.slot_cross_attn is not None
            assert wrapper_def.diff_gamma is not None
            wrapper_def.loop_lora.lora_B.fill_(0.05)
            wrapper_def.slot_cross_attn.gamma.fill_(0.2)
            wrapper_def.diff_gamma.fill_(0.2)
        slots = torch.randn(2, SLOT_COUNT, SLOT_DIM)
        labels = torch.randint(0, 64, (2, 6))
        out = wrapper_def(ids, state_slots=slots, max_loops=cfg_def.max_loops, labels=labels)
        loss = (
            F.cross_entropy(out["logits"][:, :-1, :].reshape(-1, 64), labels[:, 1:].reshape(-1))
            + out["aux_losses"]["total_aux"]
        )
        loss.backward()
        unused = [n for n, p in wrapper_def.named_parameters() if p.grad is None]
        self.assertEqual(unused, [], f"Found unused parameters with grad=None: {unused}")
        # Every element of alpha_r.grad must be strictly non-zero (no dead r=0 slice!).
        self.assertEqual(tuple(wrapper_def.alpha_r.shape), (cfg_def.max_loops - 1,))
        self.assertTrue(torch.all(wrapper_def.alpha_r.grad.abs() > 0.0))
        self.assertEqual(wrapper_def.get_effective_alpha_r()[0], 0.0)

        # 2. COCONUT with 4D -inf float mask AND 4D bool mask.
        bb_coco = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        cfg_coco = RetroLoopedConfig(
            num_layers=6,
            prelude_end=2,
            core_end=4,
            max_loops=2,
            d_model=64,
            lora_r=8,
            slot_count=SLOT_COUNT,
            slot_dim=SLOT_DIM,
            slot_num_heads=4,
            diff_num_heads=4,
            mtp_steps=3,
            enable_coconut=True,
        )
        wrapper_coco = RetroLoopedWrapper(bb_coco, cfg_coco)
        self.assertIsNotNone(wrapper_coco.coconut_adapter)

        mask_4d_float = torch.triu(torch.full((2, 1, 6, 6), float("-inf")), diagonal=1)
        mask_4d_float[0, :, :, :2] = float("-inf")
        out_f = wrapper_coco(ids, max_loops=2, attention_mask=mask_4d_float, coconut_latent_steps=2)
        self.assertEqual(out_f["logits"].shape, (2, 8, 64))
        self.assertTrue(torch.isfinite(out_f["logits"]).all())

        mask_4d_bool = torch.tril(torch.ones((2, 1, 6, 6), dtype=torch.bool))
        out_b = wrapper_coco(ids, max_loops=2, attention_mask=mask_4d_bool, coconut_latent_steps=2)
        self.assertEqual(out_b["logits"].shape, (2, 8, 64))
        self.assertTrue(torch.isfinite(out_b["logits"]).all())

    def test_return_mtp_logits_false_sequential_loss_parity(self) -> None:
        backbone = _TinyFlatBackbone(vocab_size=64, d_model=64, num_layers=6)
        cfg = _make_small_config(max_loops=2, mtp_steps=3)
        wrapper = RetroLoopedWrapper(backbone, cfg)
        input_ids = torch.randint(0, 64, (2, 10))
        labels = torch.randint(0, 64, (2, 10))
        labels[:, :2] = -100

        out_full = wrapper(input_ids, max_loops=2, labels=labels, return_mtp_logits=True)
        loss_full = out_full["aux_losses"]["mtp_loss"]
        loss_full.backward()
        assert wrapper.mtp_head is not None
        grad_full = wrapper.mtp_head.blocks[0].fc1.weight.grad.detach().clone()

        wrapper.zero_grad()
        out_seq = wrapper(input_ids, max_loops=2, labels=labels, return_mtp_logits=False)
        self.assertEqual(out_seq["mtp_logits"], [])
        loss_seq = out_seq["aux_losses"]["mtp_loss"]
        loss_seq.backward()
        grad_seq = wrapper.mtp_head.blocks[0].fc1.weight.grad.detach().clone()

        self.assertLess((loss_full.detach() - loss_seq.detach()).abs().item(), 1e-6)
        self.assertLess((grad_full - grad_seq).abs().max().item(), 1e-6)

    def test_halting_gate_4d_safe_mask_and_fp32_reduction(self) -> None:
        gate = AdaptiveHaltingGate(d_model=64, prior_p=0.5)
        with torch.no_grad():
            gate.proj.weight.normal_(std=0.5)

        h0 = torch.randn(2, 6, 64)
        h1 = torch.randn(2, 6, 64)
        h2 = torch.randn(2, 6, 64)
        mask_2d = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]], dtype=torch.long)

        # Build matching 4D additive causal+padding mask (raw -inf on pad rows).
        mask_4d_raw = torch.full((2, 1, 6, 6), float("-inf"))
        for b in range(2):
            for q in range(6):
                for k in range(q + 1):
                    if mask_2d[b, q] == 1 and mask_2d[b, k] == 1:
                        mask_4d_raw[b, 0, q, k] = 0.0

        # Build 4D SAFE causal mask where NaN-guard unmasks (q=0, k=0) on left-pad row 0!
        cache_pos = torch.arange(6, dtype=torch.long)
        mask_4d_safe = _build_4d_causal_attention_mask(
            mask_2d,
            q_len=6,
            kv_len=6,
            cache_position=cache_pos,
            dtype=torch.float32,
            device=h0.device,
        )
        # Confirm NaN guard truly unmasked (q=0, k=0) on left-padded sample 0.
        self.assertEqual(mask_4d_safe[0, 0, 0, 0].item(), 0.0)

        w_2d = gate._extract_valid_weights(h0, mask_2d)
        w_raw = gate._extract_valid_weights(h0, mask_4d_raw)
        w_safe = gate._extract_valid_weights(h0, mask_4d_safe)
        assert w_2d is not None and w_raw is not None and w_safe is not None
        self.assertEqual((w_2d - w_raw).abs().max().item(), 0.0)
        self.assertEqual((w_2d - w_safe).abs().max().item(), 0.0)
        self.assertEqual(w_safe[0, 0, 0].item(), 0.0)

        # Corrupting left-pad token 0 hidden state must cause EXACT 0.0 diff under 4D safe mask!
        h0_pad_corrupt = h0.clone()
        h1_pad_corrupt = h1.clone()
        h2_pad_corrupt = h2.clone()
        h0_pad_corrupt[0, :2, :] += 1e4
        h1_pad_corrupt[0, :2, :] -= 1e4
        h2_pad_corrupt[0, :2, :] += 5e3
        hp_clean, el_clean, kl_clean, thp_clean = gate([h0, h1, h2], attention_mask=mask_4d_safe)
        hp_corr, el_corr, kl_corr, _ = gate(
            [h0_pad_corrupt, h1_pad_corrupt, h2_pad_corrupt],
            attention_mask=mask_4d_safe,
        )
        self.assertEqual((hp_clean - hp_corr).abs().max().item(), 0.0)
        self.assertEqual((el_clean - el_corr).abs().max().item(), 0.0)
        self.assertEqual((kl_clean - kl_corr).abs().item(), 0.0)
        self.assertEqual(thp_clean.shape, (2, 6, 3))
        self.assertTrue(torch.allclose(thp_clean.sum(dim=-1), torch.ones((2, 6)), atol=1e-6))

        # Single-row q_len == 1 and all-masked 4D masks must be handled safely without NaN.
        single_row_mask = torch.full((2, 1, 1, 6), float("-inf"))
        single_row_mask[0, 0, 0, :] = 0.0
        hp_1, el_1, kl_1, thp_1 = gate(
            [h0[:, -1:, :], h1[:, -1:, :], h2[:, -1:, :]],
            attention_mask=single_row_mask,
        )
        self.assertTrue(torch.isfinite(hp_1).all())
        self.assertTrue(torch.isfinite(el_1).all())
        self.assertTrue(torch.isfinite(kl_1).all())
        self.assertEqual(thp_1.shape, (2, 1, 3))

        all_masked_4d = torch.full((2, 1, 6, 6), float("-inf"))
        hp_allm, el_allm, kl_allm, _ = gate([h0, h1, h2], attention_mask=all_masked_4d)
        self.assertTrue(torch.isfinite(hp_allm).all())
        self.assertTrue(torch.isfinite(el_allm).all())
        self.assertTrue(torch.isfinite(kl_allm).all())
        self.assertEqual(kl_allm.item(), 0.0)

        # BF16 reduction must remain finite and match FP32 closely.
        hp_bf16, el_bf16, kl_bf16, thp_bf16 = gate(
            [h0.to(torch.bfloat16), h1.to(torch.bfloat16), h2.to(torch.bfloat16)],
            attention_mask=mask_4d_safe,
        )
        self.assertEqual(hp_bf16.dtype, torch.bfloat16)
        self.assertEqual(thp_bf16.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(hp_bf16).all())
        self.assertTrue(torch.isfinite(el_bf16).all())
        self.assertTrue(torch.isfinite(kl_bf16).all())
        self.assertLess((hp_bf16.to(torch.float32) - hp_clean).abs().max().item(), 5e-2)

    def test_p0_6_strictly_causal_halting_trained_scale_kv_and_mtp4_chunk(self) -> None:
        torch.manual_seed(777)
        backbone = _TinyMinistralBackbone(vocab_size=64, d_model=64, num_layers=6).eval()
        cfg = _make_small_config(max_loops=4, mtp_steps=3)
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()

        # Trained-scale halting_gate.proj.weight (std=0.5), R=4, T=12, ALL modules active!
        with torch.no_grad():
            assert wrapper.loop_lora is not None
            assert wrapper.slot_cross_attn is not None
            assert wrapper.diff_gamma is not None
            wrapper.halting_gate.proj.weight.normal_(mean=0.0, std=0.5)
            wrapper.halting_gate.proj.bias.normal_(mean=0.0, std=0.2)
            wrapper.step_embeddings.normal_(std=0.08)
            wrapper.loop_lora.lora_B.normal_(std=0.08)
            wrapper.slot_cross_attn.gamma.fill_(0.35)
            wrapper.diff_gamma.fill_(0.35)

        bsz, seq_len, num_loops = 2, 12, 4
        input_ids = torch.randint(0, 64, (bsz, seq_len))
        slots = torch.randn(bsz, SLOT_COUNT, SLOT_DIM)

        with torch.no_grad():
            # 1. Full forward pass reference (R=4, T=12).
            full_out = wrapper(input_ids, state_slots=slots, max_loops=num_loops)
            full_logits = full_out["logits"]
            full_thp = full_out["token_halting_probs"]
            self.assertEqual(full_thp.shape, (bsz, seq_len, num_loops))
            self.assertTrue(torch.allclose(full_thp.sum(dim=-1), torch.ones((bsz, seq_len)), atol=1e-6))
            self.assertTrue(torch.allclose(full_out["halting_probs"], full_thp.mean(dim=1), atol=1e-6))

            # 2. Strict future-token causality with trained-scale halting weights:
            #    perturbing tokens [6..11] must NOT change positions [0..5].
            ids_future_pert = input_ids.clone()
            ids_future_pert[:, 6:] = (ids_future_pert[:, 6:] + 17) % 64
            pert_out = wrapper(ids_future_pert, state_slots=slots, max_loops=num_loops)
            self.assertLess((full_logits[:, :6, :] - pert_out["logits"][:, :6, :]).abs().max().item(), 1e-6)
            self.assertLess((full_thp[:, :6, :] - pert_out["token_halting_probs"][:, :6, :]).abs().max().item(), 1e-6)

            # 3. Full vs 1-by-1 LoopedKVCache incremental decode across all 12 tokens!
            kv_1by1: LoopedKVCache | None = None
            step_logits_list: list[torch.Tensor] = []
            for t in range(seq_len):
                step_out = wrapper(
                    input_ids[:, t : t + 1],
                    state_slots=slots,
                    max_loops=num_loops,
                    past_key_values=kv_1by1,
                    use_cache=True,
                )
                kv_1by1 = step_out["past_key_values"]
                step_logits_list.append(step_out["logits"])
            inc_logits = torch.cat(step_logits_list, dim=1)

            max_diff_1by1 = (inc_logits - full_logits).abs().max().item()
            argmax_flips_12 = int((inc_logits.argmax(dim=-1) != full_logits.argmax(dim=-1)).sum().item())
            self.assertLess(max_diff_1by1, 1e-5, f"1-by-1 vs full max_diff={max_diff_1by1}")
            self.assertEqual(argmax_flips_12, 0, f"1-by-1 vs full argmax flips={argmax_flips_12}")

            # 4. 4-token MTP-4 speculative chunk verification vs 1-by-1 decode (prefix=8, chunk=4)!
            prefill_8 = wrapper(input_ids[:, :8], state_slots=slots, max_loops=num_loops, use_cache=True)
            kv_chunk = prefill_8["past_key_values"]
            chunk_4 = wrapper(
                input_ids[:, 8:12],
                state_slots=slots,
                max_loops=num_loops,
                past_key_values=kv_chunk,
                use_cache=True,
            )
            chunk_logits = chunk_4["logits"]
            ref_last4 = inc_logits[:, 8:12, :]
            max_diff_chunk = (chunk_logits - ref_last4).abs().max().item()
            argmax_flips_4 = int((chunk_logits.argmax(dim=-1) != ref_last4.argmax(dim=-1)).sum().item())
            self.assertLess(max_diff_chunk, 1e-5, f"4-token chunk vs 1-by-1 max_diff={max_diff_chunk}")
            self.assertEqual(argmax_flips_4, 0, f"4-token chunk vs 1-by-1 argmax flips={argmax_flips_4}")

    def test_p1_1_diff_attn_fp16_finfo_min_mask_and_fp16_lambda_safety(self) -> None:
        torch.manual_seed(101)
        diff = DifferentialAttention(d_model=64, num_heads=4, lambda_init=0.2, causal=True).eval()
        bsz, seq_len = 2, 6
        x = torch.randn(bsz, seq_len, 64, dtype=torch.float32)

        # Build 2D left-pad mask and matching 4D fp16 mask filled with finfo(fp16).min!
        mask_2d = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        fp16_min = torch.finfo(torch.float16).min
        mask_4d_fp16 = torch.full((bsz, 1, seq_len, seq_len), fp16_min, dtype=torch.float16)
        for b in range(bsz):
            for q in range(seq_len):
                for k in range(q + 1):
                    if mask_2d[b, q] == 1 and mask_2d[b, k] == 1:
                        mask_4d_fp16[b, 0, q, k] = 0.0

        with torch.no_grad():
            out_ref = diff(x, attention_mask=mask_2d)
            out_fp16_mask = diff(x, attention_mask=mask_4d_fp16)

        self.assertTrue(torch.isfinite(out_fp16_mask).all())
        # All-masked rows [0, 1] of sample 0 must output EXACT 0.0!
        self.assertEqual(out_fp16_mask[0, :2, :].abs().max().item(), 0.0)
        # Real positions must match reference FP32 2D mask within < 1e-5!
        self.assertLess((out_fp16_mask - out_ref).abs().max().item(), 1e-5)

        # FP16 DifferentialAttention with huge lambda_q1/k1 that would overflow fp16 product (300*300 > 65504).
        diff_fp16 = DifferentialAttention(d_model=64, num_heads=4, lambda_init=0.2, causal=True).half().eval()
        with torch.no_grad():
            diff_fp16.lambda_q1.fill_(300.0)
            diff_fp16.lambda_k1.fill_(300.0)
            diff_fp16.lambda_q2.fill_(-300.0)
            diff_fp16.lambda_k2.fill_(300.0)
            lam_fp32 = diff_fp16.current_lambda()
            self.assertEqual(lam_fp32.dtype, torch.float32)
            self.assertTrue(torch.isfinite(lam_fp32).all())
            out_half = diff_fp16(x.half(), attention_mask=mask_4d_fp16)
        self.assertEqual(out_half.dtype, torch.float16)
        self.assertTrue(torch.isfinite(out_half).all())
        self.assertEqual(out_half[0, :2, :].abs().max().item(), 0.0)

    def test_p1_3_coconut_looped_kv_cache_step1_and_2d_broadcast_mask(self) -> None:
        torch.manual_seed(303)
        backbone = _TinyMinistralBackbone(vocab_size=64, d_model=64, num_layers=6).eval()
        cfg = _make_small_config(max_loops=2, mtp_steps=3, coconut_latent_steps=2)
        wrapper = RetroLoopedWrapper(backbone, cfg).eval()
        with torch.no_grad():
            assert wrapper.coconut_adapter is not None
            wrapper.coconut_adapter.fc2.weight.normal_(std=0.05)

        # 1. Prefill (4 tokens + 2 latent thoughts => kv_len=6) + step-1 decode with full kv_len=7 mask.
        ids_prefill = torch.randint(0, 64, (2, 4))
        mask_prefill = torch.ones((2, 4), dtype=torch.long)
        with torch.no_grad():
            out_p0 = wrapper(
                ids_prefill,
                max_loops=2,
                attention_mask=mask_prefill,
                use_cache=True,
            )
            kv = out_p0["past_key_values"]
            self.assertIsInstance(kv, LoopedKVCache)
            self.assertEqual(out_p0["logits"].shape, (2, 6, 64))
            self.assertEqual(kv.seen_tokens, 6)
            self.assertTrue(torch.isfinite(out_p0["logits"]).all())

            # Step 1 incremental decode passing kv_len=7 attention_mask (previously crashed!).
            ids_step1 = torch.randint(0, 64, (2, 1))
            mask_step1 = torch.ones((2, 7), dtype=torch.long)
            out_s1 = wrapper(
                ids_step1,
                max_loops=2,
                attention_mask=mask_step1,
                past_key_values=kv,
                use_cache=True,
            )
            self.assertEqual(out_s1["logits"].shape, (2, 3, 64))
            self.assertTrue(torch.isfinite(out_s1["logits"]).all())
            # Real kv_cache must advance by 1 real token + 2 latent thoughts = 9 (not corrupted by thought clones).
            self.assertEqual(kv.seen_tokens, 9)

            # 2. 2D broadcast attention_mask [1, T] on B=2 (both prefill and step-1 decode).
            mask_bcast_p0 = torch.ones((1, 4), dtype=torch.long)
            out_bc0 = wrapper(
                ids_prefill,
                max_loops=2,
                attention_mask=mask_bcast_p0,
                use_cache=True,
            )
            self.assertEqual(out_bc0["logits"].shape, (2, 6, 64))
            self.assertTrue(torch.isfinite(out_bc0["logits"]).all())

            kv_bc = out_bc0["past_key_values"]
            mask_bcast_s1 = torch.ones((1, 7), dtype=torch.long)
            out_bc1 = wrapper(
                ids_step1,
                max_loops=2,
                attention_mask=mask_bcast_s1,
                past_key_values=kv_bc,
                use_cache=True,
            )
            self.assertEqual(out_bc1["logits"].shape, (2, 3, 64))
            self.assertTrue(torch.isfinite(out_bc1["logits"]).all())
            self.assertEqual(kv_bc.seen_tokens, 9)

    def test_p2_legacy_rotary_seq_len_fallback_and_reentrant_gc_warning(self) -> None:
        # 1. Legacy rotary_emb(x, seq_len=...) signature fallback.
        legacy_calls: list[int] = []

        class _LegacyRotaryEmb(nn.Module):
            def __init__(self, d_model: int) -> None:
                super().__init__()
                self.d_model = d_model

            def forward(self, x: torch.Tensor, seq_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
                assert seq_len is not None
                legacy_calls.append(int(seq_len))
                t = x.shape[1]
                cos = torch.ones((x.shape[0], t, self.d_model), device=x.device, dtype=x.dtype)
                sin = torch.zeros((x.shape[0], t, self.d_model), device=x.device, dtype=x.dtype)
                return cos, sin

        bb = _TinyMinistralBackbone(vocab_size=64, d_model=64, num_layers=6).eval()
        bb.model.rotary_emb = _LegacyRotaryEmb(64)
        wrapper = RetroLoopedWrapper(bb, _make_small_config(max_loops=2)).eval()

        ids = torch.randint(0, 64, (2, 7))
        with torch.no_grad():
            out = wrapper(ids, max_loops=2)
        self.assertTrue(torch.isfinite(out["logits"]).all())
        self.assertEqual(legacy_calls, [7])

        # 2. Explicit use_reentrant=True warning when embed_tokens.weight.requires_grad is False.
        bb.model.embed_tokens.weight.requires_grad_(False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            wrapper.gradient_checkpointing_enable({"use_reentrant": True})
        self.assertTrue(
            any("use_reentrant=True" in str(w.message) for w in caught),
            f"Expected UserWarning for use_reentrant=True with frozen embeddings, got: {caught}",
        )
        wrapper.gradient_checkpointing_disable()


if __name__ == "__main__":
    unittest.main(verbosity=2)
