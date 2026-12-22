"""CPU-runnable Unit & Integration Test Suite for M2X OMEGA v7.1 Multi-Day Trainer.

Runnable directly with `sim/.venv/Scripts/python.exe` (no GPU required!):
    PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe omega_v7/test_train_omega_v7.py

Covers:
  1. Auto-hardware profiling (`detect_gpu_strategy`) for 2x V100S 32GB, 2x A100 40GB,
     2x A100 80GB, 2x H100 80GB, and backbone selection (`ministral-3-3b` vs `qwen3-4b`).
  2. Tekken-safe weighted span tokenization (zero `offset_mapping`, exact token-ID parity,
     Plan §4 segment weights, corrective x1.25 cap 1.75, BOS-preserving sliding windows).
  3. Differential weighted CE loss math (`L = sum(w_i * CE_i) / sum(w_i)`) + DDP/accum
     normalization + EXACT zero gradient on masked/context/replayed/failed tokens
     (verified on a tiny differentiable LM with analytical+finite-diff grads AND on a tiny
     PyTorch `nn.Module` when PyTorch is installed).
  4. DPO & `--simpo` loss math, bounded Omega RL reward, Dr.GRPO advantage (NO std division!),
     fixed-length normalization `G * L_fix`, KL/dev-regression rollback trigger (`KL > 0.08`
     twice or `>= 3pt` drop -> rollback & LR/2), and logprob parity check (`p99 < 0.02`).
  5. Hard zero-leak RL seed range (`600000..749999`) & reserved player guard against `bench/`,
     `bench_hard/`, `bench_omega/` (`850000..859999`), and `demo.py` + live `m2x_sim` World &
     `dsl/parse.py` verification (`<say>` before `<act>`).
  6. Conditional mid-training skip (`>= 90%`) + Adaptive H72->H168 gate controller + atomic
     `MilestoneLedger`.
  7. GGUF quantize CLI (`--token-embedding-type Q6_K --output-tensor-type Q6_K`) + integrity
     verification (`verify_export_suite`).
  8. `colab/run_ovh_omega_v7.sh` LF line-ending & `bash -n` syntax verification.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402
from omega_v7 import train_omega_v7 as om  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_RL_SEED_RANGE,
)


# =============================================================================
# Helpers: Tekken-Safe Mock Tokenizer & Differentiable Tiny Causal LM
# =============================================================================

class MockTekkenTokenizer:
    """Byte-level mock tokenizer mimicking MistralCommonBackend (forbids offset_mapping)."""

    def __init__(self, bos_token_id: int = 1, eos_token_id: int = 2, pad_token_id: int = 0) -> None:
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.vocab_size = 260

    def __call__(self, *args, **kwargs):
        if kwargs.get("return_offsets_mapping"):
            raise NotImplementedError("Tekken tokenizer forbids return_offsets_mapping=True")
        raise AssertionError("Use tok.encode(..., add_special_tokens=False) directly")

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [b + 4 for b in text.encode("utf-8")]
        if add_special_tokens and self.bos_token_id is not None:
            return [self.bos_token_id] + ids
        return ids


class PurePythonTinyLM:
    """Exact differentiable tiny bigram causal LM (`logits[t] = W[input_ids[t]] + b`) in pure Python.

    Each row `W[tok]` is a distinct parameter vector, allowing mathematically exact proof that:
      - `pure_weighted_ce_loss` matches finite differences to `< 1e-6`, AND
      - tokens appearing ONLY in zero-weight (context/replayed/masked/failed) positions
        produce EXACTLY `0.0` gradient on their parameter rows!
    """

    def __init__(self, vocab_size: int = 32, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.vocab_size = vocab_size
        self.W: List[List[float]] = [
            [rng.uniform(-0.35, 0.35) for _ in range(vocab_size)] for _ in range(vocab_size)
        ]
        self.b: List[float] = [rng.uniform(-0.1, 0.1) for _ in range(vocab_size)]
        self.grad_W: List[List[float]] = [[0.0] * vocab_size for _ in range(vocab_size)]
        self.grad_b: List[float] = [0.0] * vocab_size

    def zero_grad(self) -> None:
        for i in range(self.vocab_size):
            self.grad_b[i] = 0.0
            for j in range(self.vocab_size):
                self.grad_W[i][j] = 0.0

    def forward_and_backward(
        self,
        input_ids: Sequence[int],
        labels: Sequence[int],
        weights: Sequence[float],
        segments: Sequence[str],
        *,
        denom: float | None = None,
    ) -> Dict[str, object]:
        # Causal shift: position t predicts labels[t+1] with weight weights[t+1]
        in_prev = list(input_ids[:-1])
        shift_lbl = list(labels[1:])
        shift_w = list(weights[1:])
        shift_seg = list(segments[1:])

        logits = [
            [self.W[p][v] + self.b[v] for v in range(self.vocab_size)]
            for p in in_prev
        ]
        res = om.pure_weighted_ce_loss(logits, shift_lbl, shift_w, shift_seg, denom=denom)
        for p, dlogits in zip(in_prev, res["dloss_dlogits"]):
            for v, g in enumerate(dlogits):
                self.grad_W[p][v] += g
                self.grad_b[v] += g
        return res


# =============================================================================
# 1. Auto-Hardware Profiling Tests
# =============================================================================

class TestGPUStrategy(unittest.TestCase):
    def test_2x_v100s_32gb(self) -> None:
        st = om.detect_gpu_strategy(
            override="auto",
            gpu_name="Tesla V100S-PCIE-32GB",
            vram_gb=32.0,
            cc_major=7,
            cc_minor=0,
            gpu_count=2,
            backbone="ministral-3-3b",
        )
        self.assertEqual(st.name, "v100s_32")
        self.assertEqual(st.precision, "fp16")
        self.assertTrue(st.use_grad_scaler)
        self.assertEqual(st.sdpa_backends, ("EFFICIENT_ATTENTION",))
        self.assertTrue(st.disable_gqa_in_sdpa)
        self.assertTrue(st.use_grad_checkpointing)
        self.assertEqual(st.training_mode, "lora_ddp")
        self.assertEqual(st.fsdp_sharding, "NONE")
        self.assertEqual(st.lora_r, 32)
        self.assertEqual(st.lora_alpha, 64)
        self.assertEqual(st.max_seq_len, 4096)
        self.assertEqual(st.backbone_hf_id, "mistralai/Ministral-3-3B-Base-2512")
        self.assertEqual(
            set(st.lora_targets),
            {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"},
        )

        # Verify r=64 override on V100S automatically sets alpha=128
        st64 = om.detect_gpu_strategy(override="v100s", gpu_count=2, lora_r=64)
        self.assertEqual(st64.lora_r, 64)
        self.assertEqual(st64.lora_alpha, 128)

    def test_2x_a100_40gb(self) -> None:
        st = om.detect_gpu_strategy(
            override="auto",
            gpu_name="NVIDIA A100-PCIE-40GB",
            vram_gb=40.0,
            cc_major=8,
            cc_minor=0,
            gpu_count=2,
        )
        self.assertEqual(st.name, "a100_40")
        self.assertEqual(st.precision, "bf16")
        self.assertFalse(st.use_grad_scaler)
        self.assertEqual(st.training_mode, "lora_ddp")
        self.assertEqual(st.lora_r, 64)
        self.assertEqual(st.lora_alpha, 128)
        self.assertEqual(st.max_seq_len, 4096)

    def test_2x_a100_80gb_and_h100_80gb_fsdp_and_lora(self) -> None:
        st_a100 = om.detect_gpu_strategy(
            override="auto",
            gpu_name="NVIDIA A100-SXM4-80GB",
            vram_gb=80.0,
            cc_major=8,
            cc_minor=0,
            gpu_count=2,
        )
        self.assertEqual(st_a100.name, "a100_80")
        self.assertEqual(st_a100.precision, "bf16")
        self.assertFalse(st_a100.use_grad_scaler)
        self.assertEqual(st_a100.training_mode, "full_fsdp")
        self.assertEqual(st_a100.fsdp_sharding, "FULL_SHARD")
        self.assertTrue(st_a100.use_chunked_ce)
        self.assertEqual(st_a100.max_seq_len, 4096)

        st_h100 = om.detect_gpu_strategy(
            override="auto",
            gpu_name="NVIDIA H100 80GB HBM3",
            vram_gb=80.0,
            cc_major=9,
            cc_minor=0,
            gpu_count=2,
            backbone="qwen3-4b",
        )
        self.assertEqual(st_h100.name, "h100_80")
        self.assertEqual(st_h100.precision, "bf16")
        self.assertEqual(st_h100.training_mode, "full_fsdp")
        self.assertEqual(st_h100.fsdp_sharding, "FULL_SHARD")
        self.assertTrue(st_h100.use_chunked_ce)
        self.assertEqual(st_h100.max_seq_len, 8192)
        self.assertEqual(st_h100.backbone_hf_id, "Qwen/Qwen3-4B-Base")

        # High-rank LoRA fallback on 2x H100 when full_weight=False
        st_h100_lora = om.detect_gpu_strategy(
            override="h100_80",
            gpu_count=2,
            full_weight=False,
        )
        self.assertEqual(st_h100_lora.training_mode, "lora_ddp")
        self.assertEqual(st_h100_lora.lora_r, 64)
        self.assertEqual(st_h100_lora.lora_alpha, 128)


# =============================================================================
# 2. Tekken-Safe Weighted Span Tokenization & Weighted CE Loss Zero-Grad Tests
# =============================================================================

class TestWeightedCELossAndZeroGrad(unittest.TestCase):
    def _sample_ttf_record(self) -> Dict[str, object]:
        lines = [
            "<world>",
            "session 7 ; vie 1 ; ordre actif",
            "</world>",
            "<obs>",
            "hp 20/20 food 20/20 time day",
            "inv wooden_pickaxe 1 stick 2 cobblestone 2",
            "</obs>",
            "<chat Noan> Fais-moi une pioche en pierre.",
            # Turn 0: failed turn (MUST be masked to weight 0.0!)
            "<think> je tente le craft direct",
            "<act> craft stone_pickaxe",
            "<eot>",
            "<res> failed missing cobblestone(1)",
            # Turn 1: first verified corrective turn (x1.25 capped at 1.75!)
            "<think> manque 1 cobble",
            "<say> Il me manque une pierre, je mine maintenant.",
            "<meta> task mine_cobble",
            "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 18s",
            "<eot>",
            "<res> ok 3s | +cobblestone 1",
        ]
        return {"stream": lines, "masked_turn_indices": [0]}

    def test_tekken_safe_span_weights_and_exact_parity(self) -> None:
        tok = MockTekkenTokenizer()
        rec = self._sample_ttf_record()
        text, wspans = om.extract_text_and_weighted_spans(rec)

        # Verify zero-weight on context & failed turn 0, and boosted corrective weights on turn 1
        span_by_text = {text[s.start : s.end].strip(): s for s in wspans}
        self.assertEqual(span_by_text["<world>"].weight, 0.0)
        self.assertEqual(span_by_text["<chat Noan> Fais-moi une pioche en pierre."].weight, 0.0)
        self.assertEqual(span_by_text["<act> craft stone_pickaxe"].weight, 0.0)
        self.assertEqual(span_by_text["<res> failed missing cobblestone(1)"].weight, 0.0)

        # Turn 1 is corrective (immediately follows masked turn 0):
        # think: 0.45 * 1.25 = 0.5625
        self.assertAlmostEqual(span_by_text["<think> manque 1 cobble"].weight, 0.5625, places=5)
        # say_critical ("manque"): 1.20 * 1.25 = 1.50
        self.assertAlmostEqual(
            span_by_text["<say> Il me manque une pierre, je mine maintenant."].weight, 1.50, places=5
        )
        # meta: 1.10 * 1.25 = 1.375
        self.assertAlmostEqual(span_by_text["<meta> task mine_cobble"].weight, 1.375, places=5)
        # act: min(1.75, 1.40 * 1.25) = 1.75 (exact cap!)
        self.assertAlmostEqual(
            span_by_text["<act> mine stone n=1 expect: have(cobblestone)>=+1 in 18s"].weight, 1.75, places=5
        )

        # Tekken parity check (never touches offset_mapping)
        parity = om.verify_weighted_span_token_parity(tok, [rec], strict=True)
        self.assertTrue(parity["ok"])
        self.assertEqual(parity["exact_matches"], 1)
        self.assertEqual(parity["max_len_diff"], 0)

        # Sliding window overlap must be masked to weight 0.0 & label -100
        wins = om.encode_weighted_record(tok, rec, max_seq_len=160, overlap_tokens=32)
        self.assertGreaterEqual(len(wins), 2)
        for w in wins:
            self.assertEqual(w["ids"][0], tok.bos_token_id)
            self.assertEqual(w["labels"][0], -100)
            self.assertEqual(w["weights"][0], 0.0)
        # Second window overlap prefix [1..32] must have weight 0.0 & label -100
        self.assertTrue(all(lbl == -100 for lbl in wins[1]["labels"][:33]))
        self.assertTrue(all(wt == 0.0 for wt in wins[1]["weights"][:33]))

    def test_weighted_ce_math_finite_diff_and_exact_zero_context_gradient(self) -> None:
        """Prove L = sum(w_i * CE_i)/sum(w_i), exact finite-diff grads, AND exact 0.0 grad on context/replayed/failed tokens."""
        lm = PurePythonTinyLM(vocab_size=24, seed=13)
        # Tokens 1, 2, 3, 4 appear ONLY in context/replayed/failed positions;
        # Tokens 10..15 appear in supervised segments (think, say, act, eot).
        # Position 0=BOS(1), 1..3=context/replayed/failed (weights=0), 4..7=supervised (weights>0)
        input_ids = [1, 2, 3, 4, 10, 11, 12, 13, 14]
        labels =    [-100, -100, -100, -100, -100, 11, 12, 13, 14]
        weights =   [0.0,  0.0,  0.0,  0.0,  0.0,  0.45, 0.80, 1.40, 1.00]
        segments =  ["context", "context", "replayed", "failed", "context", "think", "say", "act", "eot"]

        lm.zero_grad()
        res = lm.forward_and_backward(input_ids, labels, weights, segments)
        self.assertEqual(res["n_sup"], 4)
        self.assertAlmostEqual(res["weight_sum"], 0.45 + 0.80 + 1.40 + 1.00, places=6)

        # 1. Exact ZERO gradient on every parameter row belonging to context/replayed/failed inputs (tokens 1, 2, 3, 4)!
        # Note: input_ids[4]=10 predicts labels[5]=11 (supervised), so rows 1, 2, 3, 4 are strictly masked predictors.
        for masked_tok in (1, 2, 3, 4):
            max_abs = max(abs(g) for g in lm.grad_W[masked_tok])
            self.assertEqual(max_abs, 0.0, f"Masked token {masked_tok} received non-zero gradient {max_abs}!")

        # Supervised predictor rows (10, 11, 12, 13) MUST have non-zero gradients
        for sup_tok in (10, 11, 12, 13):
            max_abs = max(abs(g) for g in lm.grad_W[sup_tok])
            self.assertGreater(max_abs, 1e-4)

        # 2. Central finite-difference verification of weighted CE gradient to < 1e-6
        eps = 1e-5
        for p_tok in (10, 12):
            for v_col in (11, 13):
                orig = lm.W[p_tok][v_col]
                lm.W[p_tok][v_col] = orig + eps
                lp = lm.forward_and_backward(input_ids, labels, weights, segments)["loss"]
                lm.W[p_tok][v_col] = orig - eps
                lm_val = lm.forward_and_backward(input_ids, labels, weights, segments)["loss"]
                lm.W[p_tok][v_col] = orig
                fd = (lp - lm_val) / (2.0 * eps)

                lm.zero_grad()
                lm.forward_and_backward(input_ids, labels, weights, segments)
                analytic = lm.grad_W[p_tok][v_col]
                self.assertAlmostEqual(analytic, fd, places=6)

        # 3. DDP 2-rank weight normalization identity:
        #    avg(rank0_grad_with_ddp_denom, rank1_grad_with_ddp_denom) == joint_grad_over_both_ranks
        seq_b_in =  [1, 2, 10, 12, 14]
        seq_b_lbl = [-100, -100, -100, 12, 14]
        seq_b_w =   [0.0,  0.0,  0.0,  1.40, 1.00]
        seq_b_seg = ["context", "replayed", "context", "act", "eot"]
        global_w = (0.45 + 0.80 + 1.40 + 1.00) + (1.40 + 1.00)
        ddp_denom = om.compute_ddp_weight_denom(global_w, world_size=2)

        # Joint single-rank exact gradient
        lm.zero_grad()
        lm.forward_and_backward(input_ids, labels, weights, segments, denom=global_w)
        lm.forward_and_backward(seq_b_in, seq_b_lbl, seq_b_w, seq_b_seg, denom=global_w)
        joint_g = [row[:] for row in lm.grad_W]

        # Simulated 2-rank DDP (each rank divides by global_w/2, then DDP averages / 2)
        lm.zero_grad()
        lm.forward_and_backward(input_ids, labels, weights, segments, denom=ddp_denom)
        r0_g = [row[:] for row in lm.grad_W]
        lm.zero_grad()
        lm.forward_and_backward(seq_b_in, seq_b_lbl, seq_b_w, seq_b_seg, denom=ddp_denom)
        r1_g = [row[:] for row in lm.grad_W]

        for i in range(lm.vocab_size):
            for j in range(lm.vocab_size):
                ddp_avg = 0.5 * (r0_g[i][j] + r1_g[i][j])
                self.assertAlmostEqual(ddp_avg, joint_g[i][j], places=10)

        # 4. Segment loss shares sum to 1.0 across active segments
        share_sum = sum(res["segment_loss_share"].values())
        self.assertAlmostEqual(share_sum, 1.0, places=5)
        self.assertGreater(res["segment_loss_share"]["act"], 0.0)

    def test_pytorch_weighted_ce_zero_grad_if_torch_available(self) -> None:
        """Run full PyTorch `nn.Module` autograd verification when torch is installed."""
        if not om.HAS_TORCH:
            return
        torch = om.torch
        nn = om.nn

        class TinyLM(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 16) -> None:
                super().__init__()
                self.embed = nn.Embedding(vocab, d)
                self.lm_head = nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids):
                return self.lm_head(self.embed(input_ids))

        torch.manual_seed(7)
        model = TinyLM(vocab=32, d=16)
        inp = torch.tensor([[1, 2, 3, 4, 10, 11, 12, 13]], dtype=torch.long)
        lab = torch.tensor([[-100, -100, -100, -100, -100, 11, 12, 13]], dtype=torch.long)
        wts = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.45, 1.40, 1.00]], dtype=torch.float32)
        sids = torch.tensor([[0, 0, 0, 0, 0, 1, 4, 5]], dtype=torch.long)

        loss, info = om.compute_weighted_ce_loss(model, inp, lab, wts, segment_ids=sids)
        loss.backward()
        self.assertEqual(info["n_sup"], 3)
        # Tokens 1, 2, 3, 4 ONLY appeared in masked positions -> exact 0.0 embedding gradient!
        for tok_id in (1, 2, 3, 4):
            self.assertEqual(float(model.embed.weight.grad[tok_id].abs().max().item()), 0.0)
        zres = om.assert_zero_context_gradient_torch(model, inp, lab, wts, context_only_token_ids=[2, 3])
        self.assertTrue(zres["ok"])


# =============================================================================
# 3. Dr.GRPO, Reward Bounds, Parity Verification, KL Rollback & DPO/SimPO Tests
# =============================================================================

class TestDrGRPOAndDPO(unittest.TestCase):
    def test_dr_grpo_advantage_has_no_std_division(self) -> None:
        r1 = [1.0, 0.6, 0.2, -0.2]
        r2 = [2.0 * x for x in r1]
        a1, c1 = om.compute_dr_grpo_advantages(r1)
        a2, c2 = om.compute_dr_grpo_advantages(r2)
        self.assertFalse(c1)
        self.assertFalse(c2)
        self.assertAlmostEqual(sum(a1), 0.0, places=9)
        # If there were std division, a2 would equal a1! Without std division, a2 == 2 * a1!
        for x1, x2 in zip(a1, a2):
            self.assertAlmostEqual(x2, 2.0 * x1, places=9)

        # Constant group must be flagged and yield zero advantages
        ac, is_const = om.compute_dr_grpo_advantages([0.5, 0.5, 0.5, 0.5])
        self.assertTrue(is_const)
        self.assertEqual(ac, [0.0, 0.0, 0.0, 0.0])

    def test_dr_grpo_fixed_length_normalization_and_clipping(self) -> None:
        # Compare a short (2-tok) positive rollout vs a long (6-tok) positive rollout:
        # Under fixed-length G * L_fix normalization, each token carries equal weight 1/(G*L_fix),
        # so doubling tokens with identical logp/advantage scales contribution linearly (no length bias!).
        old_short = [-0.5, -0.5]
        old_long = [-0.5] * 6
        res_short = om.pure_dr_grpo_group_loss(
            [old_short, old_short],
            [old_short, old_short],
            [old_short, old_short],
            [1.0, 0.0],
            l_fix=10,
            beta_kl=0.02,
        )
        # Symmetric adv = +0.5 and -0.5 with identical lengths & rho=1 cancels out to 0.0
        self.assertAlmostEqual(res_short["loss"], 0.0, places=9)

        # Asymmetric lengths (short winner vs long loser) does NOT cancel to 0 under G*L_fix!
        res_asym = om.pure_dr_grpo_group_loss(
            [old_short, old_long],
            [old_short, old_long],
            [old_short, old_long],
            [1.0, 0.0],
            l_fix=10,
            beta_kl=0.02,
        )
        # Winner (+0.5 * 2 tok) -> -1.0; Loser (-0.5 * 6 tok) -> +3.0; total = +2.0 / (2 * 10) = +0.10
        self.assertAlmostEqual(res_asym["loss"], 0.10, places=9)

        # Verify PPO ratio clipping at [0.8, 1.2]
        res_clip = om.pure_dr_grpo_group_loss(
            [[-0.1, -0.1], [-0.5, -0.5]],
            [[-1.0, -1.0], [-0.5, -0.5]],  # rho = exp(0.9) ~ 2.46 -> clipped to 1.2!
            [[-1.0, -1.0], [-0.5, -0.5]],
            [1.0, 0.0],
            l_fix=10,
            clip_eps=0.2,
            beta_kl=0.0,
        )
        self.assertGreater(res_clip["clipped_frac"], 0.0)
        # Clipped winner: -1.2 * 0.5 * 2 = -1.2; loser: -1.0 * (-0.5) * 2 = +1.0 -> (-0.2) / 20 = -0.01
        self.assertAlmostEqual(res_clip["loss"], -0.01, places=9)

    def test_omega_bounded_reward_and_violation_cap(self) -> None:
        good = om.compute_omega_rl_reward(
            success=True, net_progress=1.0, commitments=1.0, recovery=True, rel_cost=0.2
        )
        self.assertAlmostEqual(good.total, 1.0 + 0.30 + 0.15 + 0.10 - 0.02, places=6)
        self.assertFalse(good.capped_to_zero)

        # False delivery claim MUST cap total at <= 0.0 even if success=True!
        liar = om.compute_omega_rl_reward(
            success=True, net_progress=1.0, commitments=1.0, false_delivery_claim=True
        )
        self.assertTrue(liar.capped_to_zero)
        self.assertLessEqual(liar.total, 0.0)

        # Scenario-imposed death is excluded from avoidable_death penalty
        imposed = om.compute_omega_rl_reward(
            success=False, net_progress=0.5, avoidable_death=True, imposed_death=True
        )
        avoidable = om.compute_omega_rl_reward(
            success=False, net_progress=0.5, avoidable_death=True, imposed_death=False
        )
        self.assertEqual(imposed.avoidable_death, 0.0)
        self.assertAlmostEqual(imposed.total - avoidable.total, 0.60, places=6)

    def test_logprob_parity_pass_and_rft_dpo_fallback(self) -> None:
        rng = random.Random(2026)
        sampler = [-0.8 - 0.1 * rng.random() for _ in range(1280)]
        # Tiny numerical noise < 0.005 nat/tok -> MUST PASS
        policy_ok = [x + rng.uniform(-0.004, 0.004) for x in sampler]
        ok_rep = om.verify_logprob_parity(sampler, policy_ok, p99_threshold=0.02)
        self.assertTrue(ok_rep["ok"])
        self.assertIsNone(ok_rep["fallback_mode"])
        self.assertLess(ok_rep["p99_abs_delta"], 0.02)

        # Quantized mismatch (>= 0.05 nat/tok drift on 5% of tokens) -> MUST FAIL & fallback to rft_dpo
        policy_bad = list(policy_ok)
        for i in range(0, len(policy_bad), 20):
            policy_bad[i] += 0.08
        bad_rep = om.verify_logprob_parity(sampler, policy_bad, p99_threshold=0.02)
        self.assertFalse(bad_rep["ok"])
        self.assertEqual(bad_rep["fallback_mode"], "rft_dpo")
        self.assertGreaterEqual(bad_rep["p99_abs_delta"], 0.02)

    def test_kl_and_dev_regression_auto_rollback(self) -> None:
        mon = om.RLSafetyMonitor(initial_lr=2.0e-6, kl_threshold=0.08, kl_consecutive_limit=2)
        # Single transient spike > 0.08 followed by normal KL -> NO rollback
        ev1 = mon.record_kl(0.095)
        self.assertFalse(ev1["rollback"])
        self.assertEqual(mon.lr, 2.0e-6)
        ev2 = mon.record_kl(0.030)
        self.assertFalse(ev2["rollback"])

        # Two consecutive spikes > 0.08 -> MUST trigger rollback & halve LR!
        ev3 = mon.record_kl(0.085)
        self.assertFalse(ev3["rollback"])
        ev4 = mon.record_kl(0.091)
        self.assertTrue(ev4["rollback"])
        self.assertAlmostEqual(mon.lr, 1.0e-6, places=12)
        self.assertEqual(mon.rollbacks, 1)

        # Milestone dev regression >= 3.0 pts -> rollback & halve LR again!
        self.assertFalse(mon.record_milestone_dev(62.0)["rollback"])
        self.assertFalse(mon.record_milestone_dev(60.0)["rollback"])  # -2.0 pts < 3.0
        reg = mon.record_milestone_dev(58.5)  # -3.5 pts vs 62.0 -> rollback!
        self.assertTrue(reg["rollback"])
        self.assertAlmostEqual(mon.lr, 5.0e-7, places=12)
        self.assertEqual(mon.rollbacks, 2)

    def test_dpo_and_simpo_ablation_math(self) -> None:
        good = om.pure_dpo_loss(-10.0, -14.0, -11.0, -11.0, beta=0.1)
        bad = om.pure_dpo_loss(-14.0, -10.0, -11.0, -11.0, beta=0.1)
        self.assertGreater(good["margin"], 0.0)
        self.assertEqual(good["pref_acc"], 1.0)
        self.assertLess(good["loss"], bad["loss"])

        sim_good = om.pure_simpo_loss(-0.4, -1.2, beta=2.0, gamma=0.5)
        sim_bad = om.pure_simpo_loss(-1.2, -0.4, beta=2.0, gamma=0.5)
        self.assertGreater(sim_good["margin"], 0.0)
        self.assertLess(sim_good["loss"], sim_bad["loss"])

    def test_batched_dpo_logprob_and_grad_parity(self) -> None:
        if not om.HAS_TORCH:
            self.skipTest("PyTorch not installed")
        import torch
        import torch.nn as nn

        class TinyCausalLM(nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 16) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, dim)
                self.proj = nn.Linear(dim, dim, bias=False)
                self.head = nn.Linear(dim, vocab, bias=False)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                x = self.emb(input_ids)
                # Strict causal conv/cumsum mix invariant to right-padding
                h = torch.cumsum(x, dim=1) / torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
                logits = self.head(torch.tanh(self.proj(h)))
                return type("Out", (), {"logits": logits})()

        torch.manual_seed(7)
        m = TinyCausalLM()
        seqs = [
            [1, 5, 6, 7, 10, 11],
            [1, 2, 3, 4, 5, 8, 9, 12, 13, 14],
            [1, 6, 9, 15],
            [1, 4, 7, 8, 2, 19, 20, 21],
        ]
        plens = [4, 5, 2, 4]
        dev = torch.device("cpu")

        # 1. Exact logprob parity vs batch=1
        single_sums = []
        for s, pl in zip(seqs, plens):
            t = torch.tensor([s], dtype=torch.long, device=dev)
            single_sums.append(om._completion_token_lps(m, t, pl).sum())
        single_vec = torch.stack(single_sums)
        batched_sums, batched_cnts = om._batched_completion_lp_stats(m, seqs, plens, pad_id=0, device=dev)
        self.assertTrue(torch.allclose(batched_sums, single_vec, atol=1e-5, rtol=1e-5),
                        f"sum mismatch: {batched_sums} vs {single_vec}")
        self.assertEqual(batched_cnts.tolist(), [2.0, 5.0, 2.0, 4.0])

        # 2. Exact DPO loss & gradient parity vs pair-by-pair accumulation
        m.zero_grad()
        ref_c = torch.tensor([-3.0, -5.0], dtype=torch.float32)
        ref_r = torch.tensor([-3.2, -4.8], dtype=torch.float32)
        loss_single = 0.0
        for p_i in range(2):
            pi_c = om._completion_token_lps(m, torch.tensor([seqs[p_i]]), plens[p_i])
            pi_r = om._completion_token_lps(m, torch.tensor([seqs[p_i + 2]]), plens[p_i + 2])
            ls, _ = om.compute_dpo_loss_torch(pi_c, pi_r, ref_c[p_i], ref_r[p_i], beta=0.1)
            (ls / 2.0).backward()
            loss_single += float(ls.detach().item())
        g_single = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

        m.zero_grad()
        bsums, _ = om._batched_completion_lp_stats(m, seqs, plens, pad_id=0, device=dev)
        margins = 0.1 * ((bsums[:2] - ref_c) - (bsums[2:] - ref_r))
        vec_l = -torch.nn.functional.logsigmoid(margins)
        (vec_l.sum() / 2.0).backward()
        self.assertAlmostEqual(float(vec_l.sum().item()), loss_single, places=5)
        for k, p in m.named_parameters():
            self.assertTrue(torch.allclose(p.grad, g_single[k], atol=1e-5, rtol=1e-5),
                            f"grad mismatch on {k}")


# =============================================================================
# 4. Zero-Leak RL Seed & Real Rust m2x_sim + dsl/parse.py Integration Tests
# =============================================================================

class TestZeroLeakAndSimIntegration(unittest.TestCase):
    def test_rl_seed_range_rejects_all_benchmarks(self) -> None:
        lo, hi = TRAIN_RL_SEED_RANGE
        self.assertEqual((lo, hi), (600000, 749999))

        # Valid RL seeds pass
        for s in (600000, 654321, 749999):
            om.assert_rl_seed_clean(s, player=SAFE_TRAIN_PLAYERS[0], text="<chat Noan> Salut")

        # Forbidden benchmark seeds MUST raise ValueError:
        forbidden_samples = [
            900000, 950000, 999999,  # bench/
            810000, 815555, 819999,  # eval_m2x_comprehensive
            750000, 755000, 759999,  # bench_hard/
            850000, 855000, 859999,  # bench_omega/
            3918172127,              # omega_v7/demo.py
            100000, 599999,          # SFT-only range (outside RL range)
        ]
        for bad_seed in forbidden_samples:
            with self.assertRaises(ValueError, msg=f"Seed {bad_seed} should have been rejected!"):
                om.assert_rl_seed_clean(bad_seed)

        # All 30 reserved player names MUST raise ValueError (including bench_omega Thibault/Oceane!)
        for bad_name in RESERVED_PLAYER_NAMES:
            with self.assertRaises(ValueError, msg=f"Reserved player {bad_name} was not rejected!"):
                om.assert_rl_seed_clean(600100, player=bad_name)
            with self.assertRaises(ValueError, msg=f"Reserved player {bad_name} in text was not rejected!"):
                om.assert_rl_seed_clean(600100, text=f"<chat {bad_name}> Aide-moi")

        # Embedded bench_omega seed in text MUST raise ValueError
        with self.assertRaises(ValueError):
            om.assert_rl_seed_clean(600100, text="world seed: 851234")

    def test_real_rust_sim_and_dsl_parse_on_clean_rl_seed(self) -> None:
        seed = 600123
        om.assert_rl_seed_clean(seed, player="Noan")
        w = World(seed)
        obs = w.obs()
        self.assertIn("<obs>", obs)
        # Verify <say> ALWAYS before <act>, validated by dsl/parse.py and executed by Rust m2x_sim
        turn_lines = [
            "<say> Je coupe du bois maintenant.",
            "<act> chop n=1 expect: have(oak_log)>=+1 in 20s",
            "<eot>",
        ]
        seen_act = False
        for ln in turn_lines:
            if ln == "<eot>":
                continue
            if ln.startswith("<say"):
                self.assertFalse(seen_act, "<say> must appear before <act>")
            if ln.startswith("<act>"):
                seen_act = True
            parsed = dsl_parse.parse_segment(ln)
            self.assertTrue(parsed["ok"], f"parse_segment failed: {parsed}")
            if ln.startswith("<act>"):
                res = w.do(ln)
                joined = "\n".join(res) if isinstance(res, list) else str(res)
                self.assertIn("<res>", joined)

    def test_interoperability_with_serialize_omega_weighted_spans(self) -> None:
        """Verify trainer consumes 3-tuple `weighted_spans: [[start, end, weight], ...]` from serialize_omega.py."""
        tok = MockTekkenTokenizer()
        text = (
            "<obs>\nhp 20/20 food 20/20 time day\n</obs>\n"
            "<think> couper du bois\n"
            "<say> Je prends du bois.\n"
            "<act> chop n=1 expect: have(oak_log)>=+1 in 20s\n"
            "<eot>\n"
        )
        i_th = text.index("<think>")
        i_sa = text.index("<say>")
        i_ac = text.index("<act>")
        i_eo = text.index("<eot>")
        rec = {
            "text": text,
            "weighted_spans": [
                [i_th, i_sa, 0.45],
                [i_sa, i_ac, 0.80],
                [i_ac, i_eo, 1.40],
                [i_eo, len(text), 1.00],
            ],
        }
        out_text, wspans = om.extract_text_and_weighted_spans(rec)
        self.assertEqual(out_text, text)
        self.assertEqual([s.segment for s in wspans], ["think", "say", "act", "eot"])
        self.assertEqual([s.weight for s in wspans], [0.45, 0.80, 1.40, 1.00])
        parity = om.verify_weighted_span_token_parity(tok, [rec], strict=True)
        self.assertTrue(parity["ok"])


# =============================================================================
# 5. Conditional Midtrain, Adaptive H72->H168 Gate & Export Integrity Tests
# =============================================================================

class TestAdaptiveGateAndExport(unittest.TestCase):
    def test_conditional_midtrain_skip(self) -> None:
        self.assertFalse(om.should_run_midtrain(90.0)["run"])
        self.assertFalse(om.should_run_midtrain(94.5)["run"])
        self.assertTrue(om.should_run_midtrain(82.0)["run"])
        self.assertFalse(om.should_run_midtrain(82.0, pilot_gain_pts=1.5)["run"])
        self.assertFalse(om.should_run_midtrain(82.0, pilot_gain_pts=4.0, fr_dsl_loss_pts=2.5)["run"])
        self.assertTrue(om.should_run_midtrain(82.0, pilot_gain_pts=4.0, fr_dsl_loss_pts=0.5)["run"])

    def test_adaptive_h168_gate_and_milestone_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ledger_path = Path(td) / "milestone_ledger.json"
            ledger = om.MilestoneLedger(ledger_path)
            ledger.append({"tag": "sft", "strict_score_pct": 42.0, "p95_latency_s": 2.1})
            ledger.append({"tag": "dpo", "strict_score_pct": 48.0, "p95_latency_s": 2.2})
            ledger.append({"tag": "rl_r2", "strict_score_pct": 53.5, "p95_latency_s": 2.25})
            self.assertTrue(ledger_path.is_file())

            # Strong progress at H64 -> extend to H168!
            dec_ext = om.should_continue_to_h168(ledger.entries, elapsed_hours=64.0, max_hours=168.0)
            self.assertTrue(dec_ext["continue_to_h168"])
            self.assertEqual(dec_ext["action"], "extend_h168")

            # Regression >= 3 pts -> rollback!
            reg_entries = list(ledger.entries) + [{"tag": "rl_r3_bad", "strict_score_pct": 49.0, "p95_latency_s": 2.2}]
            dec_rb = om.should_continue_to_h168(reg_entries, elapsed_hours=80.0, max_hours=168.0)
            self.assertFalse(dec_rb["continue_to_h168"])
            self.assertEqual(dec_rb["action"], "rollback")

            # Two stagnant rounds -> stop_h72!
            stag_entries = [
                {"tag": "sft", "strict_score_pct": 50.0, "p95_latency_s": 2.0},
                {"tag": "rl_r1", "strict_score_pct": 51.0, "p95_latency_s": 2.0},
                {"tag": "rl_r2", "strict_score_pct": 51.5, "p95_latency_s": 2.0},
            ]
            dec_stop = om.should_continue_to_h168(stag_entries, elapsed_hours=62.0, max_hours=168.0)
            self.assertFalse(dec_stop["continue_to_h168"])
            self.assertEqual(dec_stop["action"], "stop_h72")

            # Latency bloat > 15% without >= 3pt gain -> stop_h72!
            lat_entries = [
                {"tag": "sft", "strict_score_pct": 50.0, "p95_latency_s": 2.0},
                {"tag": "rl_r1", "strict_score_pct": 51.0, "p95_latency_s": 2.6},
            ]
            dec_lat = om.should_continue_to_h168(lat_entries, elapsed_hours=62.0, max_hours=168.0)
            self.assertFalse(dec_lat["continue_to_h168"])
            self.assertEqual(dec_lat["action"], "stop_h72")

    def test_quantize_command_and_gguf_integrity_suite(self) -> None:
        cmd = om.build_quantize_command(
            Path("/llama/llama-quantize"),
            Path("/tmp/f16.gguf"),
            Path("/tmp/q5_io6.gguf"),
            quant_type="Q5_K_M",
            imatrix_path=Path("/tmp/omega.imatrix.gguf"),
            io_q6k=True,
        )
        self.assertIn("--imatrix", cmd)
        self.assertIn("--token-embedding-type", cmd)
        self.assertIn("Q6_K", cmd)
        self.assertIn("--output-tensor-type", cmd)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            def _make_fake_gguf(name: str, payload_bytes: int) -> Path:
                p = d / name
                p.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (b"\x00" * payload_bytes))
                return p

            suite = {
                "Q4_K_M": _make_fake_gguf("m-Q4_K_M.gguf", 1000),
                "Q5_K_M": _make_fake_gguf("m-Q5_K_M.gguf", 1300),
                "Q5_K_M_io6": _make_fake_gguf("m-Q5_K_M_io6.gguf", 1400),
                "Q8_0": _make_fake_gguf("m-Q8_0.gguf", 2000),
            }
            rep = om.verify_export_suite(suite, min_bytes=16)
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["ordering_ok"])

            # Corrupt magic header MUST fail integrity check
            bad_p = d / "bad.gguf"
            bad_p.write_bytes(b"NOPE" + b"\x00" * 1000)
            suite["Q4_K_M"] = bad_p
            bad_rep = om.verify_export_suite(suite, min_bytes=16)
            self.assertFalse(bad_rep["ok"])

            # Optional Q4_K_M_io6 extra quant must also be verified
            suite["Q4_K_M"] = _make_fake_gguf("m-Q4_K_M.gguf", 1000)
            suite["Q4_K_M_io6"] = _make_fake_gguf("m-Q4_K_M_io6.gguf", 1100)
            rep_extra = om.verify_export_suite(suite, min_bytes=16)
            self.assertTrue(rep_extra["ok"])
            self.assertIn("Q4_K_M_io6", rep_extra["artifacts"])

        # run_milestone_eval must parse `reports` schema emitted by run_omega_sim_bench.py
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fake_json = d / "milestone_t_quick24_omega.json"
            fake_json.write_text(json.dumps({
                "reports": [{
                    "model_name": "t",
                    "S_sim": 38.89,
                    "diagnostics": {"latency_ms_p95": 1932.3},
                    "families": {
                        "F04_forest_build": {"strict_pct": 0.0},
                        "F10_persona_empathy": {"strict_pct": 91.7},
                    },
                }]
            }), encoding="utf-8")
            with unittest.mock.patch("subprocess.run"):
                ev = om.run_milestone_eval(d / "x.gguf", d, d, "t")
            self.assertAlmostEqual(ev["strict_score_pct"], 38.89, places=2)
            self.assertAlmostEqual(ev["p95_latency_s"], 1.9323, places=3)
            self.assertEqual(ev["recoverable_families"], ["F04_forest_build"])


# =============================================================================
# 6. OVH Orchestrator Script LF & `bash -n` Syntax Verification
# =============================================================================

class TestOVHOrchestratorScript(unittest.TestCase):
    def test_lf_endings_and_bash_syntax(self) -> None:
        sh_path = ROOT / "colab" / "run_ovh_omega_v7.sh"
        self.assertTrue(sh_path.is_file(), f"Missing {sh_path}")
        raw = sh_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "colab/run_ovh_omega_v7.sh MUST use LF line endings (found CRLF)!")
        text = raw.decode("utf-8")
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", text)
        self.assertIn("--auto-destroy", text)
        self.assertIn("ovh_s3_sync.py", text)
        self.assertIn("run_omega_sim_bench.py", text)

        # Find Git Bash (Windows) or system bash (Linux/macOS) and run `bash -n`
        bash_candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
            Path("/bin/bash"),
            Path("/usr/bin/bash"),
        ]
        bash_bin = next((str(p) for p in bash_candidates if p.is_file()), shutil.which("bash"))
        self.assertIsNotNone(bash_bin, "bash binary not found for syntax check")
        # Convert Windows path for Git Bash if needed
        cp = subprocess.run(
            [str(bash_bin), "-n", str(sh_path)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            cp.returncode,
            0,
            f"bash -n failed on {sh_path} (rc={cp.returncode}):\nstdout={cp.stdout}\nstderr={cp.stderr}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
