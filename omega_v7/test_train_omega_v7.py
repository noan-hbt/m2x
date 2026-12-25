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
import unittest.mock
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
        # Derive exact line-by-line Plan §4 spans (including explicit 0.0 context/failed spans)
        # because `serialize_omega.serialize_record` emits sparse positive-weight spans only.
        text, wspans = om.derive_weighted_spans_from_lines(
            rec["stream"],
            masked_turn_indices=rec["masked_turn_indices"],
        )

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


# =============================================================================
# 7. Omega v7.3 H100 Throughput, Packing, Bucket Balance, WSD, Merge & Comp-Only Tests
# =============================================================================

class TestOmegaV73Upgrades(unittest.TestCase):
    def test_h100_throughput_and_full_ft_single_flags(self) -> None:
        # Single H100 LoRA defaults use_grad_checkpointing=False for throughput
        st_lora = om.detect_gpu_strategy(override="h100_80", gpu_count=1)
        self.assertEqual(st_lora.training_mode, "lora_single")
        self.assertFalse(st_lora.use_grad_checkpointing)
        self.assertEqual(st_lora.vram_gb_per_gpu, 80.0)

        # Single H100 --full-ft-single enables bf16 Full-FT without FSDP
        st_full = om.detect_gpu_strategy(override="h100_80", gpu_count=1, full_ft_single=True)
        self.assertEqual(st_full.training_mode, "full_single")
        self.assertEqual(st_full.fsdp_sharding, "NONE")
        self.assertEqual(st_full.precision, "bf16")
        self.assertEqual(st_full.lora_r, 0)
        self.assertEqual(st_full.lora_alpha, 0)
        self.assertTrue(st_full.use_grad_checkpointing)
        self.assertIn(st_full.optimizer_name, ("adamw_8bit", "adamw_fused"))

        # --no-gc overrides even full_single / full_fsdp / v100s_32
        st_nogc = om.detect_gpu_strategy(
            override="h100_80", gpu_count=1, full_ft_single=True, use_grad_checkpointing=False
        )
        self.assertFalse(st_nogc.use_grad_checkpointing)
        st_v100_nogc = om.detect_gpu_strategy(override="v100s_32", gpu_count=2, use_grad_checkpointing=False)
        self.assertFalse(st_v100_nogc.use_grad_checkpointing)
        self.assertEqual(st_v100_nogc.gc_skip_layers, 0)

        # --micro-batch-tokens overrides micro batch and recomputes grad_accum
        st_mb = om.detect_gpu_strategy(override="h100_80", gpu_count=1, micro_batch_tokens=32768)
        self.assertEqual(st_mb.micro_batch_tokens, 32768)
        self.assertEqual(st_mb.grad_accum, 2)

        # CLI parser exposes every requested flag cleanly
        args = om.build_arg_parser().parse_args([
            "--phase", "sft",
            "--fused-ce", "liger",
            "--pack-sequences",
            "--no-gc",
            "--full-ft-single",
            "--micro-batch-tokens", "24576",
            "--torch-compile",
            "--loss-balance", "bucket",
            "--corrective-max-share", "0.20",
            "--act-min-share", "0.35",
            "--boost-act-critical",
            "--lr-schedule", "wsd",
            "--wsd-decay-ratio", "0.15",
            "--save-stable-ckpt",
            "--dpo-epochs", "0.5",
            "--rl-batch-size", "16",
        ])
        self.assertEqual(args.fused_ce, "liger")
        self.assertTrue(args.pack_sequences)
        self.assertTrue(args.no_gc)
        self.assertTrue(args.full_ft_single)
        self.assertEqual(args.micro_batch_tokens, 24576)
        self.assertTrue(args.torch_compile)
        self.assertEqual(args.loss_balance, "bucket")
        self.assertAlmostEqual(args.corrective_max_share, 0.20)
        self.assertAlmostEqual(args.act_min_share, 0.35)
        self.assertTrue(args.boost_act_critical)
        self.assertEqual(args.lr_schedule, "wsd")
        self.assertAlmostEqual(args.wsd_decay_ratio, 0.15)
        self.assertTrue(args.save_stable_ckpt)
        self.assertAlmostEqual(args.dpo_epochs, 0.5)
        self.assertEqual(args.rl_batch_size, 16)

        # Merge CLI phase
        margs = om.build_arg_parser().parse_args([
            "--phase", "merge",
            "--merge-models", "a,b,c",
            "--merge-weights", "1,2,1",
            "--out-merged", "out_dir",
        ])
        self.assertEqual(margs.phase, "merge")
        self.assertEqual(margs.merge_models, "a,b,c")
        self.assertEqual(margs.merge_weights, "1,2,1")
        self.assertEqual(margs.out_merged, "out_dir")

        # Fused CE cleanly falls back to chunked when liger_kernel is missing
        backend, fn = om.resolve_fused_ce_mode("auto")
        self.assertEqual(backend, "chunked")
        self.assertIsNone(fn)
        backend2, fn2 = om.resolve_fused_ce_mode("liger")
        self.assertEqual(backend2, "chunked")
        self.assertIsNone(fn2)
        with self.assertRaises(ValueError):
            om.resolve_fused_ce_mode("invalid_backend")

    def test_bucket_balanced_loss_capping_and_missing_buckets(self) -> None:
        # 1. Replicate sft_v72 collapse: 90% corrective, 5% think, 5% act
        n_corr, n_th, n_act = 90, 5, 5
        wts = [1.0] * n_corr + [1.0] * n_th + [1.0] * n_act
        segs = ["corrective"] * n_corr + ["think"] * n_th + ["act"] * n_act
        lbls = [1] * len(wts)
        rebal = om.rebalance_bucket_weights_pure(
            wts, segs, lbls, corrective_max_share=0.20, act_min_share=0.35
        )
        self.assertAlmostEqual(sum(rebal), sum(wts), places=9)
        corr_share = sum(rebal[:n_corr]) / sum(rebal)
        th_share = sum(rebal[n_corr : n_corr + n_th]) / sum(rebal)
        act_share = sum(rebal[n_corr + n_th :]) / sum(rebal)
        self.assertLessEqual(corr_share, 0.20 + 1e-9)
        self.assertGreaterEqual(act_share, 0.35 - 1e-9)
        self.assertAlmostEqual(corr_share + th_share + act_share, 1.0, places=9)
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in rebal))

        # 2. Verify inside pure_weighted_ce_loss with identical CE per token
        logits = [[0.0, 1.0, -1.0]] * len(wts)
        res_tok = om.pure_weighted_ce_loss(logits, lbls, wts, segs, loss_balance="token")
        res_bkt = om.pure_weighted_ce_loss(
            logits, lbls, wts, segs, loss_balance="bucket", corrective_max_share=0.20, act_min_share=0.35
        )
        self.assertGreater(res_tok["segment_loss_share"]["corrective"], 0.89)
        self.assertLessEqual(res_bkt["segment_loss_share"]["corrective"], 0.200001)
        self.assertGreaterEqual(res_bkt["segment_loss_share"]["act"], 0.349999)
        self.assertAlmostEqual(res_bkt["weight_sum"], res_tok["weight_sum"], places=6)

        # 3. Only corrective + act (missing think/say/meta/eot)
        wts2 = [1.0] * 95 + [1.0] * 5
        segs2 = ["corrective"] * 95 + ["act"] * 5
        r2 = om.rebalance_bucket_weights_pure(wts2, segs2, corrective_max_share=0.20, act_min_share=0.35)
        self.assertAlmostEqual(sum(r2[:95]) / sum(r2), 0.20, places=9)
        self.assertAlmostEqual(sum(r2[95:]) / sum(r2), 0.80, places=9)

        # 4. Scaling non-act up must NOT push corrective above corrective_max_share
        m_edge = om.compute_bucket_weight_multipliers(
            {"corrective": 0.19, "think": 0.79, "act": 0.02},
            corrective_max_share=0.20,
            act_min_share=0.35,
        )
        tot_edge = 0.19 * m_edge["corrective"] + 0.79 * m_edge["think"] + 0.02 * m_edge["act"]
        self.assertLessEqual((0.19 * m_edge["corrective"]) / tot_edge, 0.20 + 1e-9)
        self.assertGreaterEqual((0.02 * m_edge["act"]) / tot_edge, 0.35 - 1e-9)

        # 5. Degenerate cases: single bucket, all-zero, missing act & corrective -> no NaN/Inf
        for bmap in ({}, {"corrective": 5.0}, {"think": 2.0, "say": 3.0}):
            ms = om.compute_bucket_weight_multipliers(bmap, corrective_max_share=0.20, act_min_share=0.35)
            self.assertTrue(all(math.isfinite(v) and v >= 0.0 for v in ms.values()))

    def test_highlight_act_critical_spans(self) -> None:
        tok = MockTekkenTokenizer()
        text = (
            "<obs>\nhp 20/20\n</obs>\n"
            "<say> Je mine de la pierre.\n"
            "<act> mine stone n=4 $b12 @base expect: have(cobblestone)>=+4\n"
            "<act> build blueprint=cabin_small $c1 $e2\n"
            "<eot>\n"
        )
        i_obs_end = text.index("<say>")
        i_a1 = text.index("<act> mine")
        i_a2 = text.index("<act> build")
        i_eo = text.index("<eot>")
        base_spans = [
            om.WeightedSpan(0, i_obs_end, 0.0, "context", False),
            om.WeightedSpan(i_obs_end, i_a1, 0.80, "say", False),
            om.WeightedSpan(i_a1, i_a2, 1.40, "act", False),
            om.WeightedSpan(i_a2, i_eo, 1.40, "act", False),
            om.WeightedSpan(i_eo, len(text), 1.00, "eot", False),
        ]
        hi = om.highlight_act_critical_spans(text, base_spans, boost_factor=1.25)

        # Exact contiguous coverage of [0, len(text))
        rebuilt = "".join(text[s.start : s.end] for s in hi)
        self.assertEqual(rebuilt, text)
        for a, b in zip(hi, hi[1:]):
            self.assertEqual(a.end, b.start)

        boosted_tokens = {text[s.start : s.end] for s in hi if s.weight > 1.40 + 1e-6}
        for must_have in ("mine", "stone", "n=4", "$b12", "@base", "expect:", "cobblestone", "build", "cabin_small", "$c1", "$e2"):
            self.assertIn(must_have, boosted_tokens, f"Missing boosted critical token {must_have!r} in {boosted_tokens}")

        # Non-<act> weights preserved
        say_sp = [s for s in hi if s.segment == "say"]
        self.assertEqual(len(say_sp), 1)
        self.assertAlmostEqual(say_sp[0].weight, 0.80)

        # Tekken-safe encode parity with boost_act_critical=True
        rec = {"text": text, "weighted_spans": [[s.start, s.end, s.weight, s.segment] for s in base_spans]}
        w_no = om.encode_weighted_record(tok, rec, max_seq_len=512, boost_act_critical=False)
        w_hi = om.encode_weighted_record(tok, rec, max_seq_len=512, boost_act_critical=True)
        self.assertEqual(w_no[0]["ids"], w_hi[0]["ids"])
        self.assertGreater(w_hi[0]["weight_sum"], w_no[0]["weight_sum"])

    def test_sequence_packing_boundaries_mask_and_attention_parity(self) -> None:
        # Three chunks: lengths 4, 3, 5 -> with max_seq_len=8, [4, 3] packs to 7, [5] stays separate
        c0 = {
            "ids": [1, 10, 11, 12],
            "labels": [-100, 10, 11, 12],
            "weights": [0.0, 0.5, 1.4, 1.0],
            "segments": ["context", "think", "act", "eot"],
        }
        # Deliberately give c1 non-zero pos-0 weight to prove packer masks doc boundary!
        c1 = {
            "ids": [1, 20, 21],
            "labels": [99, 20, 21],
            "weights": [1.5, 1.4, 1.0],
            "segments": ["act", "act", "eot"],
        }
        c2 = {
            "ids": [1, 30, 31, 32, 33],
            "labels": [-100, -100, 31, 32, 33],
            "weights": [0.0, 0.0, 0.8, 1.4, 1.0],
            "segments": ["context", "context", "say", "act", "eot"],
        }
        packed = om.pack_weighted_chunks([c0, c1, c2], max_seq_len=8, pad_id=0)
        self.assertEqual(len(packed), 2)
        p0 = packed[0]
        self.assertEqual(p0["ids"], [1, 10, 11, 12, 1, 20, 21])
        self.assertEqual(p0["position_ids"], [0, 1, 2, 3, 0, 1, 2])
        self.assertEqual(p0["doc_ids"], [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(p0["cu_seqlens"], [0, 4, 7])
        # Boundary token at index 4 (start of c1) MUST be masked to -100 / 0.0
        self.assertEqual(p0["labels"][4], -100)
        self.assertEqual(p0["weights"][4], 0.0)
        self.assertEqual(p0["n_sup"], 5)
        self.assertAlmostEqual(p0["weight_sum"], 0.5 + 1.4 + 1.0 + 1.4 + 1.0, places=6)

        # Oversized chunk must raise ValueError
        with self.assertRaises(ValueError):
            om.pack_weighted_chunks([c2], max_seq_len=4, pad_id=0)

        # Block-causal mask verification with trailing padding (-1)
        doc_ids_padded = p0["doc_ids"] + [-1, -1]
        mask = om.build_packed_block_causal_mask_py(doc_ids_padded)
        self.assertEqual(len(mask), 9)
        for q in range(9):
            dq = doc_ids_padded[q]
            self.assertTrue(any(mask[q]), f"All-masked query row {q} would cause softmax NaN!")
            for k in range(9):
                dk = doc_ids_padded[k]
                if dq < 0:
                    self.assertEqual(mask[q][k], k == q)
                else:
                    self.assertEqual(mask[q][k], (dk == dq and k <= q))

        # Exact pure-Python causal attention forward parity: packed (with pos_ids + mask) vs unpacked batch=1
        def _tiny_attn_logits(
            ids: Sequence[int], pos_ids: Sequence[int], doc_mask: Sequence[Sequence[bool]], vocab: int = 40
        ) -> List[List[float]]:
            dim = 4
            # Deterministic embeddings dependent on BOTH token id and reset position_id
            emb = [
                [math.sin(0.37 * tid + 0.19 * pid + d) for d in range(dim)]
                for tid, pid in zip(ids, pos_ids)
            ]
            out_logits: List[List[float]] = []
            for q in range(len(ids)):
                scores = []
                keys = [k for k in range(len(ids)) if doc_mask[q][k]]
                for k in keys:
                    sc = sum(emb[q][d] * emb[k][d] for d in range(dim)) / math.sqrt(dim)
                    scores.append(sc)
                m = max(scores)
                ex = [math.exp(s - m) for s in scores]
                z = sum(ex)
                ctx = [sum((e / z) * emb[k][d] for e, k in zip(ex, keys)) for d in range(dim)]
                out_logits.append([sum(ctx[d] * math.cos(0.11 * v + d) for d in range(dim)) for v in range(vocab)])
            return out_logits

        packed_logits = _tiny_attn_logits(p0["ids"], p0["position_ids"], om.build_packed_block_causal_mask_py(p0["doc_ids"]))
        u0_logits = _tiny_attn_logits(c0["ids"], list(range(len(c0["ids"]))), om.build_packed_block_causal_mask_py([0] * len(c0["ids"])))
        u1_logits = _tiny_attn_logits(c1["ids"], list(range(len(c1["ids"]))), om.build_packed_block_causal_mask_py([0] * len(c1["ids"])))
        for row_p, row_u in zip(packed_logits, u0_logits + u1_logits):
            for a, b in zip(row_p, row_u):
                self.assertAlmostEqual(a, b, places=10)

        p_loss = om.pure_weighted_ce_loss(packed_logits[:-1], p0["labels"][1:], p0["weights"][1:], p0["segments"][1:])
        u0_loss = om.pure_weighted_ce_loss(u0_logits[:-1], c0["labels"][1:], c0["weights"][1:], c0["segments"][1:])
        u1_loss = om.pure_weighted_ce_loss(u1_logits[:-1], c1["labels"][1:], c1["weights"][1:], c1["segments"][1:])
        expected_wce = u0_loss["weighted_ce_sum"] + u1_loss["weighted_ce_sum"]
        expected_w = u0_loss["weight_sum"] + u1_loss["weight_sum"]
        self.assertAlmostEqual(p_loss["loss"], expected_wce / expected_w, places=10)

    def test_wsd_lr_schedule_shape_and_decay_start(self) -> None:
        total = 100
        decay_start = om.get_wsd_decay_start_step(total, warmup_ratio=0.05, wsd_decay_ratio=0.15)
        self.assertEqual(decay_start, 85)

        mults = [
            om.compute_lr_multiplier(
                s, total, schedule="wsd", warmup_ratio=0.05, min_lr_ratio=0.20, wsd_decay_ratio=0.15
            )
            for s in range(total)
        ]
        # Warmup: steps 0..4 strictly increase from 0.2 to 1.0
        self.assertAlmostEqual(mults[0], 0.20, places=9)
        self.assertAlmostEqual(mults[4], 1.0, places=9)
        for s in range(4):
            self.assertLess(mults[s], mults[s + 1])
        # Flat plateau: steps 5..84 are EXACTLY 1.0
        self.assertTrue(all(abs(mults[s] - 1.0) < 1e-12 for s in range(5, 85)))
        # Decay: steps 85..99 decrease monotonically to exact floor 0.20
        for s in range(85, 99):
            self.assertGreaterEqual(mults[s], mults[s + 1])
        self.assertAlmostEqual(mults[99], 0.20, places=9)

        # Linear decay check
        lin_mults = [
            om.compute_lr_multiplier(
                s, total, schedule="wsd", warmup_ratio=0.05, min_lr_ratio=0.10, wsd_decay_ratio=0.20, wsd_decay_type="linear"
            )
            for s in range(total)
        ]
        self.assertAlmostEqual(lin_mults[79], 1.0, places=9)
        self.assertAlmostEqual(lin_mults[99], 0.10, places=9)
        self.assertLess(lin_mults[85], lin_mults[84])

        # Cosine baseline still starts at warmup and ends at floor
        cos_0 = om.compute_lr_multiplier(0, 100, schedule="cosine", warmup_ratio=0.03, min_lr_ratio=0.20)
        cos_end = om.compute_lr_multiplier(100, 100, schedule="cosine", warmup_ratio=0.03, min_lr_ratio=0.20)
        self.assertAlmostEqual(cos_0, 1.0 / 3.0, places=9)
        self.assertAlmostEqual(cos_end, 0.20, places=9)

    def test_model_merge_linear_soup_math_and_validation(self) -> None:
        self.assertEqual(om.normalize_merge_weights(None, 4), [0.25, 0.25, 0.25, 0.25])
        nw = om.normalize_merge_weights([1.0, 3.0], 2)
        self.assertAlmostEqual(nw[0], 0.25, places=9)
        self.assertAlmostEqual(nw[1], 0.75, places=9)

        for bad_w in ([-1.0, 2.0], [0.0, 0.0], [float("nan"), 1.0], [1.0]):
            with self.assertRaises(ValueError):
                om.normalize_merge_weights(bad_w, 2)

        sd1 = {"w": [1.0, 2.0, 3.0], "b": [10.0]}
        sd2 = {"w": [5.0, 6.0, 7.0], "b": [2.0]}
        merged, used_w = om.linear_merge_state_dicts_pure([sd1, sd2], weights=[3.0, 1.0])
        self.assertEqual(used_w, [0.75, 0.25])
        self.assertEqual(merged["w"], [2.0, 3.0, 4.0])
        self.assertEqual(merged["b"], [8.0])

        # Key mismatch and shape mismatch MUST raise ValueError
        with self.assertRaises(ValueError):
            om.linear_merge_state_dicts_pure([sd1, {"w": [1.0, 2.0, 3.0]}])
        with self.assertRaises(ValueError):
            om.linear_merge_state_dicts_pure([sd1, {"w": [1.0, 2.0], "b": [2.0]}])

    def test_dpo_uses_vram_gb_per_gpu_field(self) -> None:
        src = Path(om.__file__).read_text(encoding="utf-8")
        self.assertNotIn('getattr(strategy, "vram_gb", 0)', src)
        self.assertIn('getattr(strategy, "vram_gb_per_gpu", 0.0)', src)
        self.assertIn("max_pair_len <= 2048", src)

    @unittest.skipUnless(om.HAS_TORCH, "PyTorch not installed")
    def test_torch_single_pass_ce_packed_parity_comp_only_and_merge(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class TinyBackbone(nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 12, max_pos: int = 64) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, dim)
                self.pos_emb = nn.Embedding(max_pos, dim)
                self.q_proj = nn.Linear(dim, dim, bias=False)
                self.k_proj = nn.Linear(dim, dim, bias=False)
                self.v_proj = nn.Linear(dim, dim, bias=False)
                self.o_proj = nn.Linear(dim, dim, bias=False)

            def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
                bsz, slen = input_ids.shape
                if position_ids is None:
                    position_ids = torch.arange(slen, device=input_ids.device).unsqueeze(0).expand(bsz, slen)
                x = self.emb(input_ids) + self.pos_emb(position_ids)
                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
                if attention_mask is None:
                    causal = torch.triu(torch.ones(slen, slen, dtype=torch.bool, device=x.device), diagonal=1)
                    scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
                elif attention_mask.ndim == 4:
                    scores = scores + attention_mask.squeeze(1)
                elif attention_mask.ndim == 2:
                    causal = torch.triu(torch.ones(slen, slen, dtype=torch.bool, device=x.device), diagonal=1)
                    scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
                attn = torch.softmax(scores, dim=-1)
                h = self.o_proj(torch.matmul(attn, v))
                return type("Out", (), {"last_hidden_state": h})()

        class CountingHead(nn.Module):
            def __init__(self, dim: int, vocab: int) -> None:
                super().__init__()
                self.linear = nn.Linear(dim, vocab, bias=False)
                self.weight = self.linear.weight
                self.bias = self.linear.bias
                self.tokens_projected = 0

            def forward(self, x):
                self.tokens_projected += int(x.reshape(-1, x.shape[-1]).shape[0])
                return self.linear(x)

        class TinyHFModel(nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 12) -> None:
                super().__init__()
                self.model = TinyBackbone(vocab, dim)
                self.lm_head = CountingHead(dim, vocab)

        torch.manual_seed(123)
        m = TinyHFModel()

        # 1. Single-pass segment_loss_share calls F.linear EXACTLY once per chunk (no duplicate proj!)
        inp = torch.tensor([[1, 2, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        lab = torch.tensor([[-100, -100, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        wts = torch.tensor([[0.0, 0.0, 0.45, 0.80, 1.40, 1.00, 1.75, 1.40]], dtype=torch.float32)
        sids = torch.tensor([[0, 0, 1, 2, 4, 5, 6, 4]], dtype=torch.long)

        orig_linear = F.linear
        lm_head_calls = 0

        def _counting_linear(input_t, weight_t, bias_t=None):
            nonlocal lm_head_calls
            if weight_t is m.lm_head.weight:
                lm_head_calls += 1
            return orig_linear(input_t, weight_t, bias_t)

        F.linear = _counting_linear
        try:
            with torch.no_grad():
                loss_eval, info_eval = om.compute_weighted_ce_loss(m, inp, lab, wts, segment_ids=sids, chunk_size=3)
            self.assertEqual(lm_head_calls, 2, f"Expected 2 chunk F.linear calls (6 sup / chunk 3), got {lm_head_calls}")
        finally:
            F.linear = orig_linear
        self.assertAlmostEqual(sum(info_eval["segment_loss_share"].values()), 1.0, places=5)
        # Verify loss matches manual full forward
        with torch.no_grad():
            h = m.model(inp).last_hidden_state[:, :-1, :]
            lg = m.lm_head(h)[0]
            ref = om.pure_weighted_ce_loss(
                lg.tolist(), lab[0, 1:].tolist(), wts[0, 1:].tolist(),
                [om.ID_TO_SEG_NAME[int(x)] for x in sids[0, 1:].tolist()],
            )
        self.assertAlmostEqual(float(loss_eval.item()), ref["loss"], places=5)
        for k, v in ref["segment_loss_share"].items():
            self.assertAlmostEqual(info_eval["segment_loss_share"][k], v, places=5)

        # 2. Packed sequence forward/loss/grad parity vs unpacked batch=1
        c0 = {
            "ids": [1, 5, 6, 7],
            "labels": [-100, 5, 6, 7],
            "weights": [0.0, 0.5, 1.4, 1.0],
            "segments": ["context", "think", "act", "eot"],
            "weight_sum": 2.9,
        }
        c1 = {
            "ids": [1, 8, 9, 10, 11],
            "labels": [-100, -100, 9, 10, 11],
            "weights": [0.0, 0.0, 0.8, 1.4, 1.0],
            "segments": ["context", "context", "say", "act", "eot"],
            "weight_sum": 3.2,
        }
        packed = om.pack_weighted_chunks([c0, c1], max_seq_len=16, pad_id=0)
        p_inp, p_lab, p_wts, p_sids, p_pos, p_doc, p_cu, p_max, _, p_wsum = om.collate_packed_batch(
            packed, [0], pad_id=0, device=torch.device("cpu")
        )
        m.zero_grad()
        loss_p, _ = om.compute_weighted_ce_loss(
            m, p_inp, p_lab, p_wts, segment_ids=p_sids, position_ids=p_pos, doc_ids=p_doc, cu_seqlens=p_cu, max_seqlen=p_max
        )
        loss_p.backward()
        g_p = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}

        m.zero_grad()
        tot_w = c0["weights"][1] + c0["weights"][2] + c0["weights"][3] + c1["weights"][2] + c1["weights"][3] + c1["weights"][4]
        for ch in (c0, c1):
            ui, ul, uw, us, _, _ = om.collate_weighted_batch([ch], [0], pad_id=0, device=torch.device("cpu"))
            lu, _ = om.compute_weighted_ce_loss(m, ui, ul, uw, segment_ids=us, denom=tot_w)
            lu.backward()
        for k, p in m.named_parameters():
            self.assertTrue(torch.allclose(p.grad, g_p[k], atol=1e-5, rtol=1e-5), f"Packed grad mismatch on {k}")

        # 3. Completion-only lm_head parity & projection token count strictly == sum(comp_lens)
        seqs = [[1, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 8, 9, 10, 11]]
        plens = [4, 6]
        expected_comp_toks = (6 - 4) + (9 - 6)
        m.lm_head.tokens_projected = 0
        bsums, bcnts = om._batched_completion_lp_stats(m, seqs, plens, pad_id=0, device=torch.device("cpu"))
        self.assertEqual(m.lm_head.tokens_projected, expected_comp_toks)
        self.assertEqual(bcnts.tolist(), [2.0, 3.0])

        per_seq, _ = om._batched_completion_token_lps(m, seqs, plens, pad_id=0, device=torch.device("cpu"))
        for i, (s, pl) in enumerate(zip(seqs, plens)):
            ref_lp = om._completion_token_lps(m, torch.tensor([s], dtype=torch.long), pl)
            self.assertTrue(torch.allclose(per_seq[i], ref_lp, atol=1e-5, rtol=1e-5))
            self.assertAlmostEqual(float(bsums[i].item()), float(ref_lp.sum().item()), places=5)

        # 4. Torch FP32-accumulated linear merge math
        ts1 = {"w": torch.tensor([1.0, 2.0], dtype=torch.bfloat16)}
        ts2 = {"w": torch.tensor([5.0, 6.0], dtype=torch.bfloat16)}
        tm, _ = om.linear_merge_state_dicts_torch([ts1, ts2], weights=[0.25, 0.75])
        self.assertEqual(tm["w"].dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(tm["w"].float(), torch.tensor([4.0, 5.0]), atol=1e-2))


class TestPillar6SFTDynamics(unittest.TestCase):
    def test_resolve_backbone_and_head_unwraps_ddp_compile_peft(self) -> None:
        class FakeBackbone:
            pass

        class FakeLMHead:
            weight = object()

        class FakeCfg:
            logits_scaling = 2.0

        class FakeBase:
            def __init__(self) -> None:
                self.model = FakeBackbone()
                self.lm_head = FakeLMHead()
                self.config = FakeCfg()

        class FakePeft:
            def __init__(self, inner: object) -> None:
                self._inner = inner

            def get_base_model(self) -> object:
                return self._inner

        class FakeCompile:
            def __init__(self, mod: object) -> None:
                self._orig_mod = mod

        class FakeDDP:
            def __init__(self, mod: object) -> None:
                self.module = mod

        base = FakeBase()
        wrapped = FakeDDP(FakeCompile(FakePeft(base)))
        bb, head, scale = om.resolve_backbone_and_head(wrapped)
        self.assertIs(bb, base.model)
        self.assertIs(head, base.lm_head)
        self.assertAlmostEqual(scale, 0.5, places=9)

    def test_orthogonal_corr_mask_and_cap_and_packing(self) -> None:
        tok = MockTekkenTokenizer()
        text = (
            "<obs>\nhp 20/20\n</obs>\n"
            "<think> fix tool\n"
            "<act> mine stone n=1\n"
            "<eot>\n"
        )
        i_th = text.index("<think>")
        i_ac = text.index("<act>")
        i_eo = text.index("<eot>")
        # Simulate 3-list pre-serialized spans with an over-boosted corrective weight (3.0 > 1.4*1.25=1.75)
        rec = {
            "text": text,
            "weighted_spans": [
                [i_th, i_ac, 0.90],
                [i_ac, i_eo, 3.00],
                [i_eo, len(text), 1.50],
            ],
        }
        _, wspans = om.extract_text_and_weighted_spans(rec)
        # Capped at 1.25x base weight (think: 0.45*1.25=0.5625, act: 1.40*1.25=1.75, eot: 1.00*1.25=1.25)
        self.assertTrue(all(sp.is_corrective for sp in wspans))
        self.assertAlmostEqual(wspans[0].weight, 0.5625, places=5)
        self.assertAlmostEqual(wspans[1].weight, 1.75, places=5)
        self.assertAlmostEqual(wspans[2].weight, 1.25, places=5)

        # Orthogonal tokenization keeps corrective <act> inside "act", <think> in "think", <eot> in "eot"
        ids, lbls, wts, segs, corr = om.tokenize_weighted_spans_no_bos(
            tok, text, wspans, orthogonal_tags=True, return_corr_mask=True
        )
        self.assertEqual(ids, tok.encode(text, add_special_tokens=False))
        sup_segs = {s for l, s in zip(lbls, segs) if l != -100}
        self.assertEqual(sup_segs, {"think", "act", "eot"})
        self.assertNotIn("corrective", sup_segs)
        self.assertTrue(all(c == 1 for l, c in zip(lbls, corr) if l != -100))
        self.assertTrue(all(c == 0 for l, c in zip(lbls, corr) if l == -100))

        # Packed chunk masks doc boundary corr_mask to 0 and preserves alignment
        wins = om.encode_weighted_record(tok, rec, max_seq_len=256, orthogonal_tags=True)
        self.assertEqual(len(wins), 1)
        packed = om.pack_weighted_chunks([wins[0], wins[0]], max_seq_len=256, pad_id=0)
        self.assertEqual(len(packed), 1)
        p = packed[0]
        doc2_start = p["cu_seqlens"][1]
        self.assertEqual(p["corr_mask"][doc2_start], 0)
        self.assertEqual(p["labels"][doc2_start], -100)
        self.assertEqual(len(p["corr_mask"]), len(p["ids"]))

    def test_ema_loss_share_balancer_convergence_invariance_and_corr_cap(self) -> None:
        bal = om.EMALossShareBalancer(
            targets=om.EMA_LOSS_TARGET_SHARES,
            ema_decay=0.5,
            mult_min=0.25,
            mult_max=4.0,
            corrective_max_ce_share=0.25,
        )
        # Construct logits giving ~10x higher CE on think/say vs act/eot
        hi_logit = [3.0, 0.0, 0.0]   # target=1 -> CE ~ 3.10
        lo_logit = [0.0, 3.0, 0.0]   # target=1 -> CE ~ 0.10
        segs = (["think"] * 10) + (["say"] * 10) + (["meta"] * 10) + (["act"] * 40) + (["eot"] * 10)
        corr = ([1] * 10) + ([0] * 70)  # think tokens are corrective with high CE
        lbls = [1] * len(segs)
        raw_w = [1.0] * len(segs)
        logits = ([hi_logit] * 20) + ([lo_logit] * 60)

        # Simulate 25 optimizer windows updating EMA mean token CE
        res = None
        for _ in range(25):
            res = om.pure_weighted_ce_loss(
                logits, lbls, raw_w, segs, shift_corr_mask=corr, loss_balance="ema_loss", ema_balancer=bal
            )
            bal.update(
                res["segment_raw_ce_sum"],
                res["segment_tok_count"],
                corr_raw_ce_sum=res["corr_stats"]["raw_ce_sum"],
                corr_tok_count=res["corr_stats"]["tok_count"],
                noncorr_raw_ce_sum=max(0.0, res["raw_ce_sum"] - res["corr_stats"]["raw_ce_sum"]),
                noncorr_tok_count=max(0.0, res["n_sup"] - res["corr_stats"]["tok_count"]),
            )
        assert res is not None
        # Exact total active weight invariance
        self.assertAlmostEqual(res["weight_sum"], sum(raw_w), places=6)
        # Corrective CE share capped cleanly <= 0.25 (with tiny slack from mult clamp/renorm)
        corr_share = res["corr_stats"]["wce_sum"] / res["weighted_ce_sum"]
        self.assertLessEqual(corr_share, 0.26)
        # Primary tags stay well-balanced & finite
        self.assertTrue(all(math.isfinite(v) for v in res["segment_loss_share"].values()))
        self.assertGreater(res["segment_loss_share"]["act"], 0.15)
        self.assertGreater(res["segment_loss_share"]["meta"], 0.05)

        # Pure equal-raw-CE convergence check: with 2x CE ratio (within clamp [0.25, 4.0]),
        # EMA balancer hits EXACT target shares within +-3pp!
        bal2 = om.EMALossShareBalancer(targets=om.EMA_LOSS_TARGET_SHARES, ema_decay=0.5, corrective_max_ce_share=0.95)
        ce_map = {"act": 0.4, "meta": 0.8, "think": 1.2, "say": 1.0, "eot": 0.5}
        b_wts = {"act": 40.0, "meta": 15.0, "think": 20.0, "say": 15.0, "eot": 10.0}
        b_toks = {"act": 40.0, "meta": 15.0, "think": 20.0, "say": 15.0, "eot": 10.0}
        for _ in range(20):
            mults, _ = bal2.compute_multipliers(b_wts)
            bal2.update({k: ce_map[k] * b_toks[k] for k in ce_map}, b_toks)
        mults, _ = bal2.compute_multipliers(b_wts)
        eff_w = sum(b_wts[k] * mults[k] for k in b_wts)
        self.assertAlmostEqual(eff_w, sum(b_wts.values()), places=9)
        tot_wce = sum(b_wts[k] * mults[k] * ce_map[k] for k in b_wts)
        for k, tgt in om.EMA_LOSS_TARGET_SHARES.items():
            actual = (b_wts[k] * mults[k] * ce_map[k]) / tot_wce
            self.assertAlmostEqual(actual, tgt, delta=0.03, msg=f"Bucket {k} share {actual:.4f} != target {tgt:.4f}")

    def test_epoch_window_accumulator_not_last_microbatch(self) -> None:
        acc = om.SegmentMetricsAccumulator()
        # MB 0: heavy act + meta (low CE)
        acc.add(
            wce_by_bucket={"act": 20.0, "meta": 10.0},
            w_by_bucket={"act": 50.0, "meta": 20.0},
            raw_ce_by_bucket={"act": 10.0, "meta": 5.0},
            tok_by_bucket={"act": 50.0, "meta": 10.0},
        )
        # MB 1: final micro-batch mimics v8.2 pathology (0 meta, 0.5 act, 78 corrective)
        acc.add(
            wce_by_bucket={"act": 0.5, "corrective": 78.0},
            w_by_bucket={"act": 1.0, "corrective": 20.0},
            raw_ce_by_bucket={"act": 0.5, "corrective": 40.0},
            tok_by_bucket={"act": 2.0, "corrective": 20.0},
            corr_stats={"wce_sum": 78.0, "raw_ce_sum": 40.0, "w_sum": 20.0, "tok_count": 20.0},
        )
        sh = acc.loss_shares()
        self.assertAlmostEqual(sh["act"], 20.5 / 108.5, places=5)
        self.assertAlmostEqual(sh["meta"], 10.0 / 108.5, places=5)
        self.assertAlmostEqual(sh["corrective"], 78.0 / 108.5, places=5)
        self.assertGreater(sh["meta"], 0.09)  # NOT 0.0 from last micro-batch!
        raw_b = acc.raw_ce_by_bucket()
        self.assertAlmostEqual(raw_b["meta"], 0.5, places=6)
        self.assertAlmostEqual(raw_b["act"], 10.5 / 52.0, places=6)
        self.assertAlmostEqual(acc.corrective_ce_share(), 78.0 / 108.5, places=5)

    def test_sft_k3_kl_step_zero_and_finite_diff_and_batch_shuffle(self) -> None:
        ref = [-0.2, -1.5, -0.7, -2.1]
        kl0, g0 = om.pure_k3_kl_penalty(ref, ref)
        self.assertEqual(kl0, 0.0)
        self.assertTrue(all(x == 0.0 for x in g0))

        pi = [-0.4, -1.2, -0.9, -1.8]
        kl1, g1 = om.pure_k3_kl_penalty(pi, ref)
        self.assertGreater(kl1, 0.0)
        eps = 1e-6
        for i in range(len(pi)):
            pp = list(pi)
            pm = list(pi)
            pp[i] += eps
            pm[i] -= eps
            fd = (om.pure_k3_kl_penalty(pp, ref)[0] - om.pure_k3_kl_penalty(pm, ref)[0]) / (2.0 * eps)
            self.assertAlmostEqual(g1[i], fd, places=6)

        # CLI flags exist with backward-compatible defaults
        args = om.build_arg_parser().parse_args([
            "--phase", "sft",
            "--loss-balance", "ema_loss",
            "--orthogonal-corrective",
            "--corrective-max-ce-share", "0.25",
            "--sft-kl-beta", "0.03",
            "--eval-every-steps", "25",
        ])
        self.assertEqual(args.loss_balance, "ema_loss")
        self.assertTrue(args.orthogonal_corrective)
        self.assertAlmostEqual(args.corrective_max_ce_share, 0.25)
        self.assertAlmostEqual(args.sft_kl_beta, 0.03)
        self.assertEqual(args.eval_every_steps, 25)

        # Equal-length packed rows shuffle across items & batches deterministically
        eq_chunks = [{"ids": [1] * 64} for _ in range(16)]
        b1 = om.make_token_budget_batches(eq_chunks, 256, random.Random(1), shuffle=True)
        b2 = om.make_token_budget_batches(eq_chunks, 256, random.Random(2), shuffle=True)
        b1_rep = om.make_token_budget_batches(eq_chunks, 256, random.Random(1), shuffle=True)
        self.assertEqual(b1, b1_rep)
        self.assertNotEqual(b1, b2)

        # _collect_chunk_kl_positions prefers act/meta tokens
        ch = {
            "labels": [-100, 10, 11, 12, 13],
            "weights": [0.0, 0.45, 1.4, 1.1, 0.8],
            "segments": ["context", "think", "act", "meta", "say"],
        }
        self.assertEqual(om._collect_chunk_kl_positions(ch), [1, 2])

    def test_neftune_magnitude_hook_train_eval_and_removal(self) -> None:
        # Exact analytical formula: mag = alpha / sqrt(L * d)
        self.assertEqual(om.compute_neftune_magnitude(0.0, 16, 64), 0.0)
        self.assertEqual(om.compute_neftune_magnitude(-5.0, 16, 64), 0.0)
        self.assertEqual(om.compute_neftune_magnitude(5.0, 0, 64), 0.0)
        self.assertAlmostEqual(om.compute_neftune_magnitude(5.0, 16, 64), 5.0 / 32.0, places=9)
        self.assertAlmostEqual(om.compute_neftune_magnitude(5.0, 4096, 3072), 5.0 / math.sqrt(4096 * 3072), places=9)

        # Hook behavior without requiring PyTorch: fake tensor + fake embedding + fake DDP/PEFT wrapper
        class FakeTensor:
            def __init__(self, data: List[List[float]]) -> None:
                self.data = [list(row) for row in data]
                self.ndim = 2
                self.shape = (len(data), len(data[0]))

            def is_floating_point(self) -> bool:
                return True

            def uniform_(self, lo: float, hi: float) -> "FakeTensor":
                # Record exact bounds deterministically and emit midpoint-free corners
                self.bounds = (lo, hi)
                self.data = [[hi if (i + j) % 2 == 0 else lo for j in range(self.shape[1])] for i in range(self.shape[0])]
                return self

            def __add__(self, other: "FakeTensor") -> "FakeTensor":
                res = FakeTensor([
                    [a + b for a, b in zip(r1, r2)] for r1, r2 in zip(self.data, other.data)
                ])
                res.noise_bounds = getattr(other, "bounds", None)
                return res

        class FakeEmb:
            def __init__(self) -> None:
                self.training = True
                self.hooks: List[object] = []

            def register_forward_hook(self, fn):
                self.hooks.append(fn)

                class Handle:
                    def __init__(self, owner: "FakeEmb", f) -> None:
                        self.owner = owner
                        self.f = f

                    def remove(self) -> None:
                        if self.f in self.owner.hooks:
                            self.owner.hooks.remove(self.f)

                return Handle(self, fn)

            def __call__(self, inp: FakeTensor) -> FakeTensor:
                out = inp
                for fn in list(self.hooks):
                    out = fn(self, (inp,), out)
                return out

        class FakeModel:
            def __init__(self) -> None:
                self.emb = FakeEmb()

        class FakeDDP:
            def __init__(self, mod: object) -> None:
                self.module = mod

        wrapped = FakeDDP(FakeModel())
        self.assertIsNone(om.install_neftune_hook(wrapped, 0.0))

        fake_torch = unittest.mock.MagicMock()
        fake_torch.empty_like.side_effect = lambda t: FakeTensor([[0.0] * t.shape[1] for _ in range(t.shape[0])])
        with unittest.mock.patch.object(om, "torch", fake_torch):
            handle = om.install_neftune_hook(wrapped, 5.0)
            assert handle is not None
            x = FakeTensor([[1.0] * 16 for _ in range(4)])  # L=4, d=16 -> mag=5/8=0.625
            exp_mag = 5.0 / math.sqrt(4 * 16)

            # 1. training=True & enabled=True -> exact uniform [-mag, +mag] noise added
            y_train = wrapped.module.emb(x)
            self.assertEqual(handle.calls_noised, 1)
            self.assertAlmostEqual(handle.last_mag, exp_mag, places=9)
            self.assertEqual(y_train.noise_bounds, (-exp_mag, exp_mag))
            self.assertAlmostEqual(y_train.data[0][0], 1.0 + exp_mag, places=9)
            self.assertAlmostEqual(y_train.data[0][1], 1.0 - exp_mag, places=9)

            # 2. training=False (eval) -> ZERO noise
            wrapped.module.emb.training = False
            y_eval = wrapped.module.emb(x)
            self.assertEqual(handle.calls_noised, 1)
            self.assertEqual(y_eval.data, x.data)

            # 3. enabled=False (during KL check) -> ZERO noise even while training=True
            wrapped.module.emb.training = True
            handle.enabled = False
            y_kl = wrapped.module.emb(x)
            self.assertEqual(handle.calls_noised, 1)
            self.assertEqual(y_kl.data, x.data)

            # 4. Clean removal disconnects hook completely
            handle.enabled = True
            handle.remove()
            self.assertTrue(handle.removed)
            self.assertEqual(len(wrapped.module.emb.hooks), 0)
            y_after = wrapped.module.emb(x)
            self.assertEqual(y_after.data, x.data)

    def test_sft_curriculum_easy_to_hard_and_balanced(self) -> None:
        # Build 9 chunks spanning easy (short clean) -> medium -> hard (long multi-turn corrective/meta)
        chunks = []
        # 3 easy
        for _ in range(3):
            chunks.append({
                "ids": [1] * 128,
                "labels": [-100] + [5] * 20,
                "weights": [0.0] + [1.4] * 19 + [1.0],
                "segments": ["context"] + ["act"] * 19 + ["eot"],
                "corr_mask": [0] * 21,
            })
        # 3 medium
        for _ in range(3):
            chunks.append({
                "ids": [1] * 1024,
                "labels": [-100] + [5] * 24,
                "weights": [0.0] + [1.0] * 24,
                "segments": ["context"] + ["think"] * 5 + ["meta"] * 5 + ["act"] * 11 + ["eot"] * 3,
                "corr_mask": [0] * 20 + [1] * 5,
            })
        # 3 hard
        for _ in range(3):
            chunks.append({
                "ids": [1] * 3800,
                "labels": [-100] + [5] * 30,
                "weights": [0.0] + [1.0] * 30,
                "segments": ["context"] + ["meta"] * 6 + ["act"] * 18 + ["eot"] * 6,
                "corr_mask": [0] + [1] * 24 + [0] * 6,
            })
        scores = [om.score_chunk_difficulty(c) for c in chunks]
        self.assertLess(scores[0], scores[3])
        self.assertLess(scores[3], scores[6])

        # Start deliberately reversed (hard first)
        batches = [[i] for i in range(8, -1, -1)]
        ordered_ep0_a = om.order_curriculum_batches(batches, chunks, mode="easy_to_hard", epoch=0, seed=42)
        ordered_ep0_b = om.order_curriculum_batches(batches, chunks, mode="easy_to_hard", epoch=0, seed=42)
        self.assertEqual(ordered_ep0_a, ordered_ep0_b)

        t_scores = [om.score_chunk_difficulty(chunks[b[0]]) for b in ordered_ep0_a]
        self.assertLess(sum(t_scores[:3]) / 3.0, sum(t_scores[3:6]) / 3.0)
        self.assertLess(sum(t_scores[3:6]) / 3.0, sum(t_scores[6:]) / 3.0)
        self.assertEqual(sorted(b[0] for b in ordered_ep0_a), list(range(9)))

        # Balanced preserves input order; epoch >= 1 shuffles easy_to_hard
        bal = om.order_curriculum_batches(batches, chunks, mode="balanced", epoch=0, seed=42)
        self.assertEqual(bal, batches)
        ep1 = om.order_curriculum_batches(batches, chunks, mode="easy_to_hard", epoch=1, seed=42)
        self.assertNotEqual(ep1, ordered_ep0_a)
        self.assertEqual(sorted(b[0] for b in ep1), list(range(9)))

        with self.assertRaises(ValueError):
            om.order_curriculum_batches(batches, chunks, mode="bogus")

        # CLI flags
        args = om.build_arg_parser().parse_args([
            "--phase", "sft",
            "--neftune-alpha", "5.0",
            "--sft-curriculum", "easy_to_hard",
        ])
        self.assertAlmostEqual(args.neftune_alpha, 5.0)
        self.assertEqual(args.sft_curriculum, "easy_to_hard")

    def test_w3_pref_dispatch_qat_config_and_rl_pid_wiring(self) -> None:
        from omega_v7.v9_w2_pref_ops import pure_orpo_loss, pure_rpo_v2_loss
        from omega_v7.v9_w2_prm_and_rft import AdaptiveKLPID

        # 1. CLI flags for Wave 2/3 preference, QAT-LoRA & RL KL PID
        for mode in ("rpo_v2", "kto", "orpo", "rpo", "ipo", "dpo", "simpo", "cdpo"):
            a = om.build_arg_parser().parse_args([
                "--phase", "dpo",
                "--dpo-loss", mode,
                "--dpo-adaptive-beta",
                "--kto-data", "kto.jsonl",
                "--orpo-lambda", "0.40",
                "--kto-lambda-d", "1.0",
                "--kto-lambda-u", "1.33",
                "--qat-mode", "q4_k",
                "--qat-start-frac", "0.20",
                "--rl-kl-pid",
                "--rl-target-kl", "0.025",
            ])
            self.assertEqual(a.dpo_loss, mode)
            self.assertTrue(a.dpo_adaptive_beta)
            self.assertEqual(a.kto_data, "kto.jsonl")
            self.assertAlmostEqual(a.orpo_lambda, 0.40)
            self.assertEqual(a.qat_mode, "q4_k")
            self.assertAlmostEqual(a.qat_start_frac, 0.20)
            self.assertTrue(a.rl_kl_pid)
            self.assertAlmostEqual(a.rl_target_kl, 0.025)

        # 2. Wave-2 paired preference dispatch matches pure scalar references
        vl_rpo, m_rpo = om.compute_pref_loss_w2_dispatch(
            [-10.0], [-15.0], [-12.0], [-14.0], [20.0], [20.0],
            mode="rpo_v2", beta=0.10, len_norm_alpha=1.0, nll_alpha=0.50,
        )
        ref_rpo = pure_rpo_v2_loss(-10.0, -15.0, -12.0, -14.0, 20.0, 20.0, beta=0.10, len_norm_alpha=1.0, nll_alpha=0.50)
        self.assertAlmostEqual(vl_rpo[0], ref_rpo["loss"], places=9)
        self.assertAlmostEqual(m_rpo["mean_margin"], ref_rpo["margin"], places=9)

        vl_orpo, m_orpo = om.compute_pref_loss_w2_dispatch(
            [-10.0], [-15.0], [0.0], [0.0], [20.0], [20.0],
            mode="orpo", orpo_lambda=0.50,
        )
        ref_orpo = pure_orpo_loss(-10.0, -15.0, 20.0, 20.0, lambda_or=0.50)
        self.assertAlmostEqual(vl_orpo[0], ref_orpo["loss"], places=9)
        self.assertAlmostEqual(m_orpo["mean_margin"], ref_orpo["log_or"], places=9)

        with self.assertRaises(ValueError):
            om.compute_pref_loss_w2_dispatch([0.0], [0.0], [0.0], [0.0], [1.0], [1.0], mode="unknown")

        # 3. QAT-LoRA validation, zero-overhead none, smooth ramp & clean restore
        self.assertEqual(om.validate_qat_config("none", 0.20), ("none", 0.20))
        self.assertEqual(om.validate_qat_config("Q4_K", 0.25), ("q4_k", 0.25))
        self.assertEqual(om.validate_qat_config("q5_k", 0.0), ("q5_k", 0.0))
        with self.assertRaises(ValueError):
            om.validate_qat_config("int2", 0.2)
        with self.assertRaises(ValueError):
            om.validate_qat_config("q4_k", 1.0)
        self.assertIsNone(om.install_qat_lora_hooks(None, "none"))

        class DummyLayer:
            def __init__(self) -> None:
                self.orig = lambda x: x

            def forward(self, x):
                return self.orig(x)

        dl = DummyLayer()
        saved_fwd = dl.forward
        dl.forward = lambda x: x + 1
        qh = om.QATScheduleHandle([(dl, saved_fwd)], {"alpha": 0.0}, "q4_k", 0.20, ramp_frac=0.50)
        self.assertEqual(qh.set_progress(10, 100), 0.0)
        self.assertGreater(qh.set_progress(45, 100), 0.0)
        self.assertEqual(qh.set_progress(95, 100), 1.0)
        qh.remove()
        self.assertTrue(qh.removed)
        self.assertIs(dl.forward, saved_fwd)

        # 4. AdaptiveKLPID responds monotonically and respects bounds
        pid = AdaptiveKLPID(target_kl=0.025, beta_kl=0.03)
        b_hi = pid.update(0.06)
        self.assertGreater(b_hi, 0.03)
        pid_low = AdaptiveKLPID(target_kl=0.025, beta_kl=0.03)
        b_lo = pid_low.update(0.005)
        self.assertLess(b_lo, 0.03)
        self.assertEqual(pid.to_dict()["step_count"], 1)

        # 5. Source contract check: ORPO skips ref pass & RL saves kl_pid_state
        src = Path(om.__file__).read_text(encoding="utf-8")
        self.assertIn('is_ref_free = use_simpo or (use_dpo_loss == "orpo")', src)
        self.assertIn("if not is_ref_free and tokenized_pairs:", src)
        self.assertIn('report["kl_pid_state"] = kl_pid.to_dict()', src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
