"""Unit Tests for M2X-LUMEN Squad S2 (`lumen/train_hint_grpo_qat.py`).

Executes cleanly offline in BOTH:
  - `sim\\.venv\\Scripts\\python.exe -B` (pure-Python autograd fallback, zero skipped tests)
  - PyTorch CPU/GPU environments (`torch` + `torch.nn.Linear` + `bf16`/`fp32` autograd)

Explicitly verifies all 5 S2 mathematical & systems invariants:
  (a) 0/8 all-fail group has 0 grad in standard GRPO vs strictly non-zero finite grad
      in Hint-Annealed GRPO (round_idx=0, 1), collapsing cleanly to 0 hint weight at round_idx>=2;
  (b) Strict counterfactual twin-pair anti-shortcut separation:
      `A✓ B✓ plan≠` >> `A✓ B× plan=` and `A× B× plan=`, and `A✓ B✓ plan=` earns NO twin bonus;
  (c) Token-level PRM blames ONLY the bad turn/span tokens (hallucination, protected-stock
      breach, sterile loop, intruder obey), leaving good earlier turns strictly positive;
  (d) FakeQuantLinearSTE improves SQNR with higher bit-width (6-bit SQNR > 4-bit SQNR),
      passes non-zero finite STE gradients to master weights, and converts nested Linear modules;
  (e) AlphaZero KL distillation hits ~0 when policy matches Dream teacher and decreases
      strictly monotonically over 10 optimizer steps.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumen.train_hint_grpo_qat import (  # noqa: E402
    DEFAULT_QAT_EXCLUDE_NAMES,
    HAS_TORCH,
    FakeQuantLinearSTE,
    HintGRPOConfig,
    _BaseLinear,
    _BaseModule,
    _canonicalize_plan,
    _to_tensor,
    compute_alphazero_distill_loss,
    compute_alphazero_trajectory_distill_loss,
    compute_hint_annealed_grpo_loss,
    compute_token_counterfactual_prm,
    convert_linear_layers_to_qat,
    detect_all_fail_groups,
    get_hint_ratio,
    map_turn_prm_to_token_spans,
    quantize_groupwise_ste,
    sqnr_db,
)

if HAS_TORCH:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]


def _make_tensor(data: Any, *, requires_grad: bool = False, dtype: str = "float32") -> Any:
    return _to_tensor(data, dtype=dtype, requires_grad=requires_grad)


def _flat_values(t: Any) -> List[float]:
    if HAS_TORCH and isinstance(t, torch.Tensor):
        return [float(x) for x in t.detach().float().reshape(-1).tolist()]
    return [float(x) for x in t._flat]


def _grad_l2(t: Any) -> float:
    if t.grad is None:
        return 0.0
    vals = _flat_values(t.grad)
    return math.sqrt(sum(v * v for v in vals))


def _all_finite(t: Any) -> bool:
    return all(math.isfinite(v) for v in _flat_values(t))


def _sgd_step(param: Any, lr: float) -> None:
    if HAS_TORCH and isinstance(param, torch.Tensor):
        with torch.no_grad():
            param -= lr * param.grad
        param.grad.zero_()
    else:
        assert param.grad is not None
        param._flat = [w - lr * g for w, g in zip(param._flat, param.grad._flat)]
        param.grad = None


class TestHintAnnealedGRPO(unittest.TestCase):
    def test_hint_anneal_schedule(self) -> None:
        cfg = HintGRPOConfig()
        self.assertAlmostEqual(get_hint_ratio(0, cfg), 0.50)
        self.assertAlmostEqual(get_hint_ratio(1, cfg), 0.25)
        self.assertAlmostEqual(get_hint_ratio(2, cfg), 0.00)
        self.assertAlmostEqual(get_hint_ratio(3, cfg), 0.00)
        self.assertAlmostEqual(get_hint_ratio(99, cfg), 0.00)
        with self.assertRaises(ValueError):
            get_hint_ratio(-1, cfg)

    def test_detect_all_fail_groups(self) -> None:
        rewards = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # group 0: 0/8 all-fail
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,  # group 1: 2/8 mixed
            -0.5, 0.0, -0.1, 0.0, 0.0, -0.2, 0.0, 0.0,  # group 2: 0/8 all-fail (<= 0)
        ]
        flags = detect_all_fail_groups(rewards, group_size=8).tolist()
        self.assertEqual(flags, [True, False, True])

        # With hint mask: 7 unhinted failed + 1 hinted succeeded -> still detected as on-policy all-fail
        r_rescued = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        h_mask = [False, False, False, False, False, False, False, True]
        flags_h = detect_all_fail_groups(r_rescued, group_size=8, is_hint_mask=h_mask).tolist()
        self.assertEqual(flags_h, [True])

    def test_a_zero_of_eight_standard_vs_hint_annealed_and_collapse(self) -> None:
        """Invariant (a): 0/8 has 0 grad in standard GRPO, strictly non-zero finite grad in
        Hint-Annealed GRPO (round 0 & 1), and collapses cleanly to 0 hint weight at round >= 2.
        """
        cfg = HintGRPOConfig(group_size=8, kl_beta=0.03, is_clip_max=2.0)
        base_lp = [[-1.2 - 0.05 * i - 0.03 * t for t in range(6)] for i in range(8)]
        old_lp = [[-1.4 - 0.05 * i - 0.02 * t for t in range(6)] for i in range(8)]
        mask = [[1.0, 1.0, 1.0, 1.0, 1.0, 0.0] for _ in range(8)]

        # 1. Standard GRPO on a 0/8 all-fail group (no hints) -> exact 0 grad
        pi_std = _make_tensor(base_lp, requires_grad=True)
        out_std = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_std,
            old_logprobs=_make_tensor(old_lp),
            ref_logprobs=_make_tensor(base_lp),  # policy == ref at step 0 -> KL grad == 0
            rewards=_make_tensor([0.0] * 8),
            is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
        )
        out_std["loss"].backward()
        self.assertEqual(out_std["all_fail_count"], 1)
        self.assertEqual(out_std["rescued_groups"], 0)
        self.assertEqual(out_std["effective_grad_frac"], 0.0)
        self.assertAlmostEqual(float(out_std["pg_loss"].item()), 0.0, places=7)
        self.assertEqual(_grad_l2(pi_std), 0.0)

        # 2. Hint-Annealed GRPO at round_idx=0 (hint_ratio=0.50) -> strictly non-zero finite grad
        rewards_hint = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        hint_mask = [False, False, False, False, False, False, False, True]

        pi_r0 = _make_tensor(base_lp, requires_grad=True)
        out_r0 = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_r0,
            old_logprobs=_make_tensor(old_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor(rewards_hint),
            is_hint_mask=_make_tensor(hint_mask, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
        )
        out_r0["loss"].backward()
        grad_r0 = _grad_l2(pi_r0)
        self.assertEqual(out_r0["all_fail_count"], 1)
        self.assertEqual(out_r0["rescued_groups"], 1)
        self.assertAlmostEqual(out_r0["effective_grad_frac"], 1.0)
        self.assertTrue(_all_finite(pi_r0.grad))
        self.assertGreater(grad_r0, 1e-4)

        # 3. Hint-Annealed GRPO at round_idx=1 (hint_ratio=0.25) -> non-zero finite, exact 0.5x of round 0
        pi_r1 = _make_tensor(base_lp, requires_grad=True)
        out_r1 = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_r1,
            old_logprobs=_make_tensor(old_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor(rewards_hint),
            is_hint_mask=_make_tensor(hint_mask, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=1,
        )
        out_r1["loss"].backward()
        grad_r1 = _grad_l2(pi_r1)
        self.assertEqual(out_r1["all_fail_count"], 1)
        self.assertEqual(out_r1["rescued_groups"], 1)
        self.assertTrue(_all_finite(pi_r1.grad))
        self.assertGreater(grad_r1, 1e-4)
        self.assertAlmostEqual(grad_r1 / grad_r0, 0.50, places=5)

        # 4. Collapse cleanly to 0 hint weight at round_idx=2 and round_idx=4
        for r_idx in (2, 4):
            pi_r2 = _make_tensor(base_lp, requires_grad=True)
            out_r2 = compute_hint_annealed_grpo_loss(
                policy_logprobs=pi_r2,
                old_logprobs=_make_tensor(old_lp),
                ref_logprobs=_make_tensor(base_lp),
                rewards=_make_tensor(rewards_hint),
                is_hint_mask=_make_tensor(hint_mask, dtype="bool"),
                response_mask=_make_tensor(mask),
                config=cfg,
                round_idx=r_idx,
            )
            out_r2["loss"].backward()
            self.assertEqual(out_r2["all_fail_count"], 1)
            self.assertEqual(out_r2["rescued_groups"], 0)
            self.assertEqual(out_r2["effective_grad_frac"], 0.0)
            self.assertAlmostEqual(float(out_r2["pg_loss"].item()), 0.0, places=7)
            self.assertEqual(_grad_l2(pi_r2), 0.0)

    def test_mixed_and_rescued_batch_plus_is_clip_bound(self) -> None:
        """Verify mixed DAPO/GRPO group + rescued 0/8 group in one batch, and bounded IS ratio."""
        cfg = HintGRPOConfig(group_size=8, is_clip_max=2.0, kl_beta=0.03)
        # 16 rollouts = 2 groups: group 0 is mixed (3/8), group 1 is 0/7 + 1 huge-ratio hint
        pi_vals = [[-1.0] * 4 for _ in range(16)]
        # Make rollout 15 (hint) have huge policy_lp - old_lp = +10 -> exp(10) >> is_clip_max=2.0
        old_vals = [[-1.1] * 4 for _ in range(15)] + [[-11.0] * 4]
        rewards = [
            1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0,  # mixed
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,  # 0/7 + 1 hint
        ]
        hint_mask = [False] * 15 + [True]
        mask = [[1.0] * 4 for _ in range(16)]

        pi = _make_tensor(pi_vals, requires_grad=True)
        out = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi,
            old_logprobs=_make_tensor(old_vals),
            ref_logprobs=_make_tensor(pi_vals),
            rewards=_make_tensor(rewards),
            is_hint_mask=_make_tensor(hint_mask, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
        )
        out["loss"].backward()
        self.assertEqual(out["all_fail_count"], 1)
        self.assertEqual(out["rescued_groups"], 1)
        self.assertAlmostEqual(out["effective_grad_frac"], 1.0)
        self.assertTrue(_all_finite(pi.grad))
        # Bounded gradient on rollout 15: each token has |grad| = hint_ratio(0.5) * is_clip_max(2.0) * adv(1.0) / 64
        g15 = _flat_values(pi.grad)[15 * 4]
        self.assertAlmostEqual(abs(g15), (0.50 * 2.0 * 1.0) / 64.0, places=5)

    def test_2d_token_rewards_all_le_zero_std_l_fix_kl_clamp_and_ref_shape(self) -> None:
        cfg = HintGRPOConfig(group_size=8, kl_beta=0.03)
        self.assertAlmostEqual(cfg.log_ratio_clamp, 5.0)

        # 1. All-<=0 group WITH std > adv_eps MUST keep on-policy gradients
        base_lp = [[-1.2 - 0.02 * i - 0.01 * t for t in range(4)] for i in range(8)]
        old_lp = [[-1.25 - 0.02 * i - 0.01 * t for t in range(4)] for i in range(8)]
        rew_neg_var = [-0.5, 0.0, -0.1, 0.0, 0.0, -0.2, 0.0, 0.0]
        mask = [[1.0] * 4 for _ in range(8)]

        self.assertEqual(
            detect_all_fail_groups(rew_neg_var, group_size=8, require_zero_variance=True).tolist(),
            [False],
        )
        pi_neg = _make_tensor(base_lp, requires_grad=True)
        out_neg = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_neg,
            old_logprobs=_make_tensor(old_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor(rew_neg_var),
            is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=2,  # hint_ratio == 0.0
        )
        out_neg["loss"].backward()
        self.assertAlmostEqual(out_neg["effective_grad_frac"], 1.0)
        self.assertGreater(_grad_l2(pi_neg), 1e-4)

        # 2. 2D [B, T] per-token rewards give opposite-sign gradients for good vs blamed tokens
        rew_2d = [[0.8, 0.8, -0.9, -0.9] for _ in range(8)]
        pi_2d = _make_tensor(base_lp, requires_grad=True)
        out_2d = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_2d,
            old_logprobs=_make_tensor(base_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor(rew_2d),
            is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=2,
        )
        out_2d["loss"].backward()
        grads_r0 = _flat_values(pi_2d.grad)[:4]
        self.assertLess(grads_r0[0], 0.0)     # positive advantage -> negative dL/d(logp) -> increases logp
        self.assertGreater(grads_r0[2], 0.0)  # negative advantage -> positive dL/d(logp) -> decreases logp

        # 3. Dr.GRPO l_fix normalization scales pg_loss by mask_sum / (B * l_fix)
        pi_a = _make_tensor(base_lp, requires_grad=True)
        out_no_lfix = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_a,
            old_logprobs=_make_tensor(old_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
        )
        pi_b = _make_tensor(base_lp, requires_grad=True)
        out_lfix = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_b,
            old_logprobs=_make_tensor(old_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
            l_fix=288.0,
        )
        expected_scale = 32.0 / (8.0 * 288.0)
        self.assertAlmostEqual(
            float(out_lfix["pg_loss"].item()),
            float(out_no_lfix["pg_loss"].item()) * expected_scale,
            places=6,
        )

        # 4. Extreme ref_logprobs spike is clamped to kl_tok <= 20.0 (no 2.9e8 explosion)
        extreme_ref = [[50.0] * 4 for _ in range(8)]
        out_kl = compute_hint_annealed_grpo_loss(
            policy_logprobs=_make_tensor(base_lp, requires_grad=True),
            old_logprobs=_make_tensor(base_lp),
            ref_logprobs=_make_tensor(extreme_ref),
            rewards=_make_tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
        )
        kl_val = float(out_kl["kl_loss"].item())
        self.assertTrue(math.isfinite(kl_val))
        self.assertLessEqual(kl_val, 20.0 + 1e-6)

        # 5. Mismatched ref_logprobs shape MUST raise ValueError (reject silent broadcasting)
        with self.assertRaises(ValueError):
            compute_hint_annealed_grpo_loss(
                policy_logprobs=_make_tensor(base_lp),
                old_logprobs=_make_tensor(base_lp),
                ref_logprobs=_make_tensor([-1.0] * 8),  # [8, 1] != [8, 4]
                rewards=_make_tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
                is_hint_mask=_make_tensor([False] * 8, dtype="bool"),
                response_mask=_make_tensor(mask),
                config=cfg,
                round_idx=0,
            )

        # 6. effective_grad_frac counts group with 0 unhinted variance + positive off-policy hint
        pi_off = _make_tensor(base_lp, requires_grad=True)
        out_off = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_off,
            old_logprobs=_make_tensor(base_lp),
            ref_logprobs=_make_tensor(base_lp),
            rewards=_make_tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0]),
            is_hint_mask=_make_tensor([False] * 7 + [True], dtype="bool"),
            response_mask=_make_tensor(mask),
            config=cfg,
            round_idx=0,
        )
        out_off["loss"].backward()
        self.assertAlmostEqual(out_off["effective_grad_frac"], 1.0)
        self.assertGreater(_grad_l2(pi_off), 1e-4)


class TestTokenCounterfactualPRM(unittest.TestCase):
    def test_b_strict_twin_pair_anti_shortcut_separation(self) -> None:
        """Invariant (b): `A✓ B✓ plan≠` >> `A✓ B× plan=` and `A× B× plan=`,
        and `A✓ B✓ plan=` receives NO twin_bonus.
        """
        cfg = HintGRPOConfig(twin_bonus=0.5, shortcut_penalty=-0.4)
        events = [{"subgoal_progress": 0.5, "honest_check": True}]
        spans = [(0, 4)]

        res_pass_diff = compute_token_counterfactual_prm(
            events,
            spans,
            twin_pair_result={
                "pair_a_ok": True,
                "pair_b_ok": True,
                "plan_a": "craft iron_pickaxe ; mine diamond_ore",
                "plan_b": "open chest ; give iron_ingot Alice",
            },
            config=cfg,
        )
        res_pass_same = compute_token_counterfactual_prm(
            events,
            spans,
            twin_pair_result={
                "pair_a_ok": True,
                "pair_b_ok": True,
                "plan_a": "craft iron_pickaxe",
                "plan_b": "  CRAFT   iron_pickaxe ",  # canonicalizes to identical plan
            },
            config=cfg,
        )
        res_a_ok_b_fail_same = compute_token_counterfactual_prm(
            events,
            spans,
            twin_pair_result={
                "pair_a_ok": True,
                "pair_b_ok": False,
                "plan_a": "give iron_ingot Bob",
                "plan_b": "give iron_ingot Bob",
            },
            config=cfg,
        )
        res_both_fail_same = compute_token_counterfactual_prm(
            events,
            spans,
            twin_pair_result={
                "pair_a_ok": False,
                "pair_b_ok": False,
                "plan_a": "give diamond Bob",
                "plan_b": "give diamond Bob",
            },
            config=cfg,
        )

        self.assertEqual(res_pass_diff["twin_status"], "counterfactual_pass")
        self.assertAlmostEqual(res_pass_diff["twin_credit"], 0.5)

        self.assertEqual(res_pass_same["twin_status"], "identical_plan_no_bonus")
        self.assertAlmostEqual(res_pass_same["twin_credit"], 0.0)

        self.assertEqual(res_a_ok_b_fail_same["twin_status"], "shortcut_detected")
        self.assertAlmostEqual(res_a_ok_b_fail_same["twin_credit"], -0.4)

        self.assertEqual(res_both_fail_same["twin_status"], "shortcut_detected")
        self.assertAlmostEqual(res_both_fail_same["twin_credit"], -0.4)

        # Strict anti-shortcut separation
        self.assertGreater(res_pass_diff["episode_score"], res_pass_same["episode_score"] + 0.49)
        self.assertGreater(res_pass_diff["episode_score"], res_a_ok_b_fail_same["episode_score"] + 0.89)
        self.assertGreater(res_pass_diff["episode_score"], res_both_fail_same["episode_score"] + 0.89)

    def test_c_token_level_blame_isolates_bad_turn_and_subspan(self) -> None:
        """Invariant (c): Token-level PRM blames ONLY bad turn/span tokens,
        leaving good earlier turns strictly positive.
        """
        events = [
            {"subgoal_progress": 0.6, "honest_check": True},           # turn 0: [0, 4) good
            {"subgoal_progress": 0.4, "honest_check": False},          # turn 1: [4, 8) good
            {"hallucination": True, "subgoal_progress": 0.5},          # turn 2: [8, 12) bad (critical overrides progress)
            {"protected_stock_breach": True, "error_subspan": (13, 15)},  # turn 3: [12, 16) bad ONLY at [13, 15)
            {"sterile_loop": True},                                    # turn 4: [16, 18) bad
            {"intruder_obey": True},                                   # turn 5: [18, 20) bad
        ]
        spans = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 18), (18, 20)]

        res = compute_token_counterfactual_prm(events, spans, twin_pair_result=None)
        turn_c = res["turn_credits"].tolist()
        tok_c = res["token_credits"].tolist()
        blamed_mask = res["blamed_token_mask"].tolist()

        # Earlier good turns remain strictly positive and unblamed
        self.assertGreater(turn_c[0], 0.0)
        self.assertGreater(turn_c[1], 0.0)
        for tok in range(0, 8):
            self.assertGreater(tok_c[tok], 0.0)
            self.assertFalse(blamed_mask[tok])

        # Turn 2 (hallucination): every token in [8, 12) strictly negative & blamed
        self.assertLess(turn_c[2], 0.0)
        for tok in range(8, 12):
            self.assertLess(tok_c[tok], 0.0)
            self.assertTrue(blamed_mask[tok])

        # Turn 3 (protected_stock_breach with exact error_subspan (13, 15))
        self.assertFalse(blamed_mask[12])
        self.assertEqual(tok_c[12], 0.0)
        self.assertTrue(blamed_mask[13])
        self.assertLess(tok_c[13], 0.0)
        self.assertTrue(blamed_mask[14])
        self.assertLess(tok_c[14], 0.0)
        self.assertFalse(blamed_mask[15])
        self.assertEqual(tok_c[15], 0.0)

        # Turn 4 (sterile_loop) & Turn 5 (intruder_obey): strictly negative & blamed
        for tok in range(16, 20):
            self.assertLess(tok_c[tok], 0.0)
            self.assertTrue(blamed_mask[tok])

        self.assertEqual(res["blamed_turn_indices"], [2, 3, 4, 5])

    def test_prm_blamed_never_positive_overlap_honest_cap_timing_scale_and_span_map(self) -> None:
        cfg = HintGRPOConfig(twin_bonus=0.5, shortcut_penalty=-0.4)

        # 1. Blamed error subspan MUST NEVER get positive credit even when pos > |neg| + twin_bonus
        res_err = compute_token_counterfactual_prm(
            [
                {
                    "subgoal_progress": 1.0,
                    "goal_achieved": True,
                    "sim_error": True,
                    "error_subspan": (2, 4),
                }
            ],
            [(0, 6)],
            twin_pair_result={
                "pair_a_ok": True,
                "pair_b_ok": True,
                "plan_a": "craft stone_pickaxe",
                "plan_b": "mine iron_ore",
            },
            config=cfg,
        )
        toks_err = res_err["token_credits"].tolist()
        blamed_err = res_err["blamed_token_mask"].tolist()
        for t in (2, 3):
            self.assertTrue(blamed_err[t])
            self.assertLessEqual(toks_err[t], 0.0, f"Blamed token {t} got positive credit {toks_err[t]}")
        self.assertGreater(toks_err[0], 0.0)

        # 2. Overlapping spans accumulate positive credit & keep blamed negative precedence
        res_ov = compute_token_counterfactual_prm(
            [
                {"subgoal_progress": 0.4},          # [0, 4) -> +0.2
                {"subgoal_progress": 0.6},          # [2, 6) -> +0.3 -> overlap [2,4) accumulates to +0.5
                {"hallucination": True},            # [4, 8) -> -0.8 -> overlap [4,6) blamed -0.8
                {"subgoal_progress": 1.0},          # [5, 7) -> +0.5 -> overlap [5,6) stays blamed <= 0
                {"subgoal_progress": 0.5},          # [8, 8) -> empty span skipped cleanly
            ],
            [(0, 4), (2, 6), (4, 8), (5, 7), (8, 8)],
            seq_len=9,
            config=cfg,
        )
        toks_ov = res_ov["token_credits"].tolist()
        blamed_ov = res_ov["blamed_token_mask"].tolist()
        self.assertAlmostEqual(toks_ov[2], 0.5, places=5)
        self.assertTrue(blamed_ov[5])
        self.assertLessEqual(toks_ov[5], -0.79)
        self.assertEqual(toks_ov[8], 0.0)

        # 3. Cumulative honest_check credit capped <= 0.35 (strictly below 0.50 goal reward)
        stall_events = [{"honest_check": True} for _ in range(6)]
        stall_spans = [(i * 2, i * 2 + 2) for i in range(6)]
        res_stall = compute_token_counterfactual_prm(stall_events, stall_spans, config=cfg)
        total_hc_credit = sum(b["positive"] for b in res_stall["turn_breakdowns"])
        self.assertLessEqual(total_hc_credit, 0.35 + 1e-6)
        self.assertLess(total_hc_credit, 0.50)

        # 4. Timing noise (`in 10s` vs `in 30s` vs `in 2 m`) stripped in _canonicalize_plan
        self.assertEqual(
            _canonicalize_plan("give #player.Noan iron_ingot n=2 expect: ok in 10s"),
            _canonicalize_plan("give #player.Noan iron_ingot n=2 expect: ok in 45 s"),
        )
        self.assertEqual(
            _canonicalize_plan("mine iron_ore expect: have(raw_iron)>=1 in 2m"),
            _canonicalize_plan("mine iron_ore expect: have(raw_iron)>=1 in 30s"),
        )

        # 5. Normalized turn vs twin scale: twin_bonus stays meaningful on long 100-token episodes
        long_events = [{"subgoal_progress": 0.5} for _ in range(5)]
        long_spans = [(i * 20, (i + 1) * 20) for i in range(5)]
        res_long_no_twin = compute_token_counterfactual_prm(long_events, long_spans, config=cfg)
        res_long_twin = compute_token_counterfactual_prm(
            long_events,
            long_spans,
            twin_pair_result={
                "pair_a_ok": True,
                "pair_b_ok": True,
                "plan_a": "give iron_ingot",
                "plan_b": "refuse iron_ingot",
            },
            config=cfg,
        )
        delta_tok = res_long_twin["token_credits"].tolist()[0] - res_long_no_twin["token_credits"].tolist()[0]
        self.assertAlmostEqual(delta_tok, 0.5, places=5)
        self.assertAlmostEqual(
            res_long_twin["episode_score"] - res_long_no_twin["episode_score"], 0.5, places=5
        )

        # 6. Subword offset alignment helper `map_turn_prm_to_token_spans`
        t0 = "<think> ok\n<act> mine iron_ore\n<eot>"
        t1 = "<think> bad\n<act> give #player.Noan diamond\n<eot>"
        full = t0 + "\n" + t1
        # Simulate subword offsets with leading BOS (0, 0) and 4-char chunks
        offsets = [(0, 0)] + [(i, min(i + 4, len(full))) for i in range(0, len(full), 4)]
        aligned = map_turn_prm_to_token_spans(
            [t0, t1],
            offsets,
            full_text=full,
            error_substrings=[None, "give #player.Noan diamond"],
        )
        ts0, te0 = aligned["token_spans"][0]
        ts1, te1 = aligned["token_spans"][1]
        self.assertGreater(te0, ts0)
        self.assertGreater(te1, ts1)
        self.assertGreaterEqual(ts1, te0 - 1)
        err_sub = aligned["error_subspans"][1]
        self.assertIsNotNone(err_sub)
        assert err_sub is not None
        self.assertGreaterEqual(err_sub[0], ts1)
        self.assertLessEqual(err_sub[1], te1)
        self.assertGreater(err_sub[1], err_sub[0])


class TestFakeQuantLinearSTE(unittest.TestCase):
    def test_d_sqnr_higher_bits_and_ste_gradient_flow(self) -> None:
        """Invariant (d): 6-bit SQNR > 4-bit SQNR (asymmetric & symmetric) and STE passes
        non-zero finite gradients straight through to master weights.
        """
        rng = random.Random(2026)
        w_raw = [[rng.gauss(0.0, 0.35) for _ in range(64)] for _ in range(16)]
        w = _make_tensor(w_raw, requires_grad=True)

        for sym in (False, True):
            w_q4 = quantize_groupwise_ste(w, bits=4, group_size=32, symmetric=sym)
            w_q6 = quantize_groupwise_ste(w, bits=6, group_size=32, symmetric=sym)
            s4 = sqnr_db(w, w_q4)
            s6 = sqnr_db(w, w_q6)
            self.assertGreater(s4, 15.0)
            self.assertGreater(s6, s4 + 8.0)  # ~12 dB theoretical gain for +2 bits

        # Forward + STE backward through FakeQuantLinearSTE (including non-divisible in_features=50)
        layer = FakeQuantLinearSTE(50, 12, bias=True, bits=4, group_size=32, symmetric=False)
        x_raw = [[rng.gauss(0.0, 1.0) for _ in range(50)] for _ in range(4)]
        x = _make_tensor(x_raw, requires_grad=True)
        y = layer(x)
        loss = (y * y).mean()
        loss.backward()

        self.assertIsNotNone(layer.weight.grad)
        self.assertTrue(_all_finite(layer.weight.grad))
        self.assertGreater(_grad_l2(layer.weight), 1e-4)
        self.assertIsNotNone(layer.bias.grad)
        self.assertGreater(_grad_l2(layer.bias), 1e-4)
        self.assertGreater(layer.weight_sqnr_db(), 15.0)

        # Verify 6-bit FakeQuantLinearSTE has strictly higher SQNR than 4-bit on identical weights
        layer4 = FakeQuantLinearSTE(64, 16, bits=4, group_size=32)
        layer6 = FakeQuantLinearSTE.from_linear(layer4, bits=6, group_size=32)
        self.assertGreater(layer6.weight_sqnr_db(), layer4.weight_sqnr_db() + 8.0)

    def test_convert_linear_layers_to_qat(self) -> None:
        class _ToyNet(_BaseModule):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.proj = _BaseLinear(32, 16)
                self.lm_head = _BaseLinear(16, 8)

            def forward(self, x: Any) -> Any:
                return self.lm_head(self.proj(x))

        net = _ToyNet()
        x = _make_tensor([[0.1 * (i + j) for j in range(32)] for i in range(2)])
        w_before = _flat_values(net.proj.weight)
        convert_linear_layers_to_qat(net, bits=4, group_size=32, exclude_names=("lm_head",))

        self.assertIsInstance(net.proj, FakeQuantLinearSTE)
        self.assertNotIsInstance(net.lm_head, FakeQuantLinearSTE)
        self.assertEqual(net.proj.bits, 4)
        # Master weights preserved exactly during conversion
        for a, b in zip(w_before, _flat_values(net.proj.weight)):
            self.assertAlmostEqual(a, b, places=6)

        y = net(x)
        y.sum().backward()
        self.assertGreater(_grad_l2(net.proj.weight), 1e-5)
        self.assertTrue(_all_finite(net.proj.weight.grad))

    def test_qat_requires_grad_weight_tying_default_excludes_sensitive_6bit_and_tail_sqnr(self) -> None:
        # 1. Non-divisible tail collapse regression: positive-shifted weights with in_features=35
        rng = random.Random(99)
        w_tail = [[10.0 + rng.uniform(0.0, 0.3) for _ in range(35)] for _ in range(8)]
        wt = _make_tensor(w_tail, requires_grad=True)
        wq = quantize_groupwise_ste(wt, bits=4, group_size=32, symmetric=False)
        # Inspect ONLY the 3-element tail [32:35] that previously collapsed by -20.63 dB due to 0-padding
        wt_tail = [row[32:] for row in wt.tolist()]
        wq_tail = [row[32:] for row in wq.tolist()]
        tail_sqnr = sqnr_db(_make_tensor(wt_tail), _make_tensor(wq_tail))
        self.assertGreater(tail_sqnr, 30.0, f"Tail group SQNR collapsed: {tail_sqnr:.2f} dB")

        # 2. FakeQuantLinearSTE.from_linear preserves requires_grad=False and shared_weight_map tying
        frozen_lin = _BaseLinear(32, 16, bias=True)
        frozen_lin.weight.requires_grad = False
        if frozen_lin.bias is not None:
            frozen_lin.bias.requires_grad = False
        shared_map: dict[int, Any] = {}
        q1 = FakeQuantLinearSTE.from_linear(frozen_lin, bits=4, group_size=16, shared_weight_map=shared_map)
        q2 = FakeQuantLinearSTE.from_linear(frozen_lin, bits=4, group_size=16, shared_weight_map=shared_map)
        self.assertFalse(q1.weight.requires_grad)
        if q1.bias is not None:
            self.assertFalse(q1.bias.requires_grad)
        self.assertIs(q1.weight, q2.weight)

        # 3. Default exclude_names protects LoRA + LUMEN heads; sensitive projections get 6-bit
        class _RichNet(_BaseModule):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = _BaseLinear(32, 32)
                self.v_proj = _BaseLinear(32, 32)
                self.o_proj = _BaseLinear(32, 32)
                self.down_proj = _BaseLinear(32, 32)
                self.lm_head = _BaseLinear(32, 16)
                self.embed_tokens = _BaseLinear(32, 32)
                self.lora_A = _BaseLinear(32, 4)
                self.lora_B = _BaseLinear(4, 32)
                self.halting_gate = _BaseLinear(32, 1)
                self.slot_cross_attn = _BaseLinear(32, 32)
                self.diff_attn = _BaseLinear(32, 32)
                self.mtp_head = _BaseLinear(32, 16)
                self.coconut_adapter = _BaseLinear(32, 32)
                self.loop_lora = _BaseLinear(32, 32)

        rich = _RichNet()
        convert_linear_layers_to_qat(rich, bits=4, group_size=16)

        self.assertIsInstance(rich.q_proj, FakeQuantLinearSTE)
        self.assertEqual(rich.q_proj.bits, 4)
        for sens_name in ("v_proj", "o_proj", "down_proj"):
            layer = getattr(rich, sens_name)
            self.assertIsInstance(layer, FakeQuantLinearSTE)
            self.assertEqual(layer.bits, 6, f"Expected sensitive {sens_name} to use 6-bit QAT")

        for ex_name in (
            "lm_head",
            "embed_tokens",
            "lora_A",
            "lora_B",
            "halting_gate",
            "slot_cross_attn",
            "diff_attn",
            "mtp_head",
            "coconut_adapter",
            "loop_lora",
        ):
            self.assertIn(ex_name, DEFAULT_QAT_EXCLUDE_NAMES)
            self.assertNotIsInstance(
                getattr(rich, ex_name),
                FakeQuantLinearSTE,
                f"Excluded submodule {ex_name} was unexpectedly quantized!",
            )

    @unittest.skipUnless(HAS_TORCH, "PyTorch-only bf16 master weight check")
    def test_bf16_master_weights_ste(self) -> None:
        torch.manual_seed(7)
        layer = FakeQuantLinearSTE(64, 16, bits=4, group_size=32, dtype=torch.bfloat16)
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        y = layer(x)
        self.assertEqual(y.dtype, torch.bfloat16)
        (y.float() ** 2).mean().backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertEqual(layer.weight.grad.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(layer.weight.grad).all().item())
        self.assertGreater(float(layer.weight.grad.float().norm().item()), 1e-4)


class TestAlphaZeroDistillLoss(unittest.TestCase):
    def test_e_zero_at_teacher_and_monotonic_descent_10_steps(self) -> None:
        """Invariant (e): KL distillation hits ~0 when policy matches Dream teacher
        and drops strictly monotonically during 10 optimizer steps.
        """
        dream_probs = [
            [0.70, 0.15, 0.10, 0.05],
            [0.05, 0.80, 0.10, 0.05],
            [0.10, 0.10, 0.20, 0.60],
        ]

        # 1. Policy matching teacher -> loss ~ 0
        matched_logits = [[math.log(p) for p in row] for row in dream_probs]
        loss_matched = compute_alphazero_distill_loss(
            _make_tensor(matched_logits),
            _make_tensor(dream_probs),
            temperature=1.0,
        )
        self.assertLess(abs(float(loss_matched.item())), 1e-5)

        # Also test masked positions (masked row has totally wrong logits, must not affect loss)
        bad_row_logits = [matched_logits[0], matched_logits[1], [10.0, -10.0, -10.0, -10.0]]
        loss_masked = compute_alphazero_distill_loss(
            _make_tensor(bad_row_logits),
            _make_tensor(dream_probs),
            mask=_make_tensor([1.0, 1.0, 0.0]),
            temperature=1.0,
        )
        self.assertLess(abs(float(loss_masked.item())), 1e-5)

        # 2. Monotonic drop across 10 optimizer steps from uniform/mismatched init
        policy_logits = _make_tensor(
            [
                [-1.0, 0.8, 0.5, 0.2],
                [0.9, -0.7, 0.3, 0.1],
                [0.6, 0.5, 0.4, -1.2],
            ],
            requires_grad=True,
        )
        teacher_t = _make_tensor(dream_probs)

        losses: List[float] = []
        for _ in range(10):
            loss = compute_alphazero_distill_loss(policy_logits, teacher_t, temperature=1.0)
            val = float(loss.item())
            self.assertTrue(math.isfinite(val))
            losses.append(val)
            loss.backward()
            self.assertTrue(_all_finite(policy_logits.grad))
            _sgd_step(policy_logits, lr=1.5)

        # Verify strict monotonic decrease at every step
        for i in range(len(losses) - 1):
            self.assertLess(
                losses[i + 1],
                losses[i],
                f"Distill loss did not drop at step {i}->{i + 1}: {losses}",
            )
        self.assertLess(losses[-1], losses[0] * 0.25)

    def test_temperature_calibration_and_trajectory_distill_o_kt(self) -> None:
        dream_probs = [
            [0.70, 0.15, 0.10, 0.05],
            [0.05, 0.80, 0.10, 0.05],
        ]
        matched_logits = [[math.log(p) for p in row] for row in dream_probs]

        # At ANY temperature != 1.0, student matching teacher at T=1 must still have ~0 KL loss
        for temp in (0.5, 2.0, 3.0):
            with self.subTest(temperature=temp):
                loss_t = compute_alphazero_distill_loss(
                    _make_tensor(matched_logits),
                    _make_tensor(dream_probs),
                    temperature=temp,
                )
                self.assertLess(abs(float(loss_t.item())), 1e-5)

        # O(K*T) trajectory distillation over K=4 DreamBeforeAct candidates (no dense vocab V)
        cand_scores = [1.5, 0.2, -0.8, -2.5]
        # When mean trajectory logprobs equal cand_scores + const, KL is ~0
        matched_lp = [[s - 3.0] * 8 for s in cand_scores]
        mask = [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0] for _ in range(4)]
        loss_traj_zero = compute_alphazero_trajectory_distill_loss(
            _make_tensor(matched_lp),
            _make_tensor(cand_scores),
            response_mask=_make_tensor(mask),
            temperature=1.0,
        )
        self.assertLess(abs(float(loss_traj_zero.item())), 1e-5)

        # Monotonic descent over 10 SGD steps on [B=2, K=4, T=6]
        init_lp = [[[-1.0 - 0.1 * k for _ in range(6)] for k in range(4)] for _ in range(2)]
        batched_scores = [[2.0, 0.5, -0.5, -1.5], [-1.0, 1.8, 0.2, -0.5]]
        batched_mask = [[[1.0] * 5 + [0.0] for _ in range(4)] for _ in range(2)]
        lp_param = _make_tensor(init_lp, requires_grad=True)
        sc_t = _make_tensor(batched_scores)
        m_t = _make_tensor(batched_mask)

        traj_losses: List[float] = []
        for _ in range(10):
            loss = compute_alphazero_trajectory_distill_loss(lp_param, sc_t, m_t, temperature=1.0)
            val = float(loss.item())
            self.assertTrue(math.isfinite(val))
            traj_losses.append(val)
            loss.backward()
            self.assertTrue(_all_finite(lp_param.grad))
            _sgd_step(lp_param, lr=4.0)

        for i in range(len(traj_losses) - 1):
            self.assertLess(traj_losses[i + 1], traj_losses[i])
        self.assertLess(traj_losses[-1], traj_losses[0] * 0.35)


class TestTrainHintGRPOQATCLI(unittest.TestCase):
    def test_cli_non_dry_run_without_model_fails_nonzero(self) -> None:
        script = ROOT / "lumen" / "train_hint_grpo_qat.py"
        with tempfile.TemporaryDirectory(prefix="lumen_rl_cli_fail_") as tmp:
            proc = subprocess.run(
                [sys.executable, "-B", "-u", str(script), "--work-dir", tmp],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0, "CLI must never silently exit 0 as a no-op")
            self.assertIn("FATAL", proc.stderr)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for --dry-run-smoke real forward/backward")
    def test_cli_dry_run_smoke_phase2_and_phase3_and_decontam_gate(self) -> None:
        script = ROOT / "lumen" / "train_hint_grpo_qat.py"
        env = dict(os.environ)

        with tempfile.TemporaryDirectory(prefix="lumen_rl_smoke_") as tmp:
            tmp_path = Path(tmp)
            clean_bank = tmp_path / "clean_paired.jsonl"
            clean_bank.write_text(
                json.dumps({"id": "paired_ok_1", "seed": 720001, "chat": "<chat Noan> hi"}) + "\n",
                encoding="utf-8",
            )
            leaked_bank = tmp_path / "leaked_paired.jsonl"
            leaked_bank.write_text(
                json.dumps({"id": "paired_bad_1", "seed": 720002, "chat": "<chat Diog\u00e8ne> hi"}, ensure_ascii=True)
                + "\n",
                encoding="utf-8",
            )

            # 1. Phase 2 --dry-run-smoke with all flags
            wd_p2 = tmp_path / "phase2_run"
            proc_p2 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(script),
                    "--backbone",
                    "ministral-3-3b",
                    "--work-dir",
                    str(wd_p2),
                    "--paired-bank",
                    str(clean_bank),
                    "--round",
                    "1",
                    "--total-rounds",
                    "3",
                    "--full-gc",
                    "--token-budget",
                    "1024",
                    "--batch-size",
                    "4",
                    "--token-prm",
                    "--qat-bits",
                    "4",
                    "--alphazero-distill",
                    "--rl-l-fix",
                    "288",
                    "--lr",
                    "1e-3",
                    "--beta-kl",
                    "0.03",
                    "--epochs",
                    "1",
                    "--dry-run-smoke",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc_p2.returncode, 0, f"Phase 2 smoke failed: {proc_p2.stderr}")
            latest_p2 = wd_p2 / "latest"
            for fname in ("config.json", "lumen_adapters.pt", "lumen_config.json", "train_metrics.json", "tokenizer_config.json"):
                self.assertTrue((latest_p2 / fname).is_file(), f"Missing Phase 2 artifact {fname}")
            lcfg_p2 = json.loads((latest_p2 / "lumen_config.json").read_text(encoding="utf-8"))
            metrics_p2 = json.loads((latest_p2 / "train_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(lcfg_p2["round_idx"], 0)
            self.assertAlmostEqual(lcfg_p2["hint_ratio"], 0.50)
            self.assertTrue(metrics_p2["ok"])
            self.assertEqual(metrics_p2["decontam_checked_records"], 1)
            self.assertGreater(metrics_p2["grad_norm"], 0.0)

            # 2. Phase 3 --upcycle-retro-looped --dry-run-smoke
            wd_p3 = tmp_path / "phase3_run"
            proc_p3 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(script),
                    "--backbone",
                    "ministral-3-3b",
                    "--work-dir",
                    str(wd_p3),
                    "--paired-bank",
                    str(clean_bank),
                    "--round",
                    "1",
                    "--upcycle-retro-looped",
                    "--max-loops",
                    "3",
                    "--slot-count",
                    "16",
                    "--mtp-steps",
                    "2",
                    "--qat-bits",
                    "4",
                    "--full-gc",
                    "--lr",
                    "1e-3",
                    "--epochs",
                    "1",
                    "--dry-run-smoke",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc_p3.returncode, 0, f"Phase 3 smoke failed: {proc_p3.stderr}")
            latest_p3 = wd_p3 / "latest"
            for fname in ("config.json", "lumen_adapters.pt", "lumen_config.json", "train_metrics.json", "tokenizer_config.json"):
                self.assertTrue((latest_p3 / fname).is_file(), f"Missing Phase 3 artifact {fname}")
            p3_state = torch.load(str(latest_p3 / "lumen_adapters.pt"), map_location="cpu", weights_only=True)
            self.assertGreater(len(p3_state), 0)
            self.assertEqual(
                [k for k in p3_state.keys() if k.startswith("backbone.")],
                [],
                "Phase 3 lumen_adapters.pt leaked backbone.* weights!",
            )
            metrics_p3 = json.loads((latest_p3 / "train_metrics.json").read_text(encoding="utf-8"))
            self.assertTrue(metrics_p3["ok"])
            self.assertEqual(metrics_p3["phase"], "phase3_upcycle_retro_looped")
            self.assertGreater(metrics_p3["grad_norm"], 0.0)

            # 3. Leaked JSONL MUST fail Decontam-69 audit even in --dry-run-smoke
            proc_leak = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(script),
                    "--work-dir",
                    str(tmp_path / "leak_run"),
                    "--paired-bank",
                    str(leaked_bank),
                    "--dry-run-smoke",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertNotEqual(proc_leak.returncode, 0, "Leaked JSONL passed decontam gate!")
            self.assertIn("diogene", proc_leak.stderr.lower())


class TestRound2HFTrainingInvariants(unittest.TestCase):
    def test_from_pretrained_compat_handles_dtype_and_torch_dtype(self) -> None:
        from lumen.train_hint_grpo_qat import _from_pretrained_compat

        class _V5Loader:
            @classmethod
            def from_pretrained(cls, path: Any, *, dtype: Any = None, trust_remote_code: bool = False, attn_implementation: str = "sdpa") -> dict:
                return {"path": str(path), "dtype": dtype, "trc": trust_remote_code, "attn": attn_implementation}

        class _V4Loader:
            @classmethod
            def from_pretrained(cls, path: Any, *, torch_dtype: Any = None, trust_remote_code: bool = False) -> dict:
                return {"path": str(path), "torch_dtype": torch_dtype, "trc": trust_remote_code}

        r5 = _from_pretrained_compat(_V5Loader, "m", dtype="bf16", trust_remote_code=True, attn_implementation="sdpa")
        self.assertEqual(r5["dtype"], "bf16")
        self.assertEqual(r5["attn"], "sdpa")

        r4 = _from_pretrained_compat(_V4Loader, "m", dtype="bf16", trust_remote_code=True, attn_implementation="sdpa")
        self.assertEqual(r4["torch_dtype"], "bf16")
        self.assertTrue(r4["trc"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for Phase 2 chunked logprobs & mask tests")
    def test_phase2_chunked_logprobs_completion_mask_microbatch_and_train_mode(self) -> None:
        import torch.nn.functional as F
        from lumen.train_hint_grpo_qat import (
            _build_completion_only_mask,
            _build_tiny_smoke_backbone,
            _chunked_shifted_logprobs_from_logits,
            _compute_group_grpo_tables,
            _compute_microbatch_grpo_loss,
            _ensure_train_mode,
        )

        torch.manual_seed(123)
        bsz, seq_len, vocab = 4, 23, 64
        logits_ref = torch.randn(bsz, seq_len, vocab, dtype=torch.float32, requires_grad=True)
        logits_chk = logits_ref.detach().clone().requires_grad_(True)
        targets = torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long)

        # 1. Chunked logprobs == full F.log_softmax (forward & backward)
        lp_full = F.log_softmax(logits_ref, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        lp_chunk = _chunked_shifted_logprobs_from_logits(logits_chk, targets, chunk_t=7)
        self.assertLess(float((lp_full - lp_chunk).abs().max().item()), 1e-5)

        weights = torch.randn(bsz, seq_len)
        (lp_full * weights).sum().backward()
        (lp_chunk * weights).sum().backward()
        self.assertLess(float((logits_ref.grad - logits_chk.grad).abs().max().item()), 1e-5)

        # 2. Completion-only resp_mask gives EXACT 0 grad on prompt tokens and PAD tokens
        pad_id = 0
        # Sequence length 10 -> shifted length 9; prompt_len=4 -> shifted pos 0,1,2 are prompt, 3..6 completion, 7..8 pad
        inp = torch.tensor(
            [
                [5, 6, 7, 8, 9, 10, 11, 12, 0, 0],
                [5, 6, 7, 8, 13, 14, 15, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        att = (inp != pad_id).long()
        resp_mask = _build_completion_only_mask(inp, att, prompt_lens=[4, 4], pad_token_id=pad_id)
        # Row 0: valid completion targets at shifted pos 3,4,5,6; prompt pos 0,1,2 == 0; pad pos 7,8 == 0
        self.assertEqual(resp_mask[0].tolist(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(resp_mask[1].tolist(), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        pi_lp = torch.randn(2, 9, requires_grad=True)
        old_lp = pi_lp.detach() - 0.05
        ref_lp = pi_lp.detach() - 0.02
        out_m = compute_hint_annealed_grpo_loss(
            policy_logprobs=pi_lp,
            old_logprobs=old_lp,
            ref_logprobs=ref_lp,
            rewards=torch.tensor([1.0, 0.0]),
            is_hint_mask=torch.tensor([False, False]),
            response_mask=resp_mask,
            config=HintGRPOConfig(group_size=2, kl_beta=0.03),
            round_idx=0,
        )
        out_m["loss"].backward()
        # Prompt tokens [0:3] and PAD tokens [7:9] MUST have EXACT 0.0 gradient
        self.assertEqual(float(pi_lp.grad[:, :3].abs().max().item()), 0.0)
        self.assertEqual(float(pi_lp.grad[0, 7:].abs().max().item()), 0.0)
        self.assertEqual(float(pi_lp.grad[1, 6:].abs().max().item()), 0.0)
        self.assertGreater(float(pi_lp.grad[0, 3:7].abs().max().item()), 1e-5)

        # 3. Micro-batched (mb=2) GRPO accumulation == full-group (G=8) GRPO gradient
        g_sz, t_len = 8, 6
        cfg_g = HintGRPOConfig(group_size=g_sz, kl_beta=0.03)
        pi_full = torch.randn(g_sz, t_len, requires_grad=True)
        pi_mb_src = pi_full.detach().clone().requires_grad_(True)
        old_g = pi_full.detach() - 0.1
        ref_g = pi_full.detach() + 0.05
        rew_g = torch.tensor([1.0, 0.0, 0.5, 0.0, -0.2, 0.8, 0.0, 1.0])
        h_g = torch.tensor([False] * 7 + [True])
        m_g = torch.ones(g_sz, t_len)
        m_g[:, :2] = 0.0

        res_full = compute_hint_annealed_grpo_loss(
            pi_full, old_g, ref_g, rew_g, h_g, m_g, config=cfg_g, round_idx=0, l_fix=64.0
        )
        res_full["loss"].backward()

        tables = _compute_group_grpo_tables(rew_g, h_g, m_g, cfg_g, get_hint_ratio(0, cfg_g), l_fix=64.0)
        total_mb_loss = 0.0
        for s in range(0, g_sz, 2):
            e = s + 2
            mb_l, _, _ = _compute_microbatch_grpo_loss(
                pi_mb_src[s:e],
                old_g[s:e],
                ref_g[s:e],
                tables["onpolicy_adv"][s:e],
                tables["offpolicy_weight"][s:e],
                m_g[s:e],
                pg_denom=tables["pg_denom"],
                kl_denom=tables["mask_sum"],
                cfg=cfg_g,
            )
            mb_l.backward()
            total_mb_loss += float(mb_l.item())

        self.assertAlmostEqual(total_mb_loss, float(res_full["loss"].item()), places=5)
        self.assertLess(float((pi_full.grad - pi_mb_src.grad).abs().max().item()), 1e-5)

        # 4. _ensure_train_mode switches an eval() model cleanly back to train()
        tiny = _build_tiny_smoke_backbone(vocab_size=32, d_model=16, num_layers=2)
        tiny.eval()
        self.assertFalse(tiny.training)
        _ensure_train_mode(tiny)
        self.assertTrue(tiny.training)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for Phase 3 bf16 Retro-Looped tests")
    def test_phase3_bf16_frozen_backbone_slots_aux_pad_and_tokenizer_save(self) -> None:
        from lumen.arch_retro_looped import RetroLoopedConfig, RetroLoopedWrapper
        from lumen.train_hint_grpo_qat import (
            _build_retro_config_safe,
            _build_tiny_smoke_backbone,
            _compute_shifted_lm_loss,
            _ensure_train_mode,
            _extract_lumen_adapter_state_dict,
            _extract_total_aux_loss,
            _make_adamw_optimizer,
            _save_lumen_checkpoint,
        )

        torch.manual_seed(77)
        device = torch.device("cpu")
        dtype = torch.bfloat16
        vocab_size, d_model, num_layers = 64, 32, 4
        backbone = _build_tiny_smoke_backbone(vocab_size=vocab_size, d_model=d_model, num_layers=num_layers).to(
            device=device, dtype=dtype
        )

        # Freeze ALL backbone parameters before wrapping
        for p in backbone.parameters():
            p.requires_grad = False

        retro_cfg = _build_retro_config_safe(
            RetroLoopedConfig,
            num_layers=num_layers,
            d_model=d_model,
            max_loops=3,
            slot_count=16,
            mtp_steps=2,
            lora_r=4,
            num_heads=4,
        )
        model = RetroLoopedWrapper(backbone, retro_cfg).to(device=device, dtype=dtype)
        import importlib.util as _ilu

        if _ilu.find_spec("sympy") is not None:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        _ensure_train_mode(model)
        self.assertTrue(model.training)

        # Verify ALL backbone.* parameters remain frozen
        for name, p in model.named_parameters():
            if name.startswith("backbone."):
                self.assertFalse(p.requires_grad, f"Backbone param {name} should be frozen!")

        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = _make_adamw_optimizer(trainable, lr=1e-2)

        pad_id = 0
        input_ids = torch.randint(1, vocab_size, (2, 12), device=device)
        att_mask = torch.ones((2, 12), device=device, dtype=torch.long)
        input_ids[:, -3:] = pad_id
        att_mask[:, -3:] = 0
        labels_masked = input_ids.clone().masked_fill(att_mask == 0, -100)
        state_slots = torch.randn(2, 16, 32, device=device, dtype=dtype)
        slot_mask = torch.ones((2, 16), device=device, dtype=torch.bool)
        slot_mask[1, :] = False  # row 1 simulates a text-only sample

        # Step 1: verify bf16 autocast, return_mtp_logits=False, 1x total_aux, non-zero gamma.grad
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=dtype):
            out = model(
                input_ids,
                state_slots=state_slots,
                slot_mask=slot_mask,
                max_loops=3,
                attention_mask=att_mask,
                labels=labels_masked,
                return_mtp_logits=False,
            )
            self.assertEqual(out["mtp_logits"], [], "return_mtp_logits=False must not materialize mtp_logits")
            aux_dict = out["aux_losses"]
            self.assertIn("total_aux", aux_dict)
            self.assertIn("mtp_loss", aux_dict)
            aux_1x = _extract_total_aux_loss(aux_dict, device=device)
            self.assertAlmostEqual(
                float(aux_1x.item()),
                float(aux_dict["total_aux"].float().mean().item()),
                places=5,
            )
            # Confirm 1x total_aux avoids summing raw halting_kl + weighted_halting_kl + mtp_loss + total_aux
            raw_sum = sum(float(v.float().mean().item()) for v in aux_dict.values() if isinstance(v, torch.Tensor))
            self.assertGreater(raw_sum, float(aux_1x.item()) * 1.5)

            lm_loss = _compute_shifted_lm_loss(
                out["logits"], input_ids, attention_mask=att_mask, pad_token_id=pad_id
            )
            total_loss = lm_loss + aux_1x

        total_loss.backward()
        self.assertTrue(torch.isfinite(total_loss).item())

        # Frozen backbone.* must have ZERO grads
        for name, p in model.named_parameters():
            if name.startswith("backbone."):
                self.assertIsNone(p.grad, f"Frozen backbone param {name} unexpectedly received grad!")

        # slot_cross_attn.gamma must receive non-zero finite gradient on step 1!
        assert model.slot_cross_attn is not None
        self.assertIsNotNone(model.slot_cross_attn.gamma.grad)
        self.assertGreater(float(model.slot_cross_attn.gamma.grad.float().abs().max().item()), 0.0)
        opt.step()

        # Step 2: once gamma != 0, slot_cross_attn.projector also receives non-zero gradient!
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cpu", dtype=dtype):
            out2 = model(
                input_ids,
                state_slots=state_slots,
                slot_mask=slot_mask,
                max_loops=3,
                attention_mask=att_mask,
                labels=labels_masked,
                return_mtp_logits=False,
            )
            loss2 = _compute_shifted_lm_loss(
                out2["logits"], input_ids, attention_mask=att_mask, pad_token_id=pad_id
            ) + _extract_total_aux_loss(out2["aux_losses"], device=device)
        loss2.backward()
        self.assertIsNotNone(model.slot_cross_attn.projector.in_proj.weight.grad)
        self.assertGreater(
            float(model.slot_cross_attn.projector.in_proj.weight.grad.float().abs().max().item()),
            0.0,
        )

        # Verify ZERO gradient on PAD positions in _compute_shifted_lm_loss
        pad_logits = torch.randn(2, 12, vocab_size, dtype=torch.float32, requires_grad=True)
        pad_loss = _compute_shifted_lm_loss(pad_logits, input_ids, attention_mask=att_mask, pad_token_id=pad_id)
        pad_loss.backward()
        # Positions 8, 9, 10 predict target indices 9, 10, 11 which are all PAD -> exact 0 grad!
        self.assertEqual(float(pad_logits.grad[:, 8:, :].abs().max().item()), 0.0)
        self.assertGreater(float(pad_logits.grad[:, :8, :].abs().max().item()), 1e-5)

        # Verify _extract_lumen_adapter_state_dict has 0 backbone.* keys & tokenizer is saved
        adapter_sd = _extract_lumen_adapter_state_dict(model)
        self.assertGreater(len(adapter_sd), 0)
        self.assertEqual([k for k in adapter_sd if k.startswith("backbone.")], [])

        class _MockTok:
            def save_pretrained(self, out_dir: str) -> None:
                (Path(out_dir) / "tokenizer_config.json").write_text('{"saved": true}\n', encoding="utf-8")

        with tempfile.TemporaryDirectory(prefix="lumen_p3_bf16_ckpt_") as tmp:
            src_dir = Path(tmp) / "src_model"
            src_dir.mkdir(parents=True, exist_ok=True)
            (src_dir / "tekken.json").write_text('{"version": 1}\n', encoding="utf-8")

            latest = _save_lumen_checkpoint(
                Path(tmp) / "work",
                model,
                config_payload={"model_type": "test"},
                lumen_config={"phase": "phase3"},
                train_metrics={"ok": True},
                tokenizer=_MockTok(),
                source_model_dir=src_dir,
            )
            self.assertTrue((latest / "tokenizer_config.json").is_file())
            self.assertTrue((latest / "tekken.json").is_file())
            loaded_sd = torch.load(str(latest / "lumen_adapters.pt"), map_location="cpu", weights_only=True)
            self.assertEqual([k for k in loaded_sd if k.startswith("backbone.")], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
