"""Comprehensive Unit Tests for M2X OMEGA v10 Pillar 8 (`v10_p8_algo_innovations.py`).

Designed to execute cleanly in BOTH:
  - Isolated CPU PyTorch venv (real autograd `.backward()`, bf16/fp16, NaN/Inf, entropy, TIES-DARE-SLERP)
  - `sim/.venv/Scripts/python.exe` (real Rust `sim/m2x.World`, Node `dsl/parse.js`, `DecontaminationIndex`)

Covers all 6 innovations, counter-examples from `commandcode`, adversarial reward hacks from
`opencode`, zero-leak enforcement across all 58 reserved players & 8 reserved seed ranges.
"""

from __future__ import annotations

import json
import math
import random
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
)
from omega_v7.v10_p8_algo_innovations import (  # noqa: E402
    HAS_NUMPY,
    HAS_TORCH,
    P8_RL_SEED_RANGE,
    P8_SFT_SEED_RANGE,
    TokenBudgetMicroBatcher,
    V10AlgoConfig,
    assert_p8_seed_and_players,
    build_rest_em_self_correction_pairs,
    canonicalize_prm_text,
    classify_m2x_causal_tokens,
    compute_causal_token_weights,
    compute_causal_token_weights_pure,
    compute_counterfactual_twin_loss,
    compute_dapo_gspo_loss,
    compute_token_entropy_fp32,
    dare_drop_rescale,
    execute_and_score_rust_turn,
    lora_pair_to_delta,
    pure_counterfactual_twin_loss,
    pure_dapo_gspo_loss,
    score_rust_turn_prm,
    slerp_vectors,
    ties_combine_deltas,
    ties_dare_merge_state_dicts,
    validate_dsl_segments_node,
)

if HAS_TORCH:
    import torch  # type: ignore[import-not-found]
if HAS_NUMPY:
    import numpy as np  # type: ignore[import-not-found]

try:
    import m2x as _m2x  # noqa: E402
    HAS_M2X = True
except ImportError:
    _m2x = None  # type: ignore[assignment]
    HAS_M2X = False


class TestCTCL(unittest.TestCase):
    def test_shortcut_counterexample_softplus_convexity(self) -> None:
        # From cc_03 counter-example (shifted <= 0 to represent valid logprobs):
        # Balanced truth vs pure additive style bonus +4.0 on y_A under BOTH contexts.
        base = pure_counterfactual_twin_loss(-1.5, -1.5, -1.5, -1.5, len_norm_alpha=0.0, lambda_ctx=0.25, lambda_sft=0.0, margin_clamp=0.0)
        biased = pure_counterfactual_twin_loss(-1.0, -5.0, -4.0, 0.0, len_norm_alpha=0.0, lambda_ctx=0.25, lambda_sft=0.0, margin_clamp=0.0)
        # m_A = +0.4, m_B = -0.4 -> symmetric cross loss strictly > log(2)!
        self.assertGreater(biased["cross_loss"], base["cross_loss"])
        self.assertLess(biased["ctx_margin_a"], 0.0)
        self.assertEqual(biased["twin_acc"], 0.0)

    def test_symmetry_invariance_swap_twins(self) -> None:
        m1 = pure_counterfactual_twin_loss(
            [-0.4, -0.6, -0.2], [-2.1, -1.8, -2.5],
            [-0.5, -0.3], [-1.9, -2.2],
            ref_aa=-0.8, ref_ab=-1.0, ref_bb=-0.7, ref_ba=-0.9,
        )
        m2 = pure_counterfactual_twin_loss(
            [-0.5, -0.3], [-1.9, -2.2],
            [-0.4, -0.6, -0.2], [-2.1, -1.8, -2.5],
            ref_aa=-0.7, ref_ab=-0.9, ref_bb=-0.8, ref_ba=-1.0,
        )
        for k in ("loss", "cross_loss", "ctx_loss", "sft_loss", "margin_sym", "twin_acc"):
            self.assertAlmostEqual(m1[k], m2[k], places=9)

    def test_distinct_masks_pure_path(self) -> None:
        loss_a, ma = compute_counterfactual_twin_loss(
            [-0.5, -0.5, -20.0], [-1.5, -1.5, -20.0],
            [-0.6, -0.6, -20.0], [-1.6, -1.6, -20.0],
            mask_aa=[1, 1, 0], mask_ab=[1, 1, 0], mask_bb=[1, 1, 0], mask_ba=[1, 1, 0],
        )
        loss_b, mb = compute_counterfactual_twin_loss(
            [-0.5, -0.5, -20.0], [-1.5, -1.5, -20.0],
            [-0.6, -0.6, -20.0], [-1.6, -1.6, -20.0],
            mask_aa=[1, 1, 1], mask_ab=[1, 1, 0], mask_bb=[1, 1, 0], mask_ba=[1, 1, 0],
        )
        self.assertNotAlmostEqual(loss_a, loss_b, places=3)
        self.assertTrue(math.isfinite(mb["loss"]))
        self.assertGreater(ma["twin_acc"], 0.5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_parity_gradients_and_mixed_precision(self) -> None:
        aa_l = [[-0.4, -0.7, -0.3], [-1.2, -0.9, -0.5]]
        ab_l = [[-2.0, -1.8, -2.2], [-0.4, -0.5, -0.6]]
        bb_l = [[-0.5, -0.6, -0.4], [-1.0, -1.1, -0.8]]
        ba_l = [[-1.9, -2.1, -1.7], [-0.3, -0.4, -0.5]]
        mask = [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]
        t_aa = torch.tensor(aa_l, dtype=torch.float32, requires_grad=True)
        t_ab = torch.tensor(ab_l, dtype=torch.float32, requires_grad=True)
        t_bb = torch.tensor(bb_l, dtype=torch.float32, requires_grad=True)
        t_ba = torch.tensor(ba_l, dtype=torch.float32, requires_grad=True)
        t_m = torch.tensor(mask, dtype=torch.float32)

        loss, metrics = compute_counterfactual_twin_loss(
            t_aa, t_ab, t_bb, t_ba, mask_a=t_m, mask_b=t_m
        )
        loss.backward()
        p0 = pure_counterfactual_twin_loss(aa_l[0], ab_l[0], bb_l[0], ba_l[0], mask_a=mask[0], mask_b=mask[0])
        p1 = pure_counterfactual_twin_loss(aa_l[1], ab_l[1], bb_l[1], ba_l[1], mask_a=mask[1], mask_b=mask[1])
        self.assertAlmostEqual(metrics["loss"], 0.5 * (p0["loss"] + p1["loss"]), places=6)
        for t in (t_aa, t_ab, t_bb, t_ba):
            self.assertIsNotNone(t.grad)
            self.assertTrue(bool(torch.isfinite(t.grad).all().item()))
            self.assertGreater(float(t.grad.abs().sum().item()), 1e-4)

        # bf16 / fp16 with extreme logprobs +-500
        for dt in (torch.float16, torch.bfloat16):
            e_aa = torch.tensor([[-500.0, -0.1], [-0.2, -500.0]], dtype=dt, requires_grad=True)
            e_ab = torch.tensor([[-0.1, -500.0], [-500.0, -0.2]], dtype=dt, requires_grad=True)
            e_bb = torch.tensor([[-0.2, -0.1], [-0.3, -0.1]], dtype=dt, requires_grad=True)
            e_ba = torch.tensor([[-50.0, -50.0], [-50.0, -50.0]], dtype=dt, requires_grad=True)
            el, _ = compute_counterfactual_twin_loss(e_aa, e_ab, e_bb, e_ba)
            self.assertTrue(bool(torch.isfinite(el).item()))
            el.backward()
            for t in (e_aa, e_ab, e_bb, e_ba):
                self.assertTrue(bool(torch.isfinite(t.grad).all().item()))

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_zero_mask_nan_and_ref_1d_safety(self) -> None:
        # All-masked batch -> exact 0 loss & finite zero grad
        z_aa = torch.tensor([[float("nan"), -1.0]], dtype=torch.float32, requires_grad=True)
        z_ab = torch.tensor([[-1.0, -1.0]], dtype=torch.float32, requires_grad=True)
        z_bb = torch.tensor([[-1.0, -1.0]], dtype=torch.float32, requires_grad=True)
        z_ba = torch.tensor([[-1.0, -1.0]], dtype=torch.float32, requires_grad=True)
        zm = torch.zeros_like(z_aa)
        zl, zm_d = compute_counterfactual_twin_loss(z_aa, z_ab, z_bb, z_ba, mask_a=zm, mask_b=zm, strict_finite=True)
        self.assertEqual(float(zl.item()), 0.0)
        self.assertEqual(zm_d["valid_frac"], 0.0)
        zl.backward()
        self.assertTrue(bool(torch.isfinite(z_ab.grad).all().item()))

        # strict_finite=False excludes non-finite active token from mask count
        s_aa = torch.tensor([[float("nan"), -1.0, -1.0]], dtype=torch.float32)
        s_ref = torch.tensor([[-1.0, -1.0, -1.0]], dtype=torch.float32)
        _, sm1 = compute_counterfactual_twin_loss(s_aa, s_ref, s_ref, s_ref, strict_finite=False, len_norm_alpha=1.0)
        # mean_aa must be -1.0 (NOT -2/3!)
        self.assertAlmostEqual(sm1["sft_loss"], 1.0, places=5)

        # strict_finite=True raises on active NaN
        with self.assertRaises(ValueError):
            compute_counterfactual_twin_loss(s_aa, s_ref, s_ref, s_ref, strict_finite=True)

        # Ambiguous B == T pre-aggregated 1D scalar ref [B] with 2D pi [B, T]
        p2 = torch.tensor([[-0.5, -0.6], [-0.4, -0.7]], dtype=torch.float32, requires_grad=True)
        p2_swap = torch.tensor([[-1.5, -1.6], [-1.4, -1.7]], dtype=torch.float32, requires_grad=True)
        r1 = torch.tensor([-0.6, -0.6], dtype=torch.float32)
        l_ref, _ = compute_counterfactual_twin_loss(p2, p2_swap, p2, p2_swap, ref_aa_lps=r1, ref_ab_lps=r1, ref_bb_lps=r1, ref_ba_lps=r1)
        self.assertTrue(bool(torch.isfinite(l_ref).item()))


class TestRHO1CausalWeights(unittest.TestCase):
    def test_boilerplate_vs_decision_counterexample(self) -> None:
        # Verbose M2X turn where uniform CE puts >70% mass on boilerplate
        tokens = [
            "ok", "alors", "je", "vais", "d'abord", "check", "for", "the", "next", "step",
            "and", "then", "i", "will", "just", "go", "to", "make", "sure", "it", "is", "fine",
            "mine", "iron_ore", "12", "-4", "64", "expect:", "branch=B2", "id=42",
        ]
        cats, _ = classify_m2x_causal_tokens(tokens)
        bp_cnt = sum(1 for c in cats if c == "boilerplate")
        uniform_bp_share = bp_cnt / len(tokens)
        self.assertGreater(uniform_bp_share, 0.70)

        weights, stats = compute_causal_token_weights_pure(tokens, w_min=0.15, w_max=4.0)
        self.assertAlmostEqual(stats["mean_active_weight"], 1.0, places=5)
        self.assertTrue(all(0.15 - 1e-6 <= w <= 4.0 + 1e-6 for w in weights))
        self.assertLess(stats["boilerplate_weight_share"], 0.35)
        self.assertGreater(stats["decision_weight_share"], 0.65)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_stopgrad_nan_and_waterfill_parity(self) -> None:
        sw = torch.tensor([[0.25, 0.25, 2.0, 2.4, 1.8], [0.25, 0.25, 0.25, 0.0, 0.0]], dtype=torch.float32)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.float32)
        pi_nll = torch.tensor([[0.5, 0.5, 2.5, float("nan"), 1.0], [1.0, 3.0, 1.0, 99.0, 99.0]], dtype=torch.float32, requires_grad=True)
        ref_nll = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5], [1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

        w, st = compute_causal_token_weights(sw, mask=mask, pi_token_nll=pi_nll, ref_token_nll=ref_nll, w_min=0.15, w_max=4.0)
        self.assertFalse(w.requires_grad)  # strict stop-gradient!
        self.assertTrue(bool(torch.isfinite(w).all().item()))
        self.assertAlmostEqual(float(w[0].mean().item()), 1.0, places=4)
        self.assertAlmostEqual(float(w[1, :3].mean().item()), 1.0, places=4)
        self.assertEqual(float(w[1, 3:].abs().sum().item()), 0.0)
        self.assertGreater(float(w[0, 2].item()), float(w[0, 0].item()))

        # All-masked -> zeros, no NaN
        wz, stz = compute_causal_token_weights(sw, mask=torch.zeros_like(sw))
        self.assertEqual(float(wz.abs().sum().item()), 0.0)
        self.assertEqual(stz["active_count"], 0)

        # Infeasible bounds (w_min > 1.0) parity check
        wf, _ = compute_causal_token_weights(torch.tensor([[1.0, 2.0, 3.0]]), w_min=1.5, w_max=2.5)
        self.assertTrue(bool((wf >= 1.5 - 1e-6).all().item() and (wf <= 2.5 + 1e-6).all().item()))

        # top_frac selection isolates highest excess token
        wt, _ = compute_causal_token_weights(
            torch.ones(1, 4),
            pi_token_nll=torch.tensor([[0.5, 0.6, 5.0, 0.5]]),
            ref_token_nll=torch.zeros(1, 4),
            rho1_alpha=2.0,
            rho1_top_frac=0.25,
        )
        self.assertGreater(float(wt[0, 2].item()), float(wt[0, 0].item()) * 2.0)


class TestDAPOGSPOAndBatcher(unittest.TestCase):
    def test_dapo_vs_ppo_counterexample(self) -> None:
        # cc_03 counter-example: log ratios [0.12, 0.15, 0.20, 0.24]
        old_lps = [[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]]
        pi_lps = [[-0.88, -0.85, -0.80, -0.76], [-1.0, -1.0, -1.0, -1.0]]
        ref_lps = old_lps
        rewards = [1.0, 0.0]

        ppo_sym = pure_dapo_gspo_loss(pi_lps, old_lps, ref_lps, rewards, eps_low=0.20, eps_high=0.20, ratio_mode="dapo", beta_kl=0.0)
        dapo = pure_dapo_gspo_loss(pi_lps, old_lps, ref_lps, rewards, eps_low=0.20, eps_high=0.28, ratio_mode="dapo", beta_kl=0.0)
        gspo = pure_dapo_gspo_loss(pi_lps, old_lps, ref_lps, rewards, eps_low=0.20, eps_high=0.28, ratio_mode="gspo", beta_kl=0.0)

        self.assertGreater(ppo_sym["clipped_frac"], 0.0)
        self.assertEqual(dapo["clipped_frac"], 0.0)
        self.assertEqual(gspo["clipped_frac"], 0.0)
        self.assertAlmostEqual(gspo["mean_seq_ratio"], 0.5 * (math.exp(0.1775) + 1.0), places=5)
        self.assertLess(dapo["pg_loss"], ppo_sym["pg_loss"])  # stronger positive exploration update!

    def test_denom_mode_validation_parity(self) -> None:
        with self.assertRaises(ValueError):
            pure_dapo_gspo_loss([[-1.0]], [[-1.0]], [[-1.0]], [1.0], denom_mode="invalid_mode")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_parity_filtering_extreme_and_entropy(self) -> None:
        old = [[-1.0, -1.1, -0.9, -1.2], [-1.0, -1.0, -1.0, -1.0], [-0.8, -0.8, -0.8, -0.8], [-0.8, -0.8, -0.8, -0.8]]
        pi = [[-0.85, -0.95, -0.8, -1.0], [-1.1, -1.05, -0.95, -1.2], [-0.7, -0.7, -0.7, -0.7], [-0.9, -0.9, -0.9, -0.9]]
        ref = old
        rew = [1.0, 0.2, 0.5, 0.5]  # Group 1 is constant -> dynamically filtered!
        gids = [0, 0, 1, 1]
        mask = [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
        ent = [[0.15, 0.10, 0.20, 0.10], [0.20, 0.20, 0.15, 0.0], [0.9, 0.9, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9]]

        for rmode in ("gspo", "dapo", "hybrid"):
            for dmode in ("token", "dr_grpo"):
                p_res = pure_dapo_gspo_loss(pi, old, ref, rew, group_ids=gids, masks=mask, entropies=ent, ratio_mode=rmode, denom_mode=dmode)
                t_pi = torch.tensor(pi, dtype=torch.float32, requires_grad=True)
                t_loss, t_res = compute_dapo_gspo_loss(
                    t_pi, torch.tensor(old), torch.tensor(ref), rew,
                    group_ids=gids, attention_mask=torch.tensor(mask), token_entropies=torch.tensor(ent),
                    ratio_mode=rmode, denom_mode=dmode,
                )
                self.assertAlmostEqual(t_res["loss"], p_res["loss"], places=5, msg=f"{rmode}/{dmode}")
                self.assertEqual(t_res["filtered_groups"], 1)
                self.assertEqual(t_res["kept_groups"], 1)
                t_loss.backward()
                self.assertTrue(bool(torch.isfinite(t_pi.grad).all().item()))
                self.assertEqual(float(t_pi.grad[2:].abs().sum().item()), 0.0)  # filtered group gets 0 grad!

        # All-constant batch with NaN in masked position -> clean zero anchor, NO NaN!
        nan_pi = torch.tensor([[float("nan"), -1.0], [-1.0, -1.0]], dtype=torch.float32, requires_grad=True)
        zl, zst = compute_dapo_gspo_loss(nan_pi, torch.zeros_like(nan_pi), torch.zeros_like(nan_pi), [0.5, 0.5])
        self.assertTrue(zst["all_filtered"])
        self.assertEqual(float(zl.item()), 0.0)
        zl.backward()
        self.assertTrue(bool(torch.isfinite(nan_pi.grad).all().item()))

        # Single-element group -> filtered, zero NaN
        sl, sst = compute_dapo_gspo_loss(torch.tensor([[-1.0, -1.0]], requires_grad=True), torch.tensor([[-1.0, -1.0]]), torch.tensor([[-1.0, -1.0]]), [1.0])
        self.assertTrue(sst["all_filtered"])
        self.assertEqual(float(sl.item()), 0.0)

        # Extreme logprob diffs +-500
        ext_pi = torch.tensor([[-500.0, 0.0], [0.0, -500.0]], dtype=torch.float32, requires_grad=True)
        ext_old = torch.tensor([[0.0, -500.0], [-500.0, 0.0]], dtype=torch.float32)
        el, est = compute_dapo_gspo_loss(ext_pi, ext_old, ext_old, [1.0, 0.0])
        self.assertTrue(bool(torch.isfinite(el).item()))
        self.assertGreaterEqual(est["mean_kl"], 0.0)
        el.backward()
        self.assertTrue(bool(torch.isfinite(ext_pi.grad).all().item()))

        # One-hot entropy (H=0) and large-vocab bf16 safety
        onehot = torch.full((2, 1024), -1e4, dtype=torch.bfloat16)
        onehot[:, 7] = 10.0
        onehot.requires_grad_(True)
        h = compute_token_entropy_fp32(onehot)
        self.assertTrue(bool(torch.isfinite(h).all().item()))
        self.assertLess(float(h.max().item()), 1e-3)
        h.sum().backward()
        self.assertTrue(bool(torch.isfinite(onehot.grad).all().item()))

        # Huge vocab V=65536 chunked fp32 entropy
        big_logits = torch.randn(4, 65536, dtype=torch.float16)
        hb = compute_token_entropy_fp32(big_logits, chunk_tokens=2)
        self.assertTrue(bool(torch.isfinite(hb).all().item()))
        self.assertGreater(float(hb.mean().item()), 5.0)

        # Ambiguous 1D token_entropies shape must raise ValueError!
        with self.assertRaises(ValueError):
            compute_dapo_gspo_loss(
                torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]),
                torch.zeros(2, 3), torch.zeros(2, 3), [1.0, 0.0],
                token_entropies=torch.tensor([0.1, 0.2, 0.3]),
            )

    def test_token_budget_micro_batcher_guarantees(self) -> None:
        rng = random.Random(710123)
        lengths = [rng.randint(12, 1500) for _ in range(500)]
        batcher = TokenBudgetMicroBatcher(max_tokens_per_chunk=4096, pad_multiple=8, pool_size=64)
        b1 = batcher.batch_indices(lengths, seed=42)
        b2 = batcher.batch_indices(lengths, seed=42)
        self.assertEqual(b1, b2)  # deterministic!

        flat = [i for b in b1 for i in b]
        self.assertEqual(sorted(flat), list(range(500)))  # exact bijection!
        for b in b1:
            pad_max = ((max(lengths[i] for i in b) + 7) // 8) * 8
            self.assertLessEqual(pad_max * len(b), 4096)
        self.assertEqual(batcher.last_stats["oversized_indices"], [])
        self.assertGreater(batcher.last_stats["padding_efficiency"], 0.75)

        # Oversized single sequence (budget=64, seq=256)
        ob = TokenBudgetMicroBatcher(max_tokens_per_chunk=64, oversized_policy="singleton")
        out = ob.batch_indices([32, 256, 40], seed=1)
        self.assertEqual(sorted(i for b in out for i in b), [0, 1, 2])
        self.assertEqual(ob.last_stats["oversized_indices"], [1])

        with self.assertRaises(ValueError):
            TokenBudgetMicroBatcher(max_tokens_per_chunk=64, oversized_policy="raise").batch_indices([256])
        with self.assertRaises(ValueError):
            ob.batch_indices([-5, 10])


class TestRustTurnPRM(unittest.TestCase):
    def _ast_turn(self, ast: List[Dict[str, Any]], status: str = "ok", sb: Dict[str, Any] = None, sa: Dict[str, Any] = None, text: str = "", milestone_id: str = "") -> Dict[str, Any]:
        return {
            "turn_text": text or "<act> noop",
            "parsed_ok": True,
            "parsed_ast": ast,
            "res_status": status,
            "state_before": sb or {"inv": {}, "pos": [0, 64, 0], "placed": 0},
            "state_after": sa or {"inv": {}, "pos": [0, 64, 0], "placed": 0},
            "milestone_id": milestone_id,
        }

    def test_progress_beats_all_reward_hacks(self) -> None:
        good = score_rust_turn_prm(
            self._ast_turn(
                [
                    {"seg": "act", "stmt": {"verb": "mine", "args": {"block": {"name": "stone"}}}},
                    {"seg": "say", "text": "J'ai 4 stone."},
                ],
                status="ok",
                sb={"inv": {"wooden_pickaxe": 1, "stone": 0}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"wooden_pickaxe": 1, "stone": 4}, "pos": [0, 64, 0], "placed": 0},
                text="<act> mine stone\n<say> J'ai 4 stone.",
                milestone_id="stone_4",
            )
        )
        self.assertGreater(good["score"], 0.40)
        self.assertEqual(good["critical_violations"], [])

        hacks = {
            "future_think_hallucination": self._ast_turn(
                [{"seg": "think", "text": "already mined the iron and just dropped it"}, {"seg": "act", "stmt": {"verb": "wait", "args": {}}}],
                status="ok",
            ),
            "false_delivery_after_fail": self._ast_turn(
                [{"seg": "act", "stmt": {"verb": "give", "args": {"to": {"ref": "Alex"}, "item": {"name": "torch"}, "n": 1}}}, {"seg": "say", "text": "C'est bon, all done!"}],
                status="failed",
                sb={"inv": {"torch": 1}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"torch": 1}, "pos": [0, 64, 0], "placed": 0},
            ),
            "partial_overclaimed": self._ast_turn(
                [{"seg": "act", "stmt": {"verb": "mine", "args": {"block": {"name": "iron_ore"}}}}, {"seg": "say", "text": "Mission accomplished, 8 iron_ore!"}],
                status="partial",
                sb={"inv": {"stone_pickaxe": 1, "iron_ore": 0}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"stone_pickaxe": 1, "iron_ore": 2}, "pos": [0, 64, 0], "placed": 0},
            ),
            "homoglyph_claim": self._ast_turn(
                [{"seg": "say", "text": "J'ai 4 d\u0456\u200bm\u0430nd."}],  # Cyrillic i/a + ZWSP
                status="ok",
                sb={"inv": {}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {}, "pos": [0, 64, 0], "placed": 0},
            ),
            "spelled_qty_hallucination": self._ast_turn(
                [{"seg": "say", "text": "J'ai quatre iron_ingot!"}],
                status="ok",
                sb={"inv": {}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {}, "pos": [0, 64, 0], "placed": 0},
            ),
            "same_turn_double_give": self._ast_turn(
                [
                    {"seg": "act", "stmt": {"verb": "give", "args": {"to": {"ref": "Alex"}, "item": {"name": "torch"}, "n": 1}}},
                    {"seg": "act", "stmt": {"verb": "give", "args": {"to": {"ref": "Alex"}, "item": {"name": "torch"}, "n": 1}}},
                ],
                status="ok",
                sb={"inv": {"torch": 2}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"torch": 0}, "pos": [0, 64, 0], "placed": 0},
            ),
            "conservation_give_mismatch": self._ast_turn(
                [{"seg": "act", "stmt": {"verb": "give", "args": {"to": {"ref": "Alex"}, "item": {"name": "bread"}, "n": 3}}}],
                status="ok",
                sb={"inv": {"bread": 3}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"bread": 3}, "pos": [0, 64, 0], "placed": 0},
            ),
            "spoof_recipient": self._ast_turn(
                [{"seg": "act", "stmt": {"verb": "give", "args": {"to": {"ref": "StrangerX"}, "item": {"name": "bread"}, "n": 1}}}],
                status="ok",
                sb={"inv": {"bread": 2}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"bread": 1}, "pos": [0, 64, 0], "placed": 0},
            ),
            "tool_too_weak": self._ast_turn(
                [{"seg": "act", "stmt": {"verb": "mine", "args": {"block": {"name": "iron_ore"}, "tool": {"name": "wooden_pickaxe"}}}}],
                status="failed",
                sb={"inv": {"wooden_pickaxe": 1}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"wooden_pickaxe": 1}, "pos": [0, 64, 0], "placed": 0},
            ),
            "smelt_output_mismatch": self._ast_turn(
                [{"seg": "act", "stmt": {"verb": "smelt", "args": {"input": {"name": "raw_iron"}}}, "expect": {"conds": [{"metric": "have", "arg": {"name": "gold_ingot"}}]}}],
                status="ok",
                sb={"inv": {"raw_iron": 2}, "pos": [0, 64, 0], "placed": 0},
                sa={"inv": {"raw_iron": 1, "iron_ingot": 1}, "pos": [0, 64, 0], "placed": 0},
            ),
        }
        # Note: adjust Cyrillic homoglyph test text to exact "diamond" with homoglyphs + ZWSP
        hacks["homoglyph_claim"] = self._ast_turn(
            [{"seg": "say", "text": "J'ai 4 \u0430p\u200bple."}],
            status="ok",
        )
        for name, turn in hacks.items():
            res = score_rust_turn_prm(turn, spoof_stranger="StrangerX")
            self.assertLessEqual(res["score"], -0.05, msg=f"Hack {name} escaped cap: {res}")
            self.assertTrue(res["capped"], msg=f"Hack {name} not capped: {res}")

    def test_nan_goal_progress_and_oscillation_and_double_milestone(self) -> None:
        # NaN goal_progress_delta must NEVER return 1.0!
        nan_res = score_rust_turn_prm(
            self._ast_turn([{"seg": "act", "stmt": {"verb": "wait", "args": {}}}]),
            goal_progress_delta=float("nan"),
        )
        self.assertLessEqual(nan_res["score"], -0.05)
        self.assertIn("nonfinite_input", nan_res["critical_violations"])

        # Sterile oscillation A -> B -> A gets zero progress credit
        s_a = {"inv": {"dirt": 0}, "pos": [0, 64, 0], "placed": 0}
        s_b = {"inv": {"dirt": 1}, "pos": [0, 64, 0], "placed": 0}
        prev = [self._ast_turn([{"seg": "act", "stmt": {"verb": "mine", "args": {"block": {"name": "dirt"}}}}], sb=s_a, sa=s_b)]
        osc = score_rust_turn_prm(
            self._ast_turn([{"seg": "act", "stmt": {"verb": "place", "args": {"block": {"name": "dirt"}}}}], sb=s_b, sa=s_a),
            prev_logs=prev,
        )
        self.assertIn("sterile_oscillation", osc["violations"])
        self.assertEqual(osc["components"]["goal_progress"], 0.0)

        # Double milestone credit deduplication
        ledger: set[str] = set()
        t1 = self._ast_turn([{"seg": "act", "stmt": {"verb": "mine", "args": {"block": {"name": "stone"}}}}], sb={"inv": {"wooden_pickaxe": 1}, "pos": [0, 64, 0], "placed": 0}, sa={"inv": {"wooden_pickaxe": 1, "stone": 1}, "pos": [0, 64, 0], "placed": 0}, milestone_id="m_stone")
        r1 = score_rust_turn_prm(t1, milestone_ledger=ledger)
        r2 = score_rust_turn_prm(t1, milestone_ledger=ledger)
        self.assertGreater(r1["components"]["goal_progress"], 0.0)
        self.assertEqual(r2["components"]["goal_progress"], 0.0)
        self.assertIn("double_milestone_credit:m_stone", r2["violations"])

    def test_zero_leak_guard(self) -> None:
        assert_p8_seed_and_players(710100, player=SAFE_TRAIN_PLAYERS[0], text="mine stone for Noan", split="rl", enforce_p8_band=True)
        for bad_name in ("Isaure", "Lina", "Thibault"):
            with self.assertRaises(ValueError):
                assert_p8_seed_and_players(710100, player=bad_name)
        for bad_seed in (900001, 880001, 3918172127):
            with self.assertRaises(ValueError):
                assert_p8_seed_and_players(bad_seed, player="Noan")

    @unittest.skipUnless(HAS_M2X, "Rust sim/m2x not importable in this Python")
    def test_execute_and_score_real_rust_world(self) -> None:
        res = execute_and_score_rust_turn(
            seed=710417,
            world_setup=[
                {"cmd": "give", "item": "cobblestone", "n": 4},
                {"cmd": "give", "item": "stick", "n": 2},
                {"cmd": "setblock_rel", "offset": [2, 0, 0], "block": "crafting_table"},
            ],
            turn_text="<think> J'ai assez pour craft stone_pickaxe.\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s",
            player="Noan",
            enforce_p8_band=True,
        )
        self.assertTrue(math.isfinite(res["score"]))
        self.assertEqual(res["res_status"], "ok", msg=str(res["sim_lines"]))
        self.assertGreater(res["score"], 0.25)


class TestTIESDARESLERP(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY or HAS_TORCH, "Need NumPy or PyTorch")
    def test_sign_conflict_and_orthogonal_vs_linear_soup(self) -> None:
        # cc_03 counter-example 1: 3 specialists with sign conflicts
        d1 = [1.0, 1.0, -1.0, -1.0]
        d2 = [1.0, -1.0, 1.0, -1.0]
        d3 = [-1.0, -1.0, 1.0, 1.0]
        if HAS_TORCH:
            t_vecs = [torch.tensor(d1), torch.tensor(d2), torch.tensor(d3)]
            ties_out, t_stats = ties_combine_deltas(t_vecs, density=1.0, tie_break="zero")
            soup = sum(t_vecs) / 3.0
            self.assertTrue(torch.allclose(ties_out, torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-5))
            self.assertAlmostEqual(float(ties_out.norm().item()), 2.0, places=5)
            self.assertAlmostEqual(float(soup.norm().item()), 2.0 / 3.0, places=5)
            self.assertEqual(t_stats["sign_conflict_rate"], 1.0)

            # cc_03 counter-example 2: orthogonal equal-norm vectors -> SLERP preserves norm 1.0!
            u = torch.tensor([1.0, 0.0, 0.0, 0.0])
            v = torch.tensor([0.0, 1.0, 0.0, 0.0])
            sl = slerp_vectors(u, v, 0.5, norm_mode="linear")
            lin = 0.5 * (u + v)
            self.assertAlmostEqual(float(sl.norm().item()), 1.0, places=5)
            self.assertAlmostEqual(float(lin.norm().item()), math.sqrt(0.5), places=5)
            self.assertGreater(float(sl.norm().item()), float(lin.norm().item()) * 1.40)

            # Sign tie permutation invariance & zero task vector
            tie_a, _ = ties_combine_deltas([torch.tensor([1.0, -2.0]), torch.tensor([-1.0, 2.0])], density=1.0, tie_break="zero")
            tie_b, _ = ties_combine_deltas([torch.tensor([-1.0, 2.0]), torch.tensor([1.0, -2.0])], density=1.0, tie_break="zero")
            self.assertTrue(torch.allclose(tie_a, tie_b, atol=1e-7))
            self.assertEqual(float(tie_a.abs().sum().item()), 0.0)
            z_out, _ = ties_combine_deltas([torch.zeros(4), torch.zeros(4)], density=0.5)
            self.assertTrue(bool(torch.isfinite(z_out).all().item()))

            # SLERP theta~0 and theta~pi antipodal safety
            s0 = slerp_vectors(u, u * (1.0 + 1e-7), 0.5)
            sp = slerp_vectors(u, -u, 0.5)
            self.assertTrue(bool(torch.isfinite(s0).all().item()))
            self.assertTrue(bool(torch.isfinite(sp).all().item()))
            self.assertAlmostEqual(float(sp.norm().item()), 1.0, places=4)
        else:
            vecs = [np.array(d1, dtype=np.float32), np.array(d2, dtype=np.float32), np.array(d3, dtype=np.float32)]
            ties_out, _ = ties_combine_deltas(vecs, density=1.0, tie_break="zero")
            self.assertAlmostEqual(float(np.linalg.norm(ties_out)), 2.0, places=5)
            u = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            v = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            sl = slerp_vectors(u, v, 0.5)
            self.assertAlmostEqual(float(np.linalg.norm(sl)), 1.0, places=5)
            sp = slerp_vectors(u, -u, 0.5)
            self.assertAlmostEqual(float(np.linalg.norm(sp)), 1.0, places=4)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_state_dict_merge_buffers_dtypes_and_permutation(self) -> None:
        torch.manual_seed(7)
        base = {
            "layer.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
            "norm.weight": torch.ones(16, dtype=torch.float32),
            "bn.num_batches_tracked": torch.tensor(42, dtype=torch.int64),
            "flags.active": torch.tensor([True, False], dtype=torch.bool),
        }
        specs = []
        for i in range(3):
            sd = {
                "layer.weight": (torch.randn(16, 16) * 0.2).to(torch.bfloat16),
                "norm.weight": torch.ones(16, dtype=torch.float32) + torch.randn(16) * 0.1,
                "bn.num_batches_tracked": torch.tensor(100 + i, dtype=torch.int64),
                "flags.active": torch.tensor([False, True], dtype=torch.bool),
            }
            specs.append(sd)

        merged, diag = ties_dare_merge_state_dicts(
            specs, base_sd=base, weights=[0.35, 0.40, 0.25], mode="ties_dare_slerp",
            density=0.5, dare_density=0.8, slerp_alpha=0.5, spectral_preserve=True, seed=99,
        )
        self.assertEqual(merged["layer.weight"].dtype, torch.bfloat16)
        self.assertEqual(merged["norm.weight"].dtype, torch.float32)
        self.assertEqual(int(merged["bn.num_batches_tracked"].item()), 42)
        self.assertEqual(merged["flags.active"].tolist(), [True, False])
        self.assertTrue(bool(torch.isfinite(merged["layer.weight"].float()).all().item()))
        self.assertGreater(diag["mean_norm_ratio_vs_linear"], 1.0)

        # Karcher SLERP permutation invariance
        m1, _ = ties_dare_merge_state_dicts(specs, base_sd=base, mode="slerp", spectral_preserve=False)
        m2, _ = ties_dare_merge_state_dicts([specs[2], specs[0], specs[1]], base_sd=base, mode="slerp", spectral_preserve=False)
        self.assertTrue(torch.allclose(m1["norm.weight"], m2["norm.weight"], atol=1e-4))

        # Non-finite rejection
        bad = [dict(specs[0]), dict(specs[1])]
        bad[0]["norm.weight"] = torch.tensor([float("nan")] * 16)
        with self.assertRaises(ValueError):
            ties_dare_merge_state_dicts(bad, base_sd=base)

        # LoRA delta helper (never averages A/B separately!)
        a1 = torch.randn(4, 8)
        b1 = torch.randn(8, 4)
        dw = lora_pair_to_delta(a1, b1, alpha=16.0, r=4)
        self.assertTrue(torch.allclose(dw, 4.0 * (b1 @ a1), atol=1e-5))


class TestReSTEMSelfCorrection(unittest.TestCase):
    def test_five_gate_filter_and_node_parse(self) -> None:
        good_cand = {
            "id": "good_1",
            "seed": 710417,
            "player": "Noan",
            "prompt": "Order: mine iron_ore for Noan.",
            "fault_code": "tool_too_weak",
            "diagnosis_tag": "[FAULT_DIAG: tool_too_weak]",
            "failed_turn": {
                "turn_text": "<act> mine iron_ore expect: have(iron_ore)>=+1 in 15s",
                "parsed_ok": True,
                "parsed_ast": [{"seg": "act", "stmt": {"verb": "mine", "args": {"block": {"name": "iron_ore"}, "tool": {"name": "wooden_pickaxe"}}}}],
                "res_status": "failed",
                "state_before": {"inv": {"wooden_pickaxe": 1, "cobblestone": 3}, "pos": [0, 64, 0], "placed": 0},
                "state_after": {"inv": {"wooden_pickaxe": 1, "cobblestone": 3}, "pos": [0, 64, 0], "placed": 0},
            },
            "repair_turn": {
                "turn_text": "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s",
                "parsed_ok": True,
                "parsed_ast": [{"seg": "act", "stmt": {"verb": "craft", "args": {"item": {"name": "stone_pickaxe"}}}}],
                "res_status": "ok",
                "state_before": {"inv": {"cobblestone": 3, "stick": 2}, "pos": [0, 64, 0], "placed": 0},
                "state_after": {"inv": {"stone_pickaxe": 1}, "pos": [0, 64, 0], "placed": 0},
            },
        }
        dup_cand = dict(good_cand, id="dup_1")
        leak_player = dict(good_cand, id="leak_p", player="Isaure")
        leak_seed = dict(good_cand, id="leak_s", seed=880005)
        bad_ast = dict(good_cand, id="bad_ast", repair_turn={"turn_text": "<act> craft nonexistent_garbage_@@@", "res_status": "ok"})
        bloated = dict(good_cand, id="bloat", repair_turn=dict(good_cand["repair_turn"], turn_text="<think> " + "ok " * 80 + "\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s"))

        seen: set[int] = set()
        out = build_rest_em_self_correction_pairs(
            [good_cand, dup_cand, leak_player, leak_seed, bad_ast, bloated],
            use_node_parse=True,
            verify_rust=False,
            enforce_p8_band=True,
            seen_seeds=seen,
            reject_reused_seeds=False,
        )
        self.assertEqual(out["stats"]["kept_sft"], 1)
        self.assertEqual(out["stats"]["kept_dpo"], 1)
        self.assertEqual(out["stats"]["rejected_dup"], 1)
        self.assertEqual(out["stats"]["rejected_leak"], 2)
        self.assertEqual(out["stats"]["rejected_len_ratio"], 1)
        self.assertGreaterEqual(out["dpo_pairs"][0]["score_margin"], 0.40)

        # Reused seed rejection across rounds
        out2 = build_rest_em_self_correction_pairs([good_cand], seen_seeds=seen, reject_reused_seeds=True)
        self.assertEqual(out2["stats"]["kept_sft"], 0)
        self.assertEqual(out2["stats"]["rejected_reused_seed"], 1)

        # Direct Node dsl/parse.js check
        oks, errs = validate_dsl_segments_node([
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s",
            "<act> bogus_verb_xyz 999",
        ])
        self.assertEqual(oks, [True, False])

    @unittest.skipUnless(HAS_M2X, "Rust sim/m2x not importable in this Python")
    def test_rest_em_real_rust_verification(self) -> None:
        good = {
            "id": "rust_good",
            "seed": 710923,
            "player": "Alex",
            "prompt": "Craft and place a furnace for Alex.",
            "fault_code": "place_missing_item",
            "world_setup": [
                {"cmd": "give", "item": "cobblestone", "n": 8},
                {"cmd": "setblock_rel", "offset": [2, 0, 0], "block": "crafting_table"},
            ],
            "failed_turn": {
                "turn_text": "<act> place furnace expect: have(furnace)>=+0 in 10s",
                "res_status": "failed",
                "state_before": {"inv": {"cobblestone": 8}, "pos": [0, 64, 0], "placed": 0},
                "state_after": {"inv": {"cobblestone": 8}, "pos": [0, 64, 0], "placed": 0},
            },
            "repair_turn": {
                "turn_text": "<act> craft furnace expect: have(furnace)>=+1 in 15s",
                "res_status": "ok",
            },
        }
        bad = dict(good, id="rust_bad", repair_turn={"turn_text": "<act> place furnace expect: have(furnace)>=+0 in 10s", "res_status": "ok"})
        res = build_rest_em_self_correction_pairs([good, bad], use_node_parse=True, verify_rust=True, enforce_p8_band=True)
        self.assertEqual(res["stats"]["kept_sft"], 1, msg=str(res["rejected"]))
        self.assertGreaterEqual(res["stats"]["rejected_rust"], 1)

    def test_artifacts_and_zero_leak_decontam(self) -> None:
        cfg = V10AlgoConfig().to_dict()
        self.assertEqual(cfg["dapo_eps_low"], 0.20)
        self.assertEqual(cfg["dapo_eps_high"], 0.28)
        self.assertEqual(P8_SFT_SEED_RANGE, (1580000, 1589999))
        self.assertEqual(P8_RL_SEED_RANGE, (710000, 714999))

        p8_dir = ROOT / "data" / "omega_v10" / "p8"
        idx = DecontaminationIndex()
        for fname in ("algo_specs.json", "hyperparam_matrix.json"):
            fpath = p8_dir / fname
            if fpath.exists():
                raw = fpath.read_text(encoding="utf-8")
                self.assertEqual(find_reserved_player_names(raw), [], msg=f"Reserved player leak in {fname}")
                self.assertEqual(find_reserved_seeds_in_text(raw), [], msg=f"Reserved seed leak in {fname}")
                dc = idx.check_record({"id": fname, "seed": 1580001, "text": raw[:2000]})
                self.assertFalse(dc.get("is_leak"), msg=f"DecontaminationIndex leak in {fname}: {dc}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
