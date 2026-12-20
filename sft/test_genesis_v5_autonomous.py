"""Unit & integration test suite for M2X GENESIS v5 Autonomous Closed-Loop RL Engine.

Runnable directly on CPU + compiled Rust `m2x_sim` (no GPU required!):
  PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe sft/test_genesis_v5_autonomous.py

Verifies:
  1. Zero-bench-leak assertion rejects 900000..999999, 810000..819999, and all forbidden player names.
  2. Exact verifiable multi-term reward R(tau) ranks:
     clean recovery > clean direct success > partial progress > repeat-fail loop > death/invalid.
  3. On-policy scenario generation + `World.clone()` branching (`G=6`) + DADAgger repair
     ("Teaching Through Failure" with `masked_turn_indices`) + HER hindsight relabeling
     runs cleanly against real compiled `m2x_sim` (`World`) across all 6 families with 0 invalid DSL!
  4. Token-level Dr.GRPO loss & sequential per-rollout `(loss_i / G).backward()` math
     + BOS-preserving RPO-DPO truncation & 20-step EMA margin early-stop at 3.0
     verified on a tiny CPU mock model (finite grads, exact sequential==joint scaling, `<think>` preserved!).
  5. Eval gate promote & auto-rollback logic (`lr *= 0.6`, `anchor_ratio -> 35%`) + atomic Drive sync.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402
from sft import train_genesis_v5_autonomous as v5  # noqa: E402


# =============================================================================
# Helper mock tokenizers & tiny CPU mock LM for test #4
# =============================================================================

class TinyMockTokenizer:
    """Minimal deterministic tokenizer with explicit BOS token (id=1) for CPU unit tests."""

    def __init__(self) -> None:
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self._vocab: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
        self._inv: Dict[int, str] = {0: "<pad>", 1: "<bos>", 2: "<eos>"}

    def _tok_id(self, piece: str) -> int:
        if piece not in self._vocab:
            idx = len(self._vocab)
            self._vocab[piece] = idx
            self._inv[idx] = piece
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [self.bos_token_id] if add_special_tokens else []
        for tok in text.replace("\n", " \n ").split(" "):
            if tok:
                ids.append(self._tok_id(tok))
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self._inv.get(int(i), "?") for i in ids if int(i) != self.bos_token_id)


class PurePythonTinyLinearLM:
    """Exact differentiable tiny linear LM (`logits = W[prev_tok] + b`) in pure Python.

    Provides exact analytical gradients AND finite-difference verification so sequential
    per-rollout `(loss_i / G).backward()` equivalence & Dr.GRPO math are mathematically proven
    even in CPU-only environments without PyTorch installed!
    """

    def __init__(self, vocab_size: int = 32, seed: int = 7) -> None:
        import random

        rng = random.Random(seed)
        self.vocab_size = vocab_size
        # Parameters: logits[t, v] = W[prev_id][v]
        self.W: List[List[float]] = [
            [rng.uniform(-0.3, 0.3) for _ in range(vocab_size)] for _ in range(vocab_size)
        ]
        # Adapter delta DeltaW (enabled/disabled like PEFT disable_adapter)
        self.adapter: List[List[float]] = [
            [rng.uniform(-0.15, 0.15) for _ in range(vocab_size)] for _ in range(vocab_size)
        ]
        self.grad_adapter: List[List[float]] = [
            [0.0 for _ in range(vocab_size)] for _ in range(vocab_size)
        ]

    def zero_grad(self) -> None:
        for i in range(self.vocab_size):
            for j in range(self.vocab_size):
                self.grad_adapter[i][j] = 0.0

    def _softmax_and_lps(self, prev_id: int, use_adapter: bool = True) -> Tuple[List[float], List[float]]:
        base_row = self.W[prev_id]
        if use_adapter:
            logits = [base_row[v] + self.adapter[prev_id][v] for v in range(self.vocab_size)]
        else:
            logits = list(base_row)
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps)
        probs = [e / z for e in exps]
        lps = [math.log(max(p, 1e-30)) for p in probs]
        return probs, lps

    def completion_logprobs(self, ids: Sequence[int], prompt_len: int, use_adapter: bool = True) -> List[float]:
        start = max(0, prompt_len - 1)
        out: List[float] = []
        for pos in range(start, len(ids) - 1):
            prev_id = ids[pos] % self.vocab_size
            tgt_id = ids[pos + 1] % self.vocab_size
            _, lps = self._softmax_and_lps(prev_id, use_adapter=use_adapter)
            out.append(lps[tgt_id])
        return out

    def dr_grpo_rollout_loss_and_backward(
        self,
        ids: Sequence[int],
        prompt_len: int,
        old_lps: Sequence[float],
        ref_lps: Sequence[float],
        advantage: float,
        scale: float = 1.0,
        clip_eps: float = 0.2,
        beta_kl: float = 0.04,
        accumulate_grad: bool = True,
    ) -> Tuple[float, float]:
        """Forward + exact analytical backward of token-level Dr.GRPO loss into `self.grad_adapter`."""
        start = max(0, prompt_len - 1)
        t_comp = (len(ids) - 1) - start
        assert t_comp == len(old_lps) == len(ref_lps) and t_comp > 0

        loss_sum = 0.0
        kl_sum = 0.0
        for idx in range(t_comp):
            pos = start + idx
            prev_id = ids[pos] % self.vocab_size
            tgt_id = ids[pos + 1] % self.vocab_size
            probs, lps = self._softmax_and_lps(prev_id, use_adapter=True)
            pi_t = lps[tgt_id]
            old_t = old_lps[idx]
            ref_t = ref_lps[idx]

            # Clipped PPO term
            raw_lr = pi_t - old_t
            log_ratio = max(-5.0, min(5.0, raw_lr))
            rho = math.exp(log_ratio)
            rho_clip = max(1.0 - clip_eps, min(1.0 + clip_eps, rho))
            s1 = rho * advantage
            s2 = rho_clip * advantage
            surr = min(s1, s2)

            # Analytical d(-surr)/d(pi_t)
            if (-5.0 < raw_lr < 5.0) and (s1 <= s2):
                d_surr_dpi = -rho * advantage
            else:
                d_surr_dpi = 0.0

            # Schulman k3 KL term: exp(clamp(ref - pi, -5, 5)) - (ref - pi) - 1
            raw_dk = ref_t - pi_t
            dk = max(-5.0, min(5.0, raw_dk))
            kl_t = math.exp(dk) - dk - 1.0
            d_kl_dpi = beta_kl * (-(math.exp(dk) - 1.0)) if (-5.0 < raw_dk < 5.0) else 0.0

            loss_sum += -surr + beta_kl * kl_t
            kl_sum += kl_t

            if accumulate_grad:
                d_loss_dpi = scale * (d_surr_dpi + d_kl_dpi) / float(t_comp)
                # d(log_softmax(z)[tgt])/d(z[v]) = 1[v==tgt] - prob[v]
                for v in range(self.vocab_size):
                    d_lp_dz = (1.0 if v == tgt_id else 0.0) - probs[v]
                    self.grad_adapter[prev_id][v] += d_loss_dpi * d_lp_dz

        return loss_sum / float(t_comp), kl_sum / float(t_comp)


# =============================================================================
# 1. Zero-Bench-Leak Tests
# =============================================================================

class TestZeroBenchLeak(unittest.TestCase):
    def test_rejects_forbidden_seed_ranges(self) -> None:
        for bad_seed in (900000, 910001, 950000, 999999, 810000, 815432, 819999):
            with self.assertRaises(ValueError, msg=f"Seed {bad_seed} should be rejected"):
                v5.assert_no_bench_leak(seed=bad_seed)

    def test_rejects_out_of_rl_range_when_enforced(self) -> None:
        for bad_seed in (1, 599999, 800000, 850000):
            with self.assertRaises(ValueError):
                v5.assert_no_bench_leak(seed=bad_seed, enforce_rl_range=True)
        for good_seed in (600000, 654321, 799999):
            v5.assert_no_bench_leak(seed=good_seed, enforce_rl_range=True)

    def test_rejects_all_forbidden_player_names(self) -> None:
        forbidden = [
            "Lina", "Tomy", "Sam", "Kev", "Camille", "Remy",
            "Eva", "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
        ]
        for name in forbidden:
            with self.assertRaises(ValueError, msg=f"Player '{name}' must be rejected"):
                v5.assert_no_bench_leak(player=name)
            with self.assertRaises(ValueError, msg=f"Lowercase '{name.lower()}' must be rejected"):
                v5.assert_no_bench_leak(player=name.lower())
            with self.assertRaises(ValueError, msg=f"Text with '<chat {name}>' must be rejected"):
                v5.assert_no_bench_leak(text=f"<chat {name}> bonjour")
            with self.assertRaises(ValueError, msg=f"Text with '#player.{name}' must be rejected"):
                v5.assert_no_bench_leak(text=f"<act> follow #player.{name} expect: ok in 10s")

    def test_accepts_safe_rl_scenarios(self) -> None:
        scenarios = v5.build_targeted_rl_scenarios(round_idx=1, count=22)
        self.assertEqual(len(scenarios), 22)
        for sc in scenarios:
            self.assertTrue(v5.RL_SEED_MIN <= sc.seed <= v5.RL_SEED_MAX)
            v5.assert_no_bench_leak(
                seed=sc.seed,
                player=sc.player,
                text="\n".join(sc.chat_prompt),
                enforce_rl_range=True,
            )


# =============================================================================
# 2. Exact Verifiable Multi-Term Reward R(tau) Tests
# =============================================================================

class TestVerifiableReward(unittest.TestCase):
    def test_exact_formula_and_ranking(self) -> None:
        r_clean_recovery = v5.compute_v5_reward(
            goal_ok=True, progress=1.0, recover_after_fail=True, stop_clean=True, causal_ok=True,
            n_repeat_fail=0, n_invalid=0, dead=False, over_turns=0.0, verbose=0.0,
        )
        self.assertAlmostEqual(r_clean_recovery.total, 1.65, places=6)

        r_direct_win = v5.compute_v5_reward(
            goal_ok=True, progress=1.0, recover_after_fail=False, stop_clean=True, causal_ok=True,
        )
        self.assertAlmostEqual(r_direct_win.total, 1.45, places=6)

        r_partial = v5.compute_v5_reward(
            goal_ok=False, progress=0.6, recover_after_fail=False, stop_clean=True, causal_ok=False,
        )
        self.assertAlmostEqual(r_partial.total, 0.25, places=6)

        r_repeat_loop = v5.compute_v5_reward(
            goal_ok=False, progress=0.1, recover_after_fail=False, stop_clean=False, causal_ok=False,
            n_repeat_fail=2, n_invalid=0, dead=False, over_turns=0.5, verbose=0.0,
        )
        self.assertAlmostEqual(r_repeat_loop.total, 0.025 - 0.60 - 0.05, places=6)

        r_death_invalid = v5.compute_v5_reward(
            goal_ok=False, progress=0.0, n_repeat_fail=0, n_invalid=2, dead=True,
        )
        self.assertAlmostEqual(r_death_invalid.total, -1.30, places=6)

        # Strict required ranking: clean recovery > partial progress > repeat-fail loop > death/invalid
        self.assertGreater(r_clean_recovery.total, r_direct_win.total)
        self.assertGreater(r_direct_win.total, r_partial.total)
        self.assertGreater(r_partial.total, r_repeat_loop.total)
        self.assertGreater(r_repeat_loop.total, r_death_invalid.total)


# =============================================================================
# 3. Real m2x_sim Integration: Scenarios, World.clone() Branching, DADAgger, HER
# =============================================================================

class MixedPolicyMockGenerator:
    """Deterministic on-policy mock generator against real `m2x_sim` to test branching, DADAgger, and HER."""

    def __init__(self, mode: str = "contrast") -> None:
        self.mode = mode  # "contrast" | "all_fail" | "her_partial"

    def generate(
        self,
        stream: Sequence[str],
        ctx: Dict[str, Any],
        *,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 0,
        max_tokens: int = 512,
        use_gbnf: bool = False,
    ) -> Tuple[str, int]:
        full = "\n".join(stream)
        if self.mode == "all_fail":
            # Deliberately repeats a failing action so all G=6 branches fail -> triggers DADAgger!
            comp = (
                "<think> je retente directement le rangement dans un coffre\n"
                "<say> je reessaie de ranger la pierre\n"
                "<act> store filter=cobblestone expect: stored(cobblestone)>=16 in 10s\n"
                "<eot>"
            )
            return comp, 32

        if self.mode == "her_partial":
            # Achieves intermediate milestone (gathering logs) then yields cleanly without crafting pickaxe
            if "+oak_log" in full or "+birch_log" in full or "+spruce_log" in full or "oak_log 3" in full:
                return "<think> jai coupe les buches, je marrete ici\n<eot>", 14
            comp = (
                "<think> il manque du bois, je coupe 3 buches dabord\n"
                "<say> je vais couper 3 buches de bois\n"
                "<act> mine tag:logs n=3 expect: have(tag:logs)>=+3 in 35s\n"
                "<eot>"
            )
            return comp, 30

        # "contrast" mode: produces diverse winning vs failing branches across G=6 samples
        if temperature > 0.0 and (seed // 1000) % 2 == 0:
            comp = (
                "<think> aucun coffre connu, je fabrique et pose un coffre puis je range la pierre\n"
                "<say> je fabrique un coffre et je range la cobblestone\n"
                "<act> seq[craft crafting_table; place crafting_table; craft chest; place chest; store filter=cobblestone] expect: stored(cobblestone)>=16 in 25s\n"
                "<eot>"
            )
            return comp, 48
        comp = (
            "<think> je tente encore store directement\n"
            "<say> je tente de ranger\n"
            "<act> store filter=cobblestone expect: stored(cobblestone)>=16 in 10s\n"
            "<eot>"
        )
        return comp, 26


class TestRealSimIntegration(unittest.TestCase):
    def test_all_6_scenario_families_expert_zero_invalid_dsl(self) -> None:
        """Every scenario family expert runs cleanly in compiled Rust `m2x_sim` with 0 invalid DSL & <say> before <act>."""
        scenarios = v5.build_targeted_rl_scenarios(round_idx=1, count=22)
        families_seen = set()

        for sc in scenarios:
            families_seen.add(sc.family)
            w = v5.make_rl_world(sc.seed, need_tree=sc.need_tree)
            v5.apply_scenario_setup(w, sc)
            s0 = v5._snapshot_state(w)
            obs0 = s0["_obs"]
            self.assertTrue(obs0.startswith("<obs>"))
            stream = [f"<world>\nsession serveur ({sc.player} en ligne).\n</world>", obs0]
            known: Dict[str, set] = {"places": set(), "routines": set(), "blueprints": set()}

            for pre in sc.pre_acts:
                stream.extend(sc.chat_prompt)
                p = dsl_parse.parse_segment(pre)
                self.assertTrue(p["ok"], f"pre_act failed parse for {sc.scenario_id}: {p}")
                added, _, n_inv, _, _, _ = v5._execute_turn_on_world(w, stream, known, pre + "\n<eot>", None)
                self.assertEqual(n_inv, 0, f"pre_act invalid in {sc.scenario_id}")
                stream.extend(added)
            if not sc.pre_acts:
                stream.extend(sc.chat_prompt)

            verbs: List[str] = []
            for _step in range(sc.max_turns):
                ctx = v5.sheet_ctx_from_stream(stream, w.state(), known)
                exp_lines = sc.expert_fn(w, stream, ctx, sc)
                raw = v5.normalize_turn_completion("\n".join(exp_lines))
                segs, bad = v5.split_turn_segments(raw)
                self.assertEqual(bad, [], f"Expert format error in {sc.scenario_id}: {bad}")
                ok_val, errs = v5.validate_turn_lines(segs, ctx)
                self.assertTrue(ok_val, f"Expert DSL/ordering error in {sc.scenario_id}: {errs}")

                added, _failed, n_inv, _rep, verb, _act = v5._execute_turn_on_world(w, stream, known, raw, None)
                self.assertEqual(n_inv, 0, f"World.do() rejected expert in {sc.scenario_id}: {added}")
                stream.extend(added)
                if verb != "yield":
                    verbs.append(verb)
                if sc.goal_check(v5._snapshot_state(w), s0, {"verbs": verbs, "n_repeat_fail": 0, "n_invalid": 0}):
                    break

            ep_log = {"verbs": verbs, "n_repeat_fail": 0, "n_invalid": 0}
            self.assertTrue(
                sc.goal_check(v5._snapshot_state(w), s0, ep_log),
                f"Expert failed goal for {sc.scenario_id} ({sc.family}/{sc.subtype}), state_inv={w.state()['inv']}",
            )

        self.assertEqual(
            families_seen,
            {
                "failure_recovery",
                "survival_reflex",
                "tool_progression",
                "counterfactual_boundary",
                "social_obedience",
                "memory_commitment",
            },
        )

    def test_say_after_act_ordering_rejected(self) -> None:
        bad_turn = [
            "<think> mauvais ordre",
            "<act> wait 2s expect: ok in 5s",
            "<say> je parle apres lacte",
            "<eot>",
        ]
        ok, errs = v5.validate_turn_lines(bad_turn)
        self.assertFalse(ok)
        self.assertTrue(any("<say> must appear BEFORE <act>" in e for e in errs))

    def test_world_clone_branching_and_stage_2b_datasets(self) -> None:
        """G=6 `World.clone()` branching produces high-contrast RPO-DPO pairs & Dr.GRPO groups preserving `<think>`."""
        scenarios = [sc for sc in v5.build_targeted_rl_scenarios(round_idx=1, count=11) if sc.subtype == "no_chest"]
        self.assertTrue(scenarios)
        sc = scenarios[0]

        tr = v5.run_scenario_with_branching_and_dadagger(
            sc, MixedPolicyMockGenerator("contrast"), branch_g=6, use_gbnf=False
        )
        self.assertEqual(len(tr.branches), 1)
        _prompt, outcomes = tr.branches[0]
        self.assertEqual(len(outcomes), 6)
        self.assertTrue(any(o.goal_ok for o in outcomes))
        self.assertTrue(any(not o.goal_ok for o in outcomes))

        # Verify Stage 2B builds DPO + GRPO + anchor replay without stripping <think>
        with tempfile.TemporaryDirectory() as td:
            anchor_file = Path(td) / "anchor.jsonl"
            anchor_rows = [
                {"text": "<obs>\n</obs>\n<think> ok\n<act> wait 1s expect: ok in 2s\n<eot>\n", "targets": [[13, 59]]}
                for _ in range(10)
            ]
            v5.atomic_write_jsonl(anchor_file, anchor_rows)

            ds = v5.build_stage_2b_datasets([tr], round_idx=1, anchor_path=anchor_file, anchor_ratio=0.20)
            self.assertEqual(len(ds["dpo_pairs"]), 1)
            self.assertEqual(len(ds["grpo_groups"]), 1)
            pair = ds["dpo_pairs"][0]
            self.assertGreaterEqual(pair["delta_reward"], 0.5)
            self.assertIn("<think>", pair["chosen"])
            self.assertIn("<think>", pair["rejected"])
            self.assertTrue(pair["chosen"].rstrip().endswith("<eot>"))

            grp = ds["grpo_groups"][0]
            self.assertGreater(grp["group_std"], 0.1)
            for ro in grp["rollouts"]:
                self.assertIn("<think>", ro["completion"])
                self.assertTrue(ro["completion"].rstrip().endswith("<eot>"))

    def test_dadagger_repair_and_masked_failed_turn(self) -> None:
        """When all G=6 branches fail, DADAgger repairs from exact cloned state and masks failed on-policy turn."""
        scenarios = [sc for sc in v5.build_targeted_rl_scenarios(round_idx=2, count=11) if sc.subtype == "no_chest"]
        sc = scenarios[0]

        tr = v5.run_scenario_with_branching_and_dadagger(
            sc, MixedPolicyMockGenerator("all_fail"), branch_g=6, use_gbnf=False
        )
        self.assertIsNotNone(tr.dadagger_repair, "DADAgger repair must trigger when all G=6 branches fail")
        rep = tr.dadagger_repair
        assert rep is not None
        self.assertTrue(rep["goal_ok"])
        self.assertEqual(rep["source"], "dadagger_repair")
        self.assertEqual(rep["masked_turn_indices"], [0])
        self.assertGreaterEqual(len(rep["targets"]), 1)

        # Ensure the failed on-policy turn text is present in context BUT NOT inside supervised `targets` spans!
        full_txt = rep["text"]
        self.assertIn("je retente directement le rangement", full_txt)
        for s, e in rep["targets"]:
            span_txt = full_txt[s:e]
            self.assertNotIn("je retente directement le rangement", span_txt)
            self.assertIn("<think>", span_txt)
            self.assertIn("craft chest", span_txt)

    def test_her_hindsight_milestone_relabeling(self) -> None:
        """Failed episode that cleanly achieved an intermediate milestone is relabeled via HER."""
        scenarios = [sc for sc in v5.build_targeted_rl_scenarios(round_idx=3, count=11) if sc.subtype == "missing_items"]
        sc = scenarios[0]

        tr = v5.run_scenario_with_branching_and_dadagger(
            sc, MixedPolicyMockGenerator("her_partial"), branch_g=2, use_gbnf=False
        )
        self.assertFalse(tr.goal_ok)
        self.assertIsNotNone(tr.her_example, "HER should relabel clean log-gathering milestone")
        her = tr.her_example
        assert her is not None
        self.assertTrue(her["her_relabeled"])
        self.assertEqual(her["milestone"], "gather_logs")
        self.assertIn("coupe 3 buches de bois", her["text"])

    def test_parallel_stage_2a_and_dpo_verb_pair_diversity_cap(self) -> None:
        """Parallel ThreadPoolExecutor Stage 2A + <=5% DPO verb-pair diversity cap verified."""
        scenarios = [sc for sc in v5.build_targeted_rl_scenarios(round_idx=4, count=22) if sc.subtype == "no_chest"]
        traces = v5.run_stage_2a_rollouts(
            scenarios, MixedPolicyMockGenerator("contrast"), max_workers=4, branch_g=6, use_gbnf=False
        )
        self.assertEqual(len(traces), len(scenarios))
        # Synthesize 40 identical-verb-pair traces to verify <=5% cap (40 * 0.05 = max 2 per verb-pair)
        synthetic_traces = [traces[0] for _ in range(40)]
        ds = v5.build_stage_2b_datasets(synthetic_traces, round_idx=4, dpo_verb_pair_cap=0.05)
        self.assertEqual(len(ds["dpo_pairs"]), 2, "5% cap on 40 identical verb-pairs must keep at most 2 pairs")


# =============================================================================
# 4. Token-Level Dr.GRPO Math, Sequential 1/G Backward, BOS & EMA Early Stop
# =============================================================================

class TestRLMathAndUpdates(unittest.TestCase):
    def test_bos_preserving_truncation_and_think_preserved(self) -> None:
        tok = TinyMockTokenizer()
        long_prompt = " ".join(f"obs_tok_{i}" for i in range(120))
        chosen = "<think> je coupe du bois\n<say> ok\n<act> mine tag:logs n=2 expect: have(tag:logs)>=+2 in 30s\n<eot>"
        rejected = "<think> je repete\n<act> store expect: ok in 5s\n<eot>"

        c_ids, r_ids, p_len = v5.bos_preserving_encode_pair(tok, long_prompt, chosen, rejected, max_seq_len=64)
        self.assertEqual(c_ids[0], tok.bos_token_id, "BOS token MUST be preserved at index 0 after truncation!")
        self.assertEqual(r_ids[0], tok.bos_token_id, "BOS token MUST be preserved at index 0 after truncation!")
        self.assertEqual(c_ids[:p_len], r_ids[:p_len])
        self.assertLessEqual(len(c_ids), 64)
        self.assertLessEqual(len(r_ids), 64)

        decoded_chosen = tok.decode(c_ids[p_len:])
        self.assertIn("<think>", decoded_chosen)
        self.assertIn("<eot>", decoded_chosen)

    def test_ema_margin_early_stop_20_steps_at_3_0(self) -> None:
        tracker = v5.EMAMarginTracker(window=20, threshold=3.0, min_steps=20)
        # First 19 steps even with high margin MUST NOT trigger early stop before min_steps=20
        for step in range(1, 20):
            ema, stop = tracker.update(3.5)
            self.assertFalse(stop, f"Should not early-stop at step {step} < 20")
            self.assertAlmostEqual(ema, 3.5, places=6)
        # Step 20 with EMA >= 3.0 triggers stop!
        ema20, stop20 = tracker.update(3.5)
        self.assertTrue(stop20)
        self.assertGreaterEqual(ema20, 3.0)

        # Low margins never stop
        t2 = v5.EMAMarginTracker(window=20, threshold=3.0, min_steps=20)
        for _ in range(30):
            _, st = t2.update(1.2)
            self.assertFalse(st)

    def test_dr_grpo_sequential_1_over_g_backward_exact_grads_pure_python(self) -> None:
        """Prove sequential `(loss_i / G).backward()` matches joint group backward & finite differences."""
        tok = TinyMockTokenizer()
        lm = PurePythonTinyLinearLM(vocab_size=32, seed=11)
        prompt = "<obs> pos 0 70 0 </obs>\n<chat Noan> range la pierre\n"
        comps = [
            "<think> je craft un coffre\n<say> ok\n<act> craft chest expect: ok in 5s\n<eot>",
            "<think> je pose letabli\n<act> place crafting_table expect: ok in 5s\n<eot>",
            "<think> je repete store\n<act> store expect: ok in 5s\n<eot>",
            "<think> jattends\n<act> wait 2s expect: ok in 5s\n<eot>",
        ]
        rewards = [1.45, 0.25, -0.45, -0.10]
        mean_r = statistics.mean(rewards)
        advs = [r - mean_r for r in rewards]
        g_size = len(comps)

        encoded = []
        for comp, adv in zip(comps, advs):
            self.assertIn("<think>", comp)
            ids, p_len = v5.bos_preserving_encode_prompt_completion(tok, prompt, comp, max_seq_len=128)
            old_lps = lm.completion_logprobs(ids, p_len, use_adapter=True)
            ref_lps = lm.completion_logprobs(ids, p_len, use_adapter=False)
            # Perturb adapter slightly so rho != 1.0 and clipping/ratio gradients are actively tested
            encoded.append((ids, p_len, old_lps, ref_lps, adv))

        # Perturb adapter after caching old_lps to simulate step > 0 off-policy ratio
        for i in range(lm.vocab_size):
            for j in range(lm.vocab_size):
                lm.adapter[i][j] += 0.08 * ((i + j) % 3 - 1)

        # 1. Sequential per-rollout `(loss_i / G).backward()`
        lm.zero_grad()
        seq_loss = 0.0
        for ids, p_len, old_lps, ref_lps, adv in encoded:
            li, kli = lm.dr_grpo_rollout_loss_and_backward(
                ids, p_len, old_lps, ref_lps, adv, scale=1.0 / g_size, accumulate_grad=True
            )
            self.assertGreaterEqual(kli, -1e-12, "Schulman k3 KL must be non-negative")
            # Cross-check scalar value against module reference function
            pi_lps = lm.completion_logprobs(ids, p_len, use_adapter=True)
            ref_li, ref_kli = v5.pure_dr_grpo_token_loss_and_kl(pi_lps, old_lps, ref_lps, adv)
            self.assertAlmostEqual(li, ref_li, places=10)
            self.assertAlmostEqual(kli, ref_kli, places=10)
            seq_loss += li / g_size

        seq_grads = [list(row) for row in lm.grad_adapter]
        # Verify gradients are finite and non-zero
        flat_grads = [g for row in seq_grads for g in row]
        self.assertTrue(all(math.isfinite(g) for g in flat_grads))
        self.assertGreater(sum(abs(g) for g in flat_grads), 1e-4)

        # 2. Finite-difference verification of exact gradient scaling (1/G) on multiple active parameters
        eps = 1e-6
        checked = 0
        for i in range(lm.vocab_size):
            for j in range(lm.vocab_size):
                if abs(seq_grads[i][j]) < 1e-4:
                    continue
                orig = lm.adapter[i][j]

                lm.adapter[i][j] = orig + eps
                lp_plus = sum(
                    lm.dr_grpo_rollout_loss_and_backward(ids, p_len, old_lps, ref_lps, adv, accumulate_grad=False)[0]
                    for ids, p_len, old_lps, ref_lps, adv in encoded
                ) / g_size

                lm.adapter[i][j] = orig - eps
                lp_minus = sum(
                    lm.dr_grpo_rollout_loss_and_backward(ids, p_len, old_lps, ref_lps, adv, accumulate_grad=False)[0]
                    for ids, p_len, old_lps, ref_lps, adv in encoded
                ) / g_size

                lm.adapter[i][j] = orig
                num_grad = (lp_plus - lp_minus) / (2.0 * eps)
                self.assertAlmostEqual(seq_grads[i][j], num_grad, places=5)
                checked += 1
                if checked >= 12:
                    break
            if checked >= 12:
                break
        self.assertGreaterEqual(checked, 6)

    def test_pytorch_dr_grpo_sequential_equals_joint_if_torch_installed(self) -> None:
        """If PyTorch is available (e.g. Colab), verify exact sequential vs joint backward on `nn.Module`."""
        if v5.torch is None:
            return
        torch = v5.torch
        nn = v5.nn

        class TinyTorchLM(nn.Module):
            def __init__(self, vocab: int = 32, dim: int = 16) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, dim)
                self.base_proj = nn.Linear(dim, vocab, bias=False)
                self.lora_a = nn.Linear(dim, 4, bias=False)
                self.lora_b = nn.Linear(4, vocab, bias=False)
                self._adapter_on = True

            class _DisableCtx:
                def __init__(self, m: Any) -> None:
                    self.m = m

                def __enter__(self) -> None:
                    self.m._adapter_on = False

                def __exit__(self, *a: Any) -> None:
                    self.m._adapter_on = True

            def disable_adapter(self) -> Any:
                return self._DisableCtx(self)

            def forward(self, input_ids: Any) -> Any:
                h = self.emb(input_ids)
                logits = self.base_proj(h)
                if self._adapter_on:
                    logits = logits + self.lora_b(self.lora_a(h))
                return type("Out", (), {"logits": logits})()

        torch.manual_seed(0)
        m = TinyTorchLM()
        for p in m.emb.parameters():
            p.requires_grad_(False)
        for p in m.base_proj.parameters():
            p.requires_grad_(False)

        seqs = [
            (torch.tensor([[1, 3, 4, 5, 6, 7]]), 3, 0.8),
            (torch.tensor([[1, 3, 4, 8, 9]]), 3, -0.4),
            (torch.tensor([[1, 3, 4, 10, 11, 12, 13]]), 3, -0.4),
        ]
        encoded = []
        with torch.no_grad():
            for inp, pl, adv in seqs:
                old_lp = v5.completion_token_logprobs(m, inp, pl).detach()
                with m.disable_adapter():
                    ref_lp = v5.completion_token_logprobs(m, inp, pl).detach()
                encoded.append((inp, pl, old_lp, ref_lp, adv))

        # Joint backward
        m.zero_grad()
        joint_losses = []
        for inp, pl, old_lp, ref_lp, adv in encoded:
            pi_lp = v5.completion_token_logprobs(m, inp, pl)
            li, _ = v5.token_level_dr_grpo_rollout_loss(pi_lp, old_lp, ref_lp, adv)
            joint_losses.append(li)
        torch.stack(joint_losses).mean().backward()
        joint_grad_a = m.lora_a.weight.grad.clone()
        joint_grad_b = m.lora_b.weight.grad.clone()

        # Sequential per-rollout (loss_i / G).backward()
        m.zero_grad()
        g = len(encoded)
        for inp, pl, old_lp, ref_lp, adv in encoded:
            pi_lp = v5.completion_token_logprobs(m, inp, pl)
            li, _ = v5.token_level_dr_grpo_rollout_loss(pi_lp, old_lp, ref_lp, adv)
            (li / float(g)).backward()

        self.assertTrue(torch.allclose(joint_grad_a, m.lora_a.weight.grad, atol=1e-6))
        self.assertTrue(torch.allclose(joint_grad_b, m.lora_b.weight.grad, atol=1e-6))

        # Zero-variance group must be skipped cleanly
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        zero_var_enc = [(inp, pl, old_lp, ref_lp, 0.0) for (inp, pl, old_lp, ref_lp, _) in encoded]
        res_skip = v5.sequential_dr_grpo_group_step(m, opt, zero_var_enc)
        self.assertEqual(res_skip["skipped"], 1.0)


# =============================================================================
# 5. Eval Gate Promote / Auto-Rollback & Atomic Drive Sync Tests
# =============================================================================

class TestEvalGateAndSync(unittest.TestCase):
    def test_promote_and_auto_rollback_rules(self) -> None:
        state: Dict[str, Any] = {
            "last_completed_round": 0,
            "lr_scale": 1.0,
            "anchor_ratio": 0.20,
            "best_metrics": {"diag_ok": 45, "invalid_rate": 0.005, "repeat_fail": 3},
            "promotions": 0,
            "rollbacks": 0,
        }

        # Case 1: Better diag_ok, low invalid_rate, lower repeat_fail -> PROMOTE
        promoted, _ = v5.apply_gate_decision(
            state, {"diag_ok": 48, "invalid_rate": 0.004, "repeat_fail": 2}
        )
        self.assertTrue(promoted)
        self.assertEqual(state["best_metrics"]["diag_ok"], 48)
        self.assertEqual(state["promotions"], 1)
        self.assertAlmostEqual(state["lr_scale"], 1.0)
        self.assertAlmostEqual(state["anchor_ratio"], 0.20)

        # Case 2: invalid_rate > 1.0% -> AUTO-ROLLBACK (lr *= 0.6, anchor -> 0.35)
        promoted2, reason2 = v5.apply_gate_decision(
            state, {"diag_ok": 50, "invalid_rate": 0.015, "repeat_fail": 1}
        )
        self.assertFalse(promoted2)
        self.assertIn("invalid_rate", reason2)
        self.assertEqual(state["best_metrics"]["diag_ok"], 48)  # unchanged!
        self.assertEqual(state["rollbacks"], 1)
        self.assertAlmostEqual(state["lr_scale"], 0.6, places=6)
        self.assertAlmostEqual(state["anchor_ratio"], 0.35, places=6)

        # Case 3: diag_ok regresses -> AUTO-ROLLBACK (lr decays again: 0.6 * 0.6 = 0.36)
        promoted3, reason3 = v5.apply_gate_decision(
            state, {"diag_ok": 47, "invalid_rate": 0.002, "repeat_fail": 1}
        )
        self.assertFalse(promoted3)
        self.assertIn("diag_ok", reason3)
        self.assertAlmostEqual(state["lr_scale"], 0.36, places=6)
        self.assertAlmostEqual(state["anchor_ratio"], 0.35, places=6)

        # Case 4: repeat_fail regresses -> AUTO-ROLLBACK
        promoted4, reason4 = v5.apply_gate_decision(
            state, {"diag_ok": 49, "invalid_rate": 0.002, "repeat_fail": 4}
        )
        self.assertFalse(promoted4)
        self.assertIn("repeat_fail", reason4)

    def test_atomic_drive_sync_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            drive = Path(td) / "drive"
            work.mkdir()
            (work / "best_lora").mkdir()
            (work / "best_lora" / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
            (work / "best-Q4_K_M.gguf").write_bytes(b"GGUF_MOCK")

            st = {"last_completed_round": 2, "lr_scale": 0.6, "anchor_ratio": 0.35, "best_metrics": {"diag_ok": 49, "invalid_rate": 0.0, "repeat_fail": 1}}
            v5.atomic_write_json(work / "pipeline_state.json", st)
            v5.atomic_write_json(work / "round_2_metrics.json", {"round": 2, "promoted": True})
            v5.sync_artifacts_to_drive(work, drive, round_idx=2)

            self.assertTrue((drive / "pipeline_state.json").exists())
            self.assertTrue((drive / "round_2_metrics.json").exists())
            self.assertTrue((drive / "best_lora" / "adapter_config.json").exists())
            self.assertTrue((drive / "best-Q4_K_M.gguf").exists())

            # Simulate fresh VM crash-recovery from Drive into empty work_dir_2
            work2 = Path(td) / "work_resumed"
            work2.mkdir()
            restored = v5.load_or_init_pipeline_state(work2, drive)
            self.assertEqual(restored["last_completed_round"], 2)
            self.assertAlmostEqual(restored["anchor_ratio"], 0.35)
            self.assertTrue((work2 / "best_lora" / "adapter_config.json").exists())
            self.assertTrue((work2 / "best-Q4_K_M.gguf").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
