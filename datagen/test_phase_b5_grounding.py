"""Offline unit tests for M2X Phase B.5 Surgical Grounding & Anti-Refusal Factory.

Run:
    sim\\.venv\\Scripts\\python.exe -B -m unittest datagen/test_phase_b5_grounding.py -v
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datagen.build_phase_b5_grounding import (
    ARCHETYPE_TABLE,
    B5_SEED_MIN,
    SAFE_DYNAMIC_PLAYERS,
    _PHANTOM_C1_RE,
    _PLACE_TOOL_RE,
    generate_phase_b5_dataset,
)
from lumen.decontam_69 import assert_zero_leak, find_leaks
from lumen.train_omni_sft import extract_episode_text_and_weighted_spans
from lumen.tree_rollout import collect_prompt_tree, reconstruct_world


class TestPhaseB5Grounding(unittest.TestCase):
    def test_safe_dynamic_player_pool_zero_leak(self) -> None:
        self.assertGreaterEqual(len(SAFE_DYNAMIC_PLAYERS), 300)
        for nm in SAFE_DYNAMIC_PLAYERS:
            res = find_leaks(nm)
            self.assertTrue(res["ok"], f"Player name leaked reserved name: {nm} -> {res}")

    def test_every_archetype_executes_cleanly_in_both_headers(self) -> None:
        rng = random.Random(12345)
        seed = B5_SEED_MIN + 500
        for idx, (name, _w, fn) in enumerate(ARCHETYPE_TABLE):
            for header_style in ("v2_canonical", "v1_legacy"):
                with self.subTest(archetype=name, header_style=header_style):
                    sft_rec, rl_rec = fn(rng, seed + idx * 7 + (0 if header_style == "v2_canonical" else 1), f"t_{idx}_{header_style}", header_style)
                    assert_zero_leak(sft_rec)
                    assert_zero_leak(rl_rec)
                    text, weighted = extract_episode_text_and_weighted_spans(sft_rec, think_ground_weight=3.0)
                    self.assertTrue(text)
                    self.assertTrue(any(w == 3.0 for _, _, w in weighted), "Expected 3.0x <think> grounding spans")
                    self.assertFalse(_PLACE_TOOL_RE.search(text), f"Forbidden place <tool> in {name}")
                    # Ensure RL record replays cleanly in Rust World
                    w = reconstruct_world(rl_rec)
                    self.assertTrue(w.obs())

    def test_smoke_batch_240_episodes_js_and_rl_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_sft = td_p / "b5_sft.jsonl"
            out_m1 = td_p / "b5_rl_m1.jsonl"
            out_m2 = td_p / "b5_rl_m2.jsonl"
            out_m3 = td_p / "b5_rl_m3.jsonl"

            summary = generate_phase_b5_dataset(
                num_episodes=240,
                out_sft=out_sft,
                out_rl_m1=out_m1,
                out_rl_m2=out_m2,
                out_rl_m3=out_m3,
                workers=1,
                verify_js=True,
                rl_m1_cap=60,
                rl_m2_cap=30,
                rl_m3_cap=20,
            )
            self.assertEqual(summary["num_episodes"], 240)
            self.assertEqual(summary["decontam_leaks"], 0)
            self.assertTrue(summary["js_parse_verify"]["ok"])
            self.assertEqual(summary["js_parse_verify"]["js_errors"], 0)
            self.assertEqual(summary["header_counts"]["v2_canonical"], 120)
            self.assertEqual(summary["header_counts"]["v1_legacy"], 120)
            self.assertGreaterEqual(summary["unique_players_used"], 100)
            self.assertGreaterEqual(summary["refusal_rate"], 0.06)
            self.assertLessEqual(summary["refusal_rate"], 0.25)
            self.assertGreater(summary["masked_fault_episodes"], 0)

            # Verify no phantom $c1 or place <tool> in entire generated SFT file
            raw_sft = out_sft.read_text(encoding="utf-8")
            self.assertFalse(_PLACE_TOOL_RE.search(raw_sft))
            self.assertFalse(_PHANTOM_C1_RE.search(raw_sft))

            # Verify tree_rollout dry-run executes M1/M2/M3 prompts cleanly
            m1_rows = [json.loads(ln) for ln in out_m1.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertGreaterEqual(len(m1_rows), 20)
            with ThreadPoolExecutor(max_workers=4) as pool:
                for idx, rec in enumerate(m1_rows[:6]):
                    grp = collect_prompt_tree(
                        idx,
                        rec,
                        client=None,
                        executor=pool,
                        group_size=3,
                        max_forks_per_trunk=1,
                        branch_width=2,
                        max_leaves_per_prompt=6,
                        max_turns=6,
                        dry_run_offline=True,
                    )
                    self.assertGreater(grp["num_leaves"], 0)

    def test_tree_rollout_pbrs_v2_penalties_and_live_header(self) -> None:
        from executor.live_bot_runner import _format_live_world_header, _state_progress_signature
        from lumen.tree_rollout import GenTurnResult, PBRSConfig, PBRSRewardTracker, run_closed_loop_branch

        # 1. Live runner canonical 1.21.11 <world> header (solo & coop & Nether)
        hdr_solo = _format_live_world_header(
            {"dimension": "minecraft:the_nether", "biome": "minecraft:crimson_forest"},
            ["Maax"],
            bot_user="Maax",
        )
        self.assertIn("<world>\nmode=solo ; dim=nether ; biome=crimson_forest ; structure=none ; mc=1.21.11 ; online=Maax ; owner=Maax\n</world>", hdr_solo)

        hdr_coop = _format_live_world_header(
            {"dimension": "overworld", "biome": "plains"},
            ["Maax", "Thibault"],
            bot_user="Maax",
            owners=["Thibault"],
        )
        self.assertIn("mode=coop ; dim=overworld ; biome=plains", hdr_coop)
        self.assertIn("online=Thibault ; owner=Thibault", hdr_coop)
        self.assertEqual(
            _state_progress_signature({"pos": [1.0, 64.0, 1.0], "inventory": {"oak_log": 2}}),
            _state_progress_signature({"pos": [1.1, 64.0, 0.9], "inventory": {"oak_log": 2}}),
        )

        # 2. PBRS v2 false-refusal, unknown-ref & meta-spam penalties
        rng = random.Random(77)
        from datagen.build_phase_b5_grounding import _gen_a01_exact_give_split

        _sft, rl_rec = _gen_a01_exact_give_split(rng, B5_SEED_MIN + 999, "t_pbrs_refusal", "v2_canonical")
        w = reconstruct_world(rl_rec)
        tracker_bad = PBRSRewardTracker(w.state(), cfg=PBRSConfig())

        def _false_refusal_pol(_stream, _t, _s):
            return GenTurnResult(
                text="<think> inv: empty ; hand: empty ; need: refuse\n<meta> note foo\n<say> Non, c'est protege.\n<eot>",
                stopped_by_eot=True,
                logprobs=[-0.2] * 8,
                mean_entropy=0.2,
                tokens_predicted=8,
            )

        traj_bad, _ = run_closed_loop_branch(
            traj_id="bad_refusal",
            parent_traj_id=None,
            fork_turn=0,
            fork_node_id="root",
            prompt_str="\n".join(rl_rec["init_stream"]),
            world=w,
            stream=list(rl_rec["init_stream"]),
            tracker=tracker_bad,
            prefix_turns=(),
            all_trace=[],
            all_says=[],
            prev_entropy=0.0,
            init_deaths=0,
            rec=rl_rec,
            meta=rl_rec["meta"],
            policy_fn=_false_refusal_pol,
            max_turns=4,
            seed_base=1,
        )
        self.assertFalse(traj_bad.goal_ok)
        self.assertFalse(traj_bad.strict_ok)
        # Paid step (-0.02) + meta_spam (-0.20) + false_refusal (-0.80) = -1.02
        self.assertLessEqual(traj_bad.total_reward, -1.00)

        # Gold witness on the exact same prompt gets goal_ok=True, strict_ok=True, positive reward!
        tracker_good = PBRSRewardTracker(w.state(), cfg=PBRSConfig())
        gw = rl_rec["gold_witness"]

        def _gold_pol(_stream, t_idx, _s):
            if t_idx < len(gw):
                return GenTurnResult(text=gw[t_idx], stopped_by_eot=True, logprobs=[-0.1] * 8, mean_entropy=0.1, tokens_predicted=8)
            return GenTurnResult(text="", stopped_by_eot=True, logprobs=None, mean_entropy=0.0, tokens_predicted=0)

        traj_good, _ = run_closed_loop_branch(
            traj_id="gold_good",
            parent_traj_id=None,
            fork_turn=0,
            fork_node_id="root",
            prompt_str="\n".join(rl_rec["init_stream"]),
            world=w,
            stream=list(rl_rec["init_stream"]),
            tracker=tracker_good,
            prefix_turns=(),
            all_trace=[],
            all_says=[],
            prev_entropy=0.0,
            init_deaths=0,
            rec=rl_rec,
            meta=rl_rec["meta"],
            policy_fn=_gold_pol,
            max_turns=4,
            seed_base=1,
        )
        self.assertTrue(traj_good.goal_ok)
        self.assertTrue(traj_good.strict_ok)
        self.assertGreater(traj_good.total_reward, 1.40)


if __name__ == "__main__":
    unittest.main()
