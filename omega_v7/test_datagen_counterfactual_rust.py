"""Comprehensive unit & integration tests for M2X OMEGA v7.1 Counterfactual Rust Factory.

Run with:
    PYTHONIOENCODING=utf-8 ./sim/.venv/Scripts/python.exe -B omega_v7/test_datagen_counterfactual_rust.py
"""
from __future__ import annotations

import json
import random
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_SFT_SEED_RANGE,
    is_valid_train_seed,
)
from datagen_counterfactual_rust import (  # noqa: E402
    ALL_FAMILIES,
    FAMILY_G1,
    FAMILY_G2,
    FAMILY_G3,
    FAMILY_G4,
    FAMILY_G5,
    FAMILY_G6,
    NIGHT_BUCKET_WEIGHTS,
    build_night_bucket_schedule,
    generate_batch,
    generate_g1_pair,
    generate_g2_pair,
    generate_g3_night_twin_pair,
    generate_g4_episode,
    generate_g5_episode,
    generate_g6_episode,
    _gen_g3_episode,
    validate_turns_js_batch,
)

REQUIRED_SCHEMA_KEYS = (
    "id",
    "root_id",
    "parent_id",
    "cluster_id",
    "family",
    "subfamily",
    "seed",
    "actors",
    "lang",
    "night_category",
    "text",
    "turns_count",
    "masked_turn_indices",
    "corrective_turn_indices",
    "replay_line_indices",
    "replay_event_ids",
    "has_compaction",
    "has_ttf",
    "quality_score",
    "token_est",
    "think_stats",
    "evidence",
)


def _assert_say_before_act_everywhere(text: str) -> None:
    """Verify inside every model turn (delimited by <eot>) that <say> ALWAYS precedes <act>."""
    cur_turn = []
    for raw in text.splitlines():
        ln = raw.strip()
        if ln.startswith(("<think>", "<meta>", "<say", "<act>", "<q>", "<eot>")):
            cur_turn.append(ln)
            if ln == "<eot>":
                acts = [i for i, s in enumerate(cur_turn) if s.startswith("<act>")]
                says = [i for i, s in enumerate(cur_turn) if s.startswith("<say")]
                if acts and says:
                    assert max(says) < min(acts), f"<say> appeared after <act> in turn: {cur_turn}"
                cur_turn = []


class TestCounterfactualRustFactory(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.decontam = DecontaminationIndex(ROOT)

    def _assert_record_valid(self, rec: dict, turns: list) -> None:
        for k in REQUIRED_SCHEMA_KEYS:
            self.assertIn(k, rec, f"Missing schema key: {k}")
        self.assertTrue(
            TRAIN_SFT_SEED_RANGE[0] <= rec["seed"] <= TRAIN_SFT_SEED_RANGE[1],
            f"Seed out of TRAIN_SFT_SEED_RANGE: {rec['seed']}",
        )
        self.assertTrue(is_valid_train_seed(rec["seed"], split="sft"))
        for actor in rec["actors"]:
            self.assertIn(actor, SAFE_TRAIN_PLAYERS)
            self.assertNotIn(actor, RESERVED_PLAYER_NAMES)
        self.assertGreaterEqual(rec["quality_score"], 0.85)
        self.assertIn("<obs>", rec["text"])
        self.assertIn("</obs>", rec["text"])
        _assert_say_before_act_everywhere(rec["text"])

        # Validate every turn with Python parse_turn + parse_segment (updating ctx on <meta>)
        for t in turns:
            pr = parse.parse_turn(t["src"], t["ctx"])
            self.assertTrue(pr["ok"], f"Python parse_turn failed: {pr}")
            seg_ctx = json.loads(json.dumps(t["ctx"]))
            for line in t["src"].splitlines():
                if line.strip():
                    ps = parse.parse_segment(line, seg_ctx)
                    self.assertTrue(ps["ok"], f"Python parse_segment failed: {ps}")
                    if ps["ast"]["seg"] == "meta":
                        parse.apply_meta(seg_ctx, ps["ast"]["stmt"])

        # Validate against decontamination index (0 leaks)
        dc = self.decontam.check_record(rec)
        self.assertTrue(dc["ok"], f"Decontamination failed on {rec['id']}: {dc['reasons']}")

    def test_01_g1_all_five_counterfactual_twins(self) -> None:
        all_recs = []
        all_turns = []
        for sub_idx in range(5):
            seed = 110000 + sub_idx
            rng = random.Random(seed)
            pair = generate_g1_pair(seed, rng, sub_idx)
            self.assertEqual(len(pair), 2)
            (rec_a, turns_a), (rec_b, turns_b) = pair
            self._assert_record_valid(rec_a, turns_a)
            self._assert_record_valid(rec_b, turns_b)
            # Twins MUST share cluster_id & root_id and have distinct text/causal branch
            self.assertEqual(rec_a["cluster_id"], rec_b["cluster_id"])
            self.assertEqual(rec_a["root_id"], rec_b["root_id"])
            self.assertEqual(rec_b["parent_id"], rec_a["id"])
            self.assertNotEqual(rec_a["text"], rec_b["text"])
            all_recs.extend([rec_a, rec_b])
            all_turns.extend(turns_a + turns_b)

        # Batch JS validation
        checked, errs = validate_turns_js_batch(all_turns)
        self.assertEqual(checked, len(all_turns))
        self.assertEqual(errs, [])

        # Intra-corpus dedup MUST preserve counterfactual twin pairs sharing cluster_id
        accepted, quarantined, report = self.decontam.admit_corpus(all_recs, deduplicate=True)
        self.assertEqual(len(quarantined), 0, f"Twins unexpectedly quarantined: {report}")
        self.assertEqual(len(accepted), 10)

    def test_02_g2_post_death_empty_vs_keepinv_twins(self) -> None:
        rng = random.Random(120001)
        pair = generate_g2_pair(120001, rng)
        self.assertEqual(len(pair), 2)
        (rec_empty, turns_e), (rec_keep, turns_k) = pair

        for rec, turns in pair:
            self._assert_record_valid(rec, turns)
            self.assertIn("<ev> died", rec["text"])
            self.assertTrue(rec["has_compaction"])
            self.assertGreater(len(rec["replay_line_indices"]), 0)
            self.assertGreater(len(rec["replay_event_ids"]), 0)

        self.assertEqual(rec_empty["cluster_id"], rec_keep["cluster_id"])
        self.assertIn("inv -", rec_empty["text"])
        self.assertNotIn("inv -", rec_keep["text"].split("<world>")[-1])
        self.assertEqual(rec_empty["subfamily"], "g2_post_death_empty_inv")
        self.assertEqual(rec_keep["subfamily"], "g2_post_death_keep_inv")

        checked, errs = validate_turns_js_batch(turns_e + turns_k)
        self.assertEqual(checked, len(turns_e) + len(turns_k))
        self.assertEqual(errs, [])

    def test_03_g3_night_distribution_and_anti_bias(self) -> None:
        sched = build_night_bucket_schedule(200)
        counts = Counter(sched)
        self.assertEqual(counts["safe_local_work"], 90)
        self.assertEqual(counts["secure_and_resume"], 50)
        self.assertEqual(counts["combat_or_retreat"], 30)
        self.assertEqual(counts["feasible_sleep"], 20)
        self.assertEqual(counts["justified_sheltered_wait"], 10)

        all_turns = []
        # Test cloned night twin pair
        pair = generate_g3_night_twin_pair(130001, random.Random(130001))
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair[0][0]["cluster_id"], pair[1][0]["cluster_id"])
        self.assertEqual(pair[0][0]["night_category"], "safe_local_work")
        self.assertEqual(pair[1][0]["night_category"], "combat_or_retreat")
        for rec, turns in pair:
            self._assert_record_valid(rec, turns)
            self.assertNotIn("until(day)", rec["text"])
            all_turns.extend(turns)

        # Test remaining 3 buckets explicitly
        for idx, bucket in enumerate(("secure_and_resume", "feasible_sleep", "justified_sheltered_wait")):
            seed = 130010 + idx
            rec, turns = _gen_g3_episode(seed, random.Random(seed), bucket)
            self._assert_record_valid(rec, turns)
            self.assertEqual(rec["night_category"], bucket)
            self.assertNotIn("until(day)", rec["text"])
            if bucket == "feasible_sleep":
                self.assertIn("<ev> slept until morning", rec["text"])
            if bucket == "justified_sheltered_wait":
                self.assertIn("no-sky", rec["text"])
            all_turns.extend(turns)

        checked, errs = validate_turns_js_batch(all_turns)
        self.assertEqual(checked, len(all_turns))
        self.assertEqual(errs, [])

    def test_04_g4_all_five_ttf_and_semantic_loop_repair(self) -> None:
        all_turns = []
        for sub_idx in range(5):
            seed = 140000 + sub_idx
            rec, turns = generate_g4_episode(seed, random.Random(seed), sub_idx)
            self._assert_record_valid(rec, turns)
            self.assertTrue(rec["has_ttf"])
            self.assertGreater(len(rec["masked_turn_indices"]), 0)
            self.assertGreater(len(rec["corrective_turn_indices"]), 0)
            self.assertGreater(rec["corrective_turn_indices"][0], rec["masked_turn_indices"][-1])
            if rec["subfamily"] == "g4_seq_wood_loop":
                self.assertEqual(rec["masked_turn_indices"], [0, 1])
                self.assertEqual(rec["corrective_turn_indices"], [2])
                self.assertGreaterEqual(rec["evidence"]["loop_blocks"], 1)
            all_turns.extend(turns)

        checked, errs = validate_turns_js_batch(all_turns)
        self.assertEqual(checked, len(all_turns))
        self.assertEqual(errs, [])

    def test_05_g5_forest_build_and_chest_logistics(self) -> None:
        all_turns = []
        for sub_idx in range(2):
            seed = 150000 + sub_idx
            rec, turns = generate_g5_episode(seed, random.Random(seed), sub_idx)
            self._assert_record_valid(rec, turns)
            if rec["subfamily"] == "g5_forest_obstacle_build":
                self.assertIn("<meta> blueprint", rec["text"])
                self.assertIn("<q> materials", rec["text"])
                self.assertIn("<res q>", rec["text"])
            else:
                self.assertIn("<ev> gave", rec["text"])
                self.assertEqual(rec["text"].count("<ev> gave"), 1, "Must NEVER double-give!")
                self.assertIn("<act> store chest=", rec["text"])
            all_turns.extend(turns)

        checked, errs = validate_turns_js_batch(all_turns)
        self.assertEqual(checked, len(all_turns))
        self.assertEqual(errs, [])

    def test_06_g6_long_horizon_compaction_and_cancellation(self) -> None:
        all_turns = []
        for tier_idx in (0, 2, 4):
            seed = 160000 + tier_idx
            rec, turns = generate_g6_episode(seed, random.Random(seed), tier_idx)
            self._assert_record_valid(rec, turns)
            self.assertGreaterEqual(rec["turns_count"], 20)
            self.assertTrue(rec["has_compaction"])
            self.assertGreater(len(rec["replay_line_indices"]), 0)
            self.assertGreater(len(rec["replay_event_ids"]), 0)
            self.assertIn("<meta> project new", rec["text"])
            self.assertIn("<meta> task add", rec["text"])
            self.assertIn("<meta> project done", rec["text"])
            # Cancelled stone_shovel must NEVER be crafted!
            self.assertNotIn("craft stone_shovel", rec["text"])
            self.assertFalse(rec["evidence"]["cancelled_item_crafted"])
            all_turns.extend(turns)

        checked, errs = validate_turns_js_batch(all_turns)
        self.assertEqual(checked, len(all_turns))
        self.assertEqual(errs, [])

    def test_07_end_to_end_multiprocess_batch_and_kpis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rust_cf_unit"
            records, stats = generate_batch(
                episodes=80,
                workers=2,
                seed_base=200000,
                out_dir=out_dir,
                run_js_check=True,
                run_decontam=True,
            )
            self.assertEqual(len(records), 80)
            self.assertEqual(stats["js_validation_errors"], 0)
            self.assertEqual(stats["js_turns_validated"], stats["py_turns_validated"])
            self.assertEqual(stats["decontamination_leaks"], 0)
            self.assertEqual(stats["exposed_wait_until_day_count"], 0)
            self.assertGreaterEqual(stats["ttf_pct"], 25.0)
            self.assertGreaterEqual(stats["think_omission_pct"], 55.0)
            self.assertLessEqual(stats["think_omission_pct"], 70.0)
            self.assertLessEqual(stats["think_tokens_p95"], 24)
            self.assertGreaterEqual(stats["g6_turns_min"], 20)
            self.assertEqual(set(stats["families"].keys()), set(ALL_FAMILIES))
            self.assertTrue(Path(stats["output_jsonl"]).exists())
            self.assertTrue(Path(stats["output_stats"]).exists())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestCounterfactualRustFactory)
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    sys.exit(0 if res.wasSuccessful() else 1)
