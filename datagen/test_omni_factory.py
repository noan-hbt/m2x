"""Unit & 500-episode smoke tests for Decontam-N, LiveDiamond v1 leak fix, and Omni Data Factory."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "datagen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lumen import decontam_69  # noqa: E402
from livediamond_v1 import session as ld_session, world_manager as ld_world  # noqa: E402
import omni_factory as of  # noqa: E402


class TestDecontamN(unittest.TestCase):
    def test_backward_compat_69_and_9_preserved(self) -> None:
        self.assertEqual(len(decontam_69.RESERVED_NAMES_69), 69)
        self.assertEqual(len(set(decontam_69.RESERVED_NAMES_69)), 69)
        self.assertEqual(len(decontam_69.RESERVED_SEED_RANGES_9), 9)
        self.assertTrue(decontam_69.is_reserved_seed_9(890000))
        self.assertFalse(decontam_69.is_reserved_seed_9(840000))

    def test_decontam_n_tier_2_5_names_and_ranges(self) -> None:
        self.assertEqual(len(decontam_69.TIER_2_5_NAMES_6), 6)
        self.assertEqual(len(decontam_69.RESERVED_NAMES_ALL), 75)
        self.assertEqual(len(set(decontam_69.RESERVED_NAMES_ALL)), 75)
        self.assertEqual(len(decontam_69.RESERVED_SEED_RANGES_ALL), 13)

        for name in ("Alphonse", "Celandine", "Evariste", "Fleur", "Gedeon", "Olympe"):
            with self.assertRaises(ValueError):
                decontam_69.assert_zero_leak(f"<chat {name}> bonjour")
            with self.assertRaises(ValueError):
                decontam_69.assert_zero_leak(name.upper())

        # Accented & JSON-unicode escaped Tier 2-5 names
        for sneaky in ("G\u00e9d\u00e9on", r"G\u00e9d\u00e9on", "C\u00e9landine", r"\u00c9variste"):
            res = decontam_69.find_leaks(sneaky)
            self.assertFalse(res["ok"], f"Failed to detect {sneaky!r}")

        # Tier 2-5 seed ranges
        for bad_seed in (800000, 809999, 820123, 830456, 840789, 849999):
            self.assertTrue(decontam_69.is_reserved_seed_all(bad_seed))
            with self.assertRaises(ValueError):
                decontam_69.assert_zero_leak({"seed": bad_seed})
            with self.assertRaises(ValueError):
                decontam_69.assert_zero_leak(f"world seed={bad_seed}")

    def test_safe_train_seed_shards_disjoint(self) -> None:
        for ok_seed in (100000, 599999, 720000, 749999, 1000000, 1999999, 2000000, 3999999):
            self.assertTrue(decontam_69.is_any_safe_train_seed(ok_seed), f"Should allow {ok_seed}")
            self.assertFalse(decontam_69.is_reserved_seed_all(ok_seed))
        for bad_seed in (750000, 800001, 810001, 820001, 830001, 840001, 890001, 900001):
            self.assertFalse(decontam_69.is_any_safe_train_seed(bad_seed), f"Should block {bad_seed}")

    def test_livediamond_leak_fixed(self) -> None:
        self.assertEqual(ld_session.SessionOptions().order_speaker, "Celandine")
        self.assertNotIn(ld_session.SessionOptions().order_speaker, decontam_69.SAFE_TRAIN_PLAYERS)
        self.assertEqual(ld_world.resolve_seed(830123), 830123)
        for bad in (100001, 720001, 2000001, 800001, 820001, 840001, 890001, 900001):
            with self.assertRaises(ValueError):
                ld_world.resolve_seed(bad)


class TestOmniFactoryGates(unittest.TestCase):
    def test_mc_knowledge_read_only_121(self) -> None:
        mc = of.get_mc()
        self.assertEqual(mc.version, "1.21.11")
        crafter = mc.best_recipe("crafter")
        self.assertIsNotNone(crafter)
        self.assertEqual(dict(crafter["in"]).get("iron_ingot"), 5)
        mace = mc.best_recipe("mace")
        self.assertIsNotNone(mace)
        self.assertEqual(dict(mace["in"]), {"heavy_core": 1, "breeze_rod": 1})
        self.assertEqual(mc.min_pickaxe("ancient_debris"), "diamond_pickaxe")
        self.assertEqual(mc.min_pickaxe("diamond_ore"), "iron_pickaxe")

    def test_hard_gates_reject_corruptions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            of.generate_omni_pack(count=12, out_dir=Path(td), workers=1, seed_start=2000000, contrastive_pairs=6)
            first = json.loads((Path(td) / "omni_episodes.jsonl").read_text(encoding="utf-8").splitlines()[0])

        with of.NodeParseWorker() as nw:
            # Baseline passes
            of.verify_record_hard_gates(first, nw)

            # 1. Tier 2-5 name leak rejected
            bad_name = copy.deepcopy(first)
            bad_name["text"] = bad_name["text"] + "\n# Celandine"
            with self.assertRaises(ValueError):
                of.verify_record_hard_gates(bad_name, nw)

            # 2. Tier 2-5 seed leak rejected
            bad_seed = copy.deepcopy(first)
            bad_seed["seed"] = 840555
            with self.assertRaises(ValueError):
                of.verify_record_hard_gates(bad_seed, nw)

            # 3. Fabricated <obs> inside assistant_spans rejected
            bad_obs = copy.deepcopy(first)
            a, _ = bad_obs["assistant_spans"][0]
            bad_obs["text"] = bad_obs["text"][:a] + "<obs>\n" + bad_obs["text"][a:]
            bad_obs["assistant_spans"] = [[a, a + 20]]
            with self.assertRaises(ValueError):
                of.verify_record_hard_gates(bad_obs, nw)

            # 4. <say> after <act> rejected
            bad_order = copy.deepcopy(first)
            bad_order["text"] = bad_order["text"].replace(
                "<eot>", "<say> trailing after act\n<eot>", 1
            )
            with self.assertRaises(ValueError):
                of.verify_record_hard_gates(bad_order, nw)

            # 5. <think> inventory hallucination rejected
            bad_inv = copy.deepcopy(first)
            bad_inv["text"] = bad_inv["text"].replace("<think> inv:", "<think> inv:nether_star:99,", 1)
            with self.assertRaises(ValueError):
                of.verify_record_hard_gates(bad_inv, nw)

            # 6. Invalid DSL verb rejected by parse.py / parse.js
            bad_dsl = copy.deepcopy(first)
            bad_dsl["text"] = bad_dsl["text"].replace("<eot>", "<act> bogus_verb_xyz expect: ok in 5s\n<eot>", 1)
            with self.assertRaises(ValueError):
                of.verify_record_hard_gates(bad_dsl, nw)

    def test_determinism_single_vs_multi_worker(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            of.generate_omni_pack(count=48, out_dir=Path(d1), workers=1, seed_start=2050000, contrastive_pairs=12)
            of.generate_omni_pack(count=48, out_dir=Path(d2), workers=2, seed_start=2050000, contrastive_pairs=12)
            t1 = (Path(d1) / "omni_episodes.jsonl").read_text(encoding="utf-8")
            t2 = (Path(d2) / "omni_episodes.jsonl").read_text(encoding="utf-8")
            self.assertEqual(t1, t2)
            p1 = (Path(d1) / "contrastive_pairs.jsonl").read_text(encoding="utf-8")
            p2 = (Path(d2) / "contrastive_pairs.jsonl").read_text(encoding="utf-8")
            self.assertEqual(p1, p2)

    def test_live_500_episode_smoke_generation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            manifest = of.generate_omni_pack(
                count=500, out_dir=out_dir, workers=4, seed_start=2100000
            )
            self.assertTrue(manifest["ok"])
            self.assertEqual(manifest["count"], 500)
            self.assertEqual(manifest["ci_gates"]["decontam_n_leaks"], 0)
            self.assertEqual(manifest["ci_gates"]["parse_py_invalid"], 0)
            self.assertEqual(manifest["ci_gates"]["parse_js_invalid"], 0)
            self.assertEqual(manifest["ci_gates"]["py_js_disagreements"], 0)
            self.assertEqual(manifest["ci_gates"]["fabricated_obs"], 0)
            self.assertEqual(manifest["ci_gates"]["say_after_act"], 0)
            self.assertTrue(manifest["ci_gates"]["stone_pickaxe_under_8pct"])
            self.assertLessEqual(manifest["stone_pickaxe_share"], 0.08)
            self.assertLess(manifest["max_mem_tokens_est"], 600)
            self.assertLess(manifest["max_think_tokens_est"], 40)
            self.assertGreater(manifest["throughput_eps_per_s"], 10.0)

            # All 12 domains present within 1% tolerance
            for dom, target_w in of.DOMAIN_SPECS:
                actual_w = manifest["domain_shares"][dom]
                self.assertAlmostEqual(actual_w, target_w, delta=0.01, msg=f"Domain {dom} share {actual_w} vs {target_w}")

            # 70 / 20 / 10 language shares
            self.assertAlmostEqual(manifest["lang_shares"]["fr"], 0.70, delta=0.01)
            self.assertAlmostEqual(manifest["lang_shares"]["en"], 0.20, delta=0.01)
            self.assertAlmostEqual(manifest["lang_shares"]["cs"], 0.10, delta=0.01)

            # Fault injection & masked_spans integrity
            self.assertGreaterEqual(manifest["fault_injected_rate"], 0.20)
            self.assertGreaterEqual(manifest["reset_snapshot_rate"], 0.10)

            # Spot-check every row in omni_episodes.jsonl for disjoint assistant/masked spans
            ep_lines = (out_dir / "omni_episodes.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(ep_lines), 500)
            masked_seen = 0
            reset_seen = 0
            for ln in ep_lines:
                decontam_69.assert_zero_leak(ln)
                rec = json.loads(ln)
                self.assertTrue(rec["assistant_spans"], f"No positive assistant spans in {rec['id']}")
                if rec["masked_spans"]:
                    masked_seen += 1
                    # Assert masked_spans and assistant_spans do not overlap
                    for ma, mb in rec["masked_spans"]:
                        for aa, ab in rec["assistant_spans"]:
                            self.assertFalse(ma < ab and aa < mb, f"Overlap masked/assistant in {rec['id']}")
                if rec["reset_snapshot"]:
                    reset_seen += 1
                    self.assertIn("<ev> context_reset", rec["text"])
            self.assertGreater(masked_seen, 100)
            self.assertGreater(reset_seen, 50)

            # Contrastive pairs cover all 6 flip types
            pair_lines = (out_dir / "contrastive_pairs.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(pair_lines), 12)
            flips_found = set()
            for pl in pair_lines:
                decontam_69.assert_zero_leak(pl)
                p = json.loads(pl)
                flips_found.add(p["flip_type"])
                self.assertNotEqual(p["variant_a"]["text"], p["variant_b"]["text"])
            self.assertEqual(flips_found, set(of.CONTRASTIVE_FLIP_TYPES))


if __name__ == "__main__":
    unittest.main()
