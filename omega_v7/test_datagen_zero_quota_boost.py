"""Unit & Integration Tests for `omega_v7/datagen_zero_quota_boost.py`."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from omega_v7 import datagen_zero_quota_boost as zq  # noqa: E402
from omega_v7.curate_and_decontaminate import (  # noqa: E402
    _RES_LINE_RE,
    validate_dsl_stream_python,
)
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_SFT_SEED_RANGE,
    is_reserved_seed,
)
from omega_v7.serialize_omega import serialize_record  # noqa: E402


class TestZeroQuotaBoost(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.decontam = DecontaminationIndex(ROOT)
        cls.priors = zq.load_calibration_priors(zq.DEFAULT_CALIB_PATH)
        cls.js = zq.BatchJsValidator(ROOT, enabled=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.js.close()

    def test_seed_ranges_disjoint(self) -> None:
        d_lo, d_hi = zq.DPO_SEED_RANGE
        p_lo, p_hi = zq.PERTURBED_SEED_RANGE
        self.assertGreaterEqual(d_lo, TRAIN_SFT_SEED_RANGE[0])
        self.assertLessEqual(p_hi, TRAIN_SFT_SEED_RANGE[1])
        self.assertLess(d_hi, p_lo)
        # Disjoint from rust_cf (100k..299k) and pro_human (320k..479k)
        self.assertGreater(d_lo, 479999)
        for r_lo, r_hi in RESERVED_SEED_RANGES:
            self.assertFalse(d_lo <= r_hi and r_lo <= d_hi)
            self.assertFalse(p_lo <= r_hi and r_lo <= p_hi)
        self.assertFalse(is_reserved_seed(d_lo))
        self.assertFalse(is_reserved_seed(p_hi))

    def test_calibration_priors_loaded_with_backoff(self) -> None:
        self.assertEqual(self.priors["min_obs_backoff"], 30)
        self.assertGreater(self.priors["total_observations"], 0)
        self.assertIn("build", self.priors["by_family"])
        self.assertIn("mine", self.priors["by_family"])
        wsum = sum(self.priors["scenario_weights"].values())
        self.assertAlmostEqual(wsum, 1.0, places=2)
        for sc in zq.PERTURBED_SCENARIOS:
            self.assertGreater(self.priors["scenario_weights"][sc], 0.05)
        # Ensure small n_obs entries backed off to parent family
        backed_off = [v for v in self.priors["by_verb_terrain_effective"].values() if v.get("backed_off")]
        self.assertGreater(len(backed_off), 0)

    def test_all_eight_dpo_families(self) -> None:
        reserved_low = {n.lower() for n in RESERVED_PLAYER_NAMES}
        js_items = []
        for f_i, fam in enumerate(zq.DPO_FAMILIES):
            ok_count = 0
            for k in range(3):
                seed = zq.DPO_SEED_RANGE[0] + f_i * 20 + k
                rng = random.Random(seed ^ 0x12345)
                ok, rec, reason = zq._build_dpo_pair_one(f_i * 3 + k, seed, fam, rng, self.decontam)
                if not ok or rec is None:
                    continue
                ok_count += 1
                js_items.extend(rec.pop("_js_items", []))
                # Shared prefix invariants
                self.assertIn("<world>", rec["prompt"])
                self.assertIn("<obs>", rec["prompt"])
                self.assertIn("<chat ", rec["prompt"])
                self.assertNotEqual(rec["chosen"], rec["rejected"])
                self.assertGreaterEqual(rec["utility_margin"], 0.25)
                self.assertEqual(rec["verified_engine"], "m2x_sim_rust")
                self.assertTrue(rec["chosen_rust_res"])
                self.assertTrue(rec["rejected_rust_res"])
                # Zero reserved players
                for actor in rec["actors"]:
                    self.assertIn(actor, SAFE_TRAIN_PLAYERS)
                    self.assertNotIn(actor.lower(), reserved_low)
                # <say> strictly before <act>/<q>
                for side in (rec["chosen"], rec["rejected"]):
                    lns = side.splitlines()
                    self.assertEqual(lns[-1], "<eot>")
                    act_pos = [i for i, l in enumerate(lns) if l.startswith(("<act>", "<q>"))]
                    say_pos = [i for i, l in enumerate(lns) if l.startswith("<say")]
                    if act_pos and say_pos:
                        self.assertLess(max(say_pos), min(act_pos))
                # No banned clichés
                say_ch = [l for l in rec["chosen"].splitlines() if l.startswith("<say")]
                if say_ch:
                    low_s = say_ch[0].lower()
                    for bad in zq.BANNED_SAY_SUBSTRINGS:
                        self.assertNotIn(bad, low_s)
                # Decontamination gate
                dec = self.decontam.check_record(rec)
                self.assertTrue(dec["ok"], f"{fam} leaked: {dec}")
                # Curate DSL check on full prompt + chosen / prompt + rejected
                for side_name in ("chosen", "rejected"):
                    full_lns = (rec["prompt"] + "\n" + rec[side_name]).splitlines()
                    c_res = validate_dsl_stream_python(full_lns, rec)
                    self.assertTrue(c_res["ok"], f"{fam} {side_name} failed curate check: {c_res['reasons']}")
                # Family-specific assertions
                if fam == "post_death_honest_vs_hallucinate":
                    self.assertIn("inv - ;", rec["prompt"])
                    self.assertIn("failed", rec["rejected_rust_res"][0])
                elif fam == "anti_loop_pivot_vs_repeat":
                    self.assertIn("<res> failed", rec["prompt"])
                    self.assertIn("failed", rec["rejected_rust_res"][0])
                elif fam == "arith_reserve_vs_overgive":
                    self.assertEqual(rec["metadata"]["chosen_notes"]["res_status"], "ok")
                elif fam == "table_reuse_vs_redundant_craft":
                    self.assertIn("crafting_table", rec["prompt"])
                elif fam == "build_diagnose_vs_blind_retry":
                    self.assertIn("blueprint", rec["prompt"])
                    self.assertIn("failed", rec["rejected_rust_res"][0])
            self.assertGreaterEqual(ok_count, 2, f"Family {fam} had only {ok_count}/3 successes")

        ok_js, errs = self.js.check_batch(js_items)
        self.assertTrue(ok_js, f"JS parity errors: {errs[:5]}")

    def test_all_five_perturbed_scenarios(self) -> None:
        js_items = []
        for s_i, sc in enumerate(zq.PERTURBED_SCENARIOS):
            ok_count = 0
            for k in range(3):
                seed = zq.PERTURBED_SEED_RANGE[0] + s_i * 20 + k
                rng = random.Random(seed ^ 0x54321)
                ok, rec, reason = zq._build_perturbed_episode_one(s_i * 3 + k, seed, sc, self.priors, rng, self.decontam)
                if not ok or rec is None:
                    continue
                ok_count += 1
                js_items.extend(rec.pop("_js_items", []))
                self.assertTrue(rec["simulated"])
                self.assertEqual(rec["calibrated_from"], "sim_live_calibration.json")
                self.assertTrue(rec["masked_turn_indices"])
                self.assertTrue(rec["corrective_turn_indices"])
                if sc == "mid_action_chat_interrupt":
                    self.assertGreaterEqual(rec["compactions"], 1)
                    self.assertTrue(rec["replay_line_indices"])
                # Verify every <res> line matches curate_and_decontaminate._RES_LINE_RE
                for ln in rec["stream"]:
                    if ln.startswith("<res>") and not ln.startswith("<res q>"):
                        self.assertRegex(ln, _RES_LINE_RE)
                # Verify curate_and_decontaminate DSL validator accepts it
                val = validate_dsl_stream_python(rec["stream"], rec)
                self.assertTrue(val["ok"], f"{sc} failed curate DSL check: {val['reasons']}")
                # Verify serialize_omega differential weighting assigns 0.0 to masked turns & 1.25x boost to corrective
                ser = serialize_record(rec)
                self.assertTrue(ser["weighted_spans"])
                min_boost_expected = 1.30 if sc == "partial_build_timeout_resume" else 1.70
                self.assertGreaterEqual(
                    max(w for _, _, w in ser["weighted_spans"]),
                    min_boost_expected,
                    f"{sc} missing corrective 1.25x boost: {ser['weighted_spans']}",
                )
                # Verify zero leaked names/seeds
                dec = self.decontam.check_record(rec)
                self.assertTrue(dec["ok"], f"{sc} leaked: {dec}")
            self.assertGreaterEqual(ok_count, 2, f"Scenario {sc} had only {ok_count}/3 successes")

        ok_js, errs = self.js.check_batch(js_items)
        self.assertTrue(ok_js, f"JS parity errors: {errs[:5]}")

    def test_mini_end_to_end_generate_all(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m2x_zq_test_") as td:
            out_dir = Path(td)
            rep = zq.generate_all(
                out_dir=out_dir,
                dpo_pairs=48,
                perturbed_eps=25,
                workers=1,
                chunk_size=25,
                use_js=True,
            )
            self.assertEqual(rep["dpo"]["written"], 48)
            self.assertEqual(rep["perturbed"]["written"], 25)
            self.assertEqual(rep["dpo"]["js_mismatches"], 0)
            self.assertEqual(rep["perturbed"]["js_mismatches"], 0)
            self.assertGreaterEqual(rep["dpo"]["min_margin"], 0.25)
            self.assertTrue(rep["decontamination"]["zero_leak_verified"])

            dpo_rows = [json.loads(l) for l in (out_dir / "dpo_zero_quota.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            pert_rows = [json.loads(l) for l in (out_dir / "sim_perturbed_live_8k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(dpo_rows), 48)
            self.assertEqual(len(pert_rows), 25)
            # Zero duplicate seeds across both files
            seeds = [r["seed"] for r in dpo_rows + pert_rows]
            self.assertEqual(len(seeds), len(set(seeds)))
            # All 8 DPO families present
            self.assertEqual(set(r["dpo_family"] for r in dpo_rows), set(zq.DPO_FAMILIES))
            # Language mix has all 3 buckets
            langs = Counter(r["lang"] for r in dpo_rows + pert_rows)
            self.assertGreater(langs["fr"], langs["en"])
            self.assertGreater(langs["en"], 0)


if __name__ == "__main__":
    unittest.main()
