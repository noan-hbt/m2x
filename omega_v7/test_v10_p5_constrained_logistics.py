"""Comprehensive unittest suite for M2X OMEGA v10 — Pillar 5: Constrained Arithmetic & Logistics."""
from __future__ import annotations

import json
import random
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    is_reserved_seed,
)
from subq_factory import verify_no_aux_model_leaks  # noqa: E402
from v10_p5_constrained_logistics import (  # noqa: E402
    CANONICAL_RECIPES,
    FAM_LEDGER,
    FAM_MULTIHOP,
    FAM_SPLIT,
    FAM_TWINS,
    MAX_CORRECTIVE_RATIO,
    MAX_LEN_DIFF_RATIO,
    OUT_DIR,
    RUNNER_DIR,
    SEED_MAX,
    SEED_MIN,
    ConservationLedgerSolver,
    _gen_family1_ledger,
    _gen_family2_multihop,
    _gen_family3_split,
    _gen_family4_twin_pair,
    _has_think,
    _rel_len_diff,
    load_phrase_bank,
)

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


class TestConservationLedgerSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = ConservationLedgerSolver()

    def test_exact_fuel_ceil_rates(self) -> None:
        self.assertEqual(self.solver.fuel_needed_ceil(8, "coal"), 1)
        self.assertEqual(self.solver.fuel_needed_ceil(9, "coal"), 2)
        self.assertEqual(self.solver.fuel_needed_ceil(17, "charcoal"), 3)
        self.assertEqual(self.solver.fuel_needed_ceil(3, "oak_planks"), 2)
        self.assertEqual(self.solver.fuel_needed_ceil(4, "oak_planks"), 3)
        self.assertEqual(self.solver.fuel_needed_ceil(6, "oak_planks"), 4)
        self.assertEqual(self.solver.fuel_needed_ceil(7, "oak_planks"), 5)
        self.assertEqual(self.solver.fuel_needed_ceil(3, "stick"), 6)
        self.assertEqual(self.solver.fuel_needed_ceil(80, "coal_block"), 1)
        self.assertEqual(self.solver.fuel_needed_ceil(81, "coal_block"), 2)
        self.assertEqual(self.solver.fuel_needed_ceil(100, "lava_bucket"), 1)
        self.assertEqual(self.solver.fuel_needed_ceil(101, "lava_bucket"), 2)
        self.assertEqual(self.solver.fuel_capacity(4, "oak_planks"), 6)
        self.assertEqual(self.solver.fuel_capacity(1, "coal"), 8)

    def test_batch_craft_and_leftovers(self) -> None:
        self.assertEqual(self.solver.batch_craft(20, 16), (2, 32, 12))
        self.assertEqual(self.solver.batch_craft(16, 16), (1, 16, 0))
        self.assertEqual(self.solver.batch_craft(7, 4), (2, 8, 1))
        self.assertEqual(self.solver.batch_craft(4, 3), (2, 6, 2))
        self.assertEqual(self.solver.sum_ingredients({"rail": 20}), {"iron_ingot": 12, "stick": 2})
        self.assertEqual(self.solver.sum_ingredients({"anvil": 1}), {"iron_block": 3, "iron_ingot": 4})

    def test_multi_source_reservation_isolation(self) -> None:
        plan = self.solver.solve_multi_source(
            {"iron_ingot": 5},
            inv={"iron_ingot": 2},
            c0={"iron_ingot": 4},
            c1={"iron_ingot": 3},
            res_inv={"iron_ingot": 1},
            res_c0={"iron_ingot": 2},
            res_c1={"iron_ingot": 0},
        )
        self.assertTrue(plan.feasible)
        self.assertEqual(plan.total["iron_ingot"], 9)
        self.assertEqual(plan.reserved_total["iron_ingot"], 3)
        self.assertEqual(plan.avail["iron_ingot"], 6)
        self.assertEqual(plan.take_c0["iron_ingot"], 2)  # never exceeds c0 - res_c0
        self.assertEqual(plan.take_c1["iron_ingot"], 2)  # pulls remaining 2 from c1
        self.assertEqual(plan.deficit["iron_ingot"], 0)

        tight = self.solver.solve_multi_source(
            {"iron_ingot": 7},
            inv={"iron_ingot": 2},
            c0={"iron_ingot": 4},
            c1={"iron_ingot": 3},
            res_inv={"iron_ingot": 1},
            res_c0={"iron_ingot": 2},
            res_c1={"iron_ingot": 0},
        )
        self.assertFalse(tight.feasible)
        self.assertEqual(tight.deficit["iron_ingot"], 1)

    def test_two_player_split_and_idempotency(self) -> None:
        eq_odd = self.solver.solve_two_player_split(mode="equal", avail=7)
        self.assertTrue(eq_odd.feasible)
        self.assertEqual((eq_odd.give_p0, eq_odd.give_p1, eq_odd.remainder), (3, 3, 1))

        asym_ok = self.solver.solve_two_player_split(mode="asymmetric", avail=6, p0_need=3, p1_need=2)
        self.assertTrue(asym_ok.feasible)
        self.assertEqual((asym_ok.give_p0, asym_ok.give_p1, asym_ok.remainder), (3, 2, 1))

        asym_bad = self.solver.solve_two_player_split(mode="asymmetric", avail=4, p0_need=3, p1_need=2)
        self.assertFalse(asym_bad.feasible)
        self.assertEqual(asym_bad.deficit, 1)

        replay = self.solver.solve_two_player_split(mode="asymmetric", avail=2, p0_need=3, p1_need=2, p0_already=3)
        self.assertTrue(replay.feasible)
        self.assertEqual((replay.give_p0, replay.give_p1), (0, 2))

    def test_verify_conservation_detects_violations(self) -> None:
        before = {"inv": {"iron_ingot": 5, "coal": 2}, "stored": {"iron_ingot": 3}}
        after_ok = {"inv": {"iron_ingot": 2, "coal": 2}, "stored": {"iron_ingot": 3}}
        self.solver.verify_conservation(before, after_ok, given={"iron_ingot": 3}, reserved_floor={"coal": 2})

        after_leak = {"inv": {"iron_ingot": 1, "coal": 2}, "stored": {"iron_ingot": 3}}
        with self.assertRaises(AssertionError):
            self.solver.verify_conservation(before, after_leak, given={"iron_ingot": 3})

        after_res_broken = {"inv": {"iron_ingot": 2, "coal": 1}, "stored": {"iron_ingot": 3}}
        with self.assertRaises(AssertionError):
            self.solver.verify_conservation(before, after_res_broken, given={"iron_ingot": 3}, consumed={"coal": 1}, reserved_floor={"coal": 2})


class TestLiveRustHeadroomSeeds(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.solver = ConservationLedgerSolver()
        cls.bank, _ = load_phrase_bank(OUT_DIR)

    def test_fresh_rust_episodes_all_families(self) -> None:
        rng = random.Random(99005)
        for offset in (0, 1, 2):
            rec, dpo, _js, fam, _sub, _vb, aud, _act = _gen_family1_ledger(1559000 + offset, offset, rng, self.solver, self.bank)
            self.assertEqual(fam, FAM_LEDGER)
            self.assertEqual(len(aud.violations), 0)
            self.assertLessEqual(dpo["len_diff_ratio"], MAX_LEN_DIFF_RATIO)
        for idx_f2 in (0, 1, 3, 5, 7):
            rec, dpo, _js, fam, _sub, _vb, aud, _act = _gen_family2_multihop(1559100 + idx_f2, idx_f2, rng, self.solver, self.bank)
            self.assertEqual(fam, FAM_MULTIHOP)
            self.assertEqual(len(aud.violations), 0)
            self.assertLessEqual(dpo["len_diff_ratio"], MAX_LEN_DIFF_RATIO)
        for idx_f3 in (10, 110, 200, 280):
            rec, dpo, _js, fam, _sub, _vb, aud, _act = _gen_family3_split(1559200 + idx_f3, idx_f3, rng, self.solver, self.bank)
            self.assertEqual(fam, FAM_SPLIT)
            self.assertEqual(len(aud.violations), 0)
            self.assertLessEqual(dpo["len_diff_ratio"], MAX_LEN_DIFF_RATIO)
        for pidx in (0, 1, 2, 3, 4, 9):
            pair = _gen_family4_twin_pair(1559300 + pidx, pidx, rng, self.solver, self.bank)
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0][1]["cluster_id"], pair[1][1]["cluster_id"])
            for _rec, dpo, _js, fam, _sub, _vb, aud, _act in pair:
                self.assertEqual(fam, FAM_TWINS)
                self.assertEqual(len(aud.violations), 0)
                self.assertLessEqual(dpo["len_diff_ratio"], MAX_LEN_DIFF_RATIO)


class TestBuiltArtifactsAndAudits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_path = OUT_DIR / "sft.jsonl"
        cls.dpo_path = OUT_DIR / "dpo.jsonl"
        cls.rep_path = OUT_DIR / "report.json"
        cls.cli_path = OUT_DIR / "cli_audit.json"
        assert cls.sft_path.is_file(), f"Missing {cls.sft_path}"
        assert cls.dpo_path.is_file(), f"Missing {cls.dpo_path}"
        assert cls.rep_path.is_file(), f"Missing {cls.rep_path}"
        assert cls.cli_path.is_file(), f"Missing {cls.cli_path}"
        cls.sft = [json.loads(ln) for ln in cls.sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cls.dpo = [json.loads(ln) for ln in cls.dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cls.rep = json.loads(cls.rep_path.read_text(encoding="utf-8"))
        cls.cli = json.loads(cls.cli_path.read_text(encoding="utf-8"))
        cls.idx = DecontaminationIndex()

    def test_counts_and_report_gates(self) -> None:
        self.assertGreaterEqual(len(self.sft), 1200)
        self.assertGreaterEqual(len(self.dpo), 800)
        self.assertEqual(len(self.sft), self.rep["sft_episodes"])
        self.assertEqual(len(self.dpo), self.rep["dpo_pairs"])
        g = self.rep["gates"]
        self.assertTrue(g["all_gates_pass"])
        self.assertEqual(g["js_errors"], 0)
        self.assertEqual(g["final_decontam_leaks"], 0)
        self.assertEqual(g["groundedness_critical_violations"], 0)
        self.assertEqual(g["groundedness_warning_violations"], 0)
        self.assertEqual(g["dpo_has_think_mismatches"], 0)
        self.assertLessEqual(g["dpo_max_len_diff_ratio"], MAX_LEN_DIFF_RATIO)
        self.assertEqual(g["placeholder_leaks"], 0)
        self.assertLessEqual(self.rep["corrective_ratio"], MAX_CORRECTIVE_RATIO)

    def test_sft_zero_leaks_and_schema(self) -> None:
        seen_ids = set()
        for r in self.sft:
            self.assertNotIn(r["id"], seen_ids)
            seen_ids.add(r["id"])
            self.assertTrue(r.get("is_dsl"))
            self.assertTrue(r.get("weighted_spans"))
            self.assertTrue(r.get("targets"))
            self.assertGreater(r.get("token_estimate", 0), 0)
            self.assertIsNone(_PLACEHOLDER_RE.search(r["text"]), f"Placeholder in {r['id']}")
            self.assertEqual(find_reserved_player_names(r["text"]), [], f"Reserved name in {r['id']}")
            chk = self.idx.check_record({"id": r["id"], "text": r["text"]})
            self.assertTrue(chk["ok"], f"Decontam leak on {r['id']}: {chk}")

    def test_dpo_invariants_balance_and_parse(self) -> None:
        cats = Counter()
        twin_clusters = Counter()
        for p in self.dpo:
            seed = int(p["seed"])
            self.assertGreaterEqual(seed, SEED_MIN)
            self.assertLessEqual(seed, SEED_MAX)
            self.assertFalse(is_reserved_seed(seed))
            for actor in p["actors"]:
                self.assertIn(actor, SAFE_TRAIN_PLAYERS)
            self.assertEqual(_has_think(p["chosen"]), _has_think(p["rejected"]))
            self.assertTrue(p["chosen"].rstrip().endswith("<eot>"))
            self.assertTrue(p["rejected"].rstrip().endswith("<eot>"))
            self.assertNotEqual(p["chosen"].strip(), p["rejected"].strip())
            rel = _rel_len_diff(p["chosen"], p["rejected"])
            self.assertLessEqual(rel, MAX_LEN_DIFF_RATIO)
            self.assertIsInstance(p.get("math_proof"), dict)
            self.assertTrue(p["math_proof"].get("formula"))
            self.assertEqual(find_reserved_player_names(p["prompt"] + p["chosen"] + p["rejected"]), [])
            self.assertTrue(parse.parse_turn(p["chosen"])["ok"], f"chosen parse fail on {p['id']}")
            self.assertTrue(parse.parse_turn(p["rejected"])["ok"], f"rejected parse fail on {p['id']}")
            chk = self.idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})
            self.assertTrue(chk["ok"], f"DPO leak on {p['id']}: {chk}")
            cats[p["category"]] += 1
            if p["family"] == FAM_TWINS:
                twin_clusters[p["cluster_id"]] += 1

        # Verify rich category diversity (no collapsed mutation generator!)
        for req_cat in (
            "ignores_reservation",
            "off_by_one_deficit",
            "double_count_chest",
            "wrong_fuel_ceiling",
            "ceiling_to_floor_batch",
            "skipped_tool_tier",
            "wrong_recipe_tree",
            "unbalanced_or_over_split",
            "double_allocation_split",
            "reservation_erosion",
            "double_give_replay",
            "false_refusal",
            "false_feasibility",
        ):
            self.assertGreater(cats[req_cat], 0, f"Missing DPO category {req_cat}")

        # Every twin cluster must have exactly 2 records (feasible + impossible)
        self.assertGreaterEqual(len(twin_clusters), 200)
        for cid, cnt in twin_clusters.items():
            self.assertEqual(cnt, 2, f"Broken twin cluster {cid}: count={cnt}")

    def test_negative_controls_prove_gates_fire(self) -> None:
        # 1. DecontaminationIndex must reject reserved player name & reserved seed
        bad_name = RESERVED_PLAYER_NAMES[0]
        self.assertFalse(self.idx.check_record({"id": "neg_name", "text": f"<chat {bad_name}> salut\n"})["ok"])
        self.assertTrue(is_reserved_seed(RESERVED_SEED_RANGES[0][0]))
        self.assertFalse(self.idx.check_record({"id": "neg_seed", "text": f"seed={RESERVED_SEED_RANGES[0][0]} ok\n"})["ok"])
        # 2. StateGroundednessAuditor must reject hallucinated inventory quantities
        aud = StateGroundednessAuditor()
        viols = aud.audit_turn(
            ["<think> jai 6 iron_ingot pret", "<act> craft iron_pickaxe n=1 expect: have(iron_pickaxe)>=+1 in 15s", "<eot>"],
            world_state={"inv": {}, "stored": {}},
            obs_text="<obs>\ninv empty\n</obs>",
            turn_idx=0,
        )
        self.assertGreater(len(viols), 0)
        # 3. dsl/parse.py must reject invalid verb syntax
        self.assertFalse(parse.parse_turn("<act> take $c0 iron_ingot n=2 expect: ok in 10s\n<eot>\n")["ok"])

    def test_dual_fleet_cli_audit_and_isolated_runner(self) -> None:
        required = {"cli", "model", "effort_or_variant", "rc", "elapsed_s", "out_chars", "ok", "tag"}
        for e in self.cli:
            self.assertTrue(required.issubset(e.keys()), f"Missing keys in cli_audit entry: {e}")
        cc_ok = [e for e in self.cli if e["cli"] == "commandcode" and e["ok"] and e["effort_or_variant"] in ("max", "high")]
        oc_ok = [e for e in self.cli if e["cli"] == "opencode" and e["ok"] and e["effort_or_variant"] in ("max", "high")]
        self.assertGreaterEqual(len(cc_ok), 3, f"Expected >=3 OK commandcode runs, got {len(cc_ok)}")
        self.assertGreaterEqual(len(oc_ok), 6, f"Expected >=6 OK opencode runs, got {len(oc_ok)}")
        leak_check = verify_no_aux_model_leaks(RUNNER_DIR, expected_model="opencode-go/deepseek-v4.1-flash")
        self.assertTrue(leak_check["ok"])
        self.assertEqual(leak_check["leaks"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
