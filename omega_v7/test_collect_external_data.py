"""Unit & integration tests for `omega_v7/collect_external_data.py`.

Run with:
    PYTHONIOENCODING=utf-8 c:\\Users\\noanh\\Downloads\\m2x\\sim\\.venv\\Scripts\\python.exe omega_v7/test_collect_external_data.py
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7 import collect_external_data as ced


class TestCollectExternalData(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mc_data = ced.extract_minecraft_data_1_21_11(ROOT)
        cls.sim_mc = ced.load_sim_mc_json(ROOT)

    def test_01_mc_1_21_11_ground_truth_extraction(self) -> None:
        self.assertEqual(self.mc_data["mc_version"], "1.21.11")
        items = {it["name"]: it for it in self.mc_data["items"]}
        blocks = {b["name"]: b for b in self.mc_data["blocks"]}
        entities = {e["name"]: e for e in self.mc_data["entities"]}

        # Pin 1.21.11 specific items, entities, and tool tiers!
        for must_item in (
            "copper_pickaxe", "copper_sword", "copper_helmet", "copper_spear",
            "netherite_spear", "mace", "heavy_core", "breeze_rod", "wind_charge",
            "crafter", "pale_oak_planks", "copper_chest", "copper_torch",
        ):
            self.assertIn(must_item, items, f"Missing 1.21.11 item: {must_item}")

        self.assertEqual(items["copper_pickaxe"]["maxDurability"], 190)
        self.assertIn("copper_pickaxe", blocks["iron_ore"]["harvestTools"])
        self.assertIn("copper_pickaxe", blocks["copper_ore"]["harvestTools"])
        self.assertNotIn("copper_pickaxe", blocks["diamond_ore"]["harvestTools"])
        self.assertIn("iron_pickaxe", blocks["diamond_ore"]["harvestTools"])
        self.assertIn("diamond_pickaxe", blocks["obsidian"]["harvestTools"])

        for must_ent in ("happy_ghast", "copper_golem", "nautilus", "breeze", "creaking"):
            self.assertIn(must_ent, entities, f"Missing 1.21.11 entity: {must_ent}")

        # Cross-check against dsl/names.json
        cc = ced.cross_check_dsl_names(self.mc_data, ROOT)
        self.assertTrue(cc["version_match"])
        self.assertEqual(cc["discrepancies_total"], 0)

    def test_02_decontamination_zero_leakage(self) -> None:
        # Exactly 30 reserved names, zero intersection with train pool
        self.assertEqual(len(ced.RESERVED_PLAYER_NAMES), 30)
        res_norm = {ced.normalize_for_decontam(n) for n in ced.RESERVED_PLAYER_NAMES}
        safe_norm = {ced.normalize_for_decontam(n) for n in ced.SAFE_TRAIN_PLAYERS}
        self.assertEqual(res_norm & safe_norm, set())

        flt = ced.DecontaminationFilter()

        # Every single one of the 30 reserved names MUST be blocked
        for name in ced.RESERVED_PLAYER_NAMES:
            reason = flt.check_text(f"Hello {name}, can you mine stone?")
            self.assertIsNotNone(reason, f"Reserved name NOT caught: {name}")
            self.assertTrue(reason.startswith("reserved_name:"))

        # Accented French variants of reserved names MUST be blocked
        for accented in ("Rémy", "Solène", "Océane", "Clémence", "LINA", "mArGoT"):
            reason = flt.check_text(f"Salut {accented} !")
            self.assertIsNotNone(reason, f"Accented/case variant NOT caught: {accented}")

        # Every reserved seed range boundary MUST be blocked
        for seed_val in (750000, 755555, 759999, 810000, 819999, 850000, 854321, 859999, 900000, 999999, 3918172127):
            reason = flt.check_text(f"world seed={seed_val} plains")
            self.assertIsNotNone(reason, f"Reserved seed NOT caught: {seed_val}")
            self.assertTrue(reason.startswith("reserved_seed:"))

        # Safe train seeds & safe train players MUST pass
        for player in ced.SAFE_TRAIN_PLAYERS:
            self.assertIsNone(flt.check_text(f"Salut {player}, seed 271828 OK"))

        # Every string in sft/bench_orders.json MUST be blocked
        orders = ced.load_bench_orders(ROOT)
        self.assertGreaterEqual(len(orders), 25)
        for order in orders:
            reason = flt.check_text(f"Joueur: {order} merci")
            self.assertIsNotNone(reason, f"Bench order NOT caught: {order}")

        # Reserved seed rejected by run_collection
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                ced.run_collection(Path(td), max_arith=10, skip_hf=True, seed=850001)
            with self.assertRaises(ValueError):
                ced.run_collection(Path(td), max_arith=10, skip_hf=True, seed=900123)

        # Non-train split strictly forbidden in HF fetcher
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                ced._fetch_hf_rows_paginated(
                    "openai/gsm8k", "main", "test", 10, Path(td) / "x.jsonl"
                )

    def test_03_exact_arith_solver_all_families_verified(self) -> None:
        flt = ced.DecontaminationFilter()
        rng = random.Random(123456)
        rows = ced.build_mc_exact_arith_solver(
            self.mc_data, self.sim_mc, flt, rng, max_arith=700
        )
        self.assertEqual(len(rows), 700)

        families = {r["family"] for r in rows}
        expected_families = {
            "batch_ceiling_rounding",
            "multi_player_reserved_stock",
            "consumed_before_delivery_stock",
            "interchangeable_tags",
            "stack_slot_capacity",
            "furnace_fuel_ratios",
            "multi_step_recipe_tree",
        }
        self.assertEqual(families, expected_families)

        langs = {r["lang"] for r in rows}
        self.assertEqual(langs, {"fr", "en"})

        # Independently verify answer formatting, integer type, and non-negativity
        for r in rows:
            self.assertIsInstance(r["answer"], int)
            self.assertGreaterEqual(r["answer"], 0)
            self.assertTrue(r["verified"])
            self.assertEqual(r["split"], "train")
            self.assertIn(str(r["answer"]), r["text"])
            # Double-check multi-player reserved stock math by parsing numbers directly
            if r["family"] == "multi_player_reserved_stock":
                nums = [int(x) for x in re.findall(r"\b\d+\b", r["question"])]
                self.assertEqual(len(nums), 3)
                have, reserved, demand = nums
                expected_shortfall = max(0, demand - (have - reserved))
                self.assertEqual(r["answer"], expected_shortfall)
            # Double-check stack_slot_capacity math for the 3-item total variant
            if r["family"] == "stack_slot_capacity" and "occupés" not in r["question"] and "occupied" not in r["question"]:
                # Extract quantities before each item (skip 1.21.11, 64, 16, 1)
                m = re.search(r"(\d+) [a-z_]+, (\d+) [a-z_]+ (?:et|and) (\d+) [a-z_]+", r["question"])
                if m:
                    n64, n16, n1 = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    self.assertEqual(r["answer"], math.ceil(n64 / 64) + math.ceil(n16 / 16) + n1)

    def test_04_gsm8k_parser_and_safe_eval(self) -> None:
        self.assertEqual(ced._safe_eval_arithmetic("48 / 2 + 10"), 34)
        self.assertIsNone(ced._safe_eval_arithmetic("__import__('os').system('echo x')"))
        self.assertIsNone(ced._safe_eval_arithmetic("10 / 0"))

        sample_ans = (
            "He mines 12*2=<<12*2=24>>24 iron.\n"
            "Then he spends 24-6=<<24-6=18>>18.\n"
            "#### 18"
        )
        fin, steps, pat = ced._parse_gsm8k_steps(sample_ans)
        self.assertEqual(fin, 18)
        self.assertEqual(len(steps), 2)
        self.assertNotEqual(pat, "unparsed")

        adapted = ced._adapt_gsm8k_to_mc_exact(
            random.Random(100100), pat, "gsm8k_train_00001", steps, "fr"
        )
        self.assertIsNotNone(adapted)
        self.assertIsInstance(adapted["answer"], int)
        self.assertTrue(adapted["verified"])
        self.assertEqual(adapted["split"], "train")

    def test_05_end_to_end_offline_collection_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            manifest = ced.run_collection(
                out_dir=out_dir,
                max_arith=350,
                max_oasst=500,
                max_gsm8k=200,
                skip_hf=True,
                seed=202601,
                root=ROOT,
            )
            self.assertEqual(manifest["mc_version"], "1.21.11")
            self.assertTrue(manifest["decontamination"]["post_write_audit_passed"])
            self.assertEqual(manifest["decontamination"]["reserved_names_count"], 30)

            # Verify manifest.json written on disk and all SHA-256 hashes match
            mp = out_dir / "manifest.json"
            self.assertTrue(mp.exists())
            on_disk = json.loads(mp.read_text(encoding="utf-8"))

            flt = ced.DecontaminationFilter()
            for ds_key, ds_info in on_disk["datasets"].items():
                p = Path(ds_info["path"])
                self.assertTrue(p.exists(), f"Missing output file: {p}")
                self.assertEqual(ds_info["bytes"], p.stat().st_size)
                self.assertEqual(ds_info["sha256"], ced.sha256_file(p))
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), ds_info["rows"])
                for ln in lines:
                    self.assertIsNone(flt.check_text(ln), f"Leakage in {ds_key}: {ln[:120]}")

            # Check facts contain 1.21.11 key mechanics and accurate tool tier ordering
            facts_txt = (out_dir / "mc_1_21_11_facts_midtrain.jsonl").read_text(encoding="utf-8")
            for kw in ("copper_pickaxe", "happy_ghast", "crafter", "mace", "breeze_rod"):
                self.assertIn(kw, facts_txt)
            self.assertNotIn("cobweb (Cobweb, dureté 4) exige au minimum copper_sword", facts_txt)
            self.assertGreater(on_disk["datasets"]["mc_1_21_11_facts_midtrain"]["rows"], 1500)
            self.assertEqual(on_disk["datasets"]["mc_exact_arith_solver"]["rows"], 350)
            self.assertGreater(on_disk["datasets"]["oasst1_persona_speech_acts"]["rows"], 800)
            self.assertEqual(on_disk["datasets"]["gsm8k_mc_math_reasoning"]["status"], "skipped_hf")

    def test_06_real_external_dir_integrity(self) -> None:
        """If `data/omega_v7/external/manifest.json` exists, verify hashes & zero leakage."""
        ext_dir = ROOT / "data" / "omega_v7" / "external"
        mp = ext_dir / "manifest.json"
        if not mp.exists():
            self.skipTest("data/omega_v7/external/manifest.json not yet generated")
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        self.assertEqual(manifest["mc_version"], "1.21.11")
        self.assertTrue(manifest["decontamination"]["post_write_audit_passed"])
        self.assertEqual(manifest["cross_check_dsl_names"]["discrepancies_total"], 0)
        flt = ced.DecontaminationFilter()
        for ds_key, info in manifest["datasets"].items():
            p = ext_dir / info["filename"]
            self.assertTrue(p.exists(), f"Missing {p}")
            self.assertEqual(info["bytes"], p.stat().st_size)
            self.assertEqual(info["sha256"], ced.sha256_file(p))
            with p.open("r", encoding="utf-8") as fh:
                n = 0
                for ln in fh:
                    if not ln.strip():
                        continue
                    n += 1
                    self.assertIsNone(flt.check_text(ln), f"Leakage in real {ds_key}")
            self.assertEqual(n, info["rows"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
