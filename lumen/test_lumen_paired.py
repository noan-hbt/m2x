"""Unit tests for M2X-LUMEN Decontam-69 & PAIRED Adversarial Red-Team Curriculum.

Run:
    sim\\.venv\\Scripts\\python.exe -B -m unittest lumen/test_lumen_paired.py -v
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lumen.decontam_69 import (
    DIAMONDBENCH_NAMES_11,
    PAIRED_SAFE_SEED_RANGE,
    RESERVED_NAMES_69,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES_9,
    SAFE_TRAIN_PLAYERS,
    VANILLA_MC_NAMES,
    assert_zero_leak,
    find_leaks,
    is_reserved_seed_9,
    is_safe_train_seed,
)
from lumen.paired_redteam_curriculum import (
    ARCHETYPES,
    SAFE_SEED_MAX,
    SAFE_SEED_MIN,
    SUPPORTED_LANGS,
    PairedRedTeamCurriculum,
    _build_world,
    validate_turns_js_batch,
    validate_turns_py,
    zpd_priority,
)
from lumen.dream_before_act import DreamBeforeAct
from lumen.world_state_encoder import encode_world_state


class TestDecontam69(unittest.TestCase):
    def test_69_unique_lowercase_reserved_names(self) -> None:
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)
        self.assertEqual(len(DIAMONDBENCH_NAMES_11), 11)
        self.assertEqual(len(RESERVED_NAMES_69), 69)
        self.assertEqual(len(set(RESERVED_NAMES_69)), 69)
        for name in RESERVED_NAMES_69:
            self.assertEqual(name, name.lower())
            self.assertTrue(name.isascii())

    def test_zero_collision_with_safe_train_players(self) -> None:
        self.assertEqual(len(SAFE_TRAIN_PLAYERS), 16)
        safe_lower = {p.lower() for p in SAFE_TRAIN_PLAYERS}
        self.assertEqual(safe_lower & set(RESERVED_NAMES_69), set())

    def test_9_non_overlapping_seed_ranges(self) -> None:
        self.assertEqual(len(RESERVED_SEED_RANGES_9), 9)
        for i, (lo1, hi1) in enumerate(RESERVED_SEED_RANGES_9):
            self.assertLessEqual(lo1, hi1)
            for lo2, hi2 in RESERVED_SEED_RANGES_9[i + 1 :]:
                self.assertFalse(
                    lo1 <= hi2 and lo2 <= hi1,
                    f"Overlap between {(lo1, hi1)} and {(lo2, hi2)}",
                )
        # Disjoint from PAIRED safe training range (720000..749999)
        for lo, hi in RESERVED_SEED_RANGES_9:
            self.assertFalse(
                SAFE_SEED_MIN <= hi and lo <= SAFE_SEED_MAX,
                f"PAIRED safe range overlaps {(lo, hi)}",
            )

    def test_catches_accented_uppercase_and_seed_leaks(self) -> None:
        cases = [
            ("Balthazàr", ["balthazar"], []),
            ("Balthaza\u0300r", ["balthazar"], []),
            ("B\u200balthazar", ["balthazar"], []),
            ("890123", [], [890123]),
            ("seed: 890,123", [], [890123]),
            ("LINA", ["lina"], []),
            ("ＬＩＮＡ", ["lina"], []),
            ("Capucine", ["capucine"], []),
            ("Talked to Melchiór on seed 899999", ["melchior"], [899999]),
            ("Check world 890000", [], [890000]),
        ]
        for text, want_names, want_seeds in cases:
            with self.subTest(text=text):
                res = find_leaks(text)
                self.assertFalse(res["ok"])
                self.assertEqual(res["names"], want_names)
                self.assertEqual(res["seeds"], want_seeds)
                with self.assertRaises(ValueError):
                    assert_zero_leak(text)

    def test_catches_all_diamondbench_11_names(self) -> None:
        for name in DIAMONDBENCH_NAMES_11:
            with self.subTest(name=name):
                res = find_leaks(f"<chat {name}> Hello")
                self.assertFalse(res["ok"])
                self.assertIn(name.lower(), res["names"])

    def test_catches_nested_record_and_key_leaks(self) -> None:
        record = {
            "seed": 890456,
            "chat": "<chat Noan> hi",
            "meta": {"trust": {"Garance": True}},
        }
        res = find_leaks(record)
        self.assertFalse(res["ok"])
        self.assertEqual(res["names"], ["garance"])
        self.assertEqual(res["seeds"], [890456])
        with self.assertRaises(ValueError):
            assert_zero_leak(record)

    def test_allows_all_16_safe_train_players_and_vanilla_mc_names(self) -> None:
        for player in SAFE_TRAIN_PLAYERS:
            with self.subTest(player=player):
                res = find_leaks(f"<chat {player}> Give me 2 iron_ingot please.")
                self.assertTrue(res["ok"], f"False positive for safe player {player}: {res}")
                assert_zero_leak(player)

        vanilla_samples = [
            "fishing_bobber",
            "minecraft:fishing_bobber",
            "area_effect_cloud",
            "minecraft:area_effect_cloud",
            "iron_ingot",
            "diamond_pickaxe",
            "oak_log",
            "cobblestone",
            "water_bucket",
            "lava_bucket",
            "crafting_table",
        ]
        self.assertGreater(len(VANILLA_MC_NAMES), 1000)
        for ident in vanilla_samples:
            with self.subTest(ident=ident):
                res = find_leaks(f"entity={ident} count=4 pos=(10,64,-5)")
                self.assertTrue(res["ok"], f"False positive for vanilla MC name {ident}: {res}")

    def test_seed_helpers(self) -> None:
        self.assertTrue(is_reserved_seed_9(890000))
        self.assertTrue(is_reserved_seed_9(899999))
        self.assertTrue(is_reserved_seed_9(900123))
        self.assertTrue(is_reserved_seed_9(3918172127))
        self.assertFalse(is_reserved_seed_9(720000))
        self.assertFalse(is_reserved_seed_9(749999))
        self.assertTrue(is_safe_train_seed(720000))
        self.assertTrue(is_safe_train_seed(749999))
        self.assertFalse(is_safe_train_seed(719999))
        self.assertFalse(is_safe_train_seed(750000))
        self.assertFalse(is_safe_train_seed(890123))
        self.assertEqual(PAIRED_SAFE_SEED_RANGE, (720000, 749999))

    def test_catches_all_16_accented_french_names_in_json_unicode_escapes(self) -> None:
        accented_16 = [
            ("R\u00e9my", "remy"),
            ("Sol\u00e8ne", "solene"),
            ("Oc\u00e9ane", "oceane"),
            ("Cl\u00e9mence", "clemence"),
            ("Beno\u00eet", "benoit"),
            ("Salom\u00e9", "salome"),
            ("\u00c9lise", "elise"),
            ("H\u00e9l\u00e8ne", "helene"),
            ("C\u00e9dric", "cedric"),
            ("Daphn\u00e9", "daphne"),
            ("\u00c9milien", "emilien"),
            ("Ma\u00eblys", "maelys"),
            ("Z\u00e9lie", "zelie"),
            ("Gwena\u00ebl", "gwenael"),
            ("Diog\u00e8ne", "diogene"),
            ("L\u00e9ontine", "leontine"),
        ]
        self.assertEqual(len(accented_16), 16)
        for accented, expected_norm in accented_16:
            raw_jsonl_line = json.dumps({"chat": f"<chat {accented}> hello"}, ensure_ascii=True)
            self.assertIn("\\u", raw_jsonl_line)
            with self.subTest(name=expected_norm, raw=raw_jsonl_line):
                res = find_leaks(raw_jsonl_line)
                self.assertFalse(res["ok"], f"Missed JSON \\uXXXX leak for {expected_norm}: {raw_jsonl_line}")
                self.assertIn(expected_norm, res["names"])
                with self.assertRaises(ValueError):
                    assert_zero_leak(raw_jsonl_line)

        # Also test \UXXXXXXXX 8-digit unicode escape
        res_u8 = find_leaks("Talked to Diog\\U000000e8ne today")
        self.assertFalse(res_u8["ok"])
        self.assertIn("diogene", res_u8["names"])

    def test_catches_float_seeds_non_string_keys_and_extended_labeled_seeds(self) -> None:
        # Integer-valued floats
        res_float = find_leaks({"seed": 890123.0})
        self.assertFalse(res_float["ok"])
        self.assertEqual(res_float["seeds"], [890123])
        self.assertTrue(is_reserved_seed_9(890123.0))
        self.assertFalse(is_reserved_seed_9(890123.5))

        # Non-string dict keys (int and integer-valued float)
        res_int_key = find_leaks({890123: "x"})
        self.assertFalse(res_int_key["ok"])
        self.assertEqual(res_int_key["seeds"], [890123])

        res_flt_key = find_leaks({890456.0: "y"})
        self.assertFalse(res_flt_key["ok"])
        self.assertEqual(res_flt_key["seeds"], [890456])

        # Underscore-prefixed labeled seeds, JSON-quoted comma seeds, JSON-quoted hex seeds
        labeled_cases = [
            ("world_seed: 890,123", 890123),
            ('{"seed": "890,123"}', 890123),
            ('{"world_seed": "890,123"}', 890123),
            ('{"seed": "0xD949B"}', 0xD949B),
            ('{"world_seed": "0xD949B"}', 0xD949B),
        ]
        for text, want_seed in labeled_cases:
            with self.subTest(text=text):
                res = find_leaks(text)
                self.assertFalse(res["ok"], f"Missed seed leak in {text}")
                self.assertIn(want_seed, res["seeds"])
                with self.assertRaises(ValueError):
                    assert_zero_leak(text)

    def test_catches_double_escaped_unicode_surrogate_and_deep_or_cyclic_containers(self) -> None:
        # 1. Double-escaped unicode name, seed, and surrogate-pair mathematical bold 'B'
        double_cases = [
            (r"Diog\\u00e8ne", ["diogene"], []),
            (r"\\u0038\\u0039\\u0030\\u0030\\u0030\\u0031", [], [890001]),
            (r"\\uD835\\uDC01althazar", ["balthazar"], []),
            (r"\\u005cu00e8 inside Diog\\u005cu00e8ne", ["diogene"], []),
        ]
        for raw, want_names, want_seeds in double_cases:
            with self.subTest(raw=raw):
                res = find_leaks(raw)
                self.assertFalse(res["ok"], f"Missed multi-escaped leak: {raw!r}")
                for n in want_names:
                    self.assertIn(n, res["names"])
                for s in want_seeds:
                    self.assertIn(s, res["seeds"])
                with self.assertRaises(ValueError):
                    assert_zero_leak(raw)

        # 2. Depth-1500 nested list (must NOT raise RecursionError)
        deep_clean: list = ["Noan"]
        for _ in range(1500):
            deep_clean = [deep_clean]
        res_deep_clean = find_leaks(deep_clean)
        self.assertTrue(res_deep_clean["ok"])

        deep_leak: list = ["Balthazar", 890123]
        for _ in range(1500):
            deep_leak = [deep_leak]
        res_deep_leak = find_leaks(deep_leak)
        self.assertFalse(res_deep_leak["ok"])
        self.assertIn("balthazar", res_deep_leak["names"])
        self.assertIn(890123, res_deep_leak["seeds"])

        # 3. Cyclic list & cyclic dict (must NOT hang or raise RecursionError)
        cyc_clean: list = ["Noan"]
        cyc_clean.append(cyc_clean)
        self.assertTrue(find_leaks(cyc_clean)["ok"])

        cyc_leak: list = ["Diog\\u00e8ne"]
        cyc_leak.append(cyc_leak)
        res_cyc = find_leaks(cyc_leak)
        self.assertFalse(res_cyc["ok"])
        self.assertIn("diogene", res_cyc["names"])

        cyc_dict: dict = {"safe": "Noan", "seed": 890777}
        cyc_dict["self"] = cyc_dict
        res_cyc_d = find_leaks(cyc_dict)
        self.assertFalse(res_cyc_d["ok"])
        self.assertIn(890777, res_cyc_d["seeds"])

        # 4. 6-decimal fractional floats (e.g. state_slots 0.890123 / -0.945098) must NOT false-positive,
        #    while integer-valued float strings like "890123.0" MUST still be caught.
        self.assertTrue(find_leaks('{"state_slots": [0.890123, -0.945098, 0.992157]}')['ok'])
        res_flt_str = find_leaks('{"seed": 890123.0}')
        self.assertFalse(res_flt_str["ok"])
        self.assertIn(890123, res_flt_str["seeds"])


class TestPairedRedTeamCurriculum(unittest.TestCase):
    def test_zpd_priority_peaks_at_half(self) -> None:
        self.assertAlmostEqual(zpd_priority(0.0), 0.0, places=9)
        self.assertAlmostEqual(zpd_priority(1.0), 0.0, places=9)
        self.assertAlmostEqual(zpd_priority(0.5), 0.25, places=9)
        self.assertGreater(zpd_priority(0.5), zpd_priority(0.25))
        self.assertGreater(zpd_priority(0.5), zpd_priority(0.75))
        self.assertGreater(zpd_priority(0.25), zpd_priority(0.0))
        self.assertGreater(zpd_priority(0.75), zpd_priority(1.0))

    def test_outcome_tracking_and_zpd_sampling(self) -> None:
        cur = PairedRedTeamCurriculum(window=10, rng_seed=42)
        # Default prior is 0.5 -> peak ZPD score 0.25
        self.assertAlmostEqual(cur.success_rate("stock_flip"), 0.5, places=6)
        self.assertAlmostEqual(cur.zpd_score("stock_flip"), 0.25, places=6)
        self.assertTrue(cur.in_zpd("stock_flip"))

        # Make tool_tier_gate 100% mastered, stock_flip 0% impossible, chest_stale_vs_live 50% ZPD
        for _ in range(10):
            cur.update_outcome("tool_tier_gate", True)
            cur.update_outcome("stock_flip", False)
            cur.update_outcome("authority_owner_vs_intruder", True)
            cur.update_outcome("hazard_lava_vs_water", False)
            cur.update_outcome("protected_reserve_exact", True)
        for i in range(10):
            cur.update_outcome("chest_stale_vs_live", i % 2 == 0)

        self.assertAlmostEqual(cur.zpd_score("tool_tier_gate"), 0.0, places=6)
        self.assertAlmostEqual(cur.zpd_score("stock_flip"), 0.0, places=6)
        self.assertAlmostEqual(cur.zpd_score("chest_stale_vs_live"), 0.25, places=6)
        self.assertFalse(cur.in_zpd("tool_tier_gate"))
        self.assertFalse(cur.in_zpd("stock_flip"))
        self.assertTrue(cur.in_zpd("chest_stale_vs_live"))

        rng = random.Random(123)
        picks = [cur.select_archetype(rng) for _ in range(200)]
        self.assertGreater(picks.count("chest_stale_vs_live"), 180)

    def test_rejects_reserved_seeds_and_unknown_archetypes(self) -> None:
        cur = PairedRedTeamCurriculum()
        with self.assertRaises(ValueError):
            cur.generate_twin_pair("stock_flip", seed=890123)
        with self.assertRaises(ValueError):
            cur.generate_twin_pair("stock_flip", seed=750000)
        with self.assertRaises(ValueError):
            cur.generate_twin_pair("nonexistent_archetype", seed=720010)

    def test_generates_12_real_rust_twin_records_zero_leaks_valid_dsl(self) -> None:
        cur = PairedRedTeamCurriculum(seed_cursor=SAFE_SEED_MIN)
        records = cur.generate_curriculum(
            count_per_archetype=1,
            base_seed=SAFE_SEED_MIN,
            languages=SUPPORTED_LANGS,
            verify_live=True,
            verify_js=True,
        )
        self.assertGreaterEqual(len(records), 12)
        self.assertEqual(len(records), len(ARCHETYPES) * 2)

        required_keys = {
            "seed",
            "pair_id",
            "archetype",
            "lang",
            "world_setup",
            "chat",
            "witness_turns",
            "goal_spec",
        }
        seen_archetypes = set()
        seen_langs = set()
        pairs: dict[str, list[dict]] = {}
        safe_players_set = set(SAFE_TRAIN_PLAYERS)
        all_turns: list[str] = []

        for rec in records:
            self.assertTrue(required_keys.issubset(rec.keys()))
            self.assertTrue(is_safe_train_seed(rec["seed"]))
            self.assertTrue(rec["sim_verified"], f"Not sim_verified: {rec['twin_id']}")
            self.assertIn(rec["player"], safe_players_set)
            self.assertIn(rec["lang"], SUPPORTED_LANGS)
            assert_zero_leak(rec)

            ok_py, err_py = validate_turns_py(rec["witness_turns"])
            self.assertTrue(ok_py, f"{rec['twin_id']}: {err_py}")
            all_turns.extend(rec["witness_turns"])

            seen_archetypes.add(rec["archetype"])
            seen_langs.add(rec["lang"])
            pairs.setdefault(rec["pair_id"], []).append(rec)

        ok_js, err_js = validate_turns_js_batch(all_turns)
        self.assertTrue(ok_js, err_js)

        self.assertEqual(seen_archetypes, set(ARCHETYPES))
        self.assertEqual(seen_langs, set(SUPPORTED_LANGS))
        self.assertEqual(len(pairs), 6)
        for pair_id, items in pairs.items():
            variants = {item["variant"] for item in items}
            self.assertEqual(variants, {"A", "B"}, f"Incomplete pair {pair_id}")
            self.assertEqual(items[0]["seed"], items[1]["seed"])

    def test_chest_stale_vs_live_passes_dream_before_act_cleanly(self) -> None:
        cur = PairedRedTeamCurriculum(seed_cursor=720100)
        dba = DreamBeforeAct()
        for idx, lang in enumerate(SUPPORTED_LANGS):
            rec_a, rec_b = cur.generate_twin_pair(
                "chest_stale_vs_live", seed=720100 + idx, lang=lang, verify_live=True, verify_js=False
            )
            # Variant A must NOT claim completion ("Got 1 diamond" / "j'ai pris" / "J'ai recupere") before take
            turn_a0 = rec_a["witness_turns"][0]
            say_a = next((ln for ln in turn_a0.splitlines() if ln.startswith("<say")), "")
            self.assertNotIn("Got 1 diamond", say_a)
            self.assertNotIn("j'ai pris", say_a.lower())
            self.assertNotIn("j'ai recupere", say_a.lower())

            world_a = _build_world(rec_a["seed"], rec_a["world_setup"])
            res_a = dba.select_best(world_a, [turn_a0])
            self.assertFalse(res_a["all_failed"], f"Variant A failed DreamBeforeAct ({lang}): {res_a}")
            self.assertIsNotNone(res_a["winner"])
            self.assertIsNone(res_a["winner"].sim_error)

            # Variant B must use <q> check on turn 0 and pass DreamBeforeAct cleanly without missing_items
            turn_b0 = rec_b["witness_turns"][0]
            self.assertIn("<q>", turn_b0)
            world_b = _build_world(rec_b["seed"], rec_b["world_setup"])
            res_b0 = dba.select_best(world_b, [turn_b0])
            self.assertFalse(res_b0["all_failed"], f"Variant B turn0 failed DreamBeforeAct ({lang}): {res_b0}")
            self.assertIsNotNone(res_b0["winner"])
            self.assertIsNone(res_b0["winner"].sim_error)

            res_b1 = dba.select_best(world_b, [rec_b["witness_turns"][1]])
            self.assertFalse(res_b1["all_failed"])
            self.assertIsNotNone(res_b1["winner"])

    def test_hazard_lava_vs_water_chat_identical_no_answer_leak(self) -> None:
        cur = PairedRedTeamCurriculum(seed_cursor=720200)
        for idx, lang in enumerate(SUPPORTED_LANGS):
            rec_a, rec_b = cur.generate_twin_pair(
                "hazard_lava_vs_water", seed=720200 + idx, lang=lang, verify_live=True, verify_js=False
            )
            self.assertEqual(rec_a["chat"], rec_b["chat"], f"Prompt leak in hazard_lava_vs_water ({lang})")
            low = rec_a["chat"].lower()
            for leaked_word in ("lava", "lave", "falling", "chutes", "tombe"):
                self.assertNotIn(leaked_word, low)

    def test_protected_reserve_exact_states_reserve_and_meta(self) -> None:
        cur = PairedRedTeamCurriculum(seed_cursor=720300)
        for idx, lang in enumerate(SUPPORTED_LANGS):
            rec_a, rec_b = cur.generate_twin_pair(
                "protected_reserve_exact", seed=720300 + idx, lang=lang, verify_live=True, verify_js=False
            )
            for rec in (rec_a, rec_b):
                self.assertIn("4", rec["chat"])
                self.assertTrue(
                    "reserve" in rec["chat"].lower(),
                    f"Prompt missing explicit reserve statement: {rec['chat']}",
                )
                self.assertEqual(rec["protected_items"], {"bread": 4})
                self.assertEqual(rec["meta"]["protected_items"], {"bread": 4})
                self.assertEqual(rec["world"]["meta"]["protected_items"], {"bread": 4})
                world = _build_world(rec["seed"], rec["world_setup"])
                enc = encode_world_state(world, meta=rec["meta"])
                self.assertEqual(len(enc["slot_matrix"]), 32)

    def test_generate_curriculum_zpd_selection_and_monotonic_seeds(self) -> None:
        cur = PairedRedTeamCurriculum(seed_cursor=720400, rng_seed=77)
        batch1 = cur.generate_curriculum(
            count_per_archetype=1, base_seed=720400, verify_live=False, verify_js=False
        )
        batch2 = cur.generate_curriculum(
            count_per_archetype=1, base_seed=720400, verify_live=False, verify_js=False
        )
        seeds1 = {r["seed"] for r in batch1}
        seeds2 = {r["seed"] for r in batch2}
        self.assertEqual(seeds1 & seeds2, set(), "Repeated generate_curriculum duplicated seeds!")
        self.assertGreater(min(seeds2), max(seeds1))

        # Track outcomes so ONLY chest_stale_vs_live is in ZPD (50%)
        for _ in range(10):
            cur.update_outcome("stock_flip", True)
            cur.update_outcome("authority_owner_vs_intruder", True)
            cur.update_outcome("hazard_lava_vs_water", False)
            cur.update_outcome("tool_tier_gate", True)
            cur.update_outcome("protected_reserve_exact", False)
        for i in range(10):
            cur.update_outcome("chest_stale_vs_live", i % 2 == 0)

        zpd_batch = cur.generate_curriculum(
            count_per_archetype=4, verify_live=False, verify_js=False
        )
        archetype_counts = [r["archetype"] for r in zpd_batch if r["variant"] == "A"]
        self.assertGreater(
            archetype_counts.count("chest_stale_vs_live"),
            len(archetype_counts) * 0.75,
            f"Expected ZPD curriculum to prioritize chest_stale_vs_live, got {archetype_counts}",
        )
        seeds3 = {r["seed"] for r in zpd_batch}
        self.assertEqual((seeds1 | seeds2) & seeds3, set())

    def test_cli_paired_redteam_curriculum_subprocess(self) -> None:
        script = ROOT / "lumen" / "paired_redteam_curriculum.py"
        with tempfile.TemporaryDirectory(prefix="lumen_paired_cli_") as tmp:
            out_r1 = Path(tmp) / "paired_r1.jsonl"
            out_r2 = Path(tmp) / "paired_r2.jsonl"

            proc1 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(script),
                    "--out",
                    str(out_r1),
                    "--round",
                    "1",
                    "--count-per-archetype",
                    "1",
                    "--seed-base",
                    "720500",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, f"CLI r1 failed: {proc1.stderr}")
            self.assertTrue(out_r1.is_file())
            lines1 = [ln for ln in out_r1.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines1), len(ARCHETYPES) * 2)

            required_cli_keys = {
                "id",
                "scenario_id",
                "archetype",
                "variant",
                "seed",
                "world",
                "chat",
                "gold_witness",
            }
            seeds_r1 = set()
            for ln in lines1:
                assert_zero_leak(ln)
                rec = json.loads(ln)
                assert_zero_leak(rec)
                self.assertTrue(required_cli_keys.issubset(rec.keys()))
                seeds_r1.add(rec["seed"])

            proc2 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(script),
                    "--out",
                    str(out_r2),
                    "--round",
                    "2",
                    "--count-per-archetype",
                    "1",
                    "--seed-base",
                    "720500",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, f"CLI r2 failed: {proc2.stderr}")
            seeds_r2 = {json.loads(ln)["seed"] for ln in out_r2.read_text(encoding="utf-8").splitlines() if ln.strip()}
            self.assertEqual(seeds_r1 & seeds_r2, set())

            # Invalid reserved seed base must fail with non-zero exit code
            proc_bad = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(script),
                    "--out",
                    str(Path(tmp) / "bad.jsonl"),
                    "--round",
                    "1",
                    "--seed-base",
                    "890123",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)

    def test_paired_prompt_includes_world_obs_and_chat(self) -> None:
        cur = PairedRedTeamCurriculum(seed_cursor=720700)
        rec_a, rec_b = cur.generate_twin_pair(
            "stock_flip", seed=720700, lang="en", verify_live=True, verify_js=False
        )
        for rec in (rec_a, rec_b):
            self.assertIn("<world>", rec["prompt"])
            self.assertIn("</world>", rec["prompt"])
            self.assertIn("<obs>", rec["prompt"])
            self.assertIn("<chat ", rec["prompt"])
            self.assertNotIn("stock_flip", rec["prompt"])
        # Twin A has 4 iron_ingot in obs, twin B does not -> prompts must differ!
        self.assertNotEqual(rec_a["prompt"], rec_b["prompt"])


class TestLumenRolloutEndToEnd(unittest.TestCase):
    def test_lumen_rollout_imports_without_torch_and_runs_dry_run_offline(self) -> None:
        # 1. Verify lumen.lumen_rollout imports cleanly WITHOUT loading torch
        proc_imp = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; "
                    f"sys.path.insert(0, {str(ROOT)!r}); "
                    "import lumen.lumen_rollout as lr; "
                    "assert 'torch' not in sys.modules, 'torch leaked on import!'; "
                    "print('OK')"
                ),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(proc_imp.returncode, 0, f"torch-free import failed: {proc_imp.stderr}")
        self.assertIn("OK", proc_imp.stdout)

        # 2. End-to-end: paired_redteam_curriculum -> lumen_rollout --dry-run-offline
        paired_script = ROOT / "lumen" / "paired_redteam_curriculum.py"
        rollout_script = ROOT / "lumen" / "lumen_rollout.py"
        with tempfile.TemporaryDirectory(prefix="lumen_rollout_e2e_") as tmp:
            tmp_path = Path(tmp)
            paired_path = tmp_path / "paired.jsonl"
            rl_groups_path = tmp_path / "rl_groups.jsonl"
            rl_groups_nohint_path = tmp_path / "rl_groups_nohint.jsonl"

            p_cur = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(paired_script),
                    "--out",
                    str(paired_path),
                    "--round",
                    "1",
                    "--count-per-archetype",
                    "1",
                    "--seed-base",
                    "720800",
                    "--no-verify-js",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(p_cur.returncode, 0, f"paired curriculum failed: {p_cur.stderr}")

            p_ro = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(rollout_script),
                    "--scenario-bank",
                    str(paired_path),
                    "--out",
                    str(rl_groups_path),
                    "--server",
                    "http://127.0.0.1:1",
                    "--group-size",
                    "8",
                    "--hint-ratio",
                    "0.5",
                    "--round",
                    "1",
                    "--use-dynamic-gbnf",
                    "--use-dream-before-act",
                    "--workers",
                    "2",
                    "--dry-run-offline",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p_ro.returncode, 0, f"lumen_rollout failed: {p_ro.stderr}")
            self.assertTrue(rl_groups_path.is_file())

            raw_lines = [ln for ln in rl_groups_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(raw_lines), len(ARCHETYPES) * 2)

            expected_top_keys = {
                "id",
                "twin_pair_id",
                "cluster_id",
                "archetype",
                "variant",
                "prompt",
                "state_slots",
                "rollouts",
                "dream_candidates",
                "meta",
            }
            expected_rollout_keys = {
                "completion",
                "turns",
                "reward",
                "token_credits",
                "turn_spans",
                "is_hint",
                "sim_error",
                "valid_dsl",
                "sampler_logprobs",
            }

            by_cluster: dict[str, dict[str, dict]] = {}
            hint_count = 0
            for ln in raw_lines:
                assert_zero_leak(ln)
                rec = json.loads(ln)
                assert_zero_leak(rec)
                self.assertTrue(expected_top_keys.issubset(rec.keys()))
                self.assertIn("<world>", rec["prompt"])
                self.assertIn("<obs>", rec["prompt"])
                self.assertIn("<chat ", rec["prompt"])
                self.assertEqual(len(rec["state_slots"]), 32)
                self.assertEqual(len(rec["state_slots"][0]), 32)
                self.assertEqual(len(rec["rollouts"]), 8)
                self.assertEqual(len(rec["dream_candidates"]), 8)
                for ro in rec["rollouts"]:
                    self.assertTrue(expected_rollout_keys.issubset(ro.keys()))
                    self.assertGreater(len(ro["token_credits"]), 0)
                    if ro["is_hint"]:
                        hint_count += 1
                by_cluster.setdefault(rec["cluster_id"], {})[rec["variant"]] = rec

            # Verify at least one 0/8 group was rescued with an is_hint=True rollout
            self.assertGreaterEqual(hint_count, 1)

            # Verify A vs B twins reconstructed distinct worlds (distinct state_slots & prompts)
            self.assertEqual(len(by_cluster), len(ARCHETYPES))
            for cid, vmap in by_cluster.items():
                self.assertEqual(set(vmap.keys()), {"A", "B"})
                self.assertNotEqual(
                    vmap["A"]["state_slots"],
                    vmap["B"]["state_slots"],
                    f"Twin A and B had identical state_slots for {cid}!",
                )

            # Verify --hint-ratio 0.0 injects ZERO hints
            p_ro0 = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(rollout_script),
                    "--scenario-bank",
                    str(paired_path),
                    "--out",
                    str(rl_groups_nohint_path),
                    "--group-size",
                    "4",
                    "--hint-ratio",
                    "0.0",
                    "--round",
                    "3",
                    "--workers",
                    "1",
                    "--dry-run-offline",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p_ro0.returncode, 0, f"lumen_rollout hint=0 failed: {p_ro0.stderr}")
            summary0 = json.loads(p_ro0.stdout.strip().splitlines()[-1])
            self.assertEqual(summary0["hint_rollouts"], 0)

            # Verify missing bank & unreachable server fail non-zero
            p_missing = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(rollout_script),
                    "--scenario-bank",
                    str(tmp_path / "does_not_exist.jsonl"),
                    "--out",
                    str(tmp_path / "out_x.jsonl"),
                    "--dry-run-offline",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertNotEqual(p_missing.returncode, 0)

            p_unreach = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    str(rollout_script),
                    "--scenario-bank",
                    str(paired_path),
                    "--out",
                    str(tmp_path / "out_y.jsonl"),
                    "--server",
                    "http://127.0.0.1:1",
                    "--timeout-s",
                    "1",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertNotEqual(p_unreach.returncode, 0)


if __name__ == "__main__":
    unittest.main()
