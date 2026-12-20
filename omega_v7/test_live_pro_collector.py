"""M2X OMEGA v7.1 — Comprehensive Unit Tests for `live_pro_collector.py` & `mirror_calibrator.py`.

Run with:
    sim/.venv/Scripts/python.exe -B omega_v7/test_live_pro_collector.py
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from omega_v7.live_pro_collector import (  # noqa: E402
    DEFAULT_PRO_BOTS,
    IsolatedProMCServer,
    JsDslValidator,
    MISSION_CATEGORIES,
    MISSIONS_BY_ID,
    PRO_MISSIONS,
    ProTeacherBrain,
    TEACHER_SPECS,
    append_verified_records,
    build_teacher_command,
    check_say_before_act_lines,
    dual_validate_turn,
    run_dry_run_sim_episode,
    sanitize_teacher_output,
    validate_missions_disjoint,
    verify_recorded_episode,
)
from omega_v7.mirror_calibrator import (  # noqa: E402
    ACTION_FAMILIES,
    BACKOFF_MIN_OBS,
    build_calibration_probes,
    build_offline_prior_calibration,
    classify_discrepancy,
    fit_calibration_model,
    normalize_fail_cause,
    run_sim_probe,
    sample_perturbation,
)


class TestMissionLibraryDisjointness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.decontam = DecontaminationIndex(ROOT)

    def test_all_six_categories_covered(self) -> None:
        present = {m.category for m in PRO_MISSIONS}
        self.assertEqual(present, set(MISSION_CATEGORIES))
        self.assertGreaterEqual(len(PRO_MISSIONS), 12)

    def test_zero_reserved_names_or_seeds(self) -> None:
        reserved_low = {n.lower() for n in RESERVED_PLAYER_NAMES}
        for bn in DEFAULT_PRO_BOTS:
            self.assertNotIn(bn.lower(), reserved_low)
        for m in PRO_MISSIONS:
            self.assertTrue(is_valid_train_seed(m.seed, split="sft"), f"Bad seed {m.seed} in {m.mission_id}")
            self.assertFalse(is_reserved_seed(m.seed), f"Reserved seed {m.seed} in {m.mission_id}")
            self.assertIn(m.player_name, SAFE_TRAIN_PLAYERS)
            self.assertNotIn(m.player_name.lower(), reserved_low)
            for _, spk, _ in m.partner_chats:
                self.assertNotIn(spk.lower(), reserved_low)

    def test_full_decontamination_index_check(self) -> None:
        res = validate_missions_disjoint(PRO_MISSIONS, decontam_index=self.decontam)
        self.assertTrue(res["ok"], f"Mission disjointness issues: {res['issues']}")
        self.assertEqual(res["checked"], len(PRO_MISSIONS))

    def test_isolated_server_ops_json_zero_reserved_names(self) -> None:
        srv = IsolatedProMCServer(port=25590, seed=201001, bot_names=DEFAULT_PRO_BOTS)
        ops = srv.build_ops_json()
        reserved_low = {n.lower() for n in RESERVED_PLAYER_NAMES}
        names = [e["name"] for e in ops]
        for bn in DEFAULT_PRO_BOTS:
            self.assertIn(bn, names)
        for n in names:
            self.assertNotIn(n.lower(), reserved_low)


class TestTeacherCliConstruction(unittest.TestCase):
    def test_helium_command_model_before_p(self) -> None:
        argv, stdin = build_teacher_command("helium", "test prompt")
        self.assertIsNone(stdin)
        self.assertEqual(argv[0], "agy")
        self.assertIn("--model", argv)
        self.assertIn("gemini-helium-high", argv)
        self.assertIn("--disable-slash-commands", argv)
        self.assertIn("--output-format", argv)
        self.assertIn("text", argv)
        self.assertIn("-p", argv)
        self.assertLess(argv.index("--model"), argv.index("-p"), "--model MUST precede -p for agy!")
        self.assertEqual(argv[argv.index("--model") + 1], "gemini-helium-high")
        self.assertEqual(argv[argv.index("-p") + 1], "test prompt")

    def test_neon_command_model_before_p(self) -> None:
        argv, stdin = build_teacher_command("neon", "progression prompt")
        self.assertIsNone(stdin)
        self.assertEqual(argv[0], "agy")
        self.assertLess(argv.index("--model"), argv.index("-p"), "--model MUST precede -p for agy!")
        self.assertEqual(argv[argv.index("--model") + 1], "gemini-4-neon")
        self.assertIn("--disable-slash-commands", argv)
        self.assertEqual(argv[argv.index("--output-format") + 1], "text")

    def test_astra_codex_command(self) -> None:
        argv, stdin = build_teacher_command("astra", "hard architecture prompt")
        self.assertEqual(argv[:4], ["codex", "exec", "-m", "gpt-6.3-astra"])
        self.assertEqual(stdin, "hard architecture prompt")

    def test_claude_and_openrouter_strictly_forbidden(self) -> None:
        for bad in ("claude", "claude-opus-5-5", "anthropic", "openrouter"):
            with self.assertRaises(ValueError):
                build_teacher_command(bad, "hi")
            with self.assertRaises(ValueError):
                build_teacher_command("helium", "hi", model_override=bad)
            with self.assertRaises(ValueError):
                ProTeacherBrain("helium", model_override=bad)

        # Confirm registry itself has zero forbidden providers
        for k, spec in TEACHER_SPECS.items():
            combined = f"{k} {spec['cli']} {spec['model']}".lower()
            self.assertNotIn("claude", combined)
            self.assertNotIn("anthropic", combined)
            self.assertNotIn("openrouter", combined)


class TestDualParserAndSanitizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jv = JsDslValidator()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.jv.close()

    def test_sanitize_reorders_say_before_act_and_strips_fences(self) -> None:
        raw = (
            "```dsl\n"
            "<think> 3 cobbles proches\n"
            "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 30s\n"
            "<say> ok je prends la pierre\n"
            "<eot>\n"
            "```"
        )
        clean = sanitize_teacher_output(raw)
        lines = clean.splitlines()
        self.assertTrue(check_say_before_act_lines(lines))
        self.assertLess(lines.index("<say> ok je prends la pierre"), lines.index("<act> mine stone n=3 expect: have(cobblestone)>=+3 in 30s"))
        v = dual_validate_turn(clean, ctx=None, js_validator=self.jv)
        self.assertTrue(v["ok"], v)
        self.assertTrue(v["py_ok"] and v["js_ok"])

    def test_dual_validate_rejects_invalid_verb_and_say_after_act(self) -> None:
        bad_order = "<act> chop expect: have(tag:logs)>=+4 in 30s\n<say> apres coup\n<eot>"
        v1 = dual_validate_turn(bad_order, ctx=None, js_validator=self.jv)
        self.assertFalse(v1["ok"])

        bad_verb = "<act> teleport_magic (0,0,0) expect: ok in 5s\n<eot>"
        v2 = dual_validate_turn(bad_verb, ctx=None, js_validator=self.jv)
        self.assertFalse(v2["ok"])
        self.assertFalse(v2["py_ok"])
        self.assertFalse(v2["js_ok"])

    def test_teacher_retry_self_correction(self) -> None:
        calls: List[int] = []

        def flaky_runner(argv: List[str], stdin_text: Optional[str], timeout_s: float) -> str:
            calls.append(1)
            if len(calls) == 1:
                return "<act> nonexistent_verb foo expect: ok in 5s\n<eot>"
            return "<think> je coupe du bois\n<say> c est parti\n<act> chop expect: have(tag:logs)>=+3 in 30s\n<eot>"

        brain = ProTeacherBrain("helium", js_validator=self.jv, runner_fn=flaky_runner, max_retries=2)
        t = brain.turn(["<obs>", "inv - ; free 36/36", "</obs>"], ctx={"refs": {"b": 0, "e": 0, "c": 0}, "players": [], "places": [], "routines": [], "blueprints": []})
        self.assertEqual(len(calls), 2)
        self.assertEqual(brain.retry_count, 1)
        self.assertEqual(brain.fallback_count, 0)
        self.assertIn("<act> chop", t.text)


class TestCognitiveEpisodeRecordingAndExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jv = JsDslValidator()
        cls.decontam = DecontaminationIndex(ROOT)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.jv.close()

    def test_dry_run_sim_episode_export_and_zero_leak_gate(self) -> None:
        scripted_turns = [
            "<think> besoin bois pour pioche\n<say> ok jattaque le chene direct\n<act> chop expect: have(oak_log)>=+4 in 30s\n<eot>",
            "<act> seq[craft oak_planks n=12; craft stick n=4; craft crafting_table; place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 25s\n<eot>",
            "<think> je mine 3 pierres pour upgrade vite\n<act> mine stone n=3 expect: have(cobblestone)>=+3 in 30s\n<eot>",
            "<think> 3 cobbles pretes, pioche pierre\n<say> pioche pierre prete, je passe au charbon\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>",
        ]
        idx = {"i": 0}

        def scripted_runner(argv: List[str], stdin_text: Optional[str], timeout_s: float) -> str:
            i = idx["i"]
            idx["i"] += 1
            if i < len(scripted_turns):
                return scripted_turns[i]
            return "<say> base prete pour la suite\n<eot>"

        mission = MISSIONS_BY_ID["pro_surv_stone_iron"]
        rec = run_dry_run_sim_episode(
            mission,
            teacher="helium",
            max_turns=5,
            js_validator=self.jv,
            decontam_index=self.decontam,
            runner_fn=scripted_runner,
        )

        self.assertTrue(rec["dual_parser_valid"], rec["verification"])
        self.assertTrue(rec["say_before_act_ok"])
        self.assertTrue(rec["obs_from_world"])
        self.assertTrue(rec["decontam_ok"], rec["verification"])
        self.assertFalse(rec["live_verified"])  # dry-run-sim MUST NEVER fake live_verified=True!
        self.assertEqual(rec["mode"], "dry_run_sim")
        self.assertGreaterEqual(rec["verification"]["dual_turns_ok"], 4)

        # Verify loss_weight=0 on all non-model / replayed entries and >0 on model targets
        for ent in rec["stream_entries"]:
            if ent["kind"] in ("world", "obs", "chat", "res", "res_q", "ev", "delta", "mood") or ent["replayed"]:
                self.assertEqual(ent["loss_weight"], 0.0)
            else:
                self.assertEqual(ent["loss_weight"], 1.0)

        # Verify JSONL writer accepts clean record and rejects contaminated record
        with tempfile.TemporaryDirectory() as td:
            out_jsonl = Path(td) / "live_trajectories.jsonl"
            bad_rec = json.loads(json.dumps(rec))
            bad_rec["seed"] = 900001  # Forbidden bench seed!
            bad_rec["text"] += "\n<chat Lina> salut"  # Forbidden bench name!
            bad_rec["verification"] = verify_recorded_episode(bad_rec, js_validator=self.jv, decontam_index=self.decontam)
            bad_rec["decontam_ok"] = bad_rec["verification"]["decontam_ok"]
            self.assertFalse(bad_rec["decontam_ok"])

            written, rejected = append_verified_records([rec, bad_rec], output_path=out_jsonl)
            self.assertEqual(written, 1)
            self.assertEqual(rejected, 1)
            lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            loaded = json.loads(lines[0])
            self.assertEqual(loaded["mission_id"], "pro_surv_stone_iron")


class TestMirrorCalibrator(unittest.TestCase):
    def test_twelve_families_probes_valid_train_seeds_and_sim_execution(self) -> None:
        probes = build_calibration_probes(families=ACTION_FAMILIES, configs_per_family=2, reps=1)
        self.assertEqual(len(probes), 24)
        seen_fams = {p.family for p in probes}
        self.assertEqual(seen_fams, set(ACTION_FAMILIES))
        for pr in probes:
            self.assertTrue(is_valid_train_seed(pr.seed, split="sft"))
            self.assertFalse(is_reserved_seed(pr.seed))
            rows = run_sim_probe(pr)
            self.assertGreaterEqual(len(rows), 1)
            for r in rows:
                self.assertIn("sim", r)
                self.assertIn("status", r["sim"])
                self.assertIn("ticks", r["sim"])

    def test_fit_calibration_backoff_and_sampling(self) -> None:
        paired: List[Dict[str, Any]] = []
        # 35 observations for mine|flat (>=30 -> no backoff)
        for i in range(35):
            is_fail = i < 7  # 20% fail rate
            paired.append({
                "family": "mine",
                "verb": "mine",
                "terrain": "flat",
                "seed": 180000 + i,
                "sim": {"status": "ok", "cause": None, "dur": 4.0, "items": {}, "hp": 0, "note": ""},
                "live": {
                    "status": "failed" if is_fail else "ok",
                    "cause": "server_refused" if is_fail else None,
                    "fail_cause": "server_refused" if is_fail else None,
                    "dur": 8.0,
                    "tps": 19.5,
                    "wall_ms": 8050.0,
                    "items": {},
                },
            })
        # 5 observations for mine|forest (<30 -> backoff to parent family mine!)
        for i in range(5):
            paired.append({
                "family": "mine",
                "verb": "mine",
                "terrain": "forest",
                "seed": 180100 + i,
                "sim": {"status": "ok", "cause": None, "dur": 4.0, "items": {}, "hp": 0, "note": ""},
                "live": {
                    "status": "failed" if i == 0 else "ok",
                    "cause": "danger" if i == 0 else None,
                    "fail_cause": "danger" if i == 0 else None,
                    "dur": 10.0,
                    "tps": 19.2,
                    "wall_ms": 10100.0,
                    "items": {},
                },
            })

        model = fit_calibration_model(paired, min_obs_backoff=BACKOFF_MIN_OBS)
        self.assertTrue(model["all_seeds_verified_train"])
        flat_cell = model["by_verb_terrain"]["mine|flat"]
        forest_cell = model["by_verb_terrain"]["mine|forest"]
        self.assertFalse(flat_cell["backoff_to_family"])
        self.assertAlmostEqual(flat_cell["p_fail"], 0.2, places=3)
        self.assertAlmostEqual(flat_cell["dur_ratio_live_over_sim"]["median"], 2.0, places=2)
        self.assertTrue(forest_cell["backoff_to_family"])
        self.assertIn("server_refused", forest_cell["p_fail_cause"])  # shrunk from parent family!

        # Perturbation sampler deterministic with fixed RNG
        s1 = sample_perturbation(model, "mine", "flat", sim_dur_s=4.0, rng=random.Random(42))
        s2 = sample_perturbation(model, "mine", "flat", sim_dur_s=4.0, rng=random.Random(42))
        self.assertEqual(s1, s2)
        self.assertGreater(s1["perturbed_dur_s"], 0.0)

    def test_offline_prior_zero_raw_text_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "sim_live_calibration.json"
            model = build_offline_prior_calibration(output_path=out_p)
            self.assertTrue(out_p.exists())
            raw_json = out_p.read_text(encoding="utf-8")
            self.assertFalse(model["raw_eval_text_copied"])
            self.assertEqual(set(model["by_family"].keys()), set(ACTION_FAMILIES))
            # Confirm zero raw player/chat strings copied from forensic log
            self.assertNotIn("ZeiK_0", raw_json)
            self.assertNotIn("<chat", raw_json)
            self.assertNotIn("tu fous quoi", raw_json)
            for name in RESERVED_PLAYER_NAMES:
                self.assertNotIn(f'"{name}"', raw_json)

    def test_discrepancy_and_cause_normalization(self) -> None:
        self.assertEqual(normalize_fail_cause("failed", "timeout", "build chalet exceeded 60s"), "timeout")
        self.assertEqual(normalize_fail_cause("failed", "server_refused", "Digging aborted"), "server_refused")
        self.assertEqual(
            classify_discrepancy(
                {"status": "ok", "dur": 2.0, "items": {"cobblestone": 3}},
                {"status": "failed", "cause": "no_path", "dur": 1.0, "items": {}},
            ),
            "physics",
        )
        self.assertEqual(
            classify_discrepancy(
                {"status": "ok", "dur": 2.0, "items": {"cobblestone": 3}},
                {"status": "ok", "dur": 2.5, "items": {"cobblestone": 3}},
            ),
            "agree",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
