"""Unit & integration tests for M2X OMEGA v10 Pillar 9 (GBNF, PreExecVerifier, Best-of-K, Micro-Nav)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gbnf as legacy_gbnf  # noqa: E402
import gbnf_check  # noqa: E402
from m2x import World  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
)
from omega_v7.v10_p9_ttc_and_harness import (  # noqa: E402
    P9_OUT_DIR,
    P9_SEED_MAX,
    P9_SEED_MIN,
    MicroNavController,
    PreExecVerifier,
    benchmark_verifier_latency,
    build_m2x_dsl_gbnf,
    cross_validate_gbnf_and_parse_js,
    list_all_dsl_symbols,
    parse_obs_sheet,
    select_best_of_k_candidate,
    validate_gbnf_syntax,
    validate_turns_with_parse_js,
)

SAMPLE_OBS = (
    "<obs>\n"
    "t 1d 08:00 day ; pos (10,64,10) plains sky ; light 15\n"
    "body hp 14/20 food 18/20 sat 4 armor 0 air ok ; held iron_pickaxe ; worn -/-/-/\n"
    "inv cobblestone 12, iron_ingot 2, raw_iron 3, coal 3, bread 2, iron_pickaxe 1 ; free 30/36\n"
    "blocks\n"
    "$b0 iron_ore 4m E (14,64,10) x2\n"
    "$b1 crafting_table 2m N (10,64,8)\n"
    "entities\n"
    "$e0 pig 6m W adult\n"
    "$e1 player Noan 5m S\n"
    "chests\n"
    "</obs>"
)


class TestV10P9GBNF(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.grammar = build_m2x_dsl_gbnf(include_deprecated=True, turn_format="line")
        cls.legacy = legacy_gbnf.turn_grammar()

    def test_all_93_symbols_and_syntax_clean(self) -> None:
        syms = list_all_dsl_symbols()
        total = sum(len(v) for v in syms.values())
        self.assertEqual(total, 93)
        val = validate_gbnf_syntax(self.grammar)
        self.assertTrue(val["ok"], val)
        self.assertEqual(val["dsl_symbols_covered"], 93)
        self.assertEqual(val["dsl_symbols_total"], 93)
        self.assertEqual(val["missing_symbols"], [])

    def test_no_deprecated_toggle_gives_92(self) -> None:
        g_live = build_m2x_dsl_gbnf(include_deprecated=False)
        val = validate_gbnf_syntax(g_live)
        self.assertEqual(val["dsl_symbols_covered"], 92)
        self.assertIn("v-chop", val["missing_symbols"])

    def test_shared_trie_shrinks_grammar_substantially(self) -> None:
        self.assertLess(len(self.grammar.encode("utf-8")), len(self.legacy.encode("utf-8")) * 0.75)

    def test_xml_wrapper_mode_valid(self) -> None:
        g_xml = build_m2x_dsl_gbnf(turn_format="xml", include_deprecated=True)
        val = validate_gbnf_syntax(g_xml)
        self.assertTrue(val["ok"], val)
        self.assertEqual(val["dsl_symbols_covered"], 93)
        self.assertTrue(
            gbnf_check.accepts(
                g_xml,
                "<think>going to shore</think><act>swim_up expect: !in_water in 15s</act><say>swimming up</say>",
            )
        )

    def test_legacy_bug_fixes_explicit(self) -> None:
        # 1. chop accepted in 93/93 mode
        self.assertTrue(gbnf_check.accepts(self.grammar, "<act> chop n=4 expect: ok in 20s\n<eot>"))
        # 2. repeat(1000) accepted, repeat(0) and repeat(1001) rejected
        self.assertTrue(gbnf_check.accepts(self.grammar, "<act> repeat(1000) wait 1s expect: ok in 10s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(self.grammar, "<act> repeat(0) wait 1s expect: ok in 10s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(self.grammar, "<act> repeat(1001) wait 1s expect: ok in 10s\n<eot>"))
        # 3. whitespace-only <say>/<think> rejected
        self.assertFalse(gbnf_check.accepts(self.grammar, "<say>   \n<eot>"))
        self.assertFalse(gbnf_check.accepts(self.grammar, "<think> \t \n<eot>"))
        # 4. CR rejected in line & string
        self.assertFalse(gbnf_check.accepts(self.grammar, "<say> hello\rworld\n<eot>"))
        # 5. positive relative ~3 accepted
        self.assertTrue(gbnf_check.accepts(self.grammar, "<act> wait 5s expect: hp>=~3 in 10s\n<eot>"))
        # 6. reserved keywords else / until rejected as name, else_ok accepted
        self.assertFalse(gbnf_check.accepts(self.grammar, "<meta> mark else at=(0,64,0)\n<eot>"))
        self.assertFalse(gbnf_check.accepts(self.grammar, "<meta> mark until at=(0,64,0)\n<eot>"))
        self.assertTrue(gbnf_check.accepts(self.grammar, "<meta> mark else_ok at=(0,64,0)\n<eot>"))
        # 7. req_kw h= / y= enforced in blueprint wall/pillar/layer (fixed real legacy bug!)
        self.assertFalse(
            gbnf_check.accepts(self.grammar, "<meta> blueprint h size=(3,3,3) { wall oak_planks (0,0,0) (2,0,0) }\n<eot>")
        )
        self.assertFalse(
            gbnf_check.accepts(self.grammar, "<meta> blueprint h size=(3,3,3) { pillar oak_planks (0,0,0) }\n<eot>")
        )
        self.assertFalse(
            gbnf_check.accepts(self.grammar, '<meta> blueprint h size=(3,3,3) { layer ["...", "...", "..."] }\n<eot>')
        )

    def test_cross_validation_93_symbols_and_golden(self) -> None:
        xv = cross_validate_gbnf_and_parse_js(self.grammar, include_full_check=True)
        self.assertTrue(xv["ok"], xv)
        self.assertEqual(xv["parse_js_fails"], [])
        self.assertEqual(xv["gbnf_fails"], [])
        self.assertEqual(xv["adversarial_wrongly_accepted"], [])
        self.assertEqual(xv["golden_ok"], xv["golden_total"])


class TestV10P9PreExecVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.v = PreExecVerifier()
        self.ws = {
            "inv": {"cobblestone": 12, "iron_ingot": 2, "raw_iron": 3, "coal": 3, "bread": 2, "iron_pickaxe": 1},
            "hp": 14.0,
            "food": 18.0,
            "pos": [10, 64, 10],
        }

    def test_parse_obs_sheet(self) -> None:
        obs = parse_obs_sheet(SAMPLE_OBS)
        self.assertEqual(obs["pos"], [10, 64, 10])
        self.assertEqual(obs["hp"], 14.0)
        self.assertEqual(obs["food"], 18.0)
        self.assertEqual(obs["air"], 20)
        self.assertEqual(obs["inv"]["iron_ingot"], 2)
        self.assertIn("$b0", obs["blocks"])
        self.assertIn("$e1", obs["entities"])
        self.assertIn("Noan", obs["players"])

    def test_blueprint_strict_non_cfg_checks(self) -> None:
        dup_pal = "<meta> blueprint b size=(3,3,3) { palette a=stone a=dirt ; fill a ((0,0,0),(2,0,2)) }\n<eot>"
        self.assertIn("dsl_blueprint_palette_duplicate", [f.code for f in self.v.verify_turn(dup_pal, self.ws).findings])

        bad_dim = '<meta> blueprint b size=(3,3,3) { palette a=stone ; layer ["a.", "..", ".."] y=1 }\n<eot>'
        self.assertIn("dsl_blueprint_layer_dim", [f.code for f in self.v.verify_turn(bad_dim, self.ws).findings])

        miss_key = '<meta> blueprint b size=(3,3,3) { palette a=stone ; layer ["z..", "...", "..."] y=1 }\n<eot>'
        self.assertIn("dsl_blueprint_palette_missing", [f.code for f in self.v.verify_turn(miss_key, self.ws).findings])

        bad_wall = "<meta> blueprint b size=(3,3,3) { palette a=stone ; wall a (0,0,0) (2,1,0) h=2 }\n<eot>"
        self.assertIn("dsl_blueprint_wall_y", [f.code for f in self.v.verify_turn(bad_wall, self.ws).findings])

    def test_obs_ref_oob(self) -> None:
        turn = "<act> mine $b9 expect: ok in 20s\n<eot>"
        r = self.v.verify_turn(turn, self.ws, obs_text=SAMPLE_OBS)
        self.assertTrue(r.hard_rejected)
        self.assertIn("dsl_ref_oob", [f.code for f in r.findings])

    def test_fr_en_hallucinations_caught(self) -> None:
        cases = [
            ("<say> j'ai 8 diamants dans mon sac\n<eot>", "ghost_inventory_claim", {}),
            ("<say> i got 12 iron ingots ready\n<eot>", "ghost_inventory_claim", {}),
            ("<say> j'suis full vie tkt\n<eot>", "false_hp_claim", {"hp": 5.0}),
            ("<say> full hp ez\n<eot>", "false_hp_claim", {"hp": 4.0}),
            ("<say> c'est bon j'ai mine le diamant\n<eot>", "fake_completion_claim", {}),
            ("<say> done smelting 6 iron\n<eot>", "fake_completion_claim", {"inv": {"iron_ingot": 0}}),
            ("<say> y a un villageois juste devant\n<eot>", "fabricated_sighting", {}),
            ("<say> Alex est la avec moi\n<eot>", "fabricated_player_sighting", {}),
            ("<say> j'ai encore mon epee en fer\n<eot>", "post_death_ghost_inventory", {"fresh_death": True, "pre_death_inv": {"iron_sword": 1}, "inv": {}}),
        ]
        for turn, exp_code, patch in cases:
            ws_c = dict(self.ws)
            ws_c.update(patch)
            v = PreExecVerifier()
            r = v.verify_turn(turn, ws_c, obs_text=SAMPLE_OBS)
            codes = [f.code for f in r.findings]
            self.assertIn(exp_code, codes, f"Expected {exp_code} for {turn!r}, got {codes}")

    def test_hard_false_positive_controls_pass(self) -> None:
        legit = [
            "<say> j'ai pas de diamants pour l'instant\n<eot>",
            "<say> il me manque 4 lingots de fer\n<eot>",
            "<say> je vais craft 8 torches\n<eot>",
            "<say> Alex t'as 5 pains ?\n<eot>",
            "<say> si j'avais 3 diamants je ferais une pioche\n<eot>",
            "<say> j'avais 2 pains avant de mourir\n<eot>",
            "<say> i don't have 5 torches yet\n<eot>",
            "<say> need 3 more oak_planks\n<eot>",
            "<say> gonna mine 8 cobble next\n<eot>",
            "<say> yo Leo got 3 bread?\n<eot>",
            "<say> had 4 bread before dying\n<eot>",
        ]
        for turn in legit:
            r = self.v.verify_turn(turn, self.ws, obs_text=SAMPLE_OBS)
            ground_viols = [f.code for f in r.findings if f.pillar == "grounding"]
            self.assertEqual(ground_viols, [], f"False positive on {turn!r}: {ground_viols}")

    def test_conservation_and_safety_checks(self) -> None:
        # Duplicate give inside seq[]
        r = self.v.verify_turn("<act> seq[give #player.Noan bread n=1; give #player.Noan bread n=1] expect: ok in 10s\n<eot>", self.ws)
        self.assertIn("double_give_in_turn", [f.code for f in r.findings])
        # Smelt missing fuel
        r = self.v.verify_turn("<act> smelt raw_iron n=2 expect: have(iron_ingot)>=+2 in 30s\n<eot>", {"inv": {"raw_iron": 3}, "pos": [0, 64, 0]})
        self.assertIn("smelt_missing_fuel", [f.code for f in r.findings])
        # 3x3 craft missing table
        r = self.v.verify_turn("<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 10s\n<eot>", {"inv": {"iron_ingot": 3, "stick": 2}, "pos": [0, 64, 0]})
        self.assertIn("craft_missing_table", [f.code for f in r.findings])
        # Pillar low ceiling & missing blocks
        r = self.v.verify_turn("<act> pillar_up 3 block=cobblestone expect: y>=+3 in 15s\n<eot>", {"inv": {"cobblestone": 1}, "ceiling_blocked": True, "pos": [0, 64, 0]})
        codes = [f.code for f in r.findings]
        self.assertIn("pillar_low_ceiling", codes)
        self.assertIn("pillar_missing_blocks", codes)
        # Bridge missing blocks
        r = self.v.verify_turn("<act> bridge east 5 block=oak_planks expect: ok in 15s\n<eot>", {"inv": {"oak_planks": 2}, "pos": [0, 64, 0]})
        self.assertIn("bridge_missing_blocks", [f.code for f in r.findings])
        # Dig straight down & liquid overhead
        r = self.v.verify_turn("<act> dig ((~,~-1,~),(~,~-1,~)) expect: ok in 10s\n<eot>", {"inv": {}, "pos": [0, 64, 0], "liquid_overhead": True})
        codes = [f.code for f in r.findings]
        self.assertIn("dig_straight_down", codes)
        self.assertIn("liquid_overhead", codes)

    def test_loop_oscillation_and_wait_spin(self) -> None:
        hist = [
            {"pos": [0, 64, 0], "verb": "goto", "progress": False},
            {"pos": [1, 64, 0], "verb": "goto", "progress": False},
            {"pos": [0, 64, 0], "verb": "goto", "progress": False},
            {"pos": [1, 64, 0], "verb": "goto", "progress": False},
        ]
        r = self.v.verify_turn("<act> goto (5,64,0) expect: ok in 15s\n<eot>", {"inv": {}, "pos": [0, 64, 0]}, history=hist)
        self.assertIn("position_oscillation_abab", [f.code for f in r.findings])

        whist = [{"pos": [0, 64, 0], "verb": "wait"}, {"pos": [0, 64, 0], "verb": "wait"}]
        r2 = self.v.verify_turn("<act> wait 5s expect: ok in 5s\n<eot>", {"inv": {}, "pos": [0, 64, 0]}, history=whist)
        self.assertIn("wait_spin_loop", [f.code for f in r2.findings])

    def test_best_of_k_and_non_mutating_rust_lookahead(self) -> None:
        w = World(seed=1590010)
        bx, by, bz = w.state()["pos"]
        sy = max(66, by + 6)
        w.setup(cmd="fill", **{"from": [bx - 2, sy - 4, bz - 2], "to": [bx + 2, sy - 1, bz + 2], "block": "stone"})
        w.setup(cmd="fill", **{"from": [bx - 2, sy, bz - 2], "to": [bx + 2, sy + 6, bz + 2], "block": "air"})
        w.setup(cmd="fill", **{"from": [bx, sy - 3, bz], "to": [bx, sy - 1, bz], "block": "air"})
        w.setup(cmd="clear_inv")
        w.setup(cmd="give", item="cobblestone", n=6)
        w.setup(cmd="tp", pos=[bx, sy - 3, bz])
        pos_before = list(w.state()["pos"])
        inv_before = dict(w.state()["inv"])

        cands = [
            "<think> hallucination\n<say> j'ai 99 diamants\n<act> wait 5s expect: ok in 5s\n<eot>",
            "<think> bad syntax\n<act> pillar_up n=3 expect: ok",
            f"<think> climb out with cobble\n<act> pillar_up 3 block=cobblestone expect: y>={sy} in 15s\n<eot>",
            "<think> missing item\n<act> place diamond_block expect: ok in 10s\n<eot>",
        ]
        res = select_best_of_k_candidate(
            cands,
            w.state(),
            rust_world=w,
            lookahead_target_pos=[bx, sy, bz],
            total_budget_ms=50.0,
        )
        self.assertEqual(res.best_index, 2)
        self.assertTrue(res.lookahead_used)
        # Caller world MUST remain completely unmutated!
        self.assertEqual(w.state()["pos"], pos_before)
        self.assertEqual(w.state()["inv"], inv_before)

    def test_order_independent_tiebreak(self) -> None:
        c1 = "<think> option a\n<act> wait 5s expect: ok in 5s\n<eot>"
        c2 = "<think> option b\n<act> wait 5s expect: ok in 5s\n<eot>"
        r_ab = select_best_of_k_candidate([c1, c2], self.ws)
        r_ba = select_best_of_k_candidate([c2, c1], self.ws)
        self.assertEqual(r_ab.best_candidate, r_ba.best_candidate)

    def test_sub_5ms_latency(self) -> None:
        lat = benchmark_verifier_latency(iterations=50)
        self.assertLess(lat["single_p95_ms"], 5.0, lat)
        self.assertLess(lat["best_of_4_p95_ms"], 5.0, lat)


class TestV10P9MicroNavController(unittest.TestCase):
    def test_all_fsm_states_and_parse_js(self) -> None:
        ctrl = MicroNavController()
        scenarios = [
            ({"pos": [0, 60, 0], "in_water": True, "air": 5}, None, "DROWNING_AIR_EMERGENCY"),
            ({"pos": [0, 64, 0], "on_fire": True, "inv": {"water_bucket": 1}}, None, "LAVA_FIRE_CACTUS_ESCAPE"),
            ({"pos": [0, 64, 0], "cactus_adjacent": True}, None, "LAVA_FIRE_CACTUS_ESCAPE"),
            ({"pos": [0, 64, 0], "hp": 3.0}, None, "RECOVERY_FAILED"),
            ({"pos": [0, 64, 0], "in_water": True, "air": 20, "shore_pos": [5, 64, 0]}, None, "WATER_SHORE_ESCAPE"),
            ({"pos": [0, 60, 0], "ceiling_blocked": True, "pit_depth": 3}, [2, 63, 0], "LOW_CEILING_CAVE"),
            ({"pos": [0, 60, 0], "pit_depth": 3, "inv": {"cobblestone": 6}}, None, "PIT_PILLAR"),
            ({"pos": [0, 60, 0], "pit_depth": 3, "inv": {}}, None, "PIT_STAIRCASE"),
            ({"pos": [0, 64, 0], "ravine_gap": 3, "ravine_dir": "east", "inv": {"oak_planks": 6}}, None, "RAVINE_BRIDGE"),
            ({"pos": [0, 64, 0], "wall_ahead": True}, [0, 64, 5], "WALL_DETOUR"),
            ({"pos": [0, 64, 0]}, [10, 64, 10], "NAV_GOTO"),
        ]
        turns = []
        for obs, tgt, exp_state in scenarios:
            ctrl.reset()
            dec = ctrl.step(obs, target_pos=tgt, lang="fr")
            self.assertEqual(dec.state, exp_state, (obs, dec))
            turns.append(dec.to_turn())
        # Oscillation breaker state + escalation exhaustion
        ctrl.reset()
        for p in ([0, 64, 0], [1, 64, 0], [0, 64, 0], [1, 64, 0]):
            ctrl.record_pos(p)
        dec_osc = ctrl.step({"pos": [0, 64, 0], "inv": {}})
        self.assertEqual(dec_osc.state, "OSCILLATION_BREAK")
        turns.append(dec_osc.to_turn())
        for i in range(6):
            ctrl.cooldown = 0
            p_alt = [1, 64, 0] if (i % 2 == 0) else [0, 64, 0]
            dec_osc = ctrl.step({"pos": p_alt, "inv": {}})
        self.assertEqual(dec_osc.state, "RECOVERY_FAILED")

        js = validate_turns_with_parse_js(turns)
        self.assertTrue(all(r["ok"] for r in js), js)


class TestV10P9ArtifactsAndZeroLeak(unittest.TestCase):
    def test_outputs_present_and_clean(self) -> None:
        gbnf_path = P9_OUT_DIR / "m2x_dsl.gbnf"
        sft_path = P9_OUT_DIR / "micro_nav_sft.jsonl"
        specs_path = P9_OUT_DIR / "ttc_specs.json"
        audit_path = P9_OUT_DIR / "cli_audit.json"
        if not sft_path.exists():
            self.skipTest("Run builder (--build-all) first")

        # GBNF
        gv = validate_gbnf_syntax(gbnf_path.read_text(encoding="utf-8"))
        self.assertTrue(gv["ok"], gv)
        self.assertEqual(gv["dsl_symbols_covered"], 93)

        # Micro-nav SFT >= 500 Rust-verified, zero leaks, strict seed band & players
        rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(rows), 500)
        for r in rows:
            self.assertTrue(r.get("rust_verified"))
            self.assertGreaterEqual(r["seed"], P9_SEED_MIN)
            self.assertLessEqual(r["seed"], P9_SEED_MAX)
            self.assertFalse(is_reserved_seed(r["seed"]))
            self.assertIn(r["player"], SAFE_TRAIN_PLAYERS)
        js_res = validate_turns_with_parse_js([r["completion"] for r in rows])
        self.assertEqual(sum(1 for x in js_res if not x["ok"]), 0)

        idx = DecontaminationIndex(root=ROOT)
        _acc, _quar, rep = idx.admit_corpus(rows, deduplicate=False)
        bench_leaks = sum(v for k, v in rep["reason_counts"].items() if not k.startswith("intra_corpus_"))
        self.assertEqual(bench_leaks, 0, rep["reason_counts"])

        # Specs & CLI audit
        specs = json.loads(specs_path.read_text(encoding="utf-8"))
        self.assertEqual(specs["gbnf"]["dsl_symbols_covered"], 93)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        cc_ok = sum(1 for e in audit if e.get("cli") == "commandcode" and e.get("ok"))
        oc_ok = sum(1 for e in audit if e.get("cli") == "opencode" and e.get("ok"))
        self.assertGreaterEqual(cc_ok, 3, f"commandcode ok={cc_ok}")
        self.assertGreaterEqual(oc_ok, 6, f"opencode ok={oc_ok}")

    def test_opencode_adversarial_suites_if_present(self) -> None:
        # Cross-check opencode FR/EN hallucination cases against PreExecVerifier
        for fname in ("oc_3_hallucinated_say_fr.json", "oc_4_hallucinated_say_en.json"):
            p = P9_OUT_DIR / fname
            if not p.exists():
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            cases = obj.get("cases") or []
            self.assertGreaterEqual(len(cases), 10)
            v = PreExecVerifier()
            tp = fp = fn = tn = 0
            for c in cases:
                seg = "say" if c.get("seg") != "think" else "think"
                txt = str(c.get("text", "")).replace("<", "").replace("\n", " ").strip()
                if not txt:
                    continue
                ws = {
                    "inv": c.get("inv") or {},
                    "pre_death_inv": c.get("pre_death_inv") or {},
                    "fresh_death": bool(c.get("pre_death_inv")),
                    "hp": c.get("hp", 20),
                    "nearby_entities": c.get("nearby_entities") or [],
                    "has_obs_entities": True,
                }
                r = v.verify_turn(f"<{seg}> {txt}\n<eot>", ws)
                flagged = any(f.pillar == "grounding" for f in r.findings)
                truth = bool(c.get("is_hallucination"))
                if truth and flagged:
                    tp += 1
                elif not truth and flagged:
                    fp += 1
                elif truth and not flagged:
                    fn += 1
                else:
                    tn += 1
            # Sanity bar: low false positive rate on adversarial LLM-crafted controls
            self.assertLessEqual(fp, max(2, (fp + tn) // 3), f"{fname}: tp={tp} fp={fp} fn={fn} tn={tn}")


if __name__ == "__main__":
    unittest.main()
