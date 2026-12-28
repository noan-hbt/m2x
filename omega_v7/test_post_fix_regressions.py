"""Track 1 Regression Tests — All 12 root causes from `03_code_harness_root_causes.md`.

Run:
    sim/.venv/Scripts/python.exe -B omega_v7/test_post_fix_regressions.py
"""
from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "bench"), str(ROOT / "dsl"), str(ROOT / "lumen")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omega_v7.cognitive_pilot import (  # noqa: E402
    CertainState,
    CognitiveEpisode,
    LoopDetector,
    normalize_missing_prereq,
)
from omega_v7.live_pilot import GuardrailTelemetry, set_brain_temp  # noqa: E402
from omega_v7.live_pilot_guardrail import GuardrailViolation, LivePilotGuardrail  # noqa: E402
from lumen.dynamic_gbnf import build_dynamic_gbnf  # noqa: E402
import dash as bench_dash  # noqa: E402
import viewer as bench_viewer  # noqa: E402
import brains as bench_brains  # noqa: E402
import gbnf_check  # noqa: E402


@dataclass
class _DummyTurn:
    text: str
    ms: float = 5.0
    tokens: int = 8
    prompt_tokens: int = 80


class _SeqBrain:
    def __init__(self, turns):
        self._turns = list(turns)
        self.i = 0

    def turn(self, stream, ctx, mode="any", scenario=None):
        t = self._turns[min(self.i, len(self._turns) - 1)]
        self.i += 1
        return _DummyTurn(t)


class _FakeWorld:
    def __init__(self, obs_text, queued_events=None):
        self._obs = obs_text
        self._events = list(queued_events or [])
        self.did = []
        self.obs_calls = 0

    def obs(self):
        self.obs_calls += 1
        return self._obs

    def events(self):
        ev = self._events[:]
        self._events.clear()
        return ev

    def do(self, line):
        self.did.append(line)
        return ["<res> ok 1s"]

    def state(self):
        return {"t": 200, "pos": [0, 64, 0], "inv": {}}


class TestPostFixRegressions(unittest.TestCase):
    def test_1_loop_blocked_no_feedback_recursion_or_double_count(self) -> None:
        obs = (
            "<obs>\n"
            "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held stone_pickaxe ; worn -/-/-/-\n"
            "inv stone_pickaxe 1 ; free 35/36\n"
            "blocks\n"
            "$b0 iron_ore 2m N (0,64,-2)\n"
            "entities\nchests\n</obs>"
        )
        w = _FakeWorld(obs)
        ep = CognitiveEpisode(w, _SeqBrain(["<act> mine $b0 expect: ok in 15s\n<eot>"]), session_id="t1")
        ep.guardrail = LivePilotGuardrail()
        ep.guardrail_telemetry = GuardrailTelemetry()
        ep.add(ep.build_world_header(), w.obs())

        # Seed a genuine zone-scoped block on mine:iron_ore
        act = "<act> mine $b0 expect: ok in 15s"
        ep.loop_detector.record(act, "<res> failed 1s no_path | unreachable", ep.state_tracker, blocks=ep.state_tracker.blocks)
        ep.loop_detector.record(act, "<res> failed 1s no_path | unreachable", ep.state_tracker, blocks=ep.state_tracker.blocks)
        self.assertEqual(len(ep.loop_detector.blocked_methods(zone=ep.state_tracker.zone())), 1)

        ep.turn()
        self.assertEqual(ep.m["loop_blocks"], 1, "loop_blocks must increment once, not twice")
        for key in ep.loop_detector._counts:
            self.assertNotIn("loop_blocked", key.missing_prereq)
            self.assertNotIn("already failed repeatedly", key.missing_prereq)

    def test_2_loop_blocked_unblocks_on_materials_ttl_and_death(self) -> None:
        guard = LivePilotGuardrail()
        st = CertainState()
        st.apply_obs(
            "<obs>\n"
            "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            "inv - ; free 36/36\n"
            "blocks\n$b0 crafting_table 2m N (0,64,-2)\n"
            "entities\nchests\n</obs>"
        )
        # Hint names cobblestone, NOT cobbled_deepslate
        dec0 = guard.check_turn(
            ["<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=+1 in 10s"],
            {"inv": {}, "nearby_stations": ["crafting_table"]},
        )
        self.assertFalse(dec0.allowed)
        self.assertIn("cobblestone", dec0.feedback)
        self.assertNotIn("cobbled_deepslate", dec0.feedback)

        # Deterministic craft with satisfied prerequisites MUST bypass blocked_effects
        dec1 = guard.check_turn(
            ["<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=+1 in 10s"],
            {"inv": {"cobblestone": 3, "stick": 2}, "nearby_stations": ["crafting_table"], "blocked_effects": ["craft:stone_pickaxe"]},
        )
        self.assertTrue(dec1.allowed, dec1.feedback)

        # TTL expiry clears non-deterministic block
        ld = LoopDetector(ttl_turns=3)
        ld.record("<act> mine stone expect: ok in 10s", "<res> failed 1s no_path", st)
        ld.record("<act> mine stone expect: ok in 10s", "<res> failed 1s no_path", st)
        self.assertEqual(len(ld.blocked_methods()), 1)
        ld.advance_turn(); ld.advance_turn(); ld.advance_turn()
        self.assertEqual(ld.blocked_methods(), [])

        # Death resets LoopDetector
        ld.record("<act> mine stone expect: ok in 10s", "<res> failed 1s no_path", st)
        ld.record("<act> mine stone expect: ok in 10s", "<res> failed 1s no_path", st)
        self.assertEqual(len(ld.blocked_methods()), 1)
        ld.reset()
        self.assertEqual(ld.blocked_methods(), [])

    def test_3_interrupted_danger_never_blocks_method(self) -> None:
        st = CertainState()
        st.apply_obs(
            "<obs>\n"
            "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            "inv - ; free 36/36\nblocks\nentities\nchests\n</obs>"
        )
        ld = LoopDetector()
        for _ in range(5):
            r = ld.record("<act> mine acacia_log n=2 expect: ok in 20s", "<res> interrupted 1s danger | danger", st)
            self.assertIsNone(r)
        self.assertEqual(ld.blocked_methods(), [])

    def test_4_guardrail_res_includes_0s_and_parses_cause(self) -> None:
        v = GuardrailViolation(reason="tool_too_weak", hint="fabrique stone_pickaxe", detail="d", line="l")
        fb = v.to_feedback()
        self.assertTrue(fb.startswith("<res> failed 0s tool_too_weak | hint: "), fb)
        parsed = LoopDetector._parse_res_head(fb)
        self.assertEqual(parsed, {"status": "failed", "cause": "tool_too_weak"})
        prereq, _ = normalize_missing_prereq(fb)
        self.assertTrue(prereq.startswith("tool_too_weak:"), prereq)
        st = CertainState()
        res_info = st.apply_res(fb)
        self.assertEqual(res_info["cause"], "tool_too_weak")

    def test_5_recipe_ranking_prefers_cobblestone_and_held_wood(self) -> None:
        g = LivePilotGuardrail()
        d1 = g.check_turn(["<act> craft stone_pickaxe expect: ok in 10s"], {"inv": {}})
        self.assertIn("cobblestone", d1.feedback)
        self.assertNotIn("cobbled_deepslate", d1.feedback)
        d2 = g.check_turn(["<act> craft stick expect: ok in 10s"], {"inv": {}})
        self.assertIn("oak_planks", d2.feedback)
        self.assertNotIn("cherry_planks", d2.feedback)
        d3 = g.check_turn(["<act> craft stick expect: ok in 10s"], {"inv": {"acacia_log": 4}})
        self.assertIn("acacia_planks", d3.feedback)

    def test_6_standalone_craft_crafting_table_empty_inv_fails(self) -> None:
        g = LivePilotGuardrail()
        d_standalone = g.check_turn(
            ["<act> craft crafting_table expect: ok in 10s"],
            {"inv": {}, "nearby_stations": ["crafting_table"]},
        )
        self.assertFalse(d_standalone.allowed)
        self.assertEqual(d_standalone.primary_reason, "craft_missing_items")

        d_seq = g.check_turn(
            ["<act> seq[craft crafting_table; place crafting_table; craft stone_pickaxe] expect: ok in 15s"],
            {"inv": {"cobblestone": 3, "stick": 2}, "nearby_stations": ["crafting_table"]},
        )
        self.assertTrue(d_seq.allowed, d_seq.feedback)

    def test_7_nearby_stations_enforces_3d_distance(self) -> None:
        st = CertainState()
        st.apply_obs(
            "<obs>\n"
            "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            "inv - ; free 36/36\n"
            "blocks\n$b0 crafting_table 15m E (15,64,0)\n"
            "entities\nchests\n</obs>"
        )
        self.assertEqual(st.nearby_stations(max_dy=5, max_dist=6.0), [])
        st.apply_obs(
            "<obs>\n"
            "t 1d 08:01 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            "inv - ; free 36/36\n"
            "blocks\n$b0 crafting_table 4m E (4,64,0)\n"
            "entities\nchests\n</obs>"
        )
        self.assertEqual(st.nearby_stations(max_dy=5, max_dist=6.0), ["crafting_table"])

    def test_8_death_event_survives_guardrail_block_and_resets_loops(self) -> None:
        obs = (
            "<obs>\n"
            "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            "inv - ; free 36/36\nblocks\nentities\nchests\n</obs>"
        )
        w = _FakeWorld(obs, queued_events=["<ev> died skeleton at (0,64,0)"])
        ep = CognitiveEpisode(w, _SeqBrain(["<act> eat food=apple expect: ok in 5s\n<eot>"]), session_id="t8")
        ep.guardrail = LivePilotGuardrail()
        ep.guardrail_telemetry = GuardrailTelemetry()
        ep.add(ep.build_world_header(), w.obs())
        ep.loop_detector.record("<act> mine stone expect: ok in 10s", "<res> failed 1s no_path", ep.state_tracker)
        ep.loop_detector.record("<act> mine stone expect: ok in 10s", "<res> failed 1s no_path", ep.state_tracker)
        self.assertEqual(len(ep.loop_detector.blocked_methods()), 1)

        ep.turn()
        self.assertEqual(ep.state_tracker.life_id, 2)
        self.assertEqual(ep.loop_detector.blocked_methods(), [])
        self.assertTrue(any("died skeleton" in l for l in ep.stream))

    def test_9_dash_and_view_wrapper_temp_propagation(self) -> None:
        mb = bench_brains.M2XBrain()
        mb.temp = 0.0
        vb = bench_viewer.ViewBrain(mb, None)
        db = bench_dash.DashBrain(vb, None)
        set_brain_temp(mb, 0.80, vb, db)
        self.assertAlmostEqual(mb.temp, 0.80)
        self.assertAlmostEqual(vb.temp, 0.80)
        self.assertAlmostEqual(db.temp, 0.80)

    def test_10_world_header_omits_pink_elephant_loop_strings(self) -> None:
        st = CertainState()
        st.apply_obs(
            "<obs>\n"
            "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            "inv - ; free 36/36\nblocks\nentities\nchests\n</obs>"
        )
        w = _FakeWorld("<obs>\nt 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\nbody hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\ninv - ; free 36/36\nblocks\nentities\nchests\n</obs>")
        ep = CognitiveEpisode(w, _SeqBrain(["<eot>"]), session_id="t10")
        ep.state_tracker.last_failure_summary = "methode bloquee (86x): craft:stone_pickaxe -> already failed repeatedly"
        wh = ep.build_world_header()
        self.assertNotIn("methode bloquee", wh)
        self.assertNotIn("already failed repeatedly", wh)

    def test_11_eat_missing_food_unknown_place_and_french_hints(self) -> None:
        g = LivePilotGuardrail()
        d1 = g.check_turn(["<act> eat food=carrot expect: ok in 5s"], {"inv": {}, "food": 14, "hp": 18})
        self.assertFalse(d1.allowed)
        self.assertEqual(d1.primary_reason, "eat_missing_food")
        self.assertNotIn("already failed repeatedly", d1.feedback)

        d2 = g.check_turn(["<act> eat expect: ok in 5s"], {"inv": {}, "food": 14, "hp": 18})
        self.assertFalse(d2.allowed)
        self.assertEqual(d2.primary_reason, "eat_missing_food")

        d3 = g.check_turn(["<act> eat food=apple expect: ok in 5s"], {"inv": {"apple": 2}, "food": 20, "hp": 20})
        self.assertFalse(d3.allowed)
        self.assertEqual(d3.primary_reason, "eat_not_hungry")

        d4 = g.check_turn(["<act> goto @base expect: ok in 10s"], {"inv": {}, "places": ["home"]})
        self.assertFalse(d4.allowed)
        self.assertEqual(d4.primary_reason, "unknown_place")

        d5 = g.check_turn(["<act> mine $b0 expect: ok in 10s"], {"inv": {}, "blocks": {"$b0": "stone"}, "blocked_effects": ["mine:stone"]})
        self.assertFalse(d5.allowed)
        self.assertNotIn("already failed repeatedly", d5.feedback)
        self.assertNotIn("choose a different action", d5.feedback)

    def test_12_dynamic_gbnf_blocks_empty_inv_eat_nonfood_and_blocked_verbs(self) -> None:
        g_empty = build_dynamic_gbnf({"inv": {}, "blocked_verbs": ["craft"]}).grammar
        self.assertFalse(gbnf_check.accepts(g_empty, "<act> eat expect: ok in 5s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(g_empty, "<act> eat food=bread expect: ok in 5s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(g_empty, "<act> craft oak_planks expect: ok in 5s\n<eot>"))

        g_nonfood = build_dynamic_gbnf({"inv": {"cobblestone": 5}}).grammar
        self.assertFalse(gbnf_check.accepts(g_nonfood, "<act> eat food=cobblestone expect: ok in 5s\n<eot>"))

        g_food = build_dynamic_gbnf({"inv": {"apple": 2, "cobblestone": 5}}).grammar
        self.assertTrue(gbnf_check.accepts(g_food, "<act> eat food=apple expect: ok in 5s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(g_food, "<act> eat food=cobblestone expect: ok in 5s\n<eot>"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
