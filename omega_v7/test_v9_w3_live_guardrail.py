"""Wave 3 Unit Tests: `live_pilot.py` Guardrail Integration & Telemetry (NO MC/LLM).

Run:
    sim/.venv/Scripts/python.exe -B omega_v7/test_v9_w3_live_guardrail.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.live_pilot import GuardrailTelemetry, apply_live_guardrail, build_arg_parser  # noqa: E402
from omega_v7.live_pilot_guardrail import LivePilotGuardrail  # noqa: E402


class TestLivePilotGuardrailIntegration(unittest.TestCase):
    def test_arg_parser_no_guardrail_flag_and_default(self) -> None:
        ap = build_arg_parser()
        args_default = ap.parse_args([])
        self.assertFalse(args_default.no_guardrail)
        args_off = ap.parse_args(["--no-guardrail"])
        self.assertTrue(args_off.no_guardrail)

    def test_apply_live_guardrail_blocks_and_tracks_telemetry(self) -> None:
        guard = LivePilotGuardrail()
        tel = GuardrailTelemetry()

        # 1) Blocked: tool_too_weak
        ok1, fb1 = apply_live_guardrail(
            guard,
            ["<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s", "<eot>"],
            {"inv": {"wooden_pickaxe": 1}},
            telemetry=tel,
        )
        self.assertFalse(ok1)
        self.assertTrue(fb1.startswith("<res> failed 0s tool_too_weak | hint: "), fb1)

        # 2) Blocked: place_missing_item
        ok2, fb2 = apply_live_guardrail(
            guard,
            ["<act> place torch at=(~1,~0,~0) expect: ok in 10s", "<eot>"],
            {"inv": {}},
            telemetry=tel,
        )
        self.assertFalse(ok2)
        self.assertTrue(fb2.startswith("<res> failed 0s place_missing_item | hint: "), fb2)

        # 3) Allowed: valid craft
        ok3, fb3 = apply_live_guardrail(
            guard,
            ["<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s", "<eot>"],
            {"inv": {"oak_log": 2}},
            telemetry=tel,
        )
        self.assertTrue(ok3)
        self.assertEqual(fb3, "")

        snap = tel.snapshot()
        self.assertEqual(snap["guardrail_blocks"], 2)
        self.assertEqual(snap["guardrail_by_reason"], {"tool_too_weak": 1, "place_missing_item": 1})
        self.assertIsInstance(snap["guardrail_latency_ms_p95"], float)
        self.assertGreaterEqual(snap["guardrail_latency_ms_p95"], 0.0)
        self.assertLess(snap["guardrail_latency_ms_p95"], 5.0)

    def test_apply_live_guardrail_none_passthrough(self) -> None:
        ok, fb = apply_live_guardrail(None, ["<act> bogus expect: ok in 5s"], {"inv": {}})
        self.assertTrue(ok)
        self.assertEqual(fb, "")

    def test_extended_craft_smelt_ref_and_loop_checks(self) -> None:
        guard = LivePilotGuardrail()

        # craft_invalid (no recipe)
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> craft diamond_ore n=1 expect: have(diamond_ore)>=+1 in 10s", "<eot>"],
            {"inv": {}},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s craft_invalid | hint: "), fb)

        # craft_missing_items
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 10s", "<eot>"],
            {"inv": {"oak_log": 1}},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s craft_missing_items | hint: "), fb)

        # craft_missing_table (only when nearby_stations explicitly provided)
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=+1 in 10s", "<eot>"],
            {"inv": {"cobblestone": 3, "stick": 2}, "nearby_stations": []},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s craft_missing_table | hint: "), fb)

        # redundant_tool_craft (already have better pickaxe)
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> craft wooden_pickaxe n=1 expect: have(wooden_pickaxe)>=+1 in 10s", "<eot>"],
            {"inv": {"iron_pickaxe": 1, "oak_planks": 3, "stick": 2}, "nearby_stations": ["crafting_table"]},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s redundant_tool_craft | hint: "), fb)

        # smelt_missing_furnace
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> smelt raw_iron n=1 expect: have(iron_ingot)>=+1 in 20s", "<eot>"],
            {"inv": {"raw_iron": 2, "coal": 1}, "nearby_stations": []},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s smelt_missing_furnace | hint: "), fb)

        # smelt_missing_fuel
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> smelt raw_iron n=1 expect: have(iron_ingot)>=+1 in 20s", "<eot>"],
            {"inv": {"raw_iron": 2}, "nearby_stations": ["furnace"]},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s smelt_missing_fuel | hint: "), fb)

        # $bN resolution -> tool_too_weak
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> mine $b0 expect: ok in 15s", "<eot>"],
            {"inv": {"wooden_pickaxe": 1}, "blocks": {"$b0": "iron_ore"}},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s tool_too_weak | hint: "), fb)

        # loop_blocked (non-deterministic verb `mine` blocked when prereqs pass)
        ok, fb = apply_live_guardrail(
            guard,
            ["<act> mine $b0 expect: ok in 15s", "<eot>"],
            {"inv": {"stone_pickaxe": 1}, "blocks": {"$b0": "iron_ore"}, "blocked_effects": ["mine:iron_ore"]},
        )
        self.assertFalse(ok)
        self.assertTrue(fb.startswith("<res> failed 0s loop_blocked | hint: "), fb)

    def test_cognitive_episode_wires_guardrail(self) -> None:
        from dataclasses import dataclass
        from omega_v7.cognitive_pilot import CognitiveEpisode

        @dataclass
        class _DummyTurn:
            text: str
            ms: float = 5.0
            tokens: int = 8
            prompt_tokens: int = 80

        class _Brain:
            def turn(self, stream, ctx, mode="any", scenario=None):
                return _DummyTurn("<act> mine $b0 expect: ok in 15s\n<eot>")

        class _World:
            def __init__(self):
                self.did = []

            def obs(self):
                return (
                    "<obs>\n"
                    "t 1d 08:00 day ; pos (0,64,0) plains sky ; light 15\n"
                    "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held wooden_pickaxe ; worn -/-/-/-\n"
                    "inv wooden_pickaxe 1 ; free 35/36\n"
                    "blocks\n"
                    "$b0 iron_ore 2m N (0,64,-2)\n"
                    "entities\n"
                    "chests\n"
                    "</obs>"
                )

            def do(self, line):
                self.did.append(line)
                return ["<res> ok 1s"]

            def state(self):
                return {"t": 100, "pos": [0, 64, 0], "inv": {"wooden_pickaxe": 1}}

        w = _World()
        ep = CognitiveEpisode(w, _Brain(), session_id="test-guard-wire")
        tel = GuardrailTelemetry()
        setattr(ep, "guardrail", LivePilotGuardrail())
        setattr(ep, "guardrail_telemetry", tel)
        ep.add(ep.build_world_header(), w.obs())

        res = ep.turn()
        self.assertEqual(res, "act")
        self.assertEqual(w.did, [], "Guardrail must block execution before calling world.do()")
        self.assertTrue(any(l.startswith("<res> failed 0s tool_too_weak") for l in ep.stream))
        self.assertEqual(tel.snapshot()["guardrail_blocks"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
