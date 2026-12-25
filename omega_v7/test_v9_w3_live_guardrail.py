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
        self.assertTrue(fb1.startswith("<res> failed tool_too_weak | hint: "))

        # 2) Blocked: place_missing_item
        ok2, fb2 = apply_live_guardrail(
            guard,
            ["<act> place torch at=(~1,~0,~0) expect: ok in 10s", "<eot>"],
            {"inv": {}},
            telemetry=tel,
        )
        self.assertFalse(ok2)
        self.assertTrue(fb2.startswith("<res> failed place_missing_item | hint: "))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
