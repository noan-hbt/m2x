"""Wave 2 Unit Tests: Live Pilot Guardrail (<2 ms) & subq_factory `--server` Support.

Run:
    sim/.venv/Scripts/python.exe -B omega_v7/test_v9_w2_guardrail.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.live_pilot_guardrail import GiveLedger, LivePilotGuardrail  # noqa: E402
from omega_v7.subq_factory import (  # noqa: E402
    DEFAULT_MODEL,
    SubqClient,
    build_opencode_server_args,
    validate_server_url,
)


class TestLivePilotGuardrail(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = GiveLedger()
        self.guard = LivePilotGuardrail(ledger=self.ledger)

    def test_clean_turn_under_2ms(self) -> None:
        ws = {"inv": {"oak_log": 4, "wooden_pickaxe": 1}}
        turn = [
            "<think> jai 4 oak_log, je craft oak_planks",
            "<say> Je fais des planches.",
            "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s",
            "<eot>",
        ]
        # Warm LRU cache once
        self.guard.check_turn(turn, ws)
        d = self.guard.check_turn(turn, ws)
        self.assertTrue(d.allowed, d.violations)
        self.assertLess(d.elapsed_ms, 2.0)

    def test_rejects_dsl_invalid(self) -> None:
        d = self.guard.check_turn(["<act> bogus_verb foo expect: ok in 5s", "<eot>"], {"inv": {}})
        self.assertFalse(d.allowed)
        self.assertEqual(d.primary_reason, "dsl_invalid")
        self.assertTrue(d.feedback.startswith("<res> failed dsl_invalid | hint: "))

    def test_rejects_place_missing_item(self) -> None:
        d = self.guard.check_turn(["<act> place torch at=(~1,~0,~0) expect: ok in 10s", "<eot>"], {"inv": {}})
        self.assertFalse(d.allowed)
        self.assertEqual(d.primary_reason, "place_missing_item")
        self.assertIn("hint:", d.feedback)

    def test_allows_craft_then_place_in_seq(self) -> None:
        d = self.guard.check_turn(
            ["<act> seq[craft torch n=4; place torch at=(~1,~0,~0)] expect: ok in 15s", "<eot>"],
            {"inv": {"coal": 1, "stick": 1}},
        )
        self.assertTrue(d.allowed, d.violations)

    def test_rejects_build_missing_materials(self) -> None:
        ws = {"inv": {"oak_planks": 10}, "blueprints": {"abri": {"oak_planks": 28, "cobblestone": 8}}}
        d = self.guard.check_turn(["<act> build abri at=(~2,~0,~0) expect: built(abri)>=100 in 2m", "<eot>"], ws)
        self.assertFalse(d.allowed)
        self.assertEqual(d.primary_reason, "build_missing_materials")
        self.assertIn("18 oak_planks", d.feedback)

    def test_rejects_give_missing_and_double_give(self) -> None:
        ws = {"inv": {"bread": 1}}
        d1 = self.guard.check_turn(["<act> give #player.Noan bread n=3 expect: have(bread)<=~-3 in 10s", "<eot>"], ws, order_id="o1")
        self.assertFalse(d1.allowed)
        self.assertEqual(d1.primary_reason, "give_missing_item")

        ws_ok = {"inv": {"bread": 5}}
        d2 = self.guard.check_turn(["<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 10s", "<eot>"], ws_ok, order_id="o1")
        self.assertTrue(d2.allowed)
        self.guard.record_executed_give("o1", "Noan", "bread", 2)

        d3 = self.guard.check_turn(["<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 10s", "<eot>"], ws_ok, order_id="o1")
        self.assertFalse(d3.allowed)
        self.assertEqual(d3.primary_reason, "double_give")

    def test_rejects_tool_too_weak_and_durability_zero_risk(self) -> None:
        d_weak = self.guard.check_turn(
            ["<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s", "<eot>"],
            {"inv": {"wooden_pickaxe": 1}},
        )
        self.assertFalse(d_weak.allowed)
        self.assertEqual(d_weak.primary_reason, "tool_too_weak")
        self.assertIn("stone_pickaxe", d_weak.feedback)

        d_diam = self.guard.check_turn(
            ["<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 25s", "<eot>"],
            {"inv": {"stone_pickaxe": 1}},
        )
        self.assertFalse(d_diam.allowed)
        self.assertEqual(d_diam.primary_reason, "tool_too_weak")

        d_dur = self.guard.check_turn(
            ["<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 25s", "<eot>"],
            {"inv": {"iron_pickaxe": 1}, "tool_durability": {"iron_pickaxe": 1}},
        )
        self.assertFalse(d_dur.allowed)
        self.assertEqual(d_dur.primary_reason, "durability_zero_risk")

        # Backup tool with durability > 1 is allowed!
        d_dur_ok = self.guard.check_turn(
            ["<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 25s", "<eot>"],
            {"inv": {"iron_pickaxe": 2}, "tool_durability": {"iron_pickaxe": [1, 180]}},
        )
        self.assertTrue(d_dur_ok.allowed, d_dur_ok.violations)

    def test_rejects_ungrounded_say_qty_claim_and_allows_deficit(self) -> None:
        d_bad = self.guard.check_turn(
            ["<say> J'ai 5 diamond en stock !", "<eot>"],
            {"inv": {"diamond": 0}},
        )
        self.assertFalse(d_bad.allowed)
        self.assertEqual(d_bad.primary_reason, "ungrounded_qty_claim")

        d_ok = self.guard.check_turn(
            ["<say> Il me manque 5 diamond pour finir.", "<eot>"],
            {"inv": {"diamond": 0}},
        )
        self.assertTrue(d_ok.allowed, d_ok.violations)


class TestSubqFactoryServerFlag(unittest.TestCase):
    def test_server_url_helpers_and_backward_compat(self) -> None:
        self.assertEqual(build_opencode_server_args(None), [])
        self.assertEqual(build_opencode_server_args(""), [])
        self.assertEqual(
            build_opencode_server_args("http://127.0.0.1:4096/"),
            ["--server", "http://127.0.0.1:4096"],
        )
        with self.assertRaises(ValueError):
            validate_server_url("ftp://bad-scheme:1234")

    def test_client_command_with_and_without_server(self) -> None:
        seen_cmds = []

        def _fake_run(cmd, **_kw):
            seen_cmds.append(list(cmd))
            stdout = (
                '{"type":"text","sessionID":"ses_mock_1","part":{"text":"{\\"ok\\": true}",'
                '"tokens":{"input":100,"cache":{"read":80,"write":0},"output":5}}}\n'
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Default (omitted --server): identical Wave 1 argv
            c1 = SubqClient(model=DEFAULT_MODEL, runner_dir=Path(tmp) / "r1", delete_old_sessions=False, _runner_fn=_fake_run)
            self.assertEqual(c1.generate_json("hello"), {"ok": True})
            self.assertNotIn("--server", seen_cmds[-1])

            # 2) With --server: injects --server http://127.0.0.1:4096
            c2 = SubqClient(
                model=DEFAULT_MODEL,
                runner_dir=Path(tmp) / "r2",
                server_url="http://127.0.0.1:4096",
                delete_old_sessions=False,
                _runner_fn=_fake_run,
            )
            self.assertEqual(c2.generate_json("hello"), {"ok": True})
            idx = seen_cmds[-1].index("--server")
            self.assertEqual(seen_cmds[-1][idx + 1], "http://127.0.0.1:4096")
            self.assertEqual(c2.stats(1.0)["server_url"], "http://127.0.0.1:4096")


if __name__ == "__main__":
    unittest.main(verbosity=2)
