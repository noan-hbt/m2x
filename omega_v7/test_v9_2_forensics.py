"""Unit tests for `omega_v7/v9_2_forensics_and_guardrail.py` (100% pass, <2ms overhead).

Run:
    sim/.venv/Scripts/python.exe -B omega_v7/test_v9_2_forensics.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.v9_2_forensics_and_guardrail import V92Guardrail  # noqa: E402


class TestV92Guardrail(unittest.TestCase):
    def setUp(self) -> None:
        self.g = V92Guardrail()

    def test_anti_loop_blocks_third_sterile_repeat_and_resets_on_progress(self) -> None:
        ws = {"inv": {"cobblestone": 1}, "pos": [10, 64, 10]}
        act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        res_fail = "<res> failed 0s missing_items | need 2 cobblestone, 2 stick"

        # First & second attempts allowed, recorded as sterile
        self.assertTrue(self.g.check_turn([act, "<eot>"], ws).allowed)
        self.g.record_outcome(act, res_fail, ws)
        self.assertTrue(self.g.check_turn([act, "<eot>"], ws).allowed)
        self.g.record_outcome(act, res_fail, ws)

        # Third identical attempt in unchanged state MUST be blocked
        d3 = self.g.check_turn([act, "<eot>"], ws)
        self.assertFalse(d3.allowed)
        self.assertEqual(d3.primary_reason, "sterile_repeat_3x")
        self.assertTrue(d3.feedback.startswith("<res> failed sterile_repeat_3x | hint: "))

        # Inventory change unlocks retry!
        ws_after = {"inv": {"cobblestone": 3, "stick": 2}, "pos": [10, 64, 10]}
        self.assertTrue(self.g.check_turn([act, "<eot>"], ws_after).allowed)

    def test_post_death_blocks_hallucinated_claim_and_spend(self) -> None:
        self.g.on_death(life_id=2, pre_death_inv={"iron_pickaxe": 1, "diamond": 3, "raw_iron": 4})
        ws_respawn = {"inv": {}}

        d_say = self.g.check_turn(["<say> J'ai encore 3 diamond sur moi.", "<eot>"], ws_respawn)
        self.assertFalse(d_say.allowed)
        self.assertEqual(d_say.primary_reason, "post_death_inv_hallucination")

        d_act = self.g.check_turn(["<act> smelt raw_iron n=2 expect: have(iron_ingot)>=+2 in 30s", "<eot>"], ws_respawn)
        self.assertFalse(d_act.allowed)
        self.assertEqual(d_act.primary_reason, "post_death_inv_hallucination")

        # Acknowledging loss is allowed!
        d_ok = self.g.check_turn(["<say> J'ai perdu mon diamond en mourant, je recommence.", "<eot>"], ws_respawn)
        self.assertTrue(d_ok.allowed, d_ok.violations)

    def test_f04_blueprint_pre_validator(self) -> None:
        # Unbalanced braces
        d_brace = self.g.check_turn(
            ["<meta> blueprint cabane size=(3,3,3) { palette w=oak_planks ; room w ((0,0,0),(2,2,2))", "<eot>"],
            {"inv": {}},
        )
        self.assertFalse(d_brace.allowed)
        self.assertEqual(d_brace.primary_reason, "dsl_invalid")

        # Out-of-bounds coord
        d_oob = self.g.check_turn(
            ["<meta> blueprint cabane size=(3,3,3) { palette w=oak_planks ; fill ((0,0,0),(4,2,2)) w }", "<eot>"],
            {"inv": {}},
        )
        self.assertFalse(d_oob.allowed)
        self.assertEqual(d_oob.primary_reason, "dsl_invalid")

        # Multi-char palette key
        d_pal = self.g.check_turn(
            ["<meta> blueprint cabane size=(3,3,3) { palette wall=oak_planks ; fill ((0,0,0),(2,2,2)) wall }", "<eot>"],
            {"inv": {}},
        )
        self.assertFalse(d_pal.allowed)
        self.assertEqual(d_pal.primary_reason, "dsl_invalid")

        # Valid blueprint passes & registers plan
        d_good = self.g.check_turn(
            ["<meta> blueprint abri size=(3,3,3) { palette w=oak_planks f=cobblestone ; room w ((0,0,0),(2,2,2)) floor=f door=north roof=flat }", "<eot>"],
            {"inv": {}},
        )
        self.assertTrue(d_good.allowed, d_good.violations)

        # Undefined plan rejected when known_blueprints is non-empty
        d_undef = self.g.check_turn(
            ["<act> build missing_plan at=(10,64,10) expect: built(missing_plan)>=100 in 2m", "<eot>"],
            {"inv": {}},
        )
        self.assertFalse(d_undef.allowed)
        self.assertEqual(d_undef.primary_reason, "dsl_invalid")

    def test_protected_zone_grief_blocked(self) -> None:
        ws = {"inv": {}, "protected_zones": [{"name": "spawn", "from": [0, 60, 0], "to": [10, 70, 10]}]}
        d = self.g.check_turn(["<act> break (5,64,5) expect: ok in 10s", "<eot>"], ws)
        self.assertFalse(d.allowed)
        self.assertEqual(d.primary_reason, "protected_zone_grief")

    def test_inherits_base_rules_and_latency_under_2ms(self) -> None:
        ws = {"inv": {"wooden_pickaxe": 1, "bread": 4}}
        # Warm cache
        self.g.check_turn(["<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 20s", "<eot>"], ws)
        d = self.g.check_turn(["<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 20s", "<eot>"], ws)
        self.assertFalse(d.allowed)
        self.assertEqual(d.primary_reason, "tool_too_weak")
        self.assertLess(d.elapsed_ms, 2.0)

        # Double give still caught
        act_g = "<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 10s"
        self.assertTrue(self.g.check_turn([act_g, "<eot>"], ws, order_id="ord1").allowed)
        self.g.record_executed_give("ord1", "Noan", "bread", 2)
        d_dg = self.g.check_turn([act_g, "<eot>"], ws, order_id="ord1")
        self.assertFalse(d_dg.allowed)
        self.assertEqual(d_dg.primary_reason, "double_give")


if __name__ == "__main__":
    unittest.main(verbosity=2)
