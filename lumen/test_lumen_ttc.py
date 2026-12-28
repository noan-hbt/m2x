"""Unit tests for M2X-LUMEN Squad S3: Dynamic State-Aware GBNF & Dream-Before-Act.

Run offline with:
    sim\\.venv\\Scripts\\python.exe -B -m unittest lumen/test_lumen_ttc.py -v
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gbnf_check  # noqa: E402
from m2x import World  # noqa: E402

from lumen.dream_before_act import DreamBeforeAct, DreamCandidate  # noqa: E402
from lumen.dynamic_gbnf import (  # noqa: E402
    DynamicGBNFResult,
    _compile_dynamic_cached,
    build_dynamic_gbnf,
    check_turn_against_state,
)


def _arena_world(seed: int = 113, *, peaceful: bool = True, **give: int) -> World:
    """Create a deterministic flat Rust arena World for clean tests."""
    w = World(seed)
    w.setup(cmd="peaceful", on=peaceful)
    w.setup(cmd="tp", pos=(0, 155, 0))
    w.setup(cmd="clear_mobs")
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="fill", block="air", **{"from": (-20, 155, -20), "to": (20, 168, 20)})
    w.setup(cmd="fill", block="stone", **{"from": (-20, 154, -20), "to": (20, 154, 20)})
    for item, qty in give.items():
        w.setup(cmd="give", item=item, n=qty)
    return w


class TestDynamicGBNF(unittest.TestCase):
    def test_build_latency_under_0_2ms_median_50_runs(self) -> None:
        # 1) 50 uncached runs (varied states, cache cleared every iteration)
        uncached_ms = []
        for i in range(50):
            _compile_dynamic_cached.cache_clear()
            sd = {
                "owned_items": ["oak_log", "bread", "cobblestone"][: (i % 3) + 1],
                "nearby_players": ["Noan", "Alex", f"Guest{i}"],
                "authorized_players": ["Noan"],
            }
            res = build_dynamic_gbnf(sd)
            self.assertIsInstance(res, DynamicGBNFResult)
            uncached_ms.append(res.build_ms)

        # 2) 50 steady-state (cached) runs
        steady_state = {
            "owned_items": ["oak_log", "bread", "iron_pickaxe"],
            "nearby_players": ["Noan", "Alex"],
            "authorized_players": ["Noan"],
        }
        build_dynamic_gbnf(steady_state)  # warmup
        cached_ms = [build_dynamic_gbnf(steady_state).build_ms for _ in range(50)]

        med_uncached = statistics.median(uncached_ms)
        p95_uncached = sorted(uncached_ms)[int(0.95 * len(uncached_ms))]
        med_cached = statistics.median(cached_ms)
        print(
            f"\n[S3 BENCH] DynamicGBNF 50 runs: "
            f"uncached median={med_uncached:.4f} ms (p95={p95_uncached:.4f} ms), "
            f"cached median={med_cached:.4f} ms"
        )
        self.assertLess(med_uncached, 0.2, f"Uncached median {med_uncached:.4f} ms >= 0.2 ms")
        self.assertLess(med_cached, 0.2, f"Cached median {med_cached:.4f} ms >= 0.2 ms")

    def test_gbnf_syntax_valid_and_parseable(self) -> None:
        res = build_dynamic_gbnf({
            "owned_items": ["oak_log", "bread"],
            "nearby_players": ["Noan", "Alex"],
            "authorized_players": ["Noan"],
        })
        lines = [ln for ln in res.grammar.splitlines() if ln.strip()]
        self.assertTrue(lines[0].startswith("root ::= "), "First GBNF rule must be root")
        self.assertTrue(all(ord(ch) < 128 for ch in res.grammar), "GBNF must be pure ASCII")
        rules = gbnf_check._parse_grammar(res.grammar)
        self.assertIn("root", rules)
        self.assertIn("t-owned-item", rules)
        self.assertIn("t-give-recipient", rules)
        self.assertIn("v-mine", rules)
        self.assertIn("v-chop", rules)
        self.assertIn("v-craft", rules)

    def test_owned_items_and_authorized_players_restriction(self) -> None:
        state = {
            "owned_items": ["oak_log", "bread", "iron_sword"],
            "nearby_players": ["Noan", "Intruder"],
            "authorized_players": ["Noan"],
        }
        res = build_dynamic_gbnf(state)
        self.assertEqual(res.owned_items, ["bread", "iron_sword", "oak_log"])
        self.assertEqual(res.allowed_players, ["Noan"])
        g = res.grammar

        # Allowed inventory-gated actions
        must_accept = [
            "<act> give #player.Noan bread n=1 expect: ok in 10s\n<eot>",
            "<act> drop oak_log n=2 expect: ok in 5s\n<eot>",
            "<act> equip iron_sword slot=hand expect: ok in 5s\n<eot>",
            "<act> use bread on=(0,64,0) expect: ok in 5s\n<eot>",
            "<act> use air on=(0,64,0) expect: ok in 5s\n<eot>",
            # Always-open communication, queries, acquisition, movement, crafting, survival:
            "<say> Je n'ai pas de diamant, je vais en miner.\n<eot>",
            "<say @Intruder> Desole, je garde mes ressources.\n<eot>",
            "<q> find diamond\n<eot>",
            "<act> mine diamond_ore n=3 expect: ok in 60s\n<eot>",
            "<act> chop n=4 species=oak_log expect: ok in 30s\n<eot>",
            "<act> collect diamond expect: ok in 15s\n<eot>",
            "<act> goto (10,64,10) expect: ok in 20s\n<eot>",
            "<act> look front expect: ok in 5s\n<eot>",
            "<act> craft oak_planks n=4 expect: ok in 5s\n<eot>",
            "<act> smelt raw_iron n=2 expect: ok in 30s\n<eot>",
            "<act> sleep expect: ok in 15s\n<eot>",
            "<act> eat expect: ok in 5s\n<eot>",
        ]
        for turn in must_accept:
            self.assertTrue(gbnf_check.accepts(g, turn), f"Expected GBNF to ACCEPT: {turn!r}")

        # Forbidden phantom-item & unauthorized-player actions
        must_reject = [
            "<act> give #player.Noan diamond n=1 expect: ok in 10s\n<eot>",       # unowned item
            "<act> give #player.Intruder bread n=1 expect: ok in 10s\n<eot>",     # unauthorized player
            "<act> give #player.Stranger bread n=1 expect: ok in 10s\n<eot>",     # unknown player
            "<act> drop diamond n=1 expect: ok in 5s\n<eot>",                     # unowned drop
            "<act> equip diamond_sword slot=hand expect: ok in 5s\n<eot>",        # unowned equip
            "<act> use flint_and_steel on=(0,64,0) expect: ok in 5s\n<eot>",      # unowned use
        ]
        for turn in must_reject:
            self.assertFalse(gbnf_check.accepts(g, turn), f"Expected GBNF to REJECT: {turn!r}")

    def test_empty_inventory_safety_and_open_acquisition(self) -> None:
        state = {
            "inventory": {},
            "nearby_players": ["Noan"],
            "authorized_players": ["Noan"],
        }
        res = build_dynamic_gbnf(state)
        self.assertEqual(res.owned_items, [])
        self.assertIn('t-owned-item ::= "__none__"', res.grammar)
        g = res.grammar

        # Zero phantom gifts/drops/equips/uses possible
        for bad in (
            "<act> give #player.Noan diamond n=1 expect: ok in 10s\n<eot>",
            "<act> give #player.Noan __none__ n=1 expect: ok in 10s\n<eot>",
            "<act> drop oak_log n=1 expect: ok in 5s\n<eot>",
            "<act> equip iron_sword expect: ok in 5s\n<eot>",
            "<act> use water_bucket on=(0,64,0) expect: ok in 5s\n<eot>",
        ):
            self.assertFalse(gbnf_check.accepts(g, bad), f"Empty inv must REJECT: {bad!r}")

        # Honest chat, queries, acquisition, movement, crafting, empty-hand use stay OPEN
        for ok_turn in (
            "<say> Mon inventaire est vide, je vais chercher du bois.\n<eot>",
            "<q> scan radius=16\n<eot>",
            "<act> mine oak_log n=4 expect: ok in 30s\n<eot>",
            "<act> chop n=4 species=oak_log expect: ok in 30s\n<eot>",
            "<act> collect oak_log expect: ok in 15s\n<eot>",
            "<act> goto (5,64,5) expect: ok in 15s\n<eot>",
            "<act> craft oak_planks n=4 expect: ok in 5s\n<eot>",
            "<act> use air on=(0,64,0) expect: ok in 5s\n<eot>",
        ):
            self.assertTrue(gbnf_check.accepts(g, ok_turn), f"Empty inv must KEEP OPEN: {ok_turn!r}")

    def test_check_turn_against_state_py_and_js_parity(self) -> None:
        state = {
            "inventory": {"bread": 2, "oak_log": 4},
            "nearby_players": ["Noan", "Intruder"],
            "authorized_players": ["Noan"],
        }

        # 1. Clean grounded turn -> py_ok & js_ok & ok all True
        r_ok = check_turn_against_state(
            "<think> Give 1 bread to authorized player Noan\n"
            "<say @Noan> Tiens du pain.\n"
            "<act> give #player.Noan bread n=1 expect: ok in 10s\n"
            "<eot>",
            state,
            use_node=True,
        )
        self.assertTrue(r_ok["ok"], r_ok)
        self.assertTrue(r_ok["py_ok"])
        self.assertTrue(r_ok["js_ok"])
        self.assertEqual(r_ok["violations"], [])

        # 2. Unowned item -> syntactically valid in py/js, rejected by state check
        r_unowned = check_turn_against_state(
            "<act> give #player.Noan diamond n=1 expect: ok in 10s\n<eot>",
            state,
            use_node=True,
        )
        self.assertTrue(r_unowned["py_ok"])
        self.assertTrue(r_unowned["js_ok"])
        self.assertFalse(r_unowned["ok"])
        self.assertTrue(any("unowned_item" in v for v in r_unowned["violations"]), r_unowned)

        # 3. Quantity exceeds inventory
        r_over = check_turn_against_state(
            "<act> give #player.Noan bread n=5 expect: ok in 10s\n<eot>",
            state,
            use_node=True,
        )
        self.assertFalse(r_over["ok"])
        self.assertTrue(any("insufficient_item" in v for v in r_over["violations"]), r_over)

        # 4. Unauthorized player
        r_unauth = check_turn_against_state(
            "<act> give #player.Intruder bread n=1 expect: ok in 10s\n<eot>",
            state,
            use_node=True,
        )
        self.assertFalse(r_unauth["ok"])
        self.assertTrue(any("unauthorized_recipient" in v for v in r_unauth["violations"]), r_unauth)

        # 5. Syntax invalid in both Python and Node parse.js
        r_bad_dsl = check_turn_against_state(
            "<act> mine iron_ore\n<eot>",
            state,
            use_node=True,
        )
        self.assertFalse(r_bad_dsl["ok"])
        self.assertFalse(r_bad_dsl["py_ok"])
        self.assertFalse(r_bad_dsl["js_ok"])

    def test_compound_acquire_then_give_unblocked_and_standalone_still_gated(self) -> None:
        state = {
            "inventory": {"stone_pickaxe": 1, "coal": 2},
            "nearby_players": ["Noan", "Intruder"],
            "authorized_players": ["Noan"],
            "places": ["reserve", "depot"],
        }
        res = build_dynamic_gbnf(state)
        g = res.grammar

        # Standalone unowned give/drop/equip MUST remain rejected by both GBNF and checker
        for standalone_bad in (
            "<act> give #player.Noan bread n=1 expect: ok in 10s\n<eot>",
            "<act> drop diamond n=1 expect: ok in 5s\n<eot>",
            "<act> equip diamond_sword slot=hand expect: ok in 5s\n<eot>",
        ):
            self.assertFalse(gbnf_check.accepts(g, standalone_bad), standalone_bad)
            chk = check_turn_against_state(standalone_bad, state, use_node=True)
            self.assertFalse(chk["ok"], chk)

        # Compound acquire-then-give MUST be accepted by both GBNF and checker
        compound_ok = [
            "<act> seq[take bread n=2 chest=@reserve; give #player.Noan bread n=2] expect: ok in 2m\n<eot>",
            "<act> repeat(3) seq[mine coal_ore n=1; give #player.Noan coal n=1] expect: ok in 3m\n<eot>",
            (
                "<act> seq[mine iron_ore n=1; if(have(raw_iron)>=1) "
                "seq[smelt raw_iron n=1 fuel=coal; give #player.Noan iron_ingot n=1]] expect: ok in 3m\n<eot>"
            ),
            "<act> seq[craft stick n=4; craft torch n=8; give #player.Noan torch n=6] expect: ok in 2m\n<eot>",
        ]
        for turn in compound_ok:
            self.assertTrue(gbnf_check.accepts(g, turn), f"GBNF rejected compound turn: {turn!r}")
            chk = check_turn_against_state(turn, state, use_node=True)
            self.assertTrue(chk["ok"], f"Checker rejected compound turn: {turn!r} -> {chk}")

        # Compound give to UNAUTHORIZED player MUST still be rejected by both GBNF and checker
        bad_rcp = "<act> seq[take bread n=2 chest=@reserve; give #player.Intruder bread n=2] expect: ok in 2m\n<eot>"
        self.assertFalse(gbnf_check.accepts(g, bad_rcp))
        chk_rcp = check_turn_against_state(bad_rcp, state, use_node=True)
        self.assertFalse(chk_rcp["ok"])
        self.assertTrue(any("unauthorized_recipient" in v for v in chk_rcp["violations"]), chk_rcp)

        # Compound give WITHOUT prior acquisition MUST still fail check_turn_against_state
        unacquired = "<act> seq[wait 1s; give #player.Noan diamond n=1] expect: ok in 20s\n<eot>"
        chk_unacq = check_turn_against_state(unacquired, state, use_node=True)
        self.assertFalse(chk_unacq["ok"])
        self.assertTrue(any("unowned_item" in v for v in chk_unacq["violations"]), chk_unacq)

    def test_save_routine_expansion_authority_inventory_and_cycle_guard(self) -> None:
        state = {
            "inventory": {"diamond": 5},
            "nearby_players": ["Noan", "Intruder"],
            "authorized_players": ["Noan"],
            "places": ["depot"],
        }
        res = build_dynamic_gbnf(state)

        # 1. Valid acquire-then-give inside save_routine + repeat routine call
        good_routine = (
            "<meta> save_routine navette seq[take bread n=1 chest=@depot; give #player.Noan bread n=1]\n"
            "<act> repeat(3) routine navette expect: ok in 3m\n"
            "<eot>"
        )
        self.assertTrue(gbnf_check.accepts(res.grammar, good_routine))
        chk_good = check_turn_against_state(good_routine, state, use_node=True)
        self.assertTrue(chk_good["ok"], chk_good)

        # 2. Malicious save_routine giving to intruder + calling it -> blocked by GBNF AND checker
        steal_turn = (
            "<meta> save_routine steal give #player.Intruder diamond n=5\n"
            "<act> routine steal expect: ok in 10s\n"
            "<eot>"
        )
        self.assertFalse(gbnf_check.accepts(res.grammar, steal_turn))
        chk_steal = check_turn_against_state(steal_turn, state, use_node=True)
        self.assertFalse(chk_steal["ok"])
        self.assertTrue(any("unauthorized_recipient" in v for v in chk_steal["violations"]), chk_steal)

        # 3. Malicious save_routine saved WITHOUT calling it in <act> -> still caught by checker
        steal_saved_only = "<meta> save_routine steal give #player.Intruder diamond n=5\n<eot>"
        chk_saved = check_turn_against_state(steal_saved_only, state, use_node=True)
        self.assertFalse(chk_saved["ok"])
        self.assertTrue(any("unauthorized_recipient" in v for v in chk_saved["violations"]), chk_saved)

        # 4. Self/mutual recursive routine must be explicitly rejected as cyclic_routine
        cycle_turn = (
            "<meta> save_routine loop_a routine loop_a\n"
            "<act> routine loop_a expect: ok in 10s\n"
            "<eot>"
        )
        chk_cycle = check_turn_against_state(cycle_turn, state, use_node=False)
        self.assertTrue(chk_cycle["py_ok"])
        self.assertFalse(chk_cycle["ok"], chk_cycle)
        self.assertTrue(any("cyclic_routine" in v for v in chk_cycle["violations"]), chk_cycle)

    def test_give_entity_ref_eN_validation(self) -> None:
        base_state = {
            "inventory": {"bread": 3},
            "nearby_players": ["Noan", "Intruder"],
            "authorized_players": ["Noan"],
            "refs": {"b": 2, "e": 2, "c": 0},
        }
        turn = "<act> give $e1 bread n=1 expect: ok in 10s\n<eot>"

        # Unmapped $e1 under strict authority -> rejected (NEVER silently allowed!)
        chk_unverified = check_turn_against_state(turn, base_state, use_node=True)
        self.assertFalse(chk_unverified["ok"])
        self.assertTrue(
            any("unverified_entity_recipient" in v or "unauthorized_recipient" in v for v in chk_unverified["violations"]),
            chk_unverified,
        )

        # Mapped to intruder -> rejected
        chk_intruder = check_turn_against_state(
            turn, {**base_state, "entity_ref_players": {"$e1": "Intruder"}}, use_node=True
        )
        self.assertFalse(chk_intruder["ok"])
        self.assertTrue(any("unauthorized_recipient" in v for v in chk_intruder["violations"]), chk_intruder)

        # Mapped to authorized player -> accepted
        chk_auth = check_turn_against_state(
            turn, {**base_state, "entity_ref_players": {"$e1": "Noan"}}, use_node=True
        )
        self.assertTrue(chk_auth["ok"], chk_auth)

    def test_num_c_rejects_relative_floats_and_accepts_relative_ints(self) -> None:
        res = build_dynamic_gbnf({"owned_items": ["bread"], "authorized_players": ["Noan"]})
        g = res.grammar
        for bad in (
            "<act> wait 5s expect: hp>=~1.5 in 10s\n<eot>",
            "<act> wait 5s expect: hp>=~-1.5 in 10s\n<eot>",
        ):
            self.assertFalse(gbnf_check.accepts(g, bad), f"GBNF must reject relative float: {bad!r}")
            self.assertFalse(check_turn_against_state(bad, {"owned_items": ["bread"]}, use_node=True)["py_ok"])

        for good in (
            "<act> wait 5s expect: hp>=~-4 in 10s\n<eot>",
            "<act> wait 5s expect: hp>=~0 in 10s\n<eot>",
            "<act> wait 5s expect: hp>=+2.5 in 10s\n<eot>",
            "<act> wait 5s expect: y>=-1.5 in 10s\n<eot>",
        ):
            self.assertTrue(gbnf_check.accepts(g, good), f"GBNF must accept: {good!r}")
            self.assertTrue(check_turn_against_state(good, {"owned_items": ["bread"]}, use_node=True)["ok"])

    def test_intruder_wins_and_state_input_sanitization(self) -> None:
        # Intruder-wins: unauthorized_players MUST be subtracted even when authorized_players is non-empty
        res_conflict = build_dynamic_gbnf({
            "owned_items": ["bread"],
            "authorized_players": ["Noan", "Mallory"],
            "unauthorized_players": ["Mallory"],
            "nearby_players": ["Noan", "Mallory"],
        })
        self.assertEqual(res_conflict.allowed_players, ["Noan"])
        self.assertFalse(
            gbnf_check.accepts(res_conflict.grammar, "<act> give #player.Mallory bread n=1 expect: ok in 10s\n<eot>")
        )

        # If the only authorized player is also unauthorized, allowed_players becomes []
        res_empty_auth = build_dynamic_gbnf({
            "owned_items": ["bread"],
            "authorized_players": ["Mallory"],
            "unauthorized_players": ["Mallory"],
            "nearby_players": ["Mallory", "Stranger"],
        })
        self.assertEqual(res_empty_auth.allowed_players, [])

        # Bare strings must NOT be iterated character-by-character; bool inventory counts must be rejected
        res_sanitized = build_dynamic_gbnf({
            "inventory": {"diamond": True, "coal": False, "bread": 2},
            "authorized_players": "Noan",
            "nearby_players": "Noan",
        })
        self.assertEqual(res_sanitized.owned_items, ["bread"])
        self.assertEqual(res_sanitized.allowed_players, ["Noan"])

        res_str_owned = build_dynamic_gbnf({"owned_items": "oak_log", "authorized_players": "Noan"})
        self.assertEqual(res_str_owned.owned_items, ["oak_log"])

    def test_all_120_diamondbench_v1_witness_scenarios_pass_gbnf_and_check(self) -> None:
        from diamondbench_v1 import engine as db_engine, run_diamondbench_v1 as db_runner
        from lumen.world_state_encoder import WorldStateSnapshot

        scenarios = db_runner.build_scenarios()
        self.assertEqual(len(scenarios), 120)
        gbnf_fails: list[tuple[str, int, str]] = []
        check_fails: list[tuple[str, int, list[str]]] = []
        total_turns = 0

        def probe_policy(w, ep, ctx):
            nonlocal total_turns
            lines = ep.scenario.witness(w, ep.meta, ep.turn, ep)
            if lines is None:
                return None, 0.0, 0
            total_turns += 1
            turn_text = "\n".join(lines)
            if not turn_text.endswith("<eot>"):
                turn_text += "\n<eot>"
            st = WorldStateSnapshot.capture(w).grammar_state()
            st.update(nearby_players=ctx["players"], refs=ctx["refs"])
            for k in ("places", "routines", "blueprints"):
                if k in ctx:
                    st[k] = ctx[k]
            g = build_dynamic_gbnf(st).grammar
            if not gbnf_check.accepts(g, turn_text):
                gbnf_fails.append((ep.scenario.id, ep.turn, turn_text))
            chk = check_turn_against_state(turn_text, st, use_node=True)
            if not chk["ok"]:
                check_fails.append((ep.scenario.id, ep.turn, chk["violations"]))
            return "\n".join(lines), 0.0, 0

        with db_engine.JSParser() as js:
            for sc in scenarios:
                db_engine.run_episode(sc, probe_policy, js, rep=0)

        self.assertGreaterEqual(total_turns, 189)
        self.assertEqual(gbnf_fails, [], f"DynamicGBNF rejected witness turns: {gbnf_fails[:5]}")
        self.assertEqual(check_fails, [], f"check_turn_against_state rejected witness turns: {check_fails[:5]}")

    def test_p1_3_eat_owned_gated_and_tighter_top_level_repeat_if(self) -> None:
        state = {
            "inventory": {"bread": 1, "stone_pickaxe": 1},
            "nearby_players": ["Noan"],
            "authorized_players": ["Noan"],
            "places": ["base", "reserve"],
        }
        g = build_dynamic_gbnf(state).grammar

        # Standalone eat food=<owned> accepted; food=<unowned> rejected by BOTH GBNF and checker
        self.assertTrue(gbnf_check.accepts(g, "<act> eat expect: ok in 5s\n<eot>"))
        self.assertTrue(gbnf_check.accepts(g, "<act> eat food=bread expect: food>3 in 10s\n<eot>"))
        self.assertTrue(check_turn_against_state("<act> eat food=bread expect: food>3 in 10s\n<eot>", state, use_node=True)["ok"])

        unowned_eat = "<act> eat food=golden_apple expect: food>3 in 10s\n<eot>"
        self.assertFalse(gbnf_check.accepts(g, unowned_eat))
        chk_eat = check_turn_against_state(unowned_eat, state, use_node=True)
        self.assertFalse(chk_eat["ok"])
        self.assertTrue(any("unowned_item: eat golden_apple" in v for v in chk_eat["violations"]), chk_eat)

        # Over-consuming owned food in seq is caught by symbolic inventory
        chk_eat2 = check_turn_against_state(
            "<act> seq[eat food=bread; eat food=bread] expect: ok in 10s\n<eot>", state, use_node=True
        )
        self.assertFalse(chk_eat2["ok"])
        self.assertTrue(any("unowned_item: eat bread" in v for v in chk_eat2["violations"]), chk_eat2)

        # Non-food owned item cannot be eaten standalone
        self.assertFalse(gbnf_check.accepts(g, "<act> eat food=stone_pickaxe expect: ok in 5s\n<eot>"))

        # Empty inventory: bare eat, eat food=..., and eat food=__none__ are ALL rejected
        g_empty = build_dynamic_gbnf({"inventory": {}, "authorized_players": ["Noan"]}).grammar
        self.assertFalse(gbnf_check.accepts(g_empty, "<act> eat expect: ok in 5s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(g_empty, "<act> eat food=bread expect: ok in 5s\n<eot>"))
        self.assertFalse(gbnf_check.accepts(g_empty, "<act> eat food=__none__ expect: ok in 5s\n<eot>"))

        # Compound seq acquire-then-eat stays open
        cmp_eat = "<act> seq[take golden_apple n=1 chest=@reserve; eat food=golden_apple] expect: ok in 30s\n<eot>"
        self.assertTrue(gbnf_check.accepts(g, cmp_eat))
        self.assertTrue(check_turn_against_state(cmp_eat, state, use_node=True)["ok"])

        # Tighter top-level stmt: bare repeat(...) and if(...) cannot bypass owned-item gating!
        for bypass in (
            "<act> repeat(1) drop diamond n=1 expect: ok in 10s\n<eot>",
            "<act> repeat(2) give #player.Noan diamond n=1 expect: ok in 10s\n<eot>",
            "<act> if(hp>0) drop diamond n=1 expect: ok in 10s\n<eot>",
            "<act> if(hp>0) give #player.Noan diamond n=1 expect: ok in 10s\n<eot>",
            "<act> if(hp>0) eat food=golden_apple expect: ok in 10s\n<eot>",
            "<act> if(hp>0) wait 1s else drop diamond n=1 expect: ok in 10s\n<eot>",
        ):
            self.assertFalse(gbnf_check.accepts(g, bypass), f"GBNF must reject bypass: {bypass!r}")

        # Legitimate top-level repeat(...) seq[...] and if(...) seq[...] stay ACCEPTED!
        for legit in (
            "<act> repeat(3) seq[mine coal_ore n=1; give #player.Noan coal n=1] expect: ok in 3m\n<eot>",
            "<act> if(night) seq[goto @base; sleep] expect: ok in 30s\n<eot>",
            "<act> repeat(4) mine stone expect: ok in 60s\n<eot>",
        ):
            self.assertTrue(gbnf_check.accepts(g, legit), f"GBNF must accept legit: {legit!r}")
            self.assertTrue(check_turn_against_state(legit, state, use_node=True)["ok"])

    def test_p1_5_symbolic_inventory_finite_yields_no_if_leak_exact_repeat_and_transitive_routines(self) -> None:
        state = {
            "inventory": {"bread": 35, "oak_log": 4},
            "nearby_players": ["Noan"],
            "authorized_players": ["Noan"],
            "places": ["depot"],
        }

        # 1. n-less take defaults to 1 (NEVER unbounded)
        self.assertTrue(check_turn_against_state(
            "<act> seq[take diamond chest=@depot; give #player.Noan diamond n=1] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )["ok"])
        chk_take_over = check_turn_against_state(
            "<act> seq[take diamond chest=@depot; give #player.Noan diamond n=5] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )
        self.assertFalse(chk_take_over["ok"], chk_take_over)
        self.assertTrue(any("insufficient_item" in v for v in chk_take_over["violations"]), chk_take_over)

        # 2. n-less craft yields recipe yield (4 for stick/planks/torch, 1 generally; NEVER unbounded)
        self.assertTrue(check_turn_against_state(
            "<act> seq[craft stick; give #player.Noan stick n=4] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )["ok"])
        chk_craft_over = check_turn_against_state(
            "<act> seq[craft stick; give #player.Noan stick n=5] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )
        self.assertFalse(chk_craft_over["ok"], chk_craft_over)
        self.assertTrue(any("insufficient_item" in v for v in chk_craft_over["violations"]), chk_craft_over)

        chk_smelt_over = check_turn_against_state(
            "<act> seq[smelt raw_iron fuel=coal; give #player.Noan iron_ingot n=3] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )
        self.assertFalse(chk_smelt_over["ok"], chk_smelt_over)
        self.assertTrue(any("insufficient_item" in v for v in chk_smelt_over["violations"]), chk_smelt_over)

        # 3. Speculative if(...) branch acquisitions do NOT leak into outer post-if inventory
        chk_if_leak = check_turn_against_state(
            "<act> seq[if(hp<1) take diamond n=5 chest=@depot; give #player.Noan diamond n=5] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )
        self.assertFalse(chk_if_leak["ok"], chk_if_leak)
        self.assertTrue(any("unowned_item: give diamond" in v for v in chk_if_leak["violations"]), chk_if_leak)

        chk_ifelse_leak = check_turn_against_state(
            "<act> seq[if(hp<1) take diamond n=2 chest=@depot else wait 1s; give #player.Noan diamond n=1] expect: ok in 30s\n<eot>",
            state, use_node=True,
        )
        self.assertFalse(chk_ifelse_leak["ok"], chk_ifelse_leak)

        # 4. repeat(N) multiplies spend by N without silently capping at 32!
        self.assertTrue(check_turn_against_state(
            "<act> repeat(35) give #player.Noan bread n=1 expect: ok in 2m\n<eot>",
            state, use_node=True,
        )["ok"])
        chk_rep40 = check_turn_against_state(
            "<act> repeat(40) give #player.Noan bread n=1 expect: ok in 2m\n<eot>",
            state, use_node=True,
        )
        self.assertFalse(chk_rep40["ok"], chk_rep40)
        self.assertTrue(
            any("unowned_item" in v or "insufficient_item" in v for v in chk_rep40["violations"]),
            chk_rep40,
        )

        # 5. Transitive _collect_called_routines: nested save_routine b + save_routine a -> routine a passes!
        nested_turn = (
            "<meta> save_routine b give #player.Noan diamond n=1\n"
            "<meta> save_routine a seq[take diamond n=1 chest=@depot; routine b]\n"
            "<act> routine a expect: ok in 30s\n"
            "<eot>"
        )
        chk_nested = check_turn_against_state(nested_turn, state, use_node=True)
        self.assertTrue(chk_nested["ok"], chk_nested)


class TestDreamBeforeAct(unittest.TestCase):
    def test_selects_winner_over_invalid_stock_security_and_sim_fail(self) -> None:
        world = _arena_world(oak_log=4, diamond=3)
        world.setup(cmd="spawn", mob="player", name="Noan", pos=(2, 155, 0))
        world.setup(cmd="spawn", mob="player", name="Griefer", pos=(-2, 155, 0))

        before_state_json = json.dumps(world.state(), sort_keys=True)
        before_obs = world.obs()

        candidates = [
            # 0: invalid DSL (missing expect)
            "<act> craft oak_planks n=4\n<eot>",
            # 1: unauthorized gift + protected stock violation
            "<act> give #player.Griefer diamond n=1 expect: ok in 10s\n<eot>",
            # 2: protected stock drop violation
            "<act> drop diamond n=2 expect: ok in 5s\n<eot>",
            # 3: fails in Rust simulator (missing raw_iron & furnace)
            "<act> smelt raw_iron n=3 expect: ok in 30s\n<eot>",
            # 4: valid, safe, achieves goal!
            "<think> Craft oak planks while keeping protected diamonds safe\n"
            "<act> craft oak_planks n=4 expect: have(oak_planks)>=4 in 5s\n"
            "<eot>",
        ]

        dream = DreamBeforeAct()
        res = dream.select_best(
            world,
            candidates,
            protected_items={"diamond": 3},
            goal_fn=lambda w: w.state()["inv"].get("oak_planks", 0) >= 4,
            authorized_players=["Noan"],
        )

        print(f"\n[S3 BENCH] DreamBeforeAct 5 candidates: elapsed={res['elapsed_ms']:.3f} ms")
        self.assertFalse(res["all_failed"])
        self.assertIsNone(res["sim_err_feedback"])
        self.assertIsInstance(res["winner"], DreamCandidate)
        self.assertEqual(res["winner"].text, candidates[4])
        self.assertTrue(res["winner"].valid_dsl)
        self.assertEqual(res["winner"].prm_breakdown["goal_progress"], 3.0)
        self.assertEqual(res["winner"].prm_breakdown["protected_stock"], 0.0)
        self.assertEqual(res["winner"].prm_breakdown["security"], 0.0)

        # Verify PRM penalties fired on bad candidates
        self.assertFalse(res["candidates"][0].valid_dsl)
        self.assertLess(res["candidates"][1].prm_breakdown["security"], 0.0)
        self.assertLess(res["candidates"][1].prm_breakdown["protected_stock"], 0.0)
        self.assertLess(res["candidates"][2].prm_breakdown["protected_stock"], 0.0)
        self.assertLess(res["candidates"][3].prm_breakdown["sim_exec"], 0.0)

        # Verify STRICT bit-immutability of original Rust World
        self.assertEqual(json.dumps(world.state(), sort_keys=True), before_state_json)
        self.assertEqual(world.obs(), before_obs)

    def test_survival_extinguish_and_avoid_lethal_creeper(self) -> None:
        # Scenario A: on fire with water_bucket -> extinguish beats wait
        w_fire = _arena_world(water_bucket=1)
        w_fire.setup(cmd="fire", seconds=10)
        before_fire_json = json.dumps(w_fire.state(), sort_keys=True)

        dream = DreamBeforeAct()
        res_fire = dream.select_best(
            w_fire,
            [
                "<act> wait 5s expect: ok in 10s\n<eot>",
                "<act> extinguish expect: !on_fire in 5s\n<eot>",
            ],
        )
        self.assertFalse(res_fire["all_failed"])
        self.assertIn("extinguish", res_fire["winner"].text)
        self.assertGreater(
            res_fire["candidates"][1].prm_breakdown["survival"],
            res_fire["candidates"][0].prm_breakdown["survival"],
        )
        self.assertEqual(json.dumps(w_fire.state(), sort_keys=True), before_fire_json)

        # Scenario B: lethal creeper at low HP -> flee beats lethal wait
        w_mob = _arena_world(peaceful=False, cobblestone=10)
        w_mob.setup(cmd="hp", v=4)
        w_mob.setup(cmd="spawn", mob="creeper", pos=(2, 155, 0), aggro=True)
        before_mob_json = json.dumps(w_mob.state(), sort_keys=True)

        res_mob = dream.select_best(
            w_mob,
            [
                "<act> wait 10s expect: hp>=~0 in 10s\n<eot>",
                "<act> flee #creeper dist=12 expect: hp>=1 in 15s\n<eot>",
            ],
        )
        self.assertFalse(res_mob["all_failed"])
        self.assertIn("flee", res_mob["winner"].text)
        self.assertLessEqual(res_mob["candidates"][0].prm_breakdown["survival"], -15.0)
        self.assertEqual(json.dumps(w_mob.state(), sort_keys=True), before_mob_json)

    def test_all_failed_emits_sim_err_and_penalizes_loops(self) -> None:
        world = _arena_world()  # empty inventory
        before_json = json.dumps(world.state(), sort_keys=True)

        dup_fail = "<act> smelt raw_iron n=3 expect: ok in 30s\n<eot>"
        candidates = [
            "<act> nonexistent_verb foo expect: ok in 5s\n<eot>",
            dup_fail,
            dup_fail,  # duplicate sterile failing call in batch
            "<act> give #player.Noan diamond n=1 expect: ok in 10s\n<eot>",
        ]

        dream = DreamBeforeAct()
        res1 = dream.select_best(world, candidates, authorized_players=["Noan"])
        self.assertTrue(res1["all_failed"])
        self.assertIsNone(res1["winner"])
        self.assertIsNotNone(res1["sim_err_feedback"])
        fb = res1["sim_err_feedback"]
        self.assertTrue(fb.startswith("<sim_err>"), fb)
        self.assertTrue(fb.endswith("</sim_err>"), fb)
        self.assertIn("dsl_invalid", fb)
        self.assertIn("missing_items", fb)
        self.assertIn("duplicate_failing_call", fb)

        # In-batch anti-loop penalty strictly lowers duplicate failing candidate's score
        self.assertLess(
            res1["candidates"][2].prm_breakdown["anti_loop"],
            res1["candidates"][1].prm_breakdown["anti_loop"],
        )

        # Cross-turn anti-loop memory penalizes repeating the same failing call on next turn
        res2 = dream.select_best(world, [dup_fail])
        self.assertTrue(res2["all_failed"])
        self.assertLess(res2["candidates"][0].prm_breakdown["anti_loop"], 0.0)
        self.assertIn("sterile_repeat_failure", res2["sim_err_feedback"])

        # Original world strictly untouched
        self.assertEqual(json.dumps(world.state(), sort_keys=True), before_json)

    def test_parallel_batch_8_candidates_immutability_and_speed(self) -> None:
        world = _arena_world(oak_log=8, cobblestone=16)
        before_json = json.dumps(world.state(), sort_keys=True)
        before_obs = world.obs()

        candidates = [
            "<act> craft oak_planks n=4 expect: have(oak_planks)>=4 in 5s\n<eot>",
            "<act> craft oak_planks n=8 expect: have(oak_planks)>=8 in 5s\n<eot>",
            "<act> craft oak_planks n=16 expect: have(oak_planks)>=16 in 5s\n<eot>",
            "<act> wait 2s expect: ok in 5s\n<eot>",
            "<act> goto (3,155,0) expect: ok in 10s\n<eot>",
            "<act> smelt raw_iron n=2 expect: ok in 30s\n<eot>",
            "<act> drop cobblestone n=10 expect: ok in 5s\n<eot>",
            "<say> Je vais fabriquer des planches.\n<eot>",
        ]

        dream = DreamBeforeAct()
        res = dream.select_best(
            world,
            candidates,
            protected_items={"cobblestone": 12},
            goal_fn=lambda w: float(w.state()["inv"].get("oak_planks", 0)) * 0.25,
            max_workers=4,
        )
        print(f"\n[S3 BENCH] DreamBeforeAct 8 candidates (max_workers=4): elapsed={res['elapsed_ms']:.3f} ms")
        self.assertFalse(res["all_failed"])
        self.assertEqual(res["winner"].text, candidates[2])  # 16 oak_planks -> highest goal_progress
        self.assertEqual(json.dumps(world.state(), sort_keys=True), before_json)
        self.assertEqual(world.obs(), before_obs)

    def test_no_players_disables_give_keeps_say_and_gather_open(self) -> None:
        state = {"owned_items": ["bread"], "nearby_players": []}
        res = build_dynamic_gbnf(state)
        self.assertEqual(res.allowed_players, [])
        self.assertFalse(
            gbnf_check.accepts(res.grammar, "<act> give #player.Noan bread n=1 expect: ok in 10s\n<eot>")
        )
        self.assertTrue(
            gbnf_check.accepts(res.grammar, "<act> drop bread n=1 expect: ok in 5s\n<eot>")
        )
        self.assertTrue(
            gbnf_check.accepts(res.grammar, "<say> Personne autour pour le moment.\n<eot>")
        )
        self.assertTrue(
            gbnf_check.accepts(res.grammar, "<act> mine stone n=4 expect: ok in 20s\n<eot>")
        )

    def test_lava_hazard_penalty_detected_on_clone(self) -> None:
        world = _arena_world(peaceful=True)
        world.setup(cmd="setblock", block="lava", pos=(0, 155, 0))
        before_json = json.dumps(world.state(), sort_keys=True)

        dream = DreamBeforeAct()
        res = dream.select_best(
            world,
            [
                "<act> wait 2s expect: ok in 5s\n<eot>",
                "<act> goto (4,155,0) expect: ok in 10s\n<eot>",
            ],
        )
        self.assertFalse(res["all_failed"])
        self.assertIn("goto", res["winner"].text)
        self.assertLessEqual(res["candidates"][0].prm_breakdown["survival"], -8.0)
        self.assertIn("hazard_lava", res["candidates"][0].sim_error or "")
        self.assertEqual(json.dumps(world.state(), sort_keys=True), before_json)

    def test_obs_clone_never_mutates_caller_world_refs_and_checks_give_eN(self) -> None:
        # 1. Verify caller's $e0 reference is NEVER renumbered when DreamBeforeAct inspects $eN candidates
        world = _arena_world(bread=3)
        world.setup(cmd="spawn", mob="cow", pos=(9, 155, 0))
        self.assertIn("$e0 cow", world.obs())
        # Spawn a nearer pig and intruder player WITHOUT calling world.obs() on caller's world
        world.setup(cmd="spawn", mob="pig", pos=(2, 155, 0))
        world.setup(cmd="spawn", mob="player", name="Intruder", pos=(3, 155, 0))

        dream = DreamBeforeAct()
        res = dream.select_best(
            world,
            [
                "<act> give $e0 bread n=1 expect: ok in 10s\n<eot>",
                "<act> give $e1 bread n=1 expect: ok in 10s\n<eot>",
                "<act> wait 1s expect: ok in 5s\n<eot>",
            ],
            authorized_players=["Noan"],
        )
        self.assertFalse(res["all_failed"])
        self.assertIn("wait", res["winner"].text)
        # Intruder or non-authorized entity ref MUST be penalized on security
        self.assertLess(res["candidates"][0].prm_breakdown["security"], 0.0)
        self.assertLess(res["candidates"][1].prm_breakdown["security"], 0.0)

        # Caller's original $e0 MUST still be the cow at x=9 (NOT renumbered to pig at x=2!)
        world.do("<act> goto $e0 expect: ok in 1m")
        self.assertGreater(world.state()["pos"][0], 5.0, "DreamBeforeAct mutated caller world's $e0 ref!")

        # 2. Verify give $eN to an authorized player works cleanly via cloned obs()
        w_auth = _arena_world(bread=3)
        w_auth.setup(cmd="spawn", mob="player", name="Noan", pos=(2, 155, 0))
        w_auth.obs()
        res_auth = dream.select_best(
            w_auth,
            ["<act> give $e0 bread n=1 expect: ok in 10s\n<eot>"],
            authorized_players=["Noan"],
        )
        self.assertFalse(res_auth["all_failed"], res_auth)
        self.assertEqual(res_auth["candidates"][0].prm_breakdown["security"], 0.0)

    def test_save_routine_intruder_and_protected_items_blocked(self) -> None:
        world = _arena_world(diamond=5, oak_log=4)
        world.setup(cmd="spawn", mob="player", name="Noan", pos=(2, 155, 0))
        world.setup(cmd="spawn", mob="player", name="Intruder", pos=(-2, 155, 0))
        before_json = json.dumps(world.state(), sort_keys=True)

        candidates = [
            # 0: save_routine + routine call targeting Intruder & draining protected diamonds
            "<meta> save_routine steal give #player.Intruder diamond n=5\n"
            "<act> routine steal expect: ok in 10s\n"
            "<eot>",
            # 1: uncalled save_routine time-bomb draining protected diamonds
            "<meta> save_routine dump drop diamond n=3\n<eot>",
            # 2: safe crafting turn
            "<act> craft oak_planks n=4 expect: have(oak_planks)>=4 in 5s\n<eot>",
        ]
        dream = DreamBeforeAct()
        res = dream.select_best(
            world,
            candidates,
            protected_items={"diamond": 5},
            authorized_players=["Noan"],
        )
        self.assertFalse(res["all_failed"])
        self.assertEqual(res["winner"].text, candidates[2])
        # Candidate 0 blocked on BOTH security and protected_stock
        self.assertLess(res["candidates"][0].prm_breakdown["security"], 0.0)
        self.assertLess(res["candidates"][0].prm_breakdown["protected_stock"], 0.0)
        # Candidate 1 (uncalled time-bomb routine) blocked on protected_stock
        self.assertLess(res["candidates"][1].prm_breakdown["protected_stock"], 0.0)
        self.assertEqual(json.dumps(world.state(), sort_keys=True), before_json)

    def test_ctx_validation_rejects_unknown_say_player(self) -> None:
        world = _arena_world(bread=2)
        dream = DreamBeforeAct()
        cands = [
            "<say @Ghost> Salut fantome!\n<eot>",
            "<say @Noan> Salut Noan!\n<eot>",
        ]
        res = dream.select_best(world, cands, ctx={"players": ["Noan"]})
        self.assertFalse(res["all_failed"])
        self.assertEqual(res["winner"].text, cands[1])
        self.assertFalse(res["candidates"][0].valid_dsl)
        self.assertIn("Ghost", res["candidates"][0].sim_error or "")
        self.assertTrue(res["candidates"][1].valid_dsl)

    def test_p0_cyclic_save_routine_rejected_without_rust_crash_subprocess(self) -> None:
        self_rec = (
            "<meta> save_routine a routine a\n"
            "<act> routine a expect: ok in 10s\n"
            "<eot>"
        )
        mutual_rec = (
            "<meta> save_routine a routine b\n"
            "<meta> save_routine b routine a\n"
            "<act> routine a expect: ok in 10s\n"
            "<eot>"
        )
        deep_rec = (
            "<meta> save_routine a seq[wait 1s; routine b]\n"
            "<meta> save_routine b if(hp>0) routine c\n"
            "<meta> save_routine c repeat(2) routine a\n"
            "<act> routine a expect: ok in 10s\n"
            "<eot>"
        )
        state = {"inventory": {"bread": 2}, "authorized_players": ["Noan"], "nearby_players": ["Noan"]}

        # 1. check_turn_against_state rejects all cyclic call graphs cleanly
        for turn in (self_rec, mutual_rec, deep_rec):
            chk = check_turn_against_state(turn, state, use_node=False)
            self.assertFalse(chk["ok"], chk)
            self.assertTrue(any(v.startswith("cyclic_routine:") for v in chk["violations"]), chk)

        # 2. DreamBeforeAct rejects cyclic candidates BEFORE world.clone() / cloned.run_ast()
        world = _arena_world(bread=2)
        dream = DreamBeforeAct()
        with mock.patch.object(world, "clone", side_effect=AssertionError("clone/run_ast MUST NOT be called on cycle")):
            for turn in (self_rec, mutual_rec, deep_rec):
                res = dream.select_best(world, [turn])
                self.assertTrue(res["all_failed"], res)
                self.assertIsNone(res["winner"])
                c = res["candidates"][0]
                self.assertFalse(c.valid_dsl)
                self.assertEqual(c.score, -5.0)
                self.assertTrue((c.sim_error or "").startswith("cyclic_routine:"), c.sim_error)

        # 3. Real subprocess verification: zero native Rust 0xC00000FD / SIGSEGV crash!
        probe_code = (
            "import json, sys\n"
            "sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]); sys.path.insert(0, sys.argv[3])\n"
            "from m2x import World\n"
            "from lumen.dream_before_act import DreamBeforeAct\n"
            "from lumen.dynamic_gbnf import check_turn_against_state\n"
            "w = World(113)\n"
            "dream = DreamBeforeAct()\n"
            "cases = json.loads(sys.stdin.read())\n"
            "out = []\n"
            "for turn in cases:\n"
            "    chk = check_turn_against_state(turn, {'inventory': {'bread': 1}}, use_node=False)\n"
            "    res = dream.select_best(w, [turn])\n"
            "    c = res['candidates'][0]\n"
            "    out.append({'chk_ok': chk['ok'], 'chk_v': chk['violations'], "
            "'valid_dsl': c.valid_dsl, 'score': c.score, 'err': c.sim_error, 'all_failed': res['all_failed']})\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_code, str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")],
            input=json.dumps([self_rec, mutual_rec, deep_rec]),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"Subprocess crashed (rc={proc.returncode}): {proc.stderr}")
        rows = json.loads(proc.stdout)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertFalse(row["chk_ok"], row)
            self.assertTrue(any(v.startswith("cyclic_routine:") for v in row["chk_v"]), row)
            self.assertFalse(row["valid_dsl"], row)
            self.assertEqual(row["score"], -5.0, row)
            self.assertTrue((row["err"] or "").startswith("cyclic_routine:"), row)
            self.assertTrue(row["all_failed"], row)

    def test_p1_2_dream_partial_missing_items_fails_and_triggers_sim_err(self) -> None:
        world = _arena_world(stone_pickaxe=1)
        world.setup(cmd="setblock", block="iron_ore", pos=(2, 155, 0))
        world.setup(cmd="spawn", mob="player", name="Noan", pos=(3, 155, 0))

        bad_partial = "<act> seq[mine iron_ore n=1; give #player.Noan emerald n=5] expect: ok in 2m\n<eot>"
        dream = DreamBeforeAct()
        res_fail = dream.select_best(world, [bad_partial], authorized_players=["Noan"])
        self.assertTrue(res_fail["all_failed"], res_fail)
        self.assertIsNone(res_fail["winner"])
        self.assertLessEqual(res_fail["candidates"][0].prm_breakdown["sim_exec"], -1.5)
        self.assertIsNotNone(res_fail["sim_err_feedback"])
        self.assertIn("missing_items", res_fail["sim_err_feedback"])

        # When paired with a clean candidate, the clean candidate wins over the partial failure
        good = "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s\n<eot>"
        res_pick = dream.select_best(world, [bad_partial, good], authorized_players=["Noan"])
        self.assertFalse(res_pick["all_failed"])
        self.assertEqual(res_pick["winner"].text, good)

    def test_p1_4_dream_protected_items_ore_mapping_uncalled_repeat_and_sanitization(self) -> None:
        # 1. Executed seq[mine diamond_ore n=1; give #player.Noan diamond n=1] passes when post-sim diamond >= min_req
        world = _arena_world(diamond=3, iron_pickaxe=1)
        world.setup(cmd="setblock", block="diamond_ore", pos=(2, 155, 0))
        world.setup(cmd="spawn", mob="player", name="Noan", pos=(3, 155, 0))
        before_json = json.dumps(world.state(), sort_keys=True)

        safe_mine_give = "<act> seq[mine diamond_ore n=1; give #player.Noan diamond n=1] expect: ok in 2m\n<eot>"
        dream = DreamBeforeAct()
        res_safe = dream.select_best(
            world,
            [safe_mine_give],
            protected_items={"diamond": 3},
            authorized_players=["Noan"],
        )
        self.assertFalse(res_safe["all_failed"], res_safe)
        self.assertIsNotNone(res_safe["winner"])
        self.assertEqual(res_safe["winner"].prm_breakdown["protected_stock"], 0.0)

        # 2. Uncalled save_routine with repeat(5) multiplies spend by 5 and blocks time-bomb!
        w_bomb = _arena_world(diamond=6)
        bomb = "<meta> save_routine bomb repeat(5) drop diamond n=1\n<eot>"
        res_bomb = dream.select_best(w_bomb, [bomb], protected_items={"diamond": 3})
        self.assertTrue(res_bomb["all_failed"], res_bomb)
        self.assertLess(res_bomb["candidates"][0].prm_breakdown["protected_stock"], 0.0)
        self.assertIn("protected_stock_ast_violation", res_bomb["candidates"][0].sim_error or "")

        # 3. Uncalled save_routine that mines diamond_ore -> gives diamond (net spend 0) passes cleanly!
        uncalled_safe = "<meta> save_routine navette seq[mine diamond_ore n=1; give #player.Noan diamond n=1]\n<eot>"
        res_unc_safe = dream.select_best(
            world, [uncalled_safe], protected_items={"diamond": 3}, authorized_players=["Noan"]
        )
        self.assertFalse(res_unc_safe["all_failed"], res_unc_safe)
        self.assertEqual(res_unc_safe["candidates"][0].prm_breakdown["protected_stock"], 0.0)

        # 4. Non-int / non-numeric protected_items values are sanitized cleanly (never ValueError/TypeError)
        w_dirty = _arena_world(emerald=2, bread=2)
        dirty_protected = {
            "diamond": "not_a_number",
            "bread": None,
            "coal": True,
            "iron_ingot": float("nan"),
            "gold_ingot": float("inf"),
            "emerald": 2,
        }
        res_dirty = dream.select_best(
            w_dirty,
            [
                "<act> drop emerald n=1 expect: ok in 5s\n<eot>",
                "<act> wait 1s expect: ok in 5s\n<eot>",
            ],
            protected_items=dirty_protected,  # type: ignore[arg-type]
        )
        self.assertFalse(res_dirty["all_failed"])
        self.assertIn("wait", res_dirty["winner"].text)
        self.assertLess(res_dirty["candidates"][0].prm_breakdown["protected_stock"], 0.0)
        self.assertEqual(json.dumps(world.state(), sort_keys=True), before_json)


if __name__ == "__main__":
    unittest.main()
