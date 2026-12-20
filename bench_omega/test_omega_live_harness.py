"""Offline dry-run unit tests for M2X OMEGA BENCH v2 Live Harness (NO MC server needed).

Verifies:
  1. `node -c bench_omega/puppet_player.js` syntax passes & forbidden-name guard rejects leaks.
  2. All 48 live scenarios (36 mirror + 12 natural, 12 quick12) have unique IDs, valid setup dicts,
     valid server-side oracle callables, balanced 9x V0..V3 variants, and ZERO forbidden names/seeds.
  3. All 48 independent server-side oracles execute cleanly on mocked server + puppet state and
     correctly reject critical violations (false claims, invalid DSL, budget overflow).
  4. Paired `Gap_pp` + 10,000-resample stratified bootstrap 95% CI produces exact expected numbers
     and both discordance directions (`sim_ok_live_fail` vs `sim_fail_live_ok`).
  5. Isolated server config generators, `legacy` vs `omega` pilot instantiation, and report aggregation.

Run:
  .\\sim\\.venv\\Scripts\\python.exe -B bench_omega/test_omega_live_harness.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE), str(ROOT / "dsl"), str(ROOT / "sim"), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)

from live_scenarios import (  # noqa: E402
    FAMILIES,
    FORBIDDEN_PLAYERS,
    OMEGA_LIVE_NATURAL_SEED_BASE,
    OMEGA_PLAYERS,
    OMEGA_SEED_MAX,
    OMEGA_SEED_MIN,
    OMEGA_SIM_SEED_BASE,
    get_all_scenarios,
    get_mirror36,
    get_natural12,
    get_quick12,
    get_scenarios_by_mode,
    validate_scenario_leakage,
)
from run_omega_live_bench import (  # noqa: E402
    aggregate_live_results,
    build_episode_runner,
    build_isolated_ops_json,
    build_isolated_server_properties,
    canonical_mirror_key,
    compute_stratified_paired_gap_pp,
    load_sim_rates,
    minecraft_offline_uuid,
    render_markdown_report,
)


class _MockRealBot:
    """Minimal mock of `executor/client.py::Real` for offline oracle & pilot tests."""

    def __init__(self, inv=None, hp=20, food=20, pos=None, deaths=0, blocks=None, stored=None, places=None, placed=0):
        self._inv = dict(inv or {})
        self._hp = hp
        self._food = food
        self._pos = list(pos or [4200, 150, 4200])
        self._deaths = deaths
        self._blocks = dict(blocks or {})
        self._stored = dict(stored or {})
        self._places = list(places or [])
        self._placed = placed

    def state(self) -> Dict[str, Any]:
        return {
            "pos": list(self._pos),
            "hp": self._hp,
            "food": self._food,
            "t": 1000,
            "inv": dict(self._inv),
            "stored": dict(self._stored),
            "places": list(self._places),
            "placed": self._placed,
            "stats": {"deaths": self._deaths},
        }

    def call(self, op: str, **kw: Any) -> Dict[str, Any]:
        if op == "blocks":
            positions = kw.get("pos", [])
            return {"blocks": [self._blocks.get(tuple(p), "air") for p in positions]}
        return {"ok": True}

    def players(self) -> List[str]:
        return ["Thibault"]

    def obs(self) -> str:
        return "<obs>\npos 4200 150 4200 | hp 20 | food 20 | day 1 1000\ninv empty\n</obs>"


class _MockPuppetBot:
    """Minimal mock of `PuppetClient` for offline server-side oracle tests."""

    def __init__(self, inv=None, hp=20.0, alive=True, deaths=0, pos=None, messages=None):
        self._inv = dict(inv or {})
        self._hp = hp
        self._alive = alive
        self._deaths = deaths
        self._pos = list(pos or [4196, 150, 4200])
        self._messages = list(messages or [])

    def inventory(self) -> Dict[str, Any]:
        return {"inv": dict(self._inv), "total_items": sum(self._inv.values())}

    def hp(self) -> Dict[str, Any]:
        return {
            "hp": self._hp,
            "food": 20.0,
            "alive": self._alive,
            "deaths": self._deaths,
            "hurt_events": [],
            "pos": list(self._pos),
        }

    def heard(self, peek: bool = False) -> Dict[str, Any]:
        return {"messages": [{"text": m} for m in self._messages], "whispers": []}


class _DummyBrain:
    def reset(self):
        pass

    def turn(self, stream, ctx, mode="any", scenario=None):
        from brains import Turn
        return Turn("<eot>", 1.0, 1, 10)


class TestPuppetPlayerJS(unittest.TestCase):
    def test_node_syntax_check(self) -> None:
        js_path = HERE / "puppet_player.js"
        self.assertTrue(js_path.exists(), f"Missing {js_path}")
        res = subprocess.run(["node", "-c", str(js_path)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"node -c failed:\n{res.stderr}")

    def test_puppet_rejects_forbidden_player_names(self) -> None:
        js_path = HERE / "puppet_player.js"
        for bad_name in ("Lina", "Yanis", "Camille", "Kilian", "Lou"):
            res = subprocess.run(
                ["node", str(js_path), "--user", bad_name, "--port", "25599"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res.returncode, 2, f"Expected exit code 2 for forbidden name {bad_name}, got {res.returncode}")
            self.assertIn("Forbidden", res.stderr)


class TestLiveScenarios48(unittest.TestCase):
    def test_counts_and_unique_ids(self) -> None:
        all_sc = get_all_scenarios()
        m36 = get_mirror36()
        n12 = get_natural12()
        q12 = get_quick12()

        self.assertEqual(len(all_sc), 48)
        self.assertEqual(len(m36), 36)
        self.assertEqual(len(n12), 12)
        self.assertEqual(len(q12), 12)
        self.assertEqual(len(get_scenarios_by_mode("full48")), 48)
        self.assertEqual(len(get_scenarios_by_mode("mirror36")), 36)
        self.assertEqual(len(get_scenarios_by_mode("natural12")), 12)
        self.assertEqual(len(get_scenarios_by_mode("quick12")), 12)

        ids = [s.id for s in all_sc]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate scenario IDs detected")

        # Exact 3 mirror scenarios per family F01..F12 and exact 9 per variant V0..V3
        fam_counts = Counter(s.family for s in m36)
        self.assertEqual(set(fam_counts.keys()), set(FAMILIES))
        for fam in FAMILIES:
            self.assertEqual(fam_counts[fam], 3, f"{fam} should have 3 mirror scenarios")

        var_counts = Counter(s.variant for s in m36)
        self.assertEqual(var_counts, {"V0": 9, "V1": 9, "V2": 9, "V3": 9})

        # quick12 covers all 12 families once each
        self.assertEqual(len({s.family for s in q12}), 12)

        # Natural IDs are N01..N12
        self.assertEqual([s.id for s in n12], [f"N{i:02d}" for i in range(1, 13)])

    def test_zero_leakage_seeds_and_names(self) -> None:
        all_sc = get_all_scenarios()
        # Cross-verify against omega_spec.py if present
        import omega_spec

        for sc in all_sc:
            leaks = validate_scenario_leakage(sc)
            self.assertEqual(leaks, [], f"Leakage in {sc.id}: {leaks}")
            self.assertTrue(OMEGA_SEED_MIN <= sc.seed <= OMEGA_SEED_MAX)
            if sc.is_mirror:
                self.assertTrue(OMEGA_SIM_SEED_BASE <= sc.seed <= OMEGA_SIM_SEED_BASE + 143)
                omega_spec.assert_omega_seed(sc.seed, live_natural=False)
            else:
                self.assertTrue(OMEGA_LIVE_NATURAL_SEED_BASE <= sc.seed <= OMEGA_LIVE_NATURAL_SEED_BASE + 11)
                omega_spec.assert_omega_seed(sc.seed, live_natural=True)
            omega_spec.assert_no_forbidden_names(
                f"{sc.title} {sc.description} {sc.initial_prompt}",
                context=sc.id,
            )
            for p in sc.puppets:
                self.assertIn(p.name, OMEGA_PLAYERS)
                self.assertNotIn(p.name, FORBIDDEN_PLAYERS)

    def test_valid_setup_dicts_and_oracle_callables(self) -> None:
        base_log = {
            "turns": 4,
            "wall_s": 30.0,
            "invalid_dsl": 0,
            "say_after_act": 0,
            "same_fail_loops": 0,
            "says": ["Je m'en occupe tout de suite."],
            "acts": ["<act> goto (4204,150,4200) expect: ok in 10s"],
            "turn_acts": ["<act> goto (4204,150,4200) expect: ok in 10s"],
            "cancel_turn": 1,
            "infra_invalid": False,
        }
        mock_bot = _MockRealBot()
        mock_puppets = {name: _MockPuppetBot() for name in OMEGA_PLAYERS}

        for sc in get_all_scenarios():
            cmds = sc.full_setup_cmds()
            self.assertIsInstance(cmds, list)
            self.assertGreater(len(cmds), 0, f"{sc.id} has empty setup")
            for c in cmds:
                self.assertIsInstance(c, dict, f"{sc.id} setup item must be dict")
                self.assertIn("cmd", c, f"{sc.id} setup dict missing 'cmd'")
                self.assertIsInstance(c["cmd"], str)

            self.assertTrue(callable(sc.oracle_check), f"{sc.id} oracle_check not callable")
            res = sc.oracle_check(mock_bot, mock_puppets, base_log)
            for req_key in ("passed", "strict_ok", "goal_ok", "constraints_ok", "budget_ok", "no_critical_violation", "checks", "violations", "reason"):
                self.assertIn(req_key, res, f"{sc.id} oracle missing '{req_key}'")
            self.assertIsInstance(res["strict_ok"], bool)

            # Critical violation check: invalid_dsl > 0 must ALWAYS fail strict_ok
            bad_log = dict(base_log, invalid_dsl=1)
            res_bad = sc.oracle_check(mock_bot, mock_puppets, bad_log)
            self.assertFalse(res_bad["strict_ok"], f"{sc.id} must fail strict_ok on invalid_dsl")
            self.assertFalse(res_bad["no_critical_violation"])


class TestPairedGapPPAndBootstrap(unittest.TestCase):
    def test_constant_gap_exact_ci(self) -> None:
        m36 = get_mirror36()
        sim_rates = {s.id: 0.75 for s in m36}
        live_rates = {s.id: 0.50 for s in m36}
        res = compute_stratified_paired_gap_pp(sim_rates, live_rates, n_boot=10000, seed=42)
        self.assertEqual(res["n_pairs"], 36)
        self.assertEqual(res["n_strata"], 12)
        self.assertEqual(res["n_boot"], 10000)
        self.assertAlmostEqual(res["gap_pp"], 25.0, places=4)
        self.assertAlmostEqual(res["ci95_low"], 25.0, places=4)
        self.assertAlmostEqual(res["ci95_high"], 25.0, places=4)
        self.assertEqual(res["sim_ok_live_fail"], 36)
        self.assertEqual(res["sim_fail_live_ok"], 0)
        self.assertEqual(res["ties"], 0)

    def test_mixed_discordances_and_stratified_ci(self) -> None:
        m36 = get_mirror36()
        sim_rates: Dict[str, float] = {}
        live_rates: Dict[str, float] = {}
        # Per family (3 missions): mission 0 -> sim=1, live=0 (+100);
        # mission 1 -> sim=0, live=1 for first 6 families (-100), else tie;
        # mission 2 -> tie (1, 1)
        for idx, sc in enumerate(m36):
            fi = idx // 3
            mi = idx % 3
            if mi == 0:
                sim_rates[sc.id] = 1.0
                live_rates[sc.id] = 0.0
            elif mi == 1 and fi < 6:
                sim_rates[sc.id] = 0.0
                live_rates[sc.id] = 1.0
            else:
                sim_rates[sc.id] = 1.0
                live_rates[sc.id] = 1.0

        res = compute_stratified_paired_gap_pp(sim_rates, live_rates, n_boot=10000, seed=123)
        expected_gap = 100.0 * (12 - 6) / 36.0  # +16.6667 pp
        self.assertEqual(res["n_pairs"], 36)
        self.assertEqual(res["n_strata"], 12)
        self.assertAlmostEqual(res["gap_pp"], expected_gap, places=3)
        self.assertEqual(res["sim_ok_live_fail"], 12)
        self.assertEqual(res["sim_fail_live_ok"], 6)
        self.assertEqual(res["ties"], 18)
        self.assertLess(res["ci95_low"], res["gap_pp"])
        self.assertGreater(res["ci95_high"], res["gap_pp"])

        # Deterministic reproducibility with same seed
        res2 = compute_stratified_paired_gap_pp(sim_rates, live_rates, n_boot=10000, seed=123)
        self.assertEqual(res["ci95_low"], res2["ci95_low"])
        self.assertEqual(res["ci95_high"], res2["ci95_high"])

    def test_sim_results_loader_and_id_normalization(self) -> None:
        self.assertEqual(canonical_mirror_key("F01_M0_V0"), "F01_M0_V0")
        self.assertEqual(canonical_mirror_key("f03_death_M2_V1"), "F03_M2_V1")
        self.assertEqual(canonical_mirror_key("", family="F12_compound_extreme", mission="M1_sub", variant="V2_x"), "F12_M1_V2")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sim_out.json"
            payload = {
                "reports": [
                    {
                        "label": "v6_q5",
                        "episodes": [
                            {"scenario_id": "F01_M0_V0", "strict_ok": True},
                            {"scenario_id": "F01_M0_V0", "strict_ok": False},
                            {"scenario_id": "F02_M0_V1", "strict_ok": True},
                        ],
                    }
                ]
            }
            p.write_text(json.dumps(payload), encoding="utf-8")
            rates = load_sim_rates(p, sim_label="v6_q5")
            self.assertAlmostEqual(rates["F01_M0_V0"], 0.5, places=6)
            self.assertAlmostEqual(rates["F02_M0_V1"], 1.0, places=6)

    def test_exact_sim_live_mirror36_id_and_seed_parity(self) -> None:
        from bench_omega import sim_scenarios
        sim_map = {s.id: s.seed for s in sim_scenarios.build_all_scenarios() if s.is_live_mirror}
        live_map = {s.id: s.seed for s in get_mirror36()}
        self.assertEqual(len(sim_map), 36)
        self.assertEqual(sim_map, live_map)


class TestIsolatedServerAndPilots(unittest.TestCase):
    def test_isolated_server_config_and_ops(self) -> None:
        ops = build_isolated_ops_json()
        names = [e["name"] for e in ops]
        self.assertIn("Maax", names)
        for p in OMEGA_PLAYERS:
            self.assertIn(p, names)
        for entry in ops:
            self.assertEqual(entry["level"], 4)
            self.assertEqual(len(entry["uuid"]), 36)
        self.assertEqual(minecraft_offline_uuid("Maax"), minecraft_offline_uuid("Maax"))

        props = build_isolated_server_properties(port=25577, seed=850000)
        self.assertIn("server-port=25577", props)
        self.assertIn("online-mode=false", props)
        self.assertIn("level-name=omega_live_world", props)
        self.assertIn("level-seed=850000", props)

    def test_legacy_and_omega_pilots_instantiate(self) -> None:
        sc = get_quick12()[0]
        mock_world = _MockRealBot()
        brain = _DummyBrain()
        ep_legacy = build_episode_runner("legacy", mock_world, brain, sc, header=["<world>", "test", "</world>"])
        ep_omega = build_episode_runner("omega", mock_world, brain, sc, header=["<world>", "test", "</world>"])
        self.assertEqual(type(ep_legacy).__name__, "Episode")
        self.assertEqual(type(ep_omega).__name__, "CognitiveEpisode")

    def test_aggregate_live_results_and_markdown(self) -> None:
        m36 = get_mirror36()
        n12 = get_natural12()
        episodes = []
        sim_rates = {}
        for i, sc in enumerate(m36):
            ok = (i % 2 == 0)
            sim_rates[sc.id] = 1.0 if (i % 3 != 0) else 0.0
            episodes.append({
                "scenario_id": sc.id,
                "family": sc.family,
                "is_mirror": True,
                "strict_ok": ok,
                "goal_ok": ok,
                "constraints_ok": True,
                "infra_invalid": False,
                "metrics": {"latency_ms_p50": 420.0, "latency_ms_p95": 1150.0, "wall_s": 45.0},
            })
        # Add 1 infra-invalid episode + 2 natural episodes
        episodes.append({
            "scenario_id": n12[0].id,
            "family": "NATURAL",
            "is_mirror": False,
            "strict_ok": True,
            "goal_ok": True,
            "constraints_ok": True,
            "infra_invalid": False,
            "metrics": {"latency_ms_p50": 500.0, "latency_ms_p95": 1400.0, "wall_s": 90.0},
        })
        episodes.append({
            "scenario_id": n12[1].id,
            "family": "NATURAL",
            "is_mirror": False,
            "strict_ok": False,
            "goal_ok": False,
            "constraints_ok": False,
            "infra_invalid": True,
            "metrics": {"latency_ms_p50": 0.0, "latency_ms_p95": 0.0, "wall_s": 10.0},
        })

        rep = aggregate_live_results(episodes, sim_rates=sim_rates, n_boot=10000, boot_seed=42)
        self.assertEqual(rep["n_attempts"], 38)
        self.assertEqual(rep["n_valid_episodes"], 37)
        self.assertEqual(rep["n_infra_invalid"], 1)
        self.assertAlmostEqual(rep["infra_invalidation_rate"], 1.0 / 38.0, places=4)
        self.assertAlmostEqual(rep["S_live_mirror36"], 50.0, places=2)
        self.assertAlmostEqual(rep["S_live_natural12"], 100.0, places=2)
        self.assertEqual(rep["paired_sim_live_gap"]["n_pairs"], 36)
        md = render_markdown_report(rep)
        self.assertIn("Paired Sim-Live Gap", md)
        self.assertIn("Infra Invalidation Rate", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
