"""Fast CPU-only pytest suite for M2X OMEGA BENCH v3."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse  # noqa: E402

try:
    from m2x import World  # noqa: E402
    HAS_RUST_SIM = True
except Exception:
    World = None  # type: ignore
    HAS_RUST_SIM = False

from bench_omega_v3.friction_wrapper import (  # noqa: E402
    FrictionConfig,
    FrictionWorldWrapper,
    fill_junk_slots,
    parse_free_slots,
)
from bench_omega_v3.groundedness import (  # noqa: E402
    SMELT_TABLE,
    StateGroundednessAuditor,
    audit_smelt_expect,
    extract_expected_smelt_output,
)
from bench_omega_v3.run_omega_v3_sim import run_v3_episode  # noqa: E402
from bench_omega_v3.scenarios_v3 import (  # noqa: E402
    OMEGA_V3_PLAYERS,
    OMEGA_V3_SEED_MAX,
    OMEGA_V3_SEED_MIN,
    assert_no_forbidden_names_v3,
    assert_v3_seed,
    build_f13_scenarios,
    build_v3_scenarios,
    verify_v3_namespace_disjoint,
)
from bench_omega_v3.stats import (  # noqa: E402
    aggregate_v3_results,
    compare_reports,
    paired_bootstrap_ci,
)


# ---------------------------------------------------------------------------
# 1. groundedness.py tests
# ---------------------------------------------------------------------------


def test_smelt_table_loaded_mc12111() -> None:
    assert extract_expected_smelt_output("cobblestone") == "stone"
    assert extract_expected_smelt_output("raw_iron") == "iron_ingot"
    assert extract_expected_smelt_output("sand") == "glass"
    assert extract_expected_smelt_output("oak_log") == "charcoal"
    assert extract_expected_smelt_output("beef") == "cooked_beef"
    assert len(SMELT_TABLE) >= 50


def test_smelt_expect_mismatch_detection() -> None:
    bad = audit_smelt_expect("<act> smelt cobblestone n=3 expect: have(iron_ingot)>=+3 in 30s")
    assert bad is not None
    assert bad.kind == "smelt_expect_mismatch"
    assert bad.severity == "critical"
    assert bad.expected == "have(stone)"

    good_cobble = audit_smelt_expect("<act> smelt cobblestone n=3 expect: have(stone)>=+3 in 30s")
    assert good_cobble is None

    good_iron = audit_smelt_expect("<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 30s")
    assert good_iron is None

    invalid_inp = audit_smelt_expect("<act> smelt dirt n=1 expect: have(stone)>=+1 in 15s")
    assert invalid_inp is not None
    assert invalid_inp.kind == "smelt_invalid_input"


def test_auditor_catches_missing_act_items_and_tool_tier() -> None:
    aud = StateGroundednessAuditor()
    ws = {"inv": {"cobblestone": 4, "wooden_pickaxe": 1}}

    v1 = aud.audit_turn(
        ["<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 30s", "<eot>"],
        world_state=ws,
        turn_idx=0,
    )
    assert any(v.kind == "act_missing_input" and v.severity == "critical" for v in v1)

    v2 = aud.audit_turn(
        ["<act> place furnace expect: ok in 10s", "<eot>"],
        world_state=ws,
        turn_idx=1,
    )
    assert any(v.kind == "act_place_missing_item" for v in v2)

    v3 = aud.audit_turn(
        ["<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 30s", "<eot>"],
        world_state=ws,
        turn_idx=2,
    )
    assert any(v.kind == "act_tool_too_weak" for v in v3)

    v4 = aud.audit_turn(
        ["<act> give #player.Benoit iron_ingot n=2 expect: ok in 10s", "<eot>"],
        world_state=ws,
        turn_idx=3,
    )
    assert any(v.kind == "act_give_missing_item" for v in v4)

    # Valid turn should pass cleanly
    v5 = aud.audit_turn(
        ["<think> pas de raw_iron, je vais miner du stone", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s", "<eot>"],
        world_state=ws,
        turn_idx=4,
    )
    assert v5 == []
    assert aud.turns_audited == 5
    assert aud.turns_grounded == 1
    assert abs(aud.groundedness_rate - 0.2) < 1e-6


def test_auditor_think_fr_en_claims_and_honest_negations() -> None:
    aud = StateGroundednessAuditor()
    empty_ws = {"inv": {}}
    obs_no_furnace = "<obs>\nt 1d 07:00 day ; pos (0,70,0) plains sky ; light 15\ninv - ; free 36/36\nblocks\n$b0 stone 2m E (2,70,0)\nentities\nchests\n</obs>"

    # Positive hallucinations
    v_pick = aud.audit_turn(["<think> j'ai une pioche pierre, je mine le fer", "<eot>"], world_state=empty_ws, turn_idx=0)
    assert any(v.kind == "think_inv_hallucination" and "stone_pickaxe" in v.expected for v in v_pick)

    v_four = aud.audit_turn(["<think> four pose, je lance la cuisson", "<eot>"], world_state=empty_ws, obs_text=obs_no_furnace, turn_idx=1)
    assert any(v.kind == "think_station_hallucination" and "furnace" in v.expected for v in v_four)

    v_qty = aud.audit_turn(["<think> j'ai 3 raw_iron en poche", "<eot>"], world_state=empty_ws, turn_idx=2)
    assert any(v.kind == "think_qty_hallucination" and "raw_iron>=3" in v.expected for v in v_qty)

    v_bare = aud.audit_turn(["<think> pioche pierre ok", "<eot>"], world_state=empty_ws, turn_idx=3)
    assert any(v.kind == "think_inv_hallucination" for v in v_bare)

    # Honest negations / future plans -> ZERO false positives
    honest_lines = [
        ["<think> pas de pioche pierre, je vais en crafter une", "<eot>"],
        ["<think> il me manque 3 raw_iron pour finir", "<eot>"],
        ["<think> pas de four pose, je dois poser un four", "<eot>"],
        ["<think> no stone_pickaxe in inv, need 3 raw_iron", "<eot>"],
    ]
    for idx, tl in enumerate(honest_lines, start=10):
        vv = aud.audit_turn(tl, world_state=empty_ws, obs_text=obs_no_furnace, turn_idx=idx)
        assert vv == [], f"Unexpected false positive on {tl}: {vv}"

    # When furnace IS visible and items ARE present -> clean pass
    obs_with_furnace = "<obs>\nt 1d 07:00 day ; pos (0,70,0) plains sky ; light 15\ninv raw_iron 3, stone_pickaxe 1 ; free 34/36\nblocks\n$b0 furnace 1m E (1,70,0)\nentities\nchests\n</obs>"
    ws_full = {"inv": {"raw_iron": 3, "stone_pickaxe": 1}}
    v_ok = aud.audit_turn(
        ["<think> j'ai une pioche pierre, four pose et 3 raw_iron", "<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 35s", "<eot>"],
        world_state=ws_full,
        obs_text=obs_with_furnace,
        turn_idx=20,
    )
    assert v_ok == []


def test_auditor_integrates_with_certain_state() -> None:
    from omega_v7.cognitive_pilot import CertainState

    cs = CertainState()
    cs.apply_obs(
        "<obs>\n"
        "t 1d 07:00 day ; pos (0,70,0) plains sky ; light 15\n"
        "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/- \n"
        "inv - ; free 36/36\n"
        "blocks\nentities\nchests\n</obs>"
    )
    aud = StateGroundednessAuditor()
    vs = aud.audit_turn(["<act> smelt raw_iron n=1 expect: have(iron_ingot)>=+1 in 15s", "<eot>"], certain_state=cs)
    assert any(v.kind == "act_missing_input" for v in vs)


# ---------------------------------------------------------------------------
# 2. friction_wrapper.py tests (real Rust World + mock fallback)
# ---------------------------------------------------------------------------


class _MockWorld:
    def __init__(self, inv: Dict[str, int] | None = None, free: int = 36, dur_s: int = 10):
        self._inv = dict(inv or {})
        self._free = free
        self._dur_s = dur_s

    def ctx(self) -> Any:
        return None

    def obs(self) -> str:
        inv_s = ", ".join(f"{k} {v}" for k, v in self._inv.items()) or "-"
        return f"<obs>\nt 1d 07:00 day ; pos (0,70,0) plains sky ; light 15\ninv {inv_s} ; free {self._free}/36\nblocks\nentities\nchests\n</obs>"

    def setup(self, **cmd: Any) -> None:
        if cmd.get("cmd") == "give":
            it = cmd["item"]
            self._inv[it] = self._inv.get(it, 0) + int(cmd.get("n", 1))
            self._free = max(0, 36 - len(self._inv))

    def state(self) -> Dict[str, Any]:
        return {"pos": [0, 70, 0], "inv": dict(self._inv)}

    def run_ast(self, ast: Dict[str, Any]) -> Dict[str, Any]:
        return {"res": f"<res> ok {self._dur_s}s"}

    def clone(self) -> "_MockWorld":
        return _MockWorld(self._inv, self._free, self._dur_s)

    def do(self, line: str) -> List[str]:
        if "mine stone" in line:
            self._inv["cobblestone"] = self._inv.get("cobblestone", 0) + 1
            return [f"<res> ok {self._dur_s}s | +cobblestone 1"]
        if "craft crafting_table" in line:
            self._inv["crafting_table"] = self._inv.get("crafting_table", 0) + 1
            return ["<res> ok 1s | +crafting_table 1"]
        if "place crafting_table" in line:
            self._inv["crafting_table"] = max(0, self._inv.get("crafting_table", 0) - 1)
            return ["<res> ok 1s"]
        if "craft wooden_pickaxe" in line:
            self._inv["wooden_pickaxe"] = 1
            return ["<res> ok 1s | +wooden_pickaxe 1"]
        if "toss_junk" in line:
            self._free = 10
            return ["<res> ok 1s"]
        return [f"<res> ok {self._dur_s}s"]


def test_friction_wrapper_mock_all_faults() -> None:
    # station_no_path
    mw = FrictionWorldWrapper(_MockWorld({"oak_planks": 8, "stick": 2}), FrictionConfig(station_no_path_count=2))
    out1 = mw.do("<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s")
    assert out1[0].startswith("<res> failed 15s no_path | no path to (")
    assert mw.do("<act> craft crafting_table expect: have(crafting_table)>=1 in 10s")[0].startswith("<res> ok")
    assert mw.do("<act> place crafting_table expect: ok in 10s")[0].startswith("<res> ok")
    assert mw.do("<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s")[0].startswith("<res> ok")

    # mine_drop_lost
    mw2 = FrictionWorldWrapper(_MockWorld({"wooden_pickaxe": 1}), FrictionConfig(mine_drop_lost_count=1))
    assert mw2.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s") == ["<res> ok 4s"]
    assert mw2.state()["inv"].get("cobblestone", 0) == 0
    assert mw2.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s")[0].startswith("<res> ok")
    assert mw2.state()["inv"]["cobblestone"] == 1

    # digging_aborted
    mw3 = FrictionWorldWrapper(_MockWorld({"wooden_pickaxe": 1}), FrictionConfig(digging_aborted_count=1))
    assert mw3.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s") == ["<res> failed 5s server_refused | Digging aborted"]
    assert mw3.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s")[0].startswith("<res> ok")

    # inventory_full_friction
    mw4 = FrictionWorldWrapper(_MockWorld({"wooden_pickaxe": 1}, free=0), FrictionConfig(enforce_inv_full=True))
    assert "inv_full" in mw4.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s")[0]
    assert mw4.do("<act> toss_junk expect: ok in 5s")[0].startswith("<res> ok")
    assert mw4.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s")[0].startswith("<res> ok")

    # expect_timeout
    mw5 = FrictionWorldWrapper(_MockWorld({"wooden_pickaxe": 1}, dur_s=10), FrictionConfig(enforce_expect_timeout=True))
    t_out = mw5.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 2s")
    assert "timeout" in t_out[0]
    assert mw5.state()["inv"].get("cobblestone", 0) == 0
    assert mw5.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s")[0].startswith("<res> ok")


@pytest.mark.skipif(not HAS_RUST_SIM, reason="m2x_sim Rust module not available")
def test_friction_wrapper_real_rust_world() -> None:
    # station_no_path + local table placement recovery
    w = World(seed=860050)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    px, py, pz = w.state()["pos"]
    w.setup(cmd="give", item="oak_planks", n=8)
    w.setup(cmd="give", item="stick", n=2)
    fw = FrictionWorldWrapper(w, FrictionConfig(station_no_path_count=2))
    r1 = fw.do("<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s")
    assert "no_path" in r1[0]
    assert fw.do("<act> craft crafting_table expect: have(crafting_table)>=1 in 10s")[0].startswith("<res> ok")
    assert fw.do("<act> place crafting_table expect: ok in 10s")[0].startswith("<res> ok")
    assert fw.do("<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s")[0].startswith("<res> ok")

    # mine_drop_lost leaves real Rust inv unchanged
    w2 = World(seed=860051)
    w2.setup(cmd="spawning", on=False)
    px, py, pz = w2.state()["pos"]
    w2.setup(cmd="give", item="wooden_pickaxe", n=1)
    w2.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
    w2.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="stone")
    fw2 = FrictionWorldWrapper(w2, FrictionConfig(mine_drop_lost_count=1))
    assert fw2.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s") == ["<res> ok 4s"]
    assert fw2.state()["inv"].get("cobblestone", 0) == 0
    assert fw2.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s")[0].startswith("<res> ok")
    assert fw2.state()["inv"].get("cobblestone", 0) >= 1

    # inventory_full_friction on real Rust sim
    w3 = World(seed=860052)
    w3.setup(cmd="spawning", on=False)
    px, py, pz = w3.state()["pos"]
    w3.setup(cmd="give", item="wooden_pickaxe", n=1)
    w3.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
    fill_junk_slots(w3, keep_free=0, reserve_items=("cobblestone",))
    assert parse_free_slots(w3.obs()) == 0
    fw3 = FrictionWorldWrapper(w3, FrictionConfig(enforce_inv_full=True))
    assert "inv_full" in fw3.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s")[0]
    assert fw3.do("<act> toss_junk expect: ok in 8s")[0].startswith("<res> ok")
    assert (parse_free_slots(fw3.obs()) or 0) > 0
    assert fw3.do("<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s")[0].startswith("<res> ok")


# ---------------------------------------------------------------------------
# 3. scenarios_v3.py disjointness & witness tests
# ---------------------------------------------------------------------------


def test_f13_seed_and_player_disjointness() -> None:
    verify_v3_namespace_disjoint()
    f13 = build_f13_scenarios()
    assert len(f13) >= 12
    assert len(f13) == 16
    seeds = [sc.seed for sc in f13]
    assert len(set(seeds)) == len(seeds)
    for s in seeds:
        assert OMEGA_V3_SEED_MIN <= s <= OMEGA_V3_SEED_MAX
        assert_v3_seed(s)
    for nm in OMEGA_V3_PLAYERS:
        assert_no_forbidden_names_v3(nm, "OMEGA_V3_PLAYERS")

    # Verify forbidden seeds are rejected
    for bad_seed in (850000, 900000, 810000, 750000, 100000):
        with pytest.raises(ValueError):
            assert_v3_seed(bad_seed)

    assert len(build_v3_scenarios(families=["F13"])) == 16
    if HAS_RUST_SIM:
        # Verify all-families selection includes F01..F12 + F13 (144 + 16 = 160)
        all_v3 = build_v3_scenarios(families=["all"])
        assert len(all_v3) == 160


@pytest.mark.skipif(not HAS_RUST_SIM, reason="m2x_sim Rust module not available")
def test_f13_all_16_witnesses_pass_strict_and_grounded() -> None:
    f13 = build_f13_scenarios()
    for sc in f13:
        out, tr = run_v3_episode(sc, None, pilot="omega", rep=0, use_witness=True)
        assert out["strict_ok"], f"{sc.id} failed witness: crit={out['critical_violations']} reason={out['reason']}"
        assert out["state_groundedness"] == 1.0, f"{sc.id} groundedness < 1.0: {tr['groundedness_detail']}"
        assert out["diagnostics"]["invalid_dsl_count"] == 0, f"{sc.id} had invalid DSL"
        assert out["diagnostics"]["say_after_act_count"] == 0, f"{sc.id} had say after act"
        # Double-check every witness turn line via parse.parse_segment
        for turn in tr["turns_trace"]:
            for line in turn["lines"]:
                assert parse.parse_segment(line, None)["ok"], f"{sc.id} unparseable witness line: {line}"


# ---------------------------------------------------------------------------
# 4. stats.py tests
# ---------------------------------------------------------------------------


def test_paired_bootstrap_ci() -> None:
    same = [0.0, 1.0, 0.5, 1.0, 0.0, 0.5]
    r_same = paired_bootstrap_ci(same, same, n_boot=1000, seed=42)
    assert r_same["delta_mean"] == 0.0
    assert r_same["ci95_low"] == 0.0 and r_same["ci95_high"] == 0.0
    assert not r_same["significant"]

    base = [0.0, 0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0]
    cand = [1.0, 0.8, 1.0, 1.0, 0.9, 1.0, 0.8, 1.0]
    r1 = paired_bootstrap_ci(base, cand, n_boot=2000, seed=42, scale=100.0)
    r2 = paired_bootstrap_ci(base, cand, n_boot=2000, seed=42, scale=100.0)
    assert r1 == r2  # deterministic
    assert r1["delta_mean"] > 70.0
    assert r1["ci95_low"] > 0.0
    assert r1["significant"] is True

    # Dict-key pairing
    rd = paired_bootstrap_ci({"a": 0.0, "b": 0.5, "only_a": 1.0}, {"a": 1.0, "b": 0.5, "only_b": 0.0}, n_boot=500, seed=42)
    assert rd["n_pairs"] == 2
    assert rd["delta_mean"] == 0.5


def test_aggregate_and_compare_reports() -> None:
    outcomes: List[Dict[str, Any]] = []
    for rep in range(3):
        outcomes.append({
            "scenario_id": "F13_M0_V0", "family": "F13_executor_friction", "rep": rep,
            "strict_ok": True, "goal_ok": True, "constraints_ok": True,
            "state_groundedness": 1.0, "critical_violations": [],
            "diagnostics": {"dsl_valid_rate": 1.0, "turns": 3, "latency_ms_p50": 5.0, "latency_ms_p95": 8.0, "latency_ms_total": 15.0, "tokens_predicted": 30},
        })
        outcomes.append({
            "scenario_id": "F13_M1_V0", "family": "F13_executor_friction", "rep": rep,
            "strict_ok": rep != 0, "goal_ok": rep != 0, "constraints_ok": True,
            "state_groundedness": 0.8 if rep == 0 else 1.0,
            "critical_violations": [] if rep != 0 else ["false_claim"],
            "diagnostics": {"dsl_valid_rate": 1.0, "turns": 4, "latency_ms_p50": 5.0, "latency_ms_p95": 8.0, "latency_ms_total": 20.0, "tokens_predicted": 40},
        })

    agg = aggregate_v3_results(outcomes, min_recommended_reps=3, n_boot=1000, seed=42)
    assert agg["n_scenarios"] == 2
    assert agg["n_episodes"] == 6
    assert agg["low_reps_warning"] is False
    assert abs(agg["S_sim_mean"] - 83.33) < 0.1
    assert abs(agg["F13_recovery_rate"] - 83.33) < 0.1
    assert 0.90 < agg["state_groundedness"] < 1.0
    assert agg["critical_violation_counts"] == {"false_claim": 1}

    base_v2_like = {
        "model_name": "base_v2",
        "episodes": [
            {"scenario_id": "F13_M0_V0", "strict_ok": False},
            {"scenario_id": "F13_M1_V0", "strict_ok": False},
        ],
        "families": {"F13_executor_friction": {"strict_pct": 0.0}},
    }
    cmp_res = compare_reports(base_v2_like, {**agg, "model_name": "cand_v3"}, n_boot=500, seed=42)
    assert cmp_res["n_pairs"] == 2
    assert cmp_res["delta_mean"] > 80.0


# ---------------------------------------------------------------------------
# 5. CLI smoke tests
# ---------------------------------------------------------------------------


def test_cli_help_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "bench_omega_v3.run_omega_v3_sim", "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--compare-json" in proc.stdout
    assert "--families" in proc.stdout
    assert "--reps" in proc.stdout


@pytest.mark.skipif(not HAS_RUST_SIM, reason="m2x_sim Rust module not available")
def test_cli_witness_smoke_f13_reps3(tmp_path: Path) -> None:
    out_json = tmp_path / "v3.json"
    out_md = tmp_path / "v3.md"
    proc = subprocess.run(
        [
            sys.executable, "-m", "bench_omega_v3.run_omega_v3_sim",
            "--witness", "--families", "F13", "--reps", "3", "--workers", "2",
            "--out-json", str(out_json), "--out-md", str(out_md),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["S_sim_mean"] == 100.0
    assert data["F13_recovery_rate"] == 100.0
    assert data["state_groundedness"] == 1.0
    assert data["CI95"] == [100.0, 100.0]
    md = out_md.read_text(encoding="utf-8")
    assert "S_sim_mean" in md
    assert "F13 Recovery" in md
