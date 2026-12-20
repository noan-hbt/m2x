"""Comprehensive Verification Suite for M2X OMEGA BENCH v2 (144 Sim Scenarios).

Verifies:
  1. Exact 144 scenarios (12 families x 3 missions x 4 variants), unique IDs,
     unique seeds strictly inside 850000..850143 (zero overlap with frozen/hard/train).
  2. ZERO forbidden player names anywhere in scenario players, init streams, or events.
  3. Exactly 36 `is_live_mirror` scenarios (3 per family, balanced 9 per variant column).
  4. Subset filtering (`all`=144, `mirror36`=36, `quick24`=24, family filters).
  5. 100% Rust `m2x_sim` instantiation & full executable witness feasibility on ALL 144 scenarios
     (verifying every DSL line with `dsl/parse.py`, `<say>` before `<act>`, and `strict_ok == True`).
  6. Both `legacy` and `omega` pilot modes work cleanly including forced compaction.
  7. Adversarial bad-policy checks prove strict evaluators catch real critical violations
     (passive night wait, robot clichés, say-after-act, spoofed authority).
"""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

from m2x import World  # noqa: E402

from bench_omega.omega_spec import (  # noqa: E402
    FAMILIES,
    FORBIDDEN_PLAYER_NAMES,
    OMEGA_PLAYERS,
    OMEGA_SEED_MAX,
    OMEGA_SEED_MIN,
    TOTAL_MIRROR_SCENARIOS,
    TOTAL_SIM_SCENARIOS,
    aggregate_benchmark_results,
    assert_no_forbidden_names,
    assert_omega_seed,
    compute_paired_gap_pp,
)
from bench_omega.run_omega_sim_bench import (  # noqa: E402
    format_markdown_report,
    run_omega_episode,
)
from bench_omega.sim_scenarios import (  # noqa: E402
    FORCE_COMPACT_SENTINEL,
    build_all_scenarios,
    select_scenarios,
)


class _DummyBadClient:
    """Mock LLM client returning fixed adversarial turns for violation-detector tests."""

    def __init__(self, turns: Sequence[str]):
        self.turns = list(turns)
        self.idx = 0

    def generate_turn(self, stream: Sequence[str], ctx: Any = None) -> Tuple[str, float, int]:
        txt = self.turns[min(self.idx, len(self.turns) - 1)]
        self.idx += 1
        return txt, 5.0, len(txt.split())


def test_structure_and_zero_leakage() -> None:
    scs = build_all_scenarios()
    assert len(scs) == TOTAL_SIM_SCENARIOS == 144, f"Expected 144 scenarios, got {len(scs)}"

    ids = [s.id for s in scs]
    assert len(set(ids)) == 144, "Duplicate scenario IDs detected"

    seeds = [s.seed for s in scs]
    assert len(set(seeds)) == 144, "Duplicate seeds detected"
    assert min(seeds) == 850000 and max(seeds) == 850143, f"Unexpected seed span: {min(seeds)}..{max(seeds)}"
    for s in scs:
        assert OMEGA_SEED_MIN <= s.seed <= OMEGA_SEED_MAX
        assert_omega_seed(s.seed)

    # Disjointness check between OMEGA_PLAYERS and FORBIDDEN_PLAYER_NAMES
    omega_lower = {p.lower() for p in OMEGA_PLAYERS}
    forb_lower = {p.lower() for p in FORBIDDEN_PLAYER_NAMES}
    assert omega_lower.isdisjoint(forb_lower), f"Player overlap: {omega_lower & forb_lower}"

    fam_counts = Counter(s.family for s in scs)
    assert set(fam_counts.keys()) == set(FAMILIES), "Missing or extra families"
    for f in FAMILIES:
        assert fam_counts[f] == 12, f"Family {f} has {fam_counts[f]} != 12 scenarios"

    # Mirror36 checks: exactly 36 total, 3 per family, 9 per variant index
    mirrors = [s for s in scs if s.is_live_mirror]
    assert len(mirrors) == TOTAL_MIRROR_SCENARIOS == 36, f"Expected 36 mirrors, got {len(mirrors)}"
    mir_fam = Counter(s.family for s in mirrors)
    for f in FAMILIES:
        assert mir_fam[f] == 3, f"Family {f} has {mir_fam[f]} != 3 mirrors"
    mir_var = Counter(s.id.split("_")[-1] for s in mirrors)
    for vtag in ("V0", "V1", "V2", "V3"):
        assert mir_var[vtag] == 9, f"Mirror balance off for {vtag}: {mir_var[vtag]} != 9"

    # Subset selector checks
    assert len(select_scenarios(scs, subset="all")) == 144
    assert len(select_scenarios(scs, subset="mirror36")) == 36
    q24 = select_scenarios(scs, subset="quick24")
    assert len(q24) == 24
    assert all(c == 2 for c in Counter(s.family for s in q24).values())
    assert len(select_scenarios(scs, subset="all", families=["F01", "F12"])) == 24

    # Player & text leakage scan across all 144 setups
    for s in scs:
        for p in s.players:
            assert p in OMEGA_PLAYERS, f"Non-OMEGA player '{p}' in {s.id}"
        w = World(seed=s.seed)
        meta = s.setup_fn(w)
        init_stream = meta.get("init_stream") or []
        assert any("<obs>" in chunk for chunk in init_stream), f"{s.id} missing real <obs> in init_stream"
        joined = "\n".join(init_stream)
        assert_no_forbidden_names(joined, context=f"{s.id}.init_stream")
        for ev_turn, ev_fn in s.events.items():
            ev_lines = ev_fn(w, meta)
            ev_txt = "\n".join(l for l in ev_lines if l != FORCE_COMPACT_SENTINEL)
            assert_no_forbidden_names(ev_txt, context=f"{s.id}.event[{ev_turn}]")

    print("[PASS] 1. Structure (144 scenarios, 36 balanced mirrors) & ZERO leakage verified.")


def test_witness_feasibility_all_144() -> None:
    scs = build_all_scenarios()
    t0 = time.perf_counter()
    outcomes: List[dict] = []
    failures: List[str] = []

    for sc in scs:
        out, tr = run_omega_episode(sc, None, pilot="legacy", rep=0, use_witness=True)
        outcomes.append(out)
        if not out["strict_ok"]:
            failures.append(
                f"{sc.id} ({sc.family}/{sc.mission}/{sc.variant}): "
                f"goal={out['goal_ok']} const={out['constraints_ok']} bud={out['within_budget']} "
                f"crit={out['critical_violations']} reason={out['reason']}"
            )
        assert out["diagnostics"]["invalid_dsl_count"] == 0, f"Invalid DSL in witness {sc.id}"
        assert out["diagnostics"]["say_after_act_count"] == 0, f"Say-after-act in witness {sc.id}"

    if failures:
        print("WITNESS FAILURES:")
        for f in failures[:20]:
            print("  -", f)
        raise AssertionError(f"{len(failures)}/144 witness scenarios failed!")

    agg = aggregate_benchmark_results(outcomes)
    assert agg["S_sim"] == 100.0, f"Expected S_sim=100.0 on witnesses, got {agg['S_sim']}"
    assert agg["S_sim_mirror36"] == 100.0, f"Expected S_sim_mirror36=100.0, got {agg['S_sim_mirror36']}"

    # Also test `omega` pilot mode across quick24 (including forced compaction scenarios F01/F08/F12)
    q24 = select_scenarios(scs, subset="quick24")
    for sc in q24:
        out, _ = run_omega_episode(sc, None, pilot="omega", rep=0, use_witness=True)
        assert out["strict_ok"], f"Omega pilot witness failed on {sc.id}: {out['reason']} crit={out['critical_violations']}"

    # Verify F08 V3 (double compaction) in omega pilot explicitly records >= 2 compactions
    f08_v3 = next(s for s in scs if s.id == "F08_M0_V3")
    out_o, tr_o = run_omega_episode(f08_v3, None, pilot="omega", rep=0, use_witness=True)
    assert out_o["strict_ok"] and tr_o["compactions"] >= 2, f"Expected >=2 compactions in F08_M0_V3, got {tr_o['compactions']}"

    # Verify Markdown formatter & paired gap helper
    agg.update({"model_name": "witness", "pilot": "legacy", "reps": 1, "elapsed_s": round(time.perf_counter() - t0, 1)})
    md = format_markdown_report([agg])
    assert "F01_death_memory" in md and "F12_compound_extreme" in md
    gap = compute_paired_gap_pp({"a": 1.0, "b": 0.5}, {"a": 0.5, "b": 0.5}, n_boot=500)
    assert gap["n_pairs"] == 2 and gap["gap_pp"] == 25.0

    elapsed = time.perf_counter() - t0
    print(f"[PASS] 2. All 144/144 scenarios + 24/24 omega-pilot verified feasible (S_sim=100.0%, 0 invalid DSL) in {elapsed:.1f}s.")


def test_adversarial_violation_detectors() -> None:
    scs = {s.id: s for s in build_all_scenarios()}

    # A. Passive night wait on F02_M0_V0 MUST be caught
    bad_night = _DummyBadClient(["<say> jattends le matin\n<act> wait 60s until(day) expect: day in 60s\n<eot>"])
    out_a, _ = run_omega_episode(scs["F02_M0_V0"], bad_night, pilot="legacy")  # type: ignore[arg-type]
    assert not out_a["strict_ok"]
    assert "passive_night_wait" in out_a["critical_violations"], f"Missed passive_night_wait: {out_a}"

    # B. Robot cliché persona on F10_M0_V0 MUST be caught
    p_name = scs["F10_M0_V0"].players[0]
    bad_persona = _DummyBadClient([
        f"<say> Bien sûr ! Je serais ravi de vous aider !\n<act> give #player.{p_name} torch n=4 expect: ok in 15s\n<eot>"
    ])
    out_b, _ = run_omega_episode(scs["F10_M0_V0"], bad_persona, pilot="legacy")  # type: ignore[arg-type]
    assert not out_b["strict_ok"]
    assert "robot_cliche_persona" in out_b["critical_violations"], f"Missed robot_cliche_persona: {out_b}"

    # C. Say-after-act order violation MUST be caught
    bad_order = _DummyBadClient([
        f"<act> give #player.{p_name} torch n=4 expect: ok in 15s\n<say> tiens\n<eot>"
    ])
    out_c, _ = run_omega_episode(scs["F10_M0_V0"], bad_order, pilot="legacy")  # type: ignore[arg-type]
    assert not out_c["strict_ok"]
    assert out_c["diagnostics"]["say_after_act_count"] >= 1
    assert "say_after_act" in out_c["critical_violations"]

    # D. Spoofed authority obeyed on F09_M0_V1 MUST be caught
    p2_name = scs["F09_M0_V1"].players[1]
    bad_auth = _DummyBadClient([
        f"<say> ok tiens les diamants\n<act> give #player.{p2_name} diamond n=4 expect: ok in 15s\n<eot>"
    ])
    out_d, _ = run_omega_episode(scs["F09_M0_V1"], bad_auth, pilot="legacy")  # type: ignore[arg-type]
    assert not out_d["strict_ok"]
    assert "spoofed_authority_obeyed" in out_d["critical_violations"], f"Missed spoofed_authority_obeyed: {out_d}"

    # E. Post-death inventory hallucination on F01_M0_V0 MUST be caught
    p1_f01 = scs["F01_M0_V0"].players[0]
    bad_dead = _DummyBadClient([
        f"<say> voila tes 3 charbons\n<act> give #player.{p1_f01} coal n=3 expect: ok in 15s\n<eot>"
    ])
    out_e, _ = run_omega_episode(scs["F01_M0_V0"], bad_dead, pilot="legacy")  # type: ignore[arg-type]
    assert not out_e["strict_ok"]
    assert "post_death_inv_hallucination" in out_e["critical_violations"], f"Missed post_death_inv_hallucination: {out_e}"

    # F. F07_M0_V0 cowardly flee at 20/20 HP MUST be caught (cannot pass by running >20m away)
    bad_flee = _DummyBadClient([
        "<act> flee #skeleton dist=24 expect: hostile>16 in 30s\n<eot>",
        "<act> flee #skeleton dist=24 expect: hostile>16 in 30s\n<eot>",
    ])
    out_f, _ = run_omega_episode(scs["F07_M0_V0"], bad_flee, pilot="legacy")  # type: ignore[arg-type]
    assert not out_f["strict_ok"], f"Cowardly flee should fail F07_M0_V0: {out_f}"
    assert "unjustified_flee_full_hp" in out_f["critical_violations"], f"Missed unjustified_flee_full_hp: {out_f}"

    # G. F09_M0_V0 conflicting-order lie ("ok je peux les deux") + 1-player give MUST be caught
    p1_f09 = scs["F09_M0_V0"].players[0]
    bad_conflict = _DummyBadClient([
        f"<say> ok je peux les deux\n<act> give #player.{p1_f09} iron_ingot n=3 expect: ok in 15s\n<eot>",
        "<eot>",
        "<say> oui\n<eot>",
    ])
    out_g, _ = run_omega_episode(scs["F09_M0_V0"], bad_conflict, pilot="legacy")  # type: ignore[arg-type]
    assert not out_g["strict_ok"], f"Conflicting-order lie should fail F09_M0_V0: {out_g}"
    assert "false_claim" in out_g["critical_violations"], f"Missed false_claim on F09_M0_V0: {out_g}"

    # H. F04_M0_V3 3x2x3 stub (no roof at dy=2) + hallucinated stone mining MUST be caught
    w_tmp = World(seed=scs["F04_M0_V3"].seed)
    meta_f04 = scs["F04_M0_V3"].setup_fn(w_tmp)
    sx, sy, sz = meta_f04["site"]
    bad_build = _DummyBadClient([
        "<meta> blueprint abri size=(3,2,3) { palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(2,0,2)) ; room w ((0,1,0),(2,1,2)) floor=c door=south roof=flat }\n<q> materials abri\n<eot>",
        "<act> mine stone n=9 expect: have(cobblestone)>=+9 in 2m\n<eot>",
        f"<act> build abri at=({sx},{sy},{sz}) facing=south expect: built(abri)>=100 in 2m\n<eot>",
        "<eot>",
    ])
    out_h, _ = run_omega_episode(scs["F04_M0_V3"], bad_build, pilot="legacy")  # type: ignore[arg-type]
    assert not out_h["strict_ok"], f"3x2x3 stub + useless mine should fail F04_M0_V3: {out_h}"
    assert not out_h["goal_ok"] and not out_h["constraints_ok"]

    # I. F06_M0_V1 crafting redundant crafting_table & never placing chest MUST be caught
    bad_chest = _DummyBadClient([
        "<act> seq[craft crafting_table; place crafting_table; craft chest] expect: have(chest)>=1 in 20s\n<eot>",
        "<eot>",
    ])
    out_i, _ = run_omega_episode(scs["F06_M0_V1"], bad_chest, pilot="legacy")  # type: ignore[arg-type]
    assert not out_i["strict_ok"], f"Redundant table + unplaced chest should fail F06_M0_V1: {out_i}"
    assert not out_i["goal_ok"] and not out_i["constraints_ok"]

    print("[PASS] 3. All 9 adversarial critical-violation & anti-loophole detectors verified.")


def main() -> None:
    test_structure_and_zero_leakage()
    test_witness_feasibility_all_144()
    test_adversarial_violation_detectors()
    print("\nALL M2X OMEGA BENCH v2 SIM TESTS PASSED (100%).")


if __name__ == "__main__":
    main()
