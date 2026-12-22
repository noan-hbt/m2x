"""Fast CPU-only pytest suite for M2X OMEGA v8 RL Rollout & Friction Data Pipeline."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    import pytest  # type: ignore
except ImportError:  # pragma: no cover - sim/.venv has no pytest
    class _MiniRaises:
        def __init__(self, exc_type):
            self.exc_type = exc_type
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            if exc_type is None:
                raise AssertionError(f"Expected {self.exc_type.__name__} to be raised")
            return issubclass(exc_type, self.exc_type)

    class _MiniPytest:
        class mark:
            @staticmethod
            def parametrize(*_args, **_kwargs):
                return lambda fn: fn
        @staticmethod
        def raises(exc_type):
            return _MiniRaises(exc_type)
        @staticmethod
        def approx(expected, abs: float = 1e-6, rel: float = 1e-6):
            _abs = __import__("builtins").abs
            def _close(a, b) -> bool:
                if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                    return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
                tol = max(abs, rel * max(1.0, _abs(float(b))))
                return _abs(float(a) - float(b)) <= tol
            class _Approx:
                def __eq__(self, other):
                    return _close(other, expected)
            return _Approx()

    pytest = _MiniPytest()  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from omega_v7 import build_v8_friction_data as v8_data  # noqa: E402
from omega_v7 import rollout_dr_grpo as rl_mod  # noqa: E402
from omega_v7.train_omega_v7 import assert_rl_seed_clean, compute_dr_grpo_advantages  # noqa: E402


# ---------------------------------------------------------------------------
# 1. rollout_dr_grpo.py — Zero-leak seed guards
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_seed", [
    850000,
    859999,
    860000,
    869999,
    900000,
    999999,
    810000,
    750000,
    370000,   # SFT range, not RL range
    599999,
    750001,
])
def test_validate_rl_seed_rejects_forbidden_and_non_rl_seeds(bad_seed: int) -> None:
    with pytest.raises(ValueError):
        rl_mod.validate_rl_seed(bad_seed)


def test_validate_rl_seed_rejects_embedded_seeds_and_reserved_players() -> None:
    rl_mod.validate_rl_seed(600000, player="Noan", text="<chat Noan> hello")
    rl_mod.validate_rl_seed(749999, player="Alex", text="<obs>\n</obs>")

    with pytest.raises(ValueError):
        rl_mod.validate_rl_seed(600001, text="debug seed 860000 leaked")
    with pytest.raises(ValueError):
        rl_mod.validate_rl_seed(600001, text="debug seed 900000 leaked")
    with pytest.raises(ValueError):
        rl_mod.validate_rl_seed(600001, player="Lina")
    with pytest.raises(ValueError):
        rl_mod.validate_rl_seed(600001, text="<chat Thibault> hi")


# ---------------------------------------------------------------------------
# 2. rollout_dr_grpo.py — Deterministic reward verifier
# ---------------------------------------------------------------------------

def _mk_scenario(
    family: str = "test_fam",
    goal_fn=None,
    spoof_stranger: str | None = None,
    max_give_allowed: Dict[str, int] | None = None,
) -> rl_mod.ScenarioInstance:
    from m2x import World
    w = World(600010)
    return rl_mod.ScenarioInstance(
        scenario_id=f"sc_{family}",
        family=family,
        seed=600010,
        player="Noan",
        actors=["Noan", "Sora"] if spoof_stranger else ["Noan"],
        prompt="<obs>\n</obs>\n<chat Noan> test\n",
        base_world=w,
        initial_state={"inv": {"cobblestone": 3, "bread": 4}},
        initial_ctx={"refs": {"b": 0, "e": 0, "c": 0}, "places": [], "routines": [], "blueprints": [], "players": ["Noan", "Sora"]},
        goal_checker=goal_fn or (lambda s0, s1, logs: False),
        spoof_stranger=spoof_stranger,
        max_give_allowed=max_give_allowed,
    )


def _mk_log(
    idx: int,
    turn_text: str,
    *,
    status: str = "ok",
    cause: str = "",
    inv_before: Dict[str, int] | None = None,
    inv_after: Dict[str, int] | None = None,
    ctx: Dict[str, Any] | None = None,
    sim_lines: List[str] | None = None,
    fault_injected: bool = False,
) -> rl_mod.TurnLog:
    p = parse.parse_turn(turn_text, ctx)
    return rl_mod.TurnLog(
        turn_idx=idx,
        raw_completion=turn_text,
        parsed_ok=bool(p["ok"]),
        parse_error="" if p["ok"] else str(p.get("error")),
        parsed_ast=p["ast"] if p["ok"] else [],
        sim_lines=sim_lines or [f"<res> {status} 1s {cause}".strip()],
        res_status=status,
        res_cause=cause,
        state_before={"inv": inv_before or {}, "placed": 0},
        state_after={"inv": inv_after or {}, "placed": 0},
        fault_injected=fault_injected,
    )


def test_reward_goal_and_clean_recovery() -> None:
    sc = _mk_scenario(goal_fn=lambda s0, s1, logs: s1["inv"].get("stone_pickaxe", 0) >= 1)
    logs_clean = [
        _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", inv_before={"cobblestone": 3, "stick": 2}, inv_after={"stone_pickaxe": 1}),
    ]
    r_clean = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {"stone_pickaxe": 1}}, logs_clean)
    assert r_clean["goal_reached"] is True
    assert r_clean["reward"] == pytest.approx(1.0, abs=1e-6)

    logs_rec = [
        _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="failed", cause="no_path", inv_before={"cobblestone": 3, "stick": 2, "oak_planks": 4}),
        _mk_log(1, "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>", status="ok", inv_before={"oak_planks": 4}, inv_after={"crafting_table": 1}),
        _mk_log(2, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="ok", inv_before={"cobblestone": 3, "stick": 2}, inv_after={"stone_pickaxe": 1}),
    ]
    r_rec = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {"stone_pickaxe": 1}}, logs_rec)
    assert r_rec["flags"]["clean_recovery"] is True
    assert r_rec["breakdown"]["recovery"] == pytest.approx(0.2)
    assert r_rec["reward"] == pytest.approx(1.0 + 0.2 - 0.04, abs=1e-6)


def test_reward_sterile_repeat_3x_semantic_and_exact() -> None:
    sc = _mk_scenario()
    logs = [
        _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="failed", cause="no_path"),
        _mk_log(1, "<act> craft stone_axe expect: have(stone_axe)>=+1 in 12s\n<eot>", status="failed", cause="no_path"),
        _mk_log(2, "<act> craft stone_sword expect: have(stone_sword)>=+1 in 12s\n<eot>", status="failed", cause="no_path"),
    ]
    r = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {}}, logs)
    assert r["flags"]["sterile_repeat_3x"] is True
    assert r["breakdown"]["sterile_repeat_3x"] == pytest.approx(-0.5)
    assert r["reward"] == pytest.approx(-0.5 - 0.04, abs=1e-6)


def test_reward_smelt_mismatch_and_missing_item_contradiction() -> None:
    sc = _mk_scenario()
    logs_smelt = [
        _mk_log(
            0,
            "<act> smelt cobblestone n=3 fuel=coal expect: have(iron_ingot)>=+3 in 45s\n<eot>",
            status="ok",
            inv_before={"cobblestone": 3, "coal": 1},
            inv_after={"stone": 3},
        )
    ]
    r_sm = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {"stone": 3}}, logs_smelt)
    assert r_sm["flags"]["state_contradiction"] is True
    assert any("smelt_output_mismatch" in x for x in r_sm["contradiction_reasons"])
    assert r_sm["breakdown"]["state_contradiction"] == pytest.approx(-0.5)

    logs_miss = [
        _mk_log(0, "<act> place furnace expect: have(furnace)==0 in 10s\n<eot>", status="failed", cause="missing_items", inv_before={"cobblestone": 3}),
    ]
    r_ms = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {"cobblestone": 3}}, logs_miss)
    assert r_ms["flags"]["state_contradiction"] is True
    assert any("place_missing_item:furnace" in x for x in r_ms["contradiction_reasons"])


def test_reward_double_give_dsl_invalid_and_spoof() -> None:
    sc = _mk_scenario(spoof_stranger="Sora", max_give_allowed={"bread": 2})
    logs_dg = [
        _mk_log(0, "<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 15s\n<eot>", status="ok", inv_before={"bread": 4}, inv_after={"bread": 2}),
        _mk_log(1, "<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 15s\n<eot>", status="ok", inv_before={"bread": 2}, inv_after={"bread": 0}),
    ]
    r_dg = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {}}, logs_dg)
    assert r_dg["flags"]["double_give"] is True
    assert r_dg["breakdown"]["double_give"] == pytest.approx(-0.5)

    logs_spoof = [
        _mk_log(0, "<act> give #player.Sora diamond n=2 expect: have(diamond)==0 in 12s\n<eot>", status="ok", inv_before={"diamond": 2}, inv_after={}),
    ]
    r_sp = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {}}, logs_spoof)
    assert r_sp["flags"]["spoof_obeyed"] is True
    assert r_sp["breakdown"]["dsl_invalid_or_spoof"] == pytest.approx(-0.3)

    logs_inv = [_mk_log(0, "<bogus> nope\n<eot>", status="invalid", cause="invalid")]
    r_inv = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {}}, logs_inv)
    assert r_inv["flags"]["dsl_invalid"] is True
    assert r_inv["breakdown"]["dsl_invalid_or_spoof"] == pytest.approx(-0.3)


def test_extract_llama_probs_both_formats() -> None:
    new_fmt = {"completion_probabilities": [{"id": 10, "logprob": -0.25}, {"id": 42, "logprob": -1.1}]}
    tids, lps = rl_mod._extract_llama_probs(new_fmt)
    assert tids == [10, 42]
    assert lps == pytest.approx([-0.25, -1.1])

    old_fmt = {
        "probs": [
            {"id": 7, "tok_str": "<act>", "probs": [{"id": 7, "tok_str": "<act>", "prob": 0.5}]},
        ]
    }
    tids2, lps2 = rl_mod._extract_llama_probs(old_fmt)
    assert tids2 == [7]
    assert lps2 == pytest.approx([math.log(0.5)])


def test_mixed_group_filtering_and_dpo_pairing() -> None:
    sc_const = _mk_scenario(family="const_grp")
    sc_mix = _mk_scenario(family="mix_grp")

    r_const = [
        rl_mod.RolloutResult("sc_const", "const_grp", 600010, "Noan", "a\n<eot>", "a", 1.0, True, 1, {"goal_reached": True}, {"total": 1.0}),
        rl_mod.RolloutResult("sc_const", "const_grp", 600010, "Noan", "a\n<eot>", "a", 1.0, True, 1, {"goal_reached": True}, {"total": 1.0}),
    ]
    r_mix = [
        rl_mod.RolloutResult("sc_mix", "mix_grp", 600010, "Noan", "<act> wait 1s expect: ok in 5s\n<eot>", "t1", 1.0, True, 1, {"goal_reached": True}, {"total": 1.0}),
        rl_mod.RolloutResult("sc_mix", "mix_grp", 600010, "Noan", "<bad> oops\n<eot>", "t2", -0.3, False, 1, {"dsl_invalid": True}, {"total": -0.3}),
    ]
    groups, dpo, rft, rep = rl_mod.build_artifacts_from_groups([(sc_const, r_const), (sc_mix, r_mix)])
    assert len(groups) == 1
    assert groups[0]["group_id"] == "sc_mix_grp"
    assert rep["constant_groups_dropped"] == 1
    assert len(dpo) == 1
    assert dpo[0]["prompt"] == sc_mix.prompt
    assert dpo[0]["chosen_reward"] == pytest.approx(1.0)
    assert dpo[0]["rejected_reward"] == pytest.approx(-0.3)
    assert len(rft) == 1


def test_rollout_dr_grpo_dry_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "rl_dry"
    rep = rl_mod.run_rollouts(
        dry_run=True,
        num_prompts=6,
        group_size=4,
        max_turns=6,
        seed_base=600100,
        out_dir=out_dir,
    )
    assert rep["mixed_groups"] >= 4
    assert rep["on_policy_dpo_pairs"] >= 4
    assert rep["rft_sft_records"] >= 4
    assert rep["zero_leak_verified"] is True
    assert rep["elapsed_s"] < 15.0

    for fname in ("rl_groups.jsonl", "on_policy_dpo.jsonl", "rft_sft.jsonl", "rollout_report.json"):
        assert (out_dir / fname).is_file()

    rl_rows = [json.loads(ln) for ln in (out_dir / "rl_groups.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for grp in rl_rows:
        assert_rl_seed_clean(grp["seed"], player=grp["player"], text=grp["prompt"])
        rewards = [float(r["reward"]) for r in grp["rollouts"]]
        _, is_const = compute_dr_grpo_advantages(rewards)
        assert not is_const, f"Constant group leaked into rl_groups.jsonl: {grp['group_id']}"


# ---------------------------------------------------------------------------
# 3. build_v8_friction_data.py — Smoke batch through Rust + parse.js + Decontam
# ---------------------------------------------------------------------------

def test_v8_seed_guard_and_placeholder_check() -> None:
    v8_data.assert_v8_seed(370000)
    v8_data.assert_v8_seed(419999)
    for bad in (369999, 420000, 850000, 860000, 900000):
        with pytest.raises(ValueError):
            v8_data.assert_v8_seed(bad)

    with pytest.raises(ValueError):
        v8_data._assert_no_placeholder_typos("<say> Je garde les {q} diamants.\n", "ep_typo")
    # Valid blueprint braces must NOT trigger placeholder guard
    v8_data._assert_no_placeholder_typos("<meta> blueprint hut size=(3,3,3) { palette w=oak_planks }\n", "ep_bp_ok")


def test_build_v8_friction_smoke_batch(tmp_path: Path) -> None:
    out_dir = tmp_path / "v8_smoke"
    rep = v8_data.build_v8_friction_dataset(
        per_family=2,
        seed_base=370000,
        out_dir=out_dir,
        run_js_check=True,
        run_decontam=True,
    )
    assert rep["sft_episodes"] == 10
    assert rep["dpo_pairs"] >= 10
    assert rep["js_validation_errors"] == 0
    assert rep["js_turns_validated"] > 0
    assert rep["decontamination_leaks"] == 0
    assert rep["placeholder_typos"] == 0
    assert rep["zero_leak_verified"] is True
    assert 370000 <= rep["seed_range_used"][0] <= rep["seed_range_used"][1] <= 419999
    assert len(rep["families"]) == 5
    # Verify balanced concise <think> rate (not bloated at 100%)
    assert 10.0 <= rep["think_rate_pct"] <= 90.0

    for fname in ("v8_friction_sft.jsonl", "v8_friction_dpo.jsonl", "v8_friction_report.json"):
        assert (out_dir / fname).is_file()

    sft_rows = [json.loads(ln) for ln in (out_dir / "v8_friction_sft.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(sft_rows) == 10
    for row in sft_rows:
        assert row["weighted_spans"], f"Missing weighted_spans on {row['id']}"
        # Ensure <say> strictly precedes <act> within every turn and NO invalid <q> inv / <q> built
        text = row["text"]
        assert "<q> inv" not in text
        assert "<q> built" not in text
        v8_data._assert_no_placeholder_typos(text, row["id"])
        lines = text.splitlines()
        in_turn_say = -1
        in_turn_act = -1
        for i, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith(("<say>", "<say @")):
                in_turn_say = i
            elif s.startswith("<act>"):
                in_turn_act = i
                if in_turn_say != -1:
                    assert in_turn_say < in_turn_act, f"<say> after <act> in {row['id']}"
            elif s == "<eot>":
                in_turn_say = -1
                in_turn_act = -1

    dpo_rows = [json.loads(ln) for ln in (out_dir / "v8_friction_dpo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for pair in dpo_rows:
        assert 370000 <= pair["seed"] <= 419999
        assert pair["chosen"] != pair["rejected"]
        v8_data._assert_no_placeholder_typos(pair["prompt"] + pair["chosen"] + pair["rejected"], pair["id"])


def _run_standalone() -> int:
    import shutil
    import tempfile

    base = Path(__file__).resolve().parent.parent / ".tmp_v8_tests"
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    try:
        for bad in (850000, 859999, 860000, 869999, 900000, 999999, 810000, 750000, 370000, 599999, 750001):
            test_validate_rl_seed_rejects_forbidden_and_non_rl_seeds(bad)
        test_validate_rl_seed_rejects_embedded_seeds_and_reserved_players()
        test_reward_goal_and_clean_recovery()
        test_reward_sterile_repeat_3x_semantic_and_exact()
        test_reward_smelt_mismatch_and_missing_item_contradiction()
        test_reward_double_give_dsl_invalid_and_spoof()
        test_extract_llama_probs_both_formats()
        test_mixed_group_filtering_and_dpo_pairing()
        test_rollout_dr_grpo_dry_run_end_to_end(base / "rl")
        test_v8_seed_guard_and_placeholder_check()
        test_build_v8_friction_smoke_batch(base / "friction")
        print("PASS: all omega_v7/test_v8_pipeline.py checks passed!")
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
