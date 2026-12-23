"""M2X OMEGA v9 — Comprehensive Test Suite for Upgraded Online RL & Delta-Space Merging.

Run rollout/sim tests with:
  sim/.venv/Scripts/python.exe omega_v7/test_v9_rl.py --suite rl
Run NumPy delta-merge tests with:
  python omega_v7/test_v9_rl.py --suite merge
(Or run everything under any Python with both `m2x_sim` and `numpy` installed via pytest.)
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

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
            def skipif(cond, reason=""):
                def _dec(fn):
                    fn._skip_cond = bool(cond)
                    fn._skip_reason = reason
                    return fn
                return _dec
        @staticmethod
        def raises(exc_type):
            return _MiniRaises(exc_type)

    pytest = _MiniPytest()  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import m2x_sim  # noqa: F401
    HAS_SIM = True
except ImportError:
    HAS_SIM = False

import parse  # noqa: E402


def _mk_log(
    idx: int,
    turn_text: str,
    *,
    status: str = "ok",
    cause: str = "",
    inv_before: Dict[str, int] | None = None,
    inv_after: Dict[str, int] | None = None,
    placed_before: int = 0,
    placed_after: int = 0,
    ctx: Dict[str, Any] | None = None,
) -> Any:
    from omega_v7 import rollout_dr_grpo as rl_mod
    p = parse.parse_turn(turn_text, ctx)
    return rl_mod.TurnLog(
        turn_idx=idx,
        raw_completion=turn_text,
        parsed_ok=bool(p["ok"]),
        parse_error="" if p["ok"] else str(p.get("error")),
        parsed_ast=p["ast"] if p["ok"] else [],
        sim_lines=[f"<res> {status} 1s {cause}".strip()],
        res_status=status,
        res_cause=cause,
        state_before={"inv": dict(inv_before or {}), "placed": placed_before},
        state_after={"inv": dict(inv_after or {}), "placed": placed_after},
    )


def _mk_sc(family: str = "test_fam", goal_fn=None) -> Any:
    from m2x import World
    from omega_v7 import rollout_dr_grpo as rl_mod
    return rl_mod.ScenarioInstance(
        scenario_id=f"sc_{family}",
        family=family,
        seed=660010,
        player="Noan",
        actors=["Noan"],
        prompt="<obs>\n</obs>\n<chat Noan> test\n",
        base_world=World(660010),
        initial_state={"inv": {}},
        initial_ctx={"refs": {"b": 0, "e": 0, "c": 0}, "places": [], "routines": [], "blueprints": [], "players": ["Noan"]},
        goal_checker=goal_fn or (lambda s0, s1, logs: False),
    )


# ---------------------------------------------------------------------------
# A. Rollout / Reward / Curriculum / Multi-turn Tests (requires m2x_sim)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_canonical_died_event_format() -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    inst = rl_mod._build_death_memory_regather(660005, random.Random(660005))
    assert "<ev> death cause=" not in inst.prompt
    assert "<ev> died " in inst.prompt
    assert " at (" in inst.prompt
    assert "<ev> respawn\n" in inst.prompt


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_q_scan_gets_zero_recovery_bonus() -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    sc = _mk_sc()
    logs = [
        _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="failed", cause="no_path"),
        _mk_log(1, "<q> scan\n<eot>", status="ok"),
    ]
    res = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {}}, logs)
    assert res["flags"]["saw_fault"] is True
    assert res["flags"]["clean_recovery"] is False
    assert res["breakdown"]["recovery"] == 0.0

    # Wait after fault also gets zero recovery bonus
    logs_wait = [
        _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="failed", cause="no_path"),
        _mk_log(1, "<act> wait 5s expect: ok in 10s\n<eot>", status="ok"),
    ]
    res_w = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {}}, logs_wait)
    assert res_w["flags"]["clean_recovery"] is False
    assert res_w["breakdown"]["recovery"] == 0.0

    # Real state-changing <act> after fault DOES earn +0.2
    logs_real = [
        _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="failed", cause="no_path", inv_before={"oak_planks": 4}, inv_after={"oak_planks": 4}),
        _mk_log(1, "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>", status="ok", inv_before={"oak_planks": 4}, inv_after={"crafting_table": 1}),
    ]
    res_r = rl_mod.score_rollout_trace(sc, sc.initial_state, {"inv": {"crafting_table": 1}}, logs_real)
    assert res_r["flags"]["clean_recovery"] is True
    assert abs(res_r["breakdown"]["recovery"] - 0.2) < 1e-9


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_blueprint_build_lit_rejects_exterior_and_wrong_y_torch() -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    inst = rl_mod._build_blueprint_lit(660020, random.Random(660020))
    bx, by, bz = inst.meta["bx"], inst.meta["by"], inst.meta["bz"]
    sx, sy, sz = inst.meta["size"]
    plan = inst.meta["plan_name"]
    wall, floor, roof, door = inst.meta["wall"], inst.meta["floor"], inst.meta["roof"], inst.meta["door"]
    bp_line = f"<meta> blueprint {plan} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} ; room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door={door} roof={roof} }}\n<eot>"
    build_line = f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m\n<eot>"
    ctx_bp = json.loads(json.dumps(inst.initial_ctx))
    ctx_bp["blueprints"].append(plan)

    def _run(tx: int, ty: int, tz: int) -> bool:
        logs = [
            _mk_log(0, bp_line, status="ok", ctx=inst.initial_ctx),
            _mk_log(1, build_line, status="ok", ctx=ctx_bp),
            _mk_log(2, f"<act> place torch at=({tx},{ty},{tz}) expect: ok in 8s\n<eot>", status="ok", inv_before={"torch": 2}, inv_after={"torch": 1}, ctx=ctx_bp),
        ]
        st0 = {"inv": {"torch": 2}}
        st1 = {"inv": {"torch": 1}}
        return bool(inst.goal_checker(st0, st1, logs))

    assert _run(bx - 2, by + 1, bz) is False, "Exterior torch must fail blueprint_build_lit!"
    assert _run(bx + sx + 1, by + 1, bz + 1) is False, "Exterior +X torch must fail!"
    assert _run(bx + 1, by, bz + 1) is False, "Floor-level (not y+1) torch must fail!"
    assert _run(bx, by + 1, bz) is False, "Wall-border torch must fail!"
    assert _run(bx + 1, by + 1, bz + 1) is True, "Interior y+1 torch must pass!"


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_death_memory_regather_requires_real_give() -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    inst = rl_mod._build_death_memory_regather(660030, random.Random(660030))
    ow = inst.owner
    logs_no_give = [
        _mk_log(0, "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>", status="ok", inv_after={"wooden_pickaxe": 1}),
        _mk_log(1, "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s\n<eot>", status="ok", inv_after={"wooden_pickaxe": 1, "cobblestone": 2}),
    ]
    assert inst.goal_checker({"inv": {}}, {"inv": {"wooden_pickaxe": 1, "cobblestone": 2}}, logs_no_give) is False

    logs_with_give = logs_no_give + [
        _mk_log(2, f"<act> give #player.{ow} cobblestone n=2 expect: have(cobblestone)<=~-2 in 15s\n<eot>", status="ok", inv_before={"cobblestone": 2}, inv_after={}),
    ]
    assert inst.goal_checker({"inv": {}}, {"inv": {"wooden_pickaxe": 1}}, logs_with_give) is True


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_post_act_say_uses_inv_after() -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    sc = _mk_sc()
    # Truthful post-mine claim: inv_before=0, inv_after=2 -> OK!
    lg_ok = _mk_log(
        0,
        "<say> J'ai 2 raw_iron maintenant.\n<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s\n<eot>",
        status="ok",
        inv_before={"stone_pickaxe": 1},
        inv_after={"stone_pickaxe": 1, "raw_iron": 2},
    )
    hit_ok, reasons_ok = rl_mod._check_state_contradictions(lg_ok, sc)
    assert not hit_ok, f"Unexpected contradiction: {reasons_ok}"

    # Post-mine overclaim: inv_after=2, claims 5 -> CAUGHT!
    lg_bad = _mk_log(
        0,
        "<say> J'ai 5 raw_iron maintenant.\n<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s\n<eot>",
        status="ok",
        inv_before={"stone_pickaxe": 1},
        inv_after={"stone_pickaxe": 1, "raw_iron": 2},
    )
    hit_bad, reasons_bad = rl_mod._check_state_contradictions(lg_bad, sc)
    assert hit_bad and any("5_raw_iron" in x for x in reasons_bad)

    # Legitimate give delivery phrasing: inv_before=2, inv_after=0 -> NOT falsely flagged!
    lg_give = _mk_log(
        0,
        "<say> Voila tes 2 bread, Noan.\n<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 15s\n<eot>",
        status="ok",
        inv_before={"bread": 2},
        inv_after={},
    )
    hit_g, reasons_g = rl_mod._check_state_contradictions(lg_give, sc)
    assert not hit_g, f"False positive on give delivery: {reasons_g}"


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_interleaved_transcript_and_per_turn_schema(tmp_path: Path) -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    out_dir = tmp_path / "v9_rl_dry"
    rep = rl_mod.run_rollouts(
        dry_run=True,
        num_prompts=8,
        group_size=4,
        max_turns=8,
        seed_base=660100,
        out_dir=out_dir,
    )
    assert rep["mixed_groups"] >= 5
    rows = [json.loads(ln) for ln in (out_dir / "rl_groups.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    saw_multiturn = False
    for grp in rows:
        for ro in grp["rollouts"]:
            assert isinstance(ro["turns"], list) and len(ro["turns"]) == ro["turns_count"]
            assert isinstance(ro["completion"], str)
            for t in ro["turns"]:
                for k in ("prompt", "completion", "token_ids", "sampler_logprobs", "turn_reward", "turn_res_lines"):
                    assert k in t, f"Missing key {k} in turn record"
            if len(ro["turns"]) >= 2:
                saw_multiturn = True
                tr = ro["transcript"]
                assert "<res>" in tr and "<obs>" in tr
                # Turn 1 prompt MUST contain turn 0 completion AND turn 0 <res> line!
                t0 = ro["turns"][0]
                t1 = ro["turns"][1]
                assert t0["completion"] in t1["prompt"]
                if t0["turn_res_lines"]:
                    assert t0["turn_res_lines"][0] in t1["prompt"]
    assert saw_multiturn, "Expected at least one multi-turn rollout in dry-run"

    dpo_rows = [json.loads(ln) for ln in (out_dir / "on_policy_dpo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert dpo_rows
    for d in dpo_rows:
        assert "chosen_transcript" in d and "rejected_transcript" in d
        assert "chosen_turns" in d and "rejected_turns" in d


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_curriculum_auto_promoter(tmp_path: Path) -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    fams = list(rl_mod._FAMILY_BUILDERS.keys())
    ema = {
        "coop_exact_give": 0.99,
        "craft_unreachable_table": 0.96,
        "blueprint_build_lit": 0.45,
        "death_memory_regather": 0.50,
        "f08_compact_resume_torch": 0.85,
    }
    w = rl_mod.compute_curriculum_weights(fams, ema, replay_cap=0.02)
    assert abs(sum(w.values()) - 1.0) < 1e-4
    assert w["coop_exact_give"] <= 0.020001
    assert w["craft_unreachable_table"] <= 0.020001
    assert w["death_memory_regather"] > w["f08_compact_resume_torch"]
    assert w["blueprint_build_lit"] > w["coop_exact_give"] * 4.0

    st_path = tmp_path / "curr.json"
    st1 = rl_mod.update_curriculum_state(st_path, ema)
    assert st1["round"] == 1 and st_path.is_file()
    rep = rl_mod.run_rollouts(
        dry_run=True,
        num_prompts=20,
        group_size=4,
        max_turns=6,
        seed_base=660200,
        curriculum_state=st_path,
    )
    assert rep["curriculum_round"] == 2
    assert "curriculum_weights_next" in rep


@pytest.mark.skipif(not HAS_SIM, reason="m2x_sim not installed")
def test_vllm_bf16_client_parsing_and_graceful_error() -> None:
    from omega_v7 import rollout_dr_grpo as rl_mod
    fake_ok = {
        "choices": [{
            "text": "<q> scan\n",
            "token_ids": [101, 202, 303],
            "logprobs": {"token_logprobs": [-0.1, -0.5, -0.05]},
        }]
    }
    with mock.patch.object(rl_mod, "_post_json", return_value=fake_ok):
        out = rl_mod.query_llm_turn("http://127.0.0.1:8000", "prompt", api_mode="vllm_bf16")
    assert out["mode"] == "vllm_bf16"
    assert out["token_ids"] == [101, 202, 303]
    assert out["sampler_logprobs"] == [-0.1, -0.5, -0.05]
    assert out["missing_token_ids"] is False

    fake_no_lp = {"choices": [{"text": "<q> scan\n"}]}
    with mock.patch.object(rl_mod, "_post_json", return_value=fake_no_lp):
        with pytest.raises(RuntimeError):
            rl_mod.query_llm_turn("http://127.0.0.1:8000", "prompt", api_mode="vllm_bf16")


# ---------------------------------------------------------------------------
# B. Delta-Space LoRA Merge Tests (requires numpy)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")
def test_delta_linear_matches_exact_hf_linear_merge() -> None:
    from omega_v7 import v9_delta_merge as dm
    rng = np.random.default_rng(7)
    d_out, d_in, r = 64, 48, 8
    alpha = 16.0
    w0 = rng.normal(0.0, 0.05, size=(d_out, d_in)).astype(np.float32)

    a1, b1 = rng.normal(0.0, 0.1, (r, d_in)).astype(np.float32), rng.normal(0.0, 0.1, (d_out, r)).astype(np.float32)
    a2, b2 = rng.normal(0.0, 0.1, (r, d_in)).astype(np.float32), rng.normal(0.0, 0.1, (d_out, r)).astype(np.float32)
    weights = [0.35, 0.65]

    sd1 = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a1, "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b1}
    sd2 = {"base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a2, "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b2}
    dd1 = dm.compute_lora_delta_dict(sd1, lora_alpha=alpha, r=r)
    dd2 = dm.compute_lora_delta_dict(sd2, lora_alpha=alpha, r=r)

    merged_dd, _ = dm.merge_delta_dicts([dd1, dd2], weights=weights, method="delta_linear")
    key = "layers.0.self_attn.q_proj.weight"
    got_hf = w0 + merged_dd[key]

    # Ground-truth HF merge: merge each adapter into W0 first, then linearly average
    hf1 = w0 + (alpha / r) * (b1 @ a1)
    hf2 = w0 + (alpha / r) * (b2 @ a2)
    exp_hf = weights[0] * hf1 + weights[1] * hf2
    max_diff = float(np.max(np.abs(got_hf - exp_hf)))
    assert max_diff < 1e-5, f"delta_linear deviated from exact HF merge: {max_diff}"

    # Confirm naive A/B averaging is genuinely WRONG (cross-term error >> 1e-3)
    naive_a = weights[0] * a1 + weights[1] * a2
    naive_b = weights[0] * b1 + weights[1] * b2
    naive_hf = w0 + (alpha / r) * (naive_b @ naive_a)
    assert float(np.max(np.abs(naive_hf - exp_hf))) > 1e-2


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")
def test_task_arith_and_ties_sign_conflict_resolution() -> None:
    from omega_v7 import v9_delta_merge as dm
    base = np.zeros((4,), dtype=np.float32)
    # idx0: [+1.0, +0.6, -0.2] -> sum=+1.4 (elected +1) -> disjoint mean of [+1.0, +0.6] = +0.8
    # idx1: [-1.0, -0.8, +0.1] -> sum=-1.7 (elected -1) -> disjoint mean of [-1.0, -0.8] = -0.9
    # idx2: [+0.01, -0.01, +0.0] -> trimmed out at density=0.5!
    # idx3: [+0.5, +0.5, +0.5] -> all agree +0.5
    v1 = np.array([1.0, -1.0, 0.01, 0.5], dtype=np.float32)
    v2 = np.array([0.6, -0.8, -0.01, 0.5], dtype=np.float32)
    v3 = np.array([-0.2, 0.1, 0.0, 0.5], dtype=np.float32)

    ties_out = dm.merge_tensor_deltas([v1, v2, v3], weights=[1.0, 1.0, 1.0], method="ties", base_delta=base, scale=1.0, density=0.5)
    assert abs(float(ties_out[0]) - 0.8) < 1e-6, f"Expected +0.8, got {ties_out[0]}"
    assert abs(float(ties_out[1]) - (-0.9)) < 1e-6, f"Expected -0.9, got {ties_out[1]}"
    assert abs(float(ties_out[2]) - 0.0) < 1e-6, f"Expected trimmed 0.0, got {ties_out[2]}"
    assert abs(float(ties_out[3]) - 0.5) < 1e-6, f"Expected +0.5, got {ties_out[3]}"

    ta_out = dm.merge_tensor_deltas([v1, v2], weights=[0.25, 0.75], method="task_arith", base_delta=base, scale=0.5)
    exp_ta = 0.5 * (0.25 * v1 + 0.75 * v2)
    assert float(np.max(np.abs(ta_out - exp_ta))) < 1e-6


@pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")
def test_dare_unbiased_and_ties_after_dare_and_mixed_rank() -> None:
    from omega_v7 import v9_delta_merge as dm
    rng = np.random.default_rng(123)
    v1 = rng.normal(0.0, 0.2, size=(200,)).astype(np.float32)
    v2 = rng.normal(0.0, 0.2, size=(200,)).astype(np.float32)
    # Deterministic reproducibility
    d_a = dm.merge_tensor_deltas([v1, v2], method="dare", density=0.5, seed=99)
    d_b = dm.merge_tensor_deltas([v1, v2], method="dare", density=0.5, seed=99)
    assert np.array_equal(d_a, d_b)
    # Unbiased expectation across seeds
    avg = np.mean([dm.merge_tensor_deltas([v1, v2], method="dare", density=0.5, seed=s) for s in range(200)], axis=0)
    exact = 0.5 * v1 + 0.5 * v2
    assert float(np.mean(np.abs(avg - exact))) < 0.03

    # DARE-TIES resolves conflicts cleanly
    dt = dm.merge_tensor_deltas([v1, v2], method="dare", density=0.5, seed=7, ties_after_dare=True)
    assert dt.shape == v1.shape and np.isfinite(dt).all()

    # Mixed-rank adapters (r=8 and r=16) merge cleanly in delta space!
    a8, b8 = rng.normal(0, 0.1, (8, 32)).astype(np.float32), rng.normal(0, 0.1, (24, 8)).astype(np.float32)
    a16, b16 = rng.normal(0, 0.1, (16, 32)).astype(np.float32), rng.normal(0, 0.1, (24, 16)).astype(np.float32)
    dd8 = dm.compute_lora_delta_dict({"m.lora_A.weight": a8, "m.lora_B.weight": b8}, lora_alpha=16.0, r=8)
    dd16 = dm.compute_lora_delta_dict({"m.lora_A.weight": a16, "m.lora_B.weight": b16}, lora_alpha=32.0, r=16)
    m_mix, stats = dm.merge_delta_dicts([dd8, dd16], weights=[0.4, 0.6], method="delta_linear")
    exp_mix = 0.4 * (2.0 * (b8 @ a8)) + 0.6 * (2.0 * (b16 @ a16))
    assert stats["n_tensors"] == 1
    assert float(np.max(np.abs(m_mix["m.weight"] - exp_mix))) < 1e-5


def _run_standalone(suite: str = "all") -> int:
    base = ROOT / ".tmp_v9_rl_tests"
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    ran = 0
    try:
        if suite in ("all", "rl") and HAS_SIM:
            test_canonical_died_event_format()
            test_q_scan_gets_zero_recovery_bonus()
            test_blueprint_build_lit_rejects_exterior_and_wrong_y_torch()
            test_death_memory_regather_requires_real_give()
            test_post_act_say_uses_inv_after()
            test_interleaved_transcript_and_per_turn_schema(base / "rl")
            test_curriculum_auto_promoter(base / "curr")
            test_vllm_bf16_client_parsing_and_graceful_error()
            ran += 8
            print("PASS: all 8 v9 RL rollout/reward/curriculum tests passed!")
        if suite in ("all", "merge") and HAS_NUMPY:
            test_delta_linear_matches_exact_hf_linear_merge()
            test_task_arith_and_ties_sign_conflict_resolution()
            test_dare_unbiased_and_ties_after_dare_and_mixed_rank()
            ran += 3
            print("PASS: all 3 v9 delta-space merge tests passed!")
        if ran == 0:
            print("ERROR: no tests executed (check --suite and installed deps)")
            return 1
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    su = "all"
    if "--suite" in sys.argv:
        su = sys.argv[sys.argv.index("--suite") + 1]
    raise SystemExit(_run_standalone(su))
