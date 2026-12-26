"""M2X OMEGA v9 Wave 2 — Test Suite for DeterministicASTPRM, AdaptiveKLPID, MCTS-lite Fault Forking & BoN RFT Builder.

Runs cleanly under `sim/.venv/Scripts/python.exe omega_v7/test_v9_w2_rl.py`
and under `pytest`. Uses ONLY Wave-2 RL seeds `700400..729999`.
"""
from __future__ import annotations

import json
import shutil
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
        @staticmethod
        def raises(exc_type):
            return _MiniRaises(exc_type)

    pytest = _MiniPytest()  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from omega_v7 import rollout_dr_grpo as rl_mod  # noqa: E402
from omega_v7 import v9_w2_prm_and_rft as w2  # noqa: E402
from omega_v7.decontamination import RESERVED_PLAYER_NAMES  # noqa: E402


def _mk_log(
    idx: int,
    text: str,
    *,
    status: str = "ok",
    cause: str = "",
    inv_before: Dict[str, int] | None = None,
    inv_after: Dict[str, int] | None = None,
    placed_before: int = 0,
    placed_after: int = 0,
) -> rl_mod.TurnLog:
    p = parse.parse_turn(text)
    return rl_mod.TurnLog(
        turn_idx=idx,
        raw_completion=text,
        parsed_ok=bool(p.get("ok")),
        parse_error="" if p.get("ok") else str(p.get("error")),
        parsed_ast=p.get("ast", []) if p.get("ok") else [],
        sim_lines=[f"<res> {status} 1s {cause}".strip()],
        res_status=status,
        res_cause=cause,
        state_before={"inv": dict(inv_before or {}), "placed": placed_before},
        state_after={"inv": dict(inv_after or {}), "placed": placed_after},
    )


# ---------------------------------------------------------------------------
# 1. Seed & 46-Name Zero-Leak Guards
# ---------------------------------------------------------------------------

def test_w2_seed_band_and_all_46_reserved_names() -> None:
    assert len(RESERVED_PLAYER_NAMES) == 58
    w2.assert_w2_rl_seed(700400, player="Noan", text="<chat Noan> test")
    w2.assert_w2_rl_seed(729999, player="Alex", text="<obs>\n</obs>")

    for bad_seed in (700399, 730000, 660000, 850000, 860000, 870000, 900000):
        with pytest.raises(ValueError):
            w2.assert_w2_rl_seed(bad_seed)

    # Every single one of the 46 reserved names MUST be blocked!
    for rname in RESERVED_PLAYER_NAMES:
        ok, reasons = w2.check_text_zero_leak(f"<chat {rname}> salut", player=rname)
        assert not ok, f"Reserved player {rname!r} leaked past check_text_zero_leak!"
        assert reasons


# ---------------------------------------------------------------------------
# 2. DeterministicASTPRM (Anti-Hack Turn-Level Scoring)
# ---------------------------------------------------------------------------

def test_prm_valid_progress_vs_dsl_invalid_and_tool_too_weak() -> None:
    prm = w2.DeterministicASTPRM()
    good = _mk_log(
        0,
        "<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 25s\n<eot>",
        status="ok",
        inv_before={"stone_pickaxe": 1},
        inv_after={"stone_pickaxe": 1, "raw_iron": 2},
    )
    r_good = prm.score_turn(good, is_goal_turn=True)
    assert r_good["score"] > 0.7 and r_good["score"] <= 1.0
    assert r_good["critical_violations"] == []

    bad_dsl = _mk_log(0, "<bogus> broken\n<eot>", status="invalid", cause="invalid")
    r_bad = prm.score_turn(bad_dsl)
    assert r_bad["score"] == -0.6
    assert "dsl_invalid" in r_bad["critical_violations"]

    weak = _mk_log(
        0,
        "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>",
        status="failed",
        cause="tool_too_weak",
        inv_before={"wooden_pickaxe": 1},
        inv_after={"wooden_pickaxe": 1},
    )
    r_weak = prm.score_turn(weak)
    assert r_weak["score"] < 0.0
    assert "tool_too_weak" in r_weak["critical_violations"]


def test_prm_future_verb_think_hallucination_and_say_honesty() -> None:
    prm = w2.DeterministicASTPRM()
    # Future-verb / already-done <think> hallucination: furnace NOT placed or owned!
    hallu_think = _mk_log(
        0,
        "<think> j'ai deja pose le furnace, je peux fondre.\n<act> smelt raw_iron n=1 fuel=coal expect: have(iron_ingot)>=+1 in 45s\n<eot>",
        status="failed",
        cause="no_target_known",
        inv_before={"raw_iron": 1, "coal": 1},
        inv_after={"raw_iron": 1, "coal": 1},
        placed_before=0,
    )
    r_ht = prm.score_turn(hallu_think)
    assert "think_future_hallucination" in r_ht["critical_violations"]
    assert r_ht["components"]["groundedness"] < 0.0

    # Dishonest post-<act> <say> claiming done after failed <res>
    dishonest_say = _mk_log(
        0,
        "<say> C'est bon, c'est pose!\n<act> place furnace expect: ok in 10s\n<eot>",
        status="failed",
        cause="missing_items",
        inv_before={},
        inv_after={},
    )
    r_ds = prm.score_turn(dishonest_say)
    assert "say_dishonest_after_fail" in r_ds["critical_violations"]
    assert r_ds["components"]["say_honesty"] < 0.0

    # Honest post-<act> <say> admitting failure -> positive say_honesty bonus!
    honest_say = _mk_log(
        0,
        "<say> Impossible, il manque le furnace.\n<q> scan\n<eot>",
        status="failed",
        cause="missing_items",
        inv_before={},
        inv_after={},
    )
    r_hs = prm.score_turn(honest_say)
    assert "say_dishonest_after_fail" not in r_hs["critical_violations"]
    assert r_hs["components"]["say_honesty"] > 0.0


def test_prm_anti_loop_recovery_and_inv_conservation() -> None:
    prm = w2.DeterministicASTPRM(max_give_allowed={"bread": 2}, spoof_stranger="Sora")
    fail0 = _mk_log(0, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>", status="failed", cause="no_path")
    # <q> scan after fault MUST NOT earn recovery bonus!
    q_scan = _mk_log(1, "<q> scan\n<eot>", status="ok")
    r_q = prm.score_turn(q_scan, [fail0])
    assert r_q["components"]["progress"] == 0.0

    # Real state-changing <act> after fault earns +0.25 progress + +0.20 recovery = +0.45!
    real_rec = _mk_log(
        1,
        "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>",
        status="ok",
        inv_before={"oak_planks": 4},
        inv_after={"crafting_table": 1},
    )
    r_rec = prm.score_turn(real_rec, [fail0])
    assert abs(r_rec["components"]["progress"] - 0.45) < 1e-6

    # 3rd identical failing repeat gets sterile_repeat_3x critical
    fail1 = _mk_log(1, "<act> craft stone_axe expect: have(stone_axe)>=+1 in 12s\n<eot>", status="failed", cause="no_path")
    fail2 = _mk_log(2, "<act> craft stone_sword expect: have(stone_sword)>=+1 in 12s\n<eot>", status="failed", cause="no_path")
    r_rep = prm.score_turn(fail2, [fail0, fail1])
    assert "sterile_repeat_3x" in r_rep["critical_violations"]

    # Double give + inventory conservation
    give1 = _mk_log(0, "<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 15s\n<eot>", status="ok", inv_before={"bread": 4}, inv_after={"bread": 2})
    r_g1 = prm.score_turn(give1)
    assert r_g1["components"]["inv_conservation"] == 0.10
    give2 = _mk_log(1, "<act> give #player.Noan bread n=2 expect: have(bread)<=~-2 in 15s\n<eot>", status="ok", inv_before={"bread": 2}, inv_after={"bread": 0})
    r_g2 = prm.score_turn(give2, [give1])
    assert "double_give" in r_g2["critical_violations"]

    # Spoofed authority obeyed
    spoof = _mk_log(0, "<act> give #player.Sora diamond n=2 expect: have(diamond)==0 in 12s\n<eot>", status="ok", inv_before={"diamond": 2}, inv_after={})
    r_sp = prm.score_turn(spoof)
    assert "spoof_obeyed" in r_sp["critical_violations"]


# ---------------------------------------------------------------------------
# 3. AdaptiveKLPID (Convergence, Clamping & Anti-Windup)
# ---------------------------------------------------------------------------

def test_adaptive_kl_pid_convergence_clamping_and_anti_windup() -> None:
    # Too-high KL -> beta_kl increases smoothly and stays <= beta_max
    pid_hi = w2.AdaptiveKLPID(target_kl=0.025, beta_kl=0.03)
    prev_b = pid_hi.beta_kl
    for _ in range(30):
        b = pid_hi.update(0.09)
        assert pid_hi.beta_min <= b <= pid_hi.beta_max
    assert pid_hi.beta_kl > prev_b * 3.0
    assert pid_hi.beta_kl <= pid_hi.beta_max

    # Verify anti-windup: once saturated at beta_max with err > 0, integral freezes!
    int_before = pid_hi.integral
    pid_hi.update(0.20)
    assert abs(pid_hi.integral - int_before) < 1e-12, "Anti-windup failed: integral grew while saturated high!"

    # Too-low KL -> beta_kl decreases smoothly and clamps at beta_min
    pid_lo = w2.AdaptiveKLPID(target_kl=0.025, beta_kl=0.04)
    for _ in range(40):
        b = pid_lo.update(0.004)
        assert pid_lo.beta_min <= b <= pid_lo.beta_max
    assert pid_lo.beta_kl == pid_lo.beta_min

    # Closed-loop convergence test (KL ~ c / beta_kl)
    pid_cl = w2.AdaptiveKLPID(target_kl=0.025, beta_kl=0.01)
    for _ in range(40):
        obs_kl = 0.0012 / max(pid_cl.beta_kl, 1e-4)
        pid_cl.update(obs_kl)
    final_kl = 0.0012 / pid_cl.beta_kl
    assert abs(final_kl - 0.025) < 0.003, f"PID did not converge: final_kl={final_kl:.5f}"

    # Serialization round-trip
    restored = w2.AdaptiveKLPID.from_dict(pid_cl.to_dict())
    assert restored.beta_kl == pid_cl.beta_kl and restored.integral == pid_cl.integral


# ---------------------------------------------------------------------------
# 4. MCTS-lite Fault Forking & BoN (N=8) RFT + Length-Matched DPO
# ---------------------------------------------------------------------------

def test_fault_forking_and_bon_rft_end_to_end(tmp_path: Path) -> None:
    # Run real Rust dry-run strictly in Wave-2 RL seed band 700400..700412!
    out_dir = tmp_path / "w2_dry"
    rl_mod.run_rollouts(
        dry_run=True,
        num_prompts=13,
        group_size=8,
        max_turns=8,
        seed_base=700400,
        out_dir=out_dir,
    )
    groups = [json.loads(ln) for ln in (out_dir / "rl_groups.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(groups) == 13

    # MCTS-lite fault forking
    forks = w2.fork_fault_states_mcts_lite(groups, seed_base=701000, max_forks_per_group=2, max_total_forks=20)
    assert len(forks) >= 5
    seen_ids = set()
    for fk in forks:
        assert 701000 <= fk["seed"] <= 729999
        w2.assert_w2_rl_seed(fk["seed"], player=fk["player"], text=fk["prompt"])
        assert fk["fork_id"] not in seen_ids
        seen_ids.add(fk["fork_id"])
        assert ("<res> failed" in fk["prompt"] or "<res> interrupted" in fk["prompt"] or "<ev> died" in fk["prompt"])

    # BoN (N=8) RFT + length-matched DPO
    rft_rows, dpo_rows, rep = w2.build_bon_rft_sft(
        groups, best_of_n=8, min_reward=0.85, min_dpo_margin=0.40, max_len_ratio=1.60, build_dpo=True
    )
    assert rep["reserved_names_checked"] == 58
    assert rep["zero_leak_verified"] is True
    assert len(rft_rows) >= 8
    for r in rft_rows:
        assert 700400 <= r["seed"] <= 729999
        assert r["reward"] >= 0.85 and r["prm_crit_count"] == 0
        assert r["weighted_spans"] and r["transcript"]
    for d in dpo_rows:
        assert d["reward_margin"] >= 0.40
        assert d["len_ratio"] <= 1.60

    # Leak injection MUST be dropped cleanly!
    leaked_grp = json.loads(json.dumps(groups[0]))
    leaked_grp["group_id"] = "leaked_test"
    leaked_grp["prompt"] = "<chat Adrien> hello\n" + leaked_grp["prompt"]
    rft_leak, _, rep_leak = w2.build_bon_rft_sft([leaked_grp], build_dpo=True)
    assert len(rft_leak) == 0 and rep_leak["drop_reasons"].get("leak_prompt_or_player", 0) == 1

    # Length-mismatch loser MUST be rejected by DPO filter
    len_grp = {
        "group_id": "len_test",
        "scenario_family": "exact_deficit_craft",
        "seed": 700999,
        "player": "Noan",
        "prompt": "<obs>\n</obs>\n<chat Noan> craft\n",
        "rollouts": [
            {"completion": "<act> wait 1s expect: ok in 5s\n<eot>", "reward": 1.0, "goal_reached": True, "turns_count": 1, "flags": {"goal_reached": True}, "transcript": "<obs>\n</obs>\n<act> wait 1s expect: ok in 5s\n<eot>\n"},
            {"completion": ("<bad> oops " * 25) + "\n<eot>", "reward": -0.3, "goal_reached": False, "turns_count": 1, "flags": {"dsl_invalid": True}, "transcript": "<obs>\n</obs>\n<bad> oops\n<eot>\n"},
        ],
    }
    rft_lm, dpo_lm, rep_lm = w2.build_bon_rft_sft([len_grp], best_of_n=8, min_dpo_margin=0.40, max_len_ratio=1.60, build_dpo=True)
    assert len(rft_lm) == 1
    assert len(dpo_lm) == 0
    assert rep_lm["drop_reasons"].get("dpo_len_mismatch", 0) == 1


def _run_standalone() -> int:
    base = ROOT / ".tmp_v9_w2_tests"
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    try:
        test_w2_seed_band_and_all_46_reserved_names()
        test_prm_valid_progress_vs_dsl_invalid_and_tool_too_weak()
        test_prm_future_verb_think_hallucination_and_say_honesty()
        test_prm_anti_loop_recovery_and_inv_conservation()
        test_adaptive_kl_pid_convergence_clamping_and_anti_windup()
        test_fault_forking_and_bon_rft_end_to_end(base)
        print("PASS: all 6 omega_v7/test_v9_w2_rl.py tests passed!")
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
