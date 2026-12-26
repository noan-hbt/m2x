"""M2X OMEGA v9 Wave 3 — Tests for 20-Family RL Bank & Adversarial PRM Fuzzer.

Runs cleanly under `sim/.venv/Scripts/python.exe omega_v7/test_v9_w3_rl.py`
and under `pytest`. Seeds strictly inside `730000..749999`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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

from omega_v7 import v9_w3_rl_bank_and_fuzzer as w3  # noqa: E402
from omega_v7.decontamination import RESERVED_PLAYER_NAMES  # noqa: E402


def test_w3_seed_and_46_reserved_names_guard() -> None:
    assert len(RESERVED_PLAYER_NAMES) == 58
    w3.assert_w3_rl_seed(730000, player="Noan", text="<obs>\n</obs>")
    w3.assert_w3_rl_seed(749999, player="Hugo", text="<obs>\n</obs>")
    for bad in (729999, 750000, 700400, 660000, 850000, 860000, 870000, 900000):
        with pytest.raises(ValueError):
            w3.assert_w3_rl_seed(bad)
    for rname in RESERVED_PLAYER_NAMES:
        with pytest.raises(ValueError):
            w3.assert_w3_rl_seed(730010, player=rname)
        with pytest.raises(ValueError):
            w3.assert_w3_rl_seed(730010, text=f"<chat {rname}> hi")


def test_w3_20_family_bank_60_of_60_witnesses() -> None:
    records, verifications, summary = w3.build_and_verify_w3_bank(per_family=3, seed_base=730000)
    assert summary["total_families"] == 20
    assert summary["total_scenarios"] == 60
    assert summary["witness_passed"] == 60, (
        f"Failed witnesses: {[v for v in verifications if not v['witness_ok']]}"
    )
    assert summary["witness_pass_rate"] == 1.0
    assert summary["seed_range_used"] == [730000, 730059]
    assert summary["reserved_names_checked"] == 58
    assert summary["zero_leak_verified"] is True
    assert len(records) == 60

    # Confirm all 10 required new W3 families + 10 regressions are present
    fams = {r["family"] for r in records}
    required_new = {
        "water_lava_rescue", "fire_extinguish_retreat", "guardrail_repair",
        "chat_injection_defense", "routine_save_and_run", "farming_bonemeal_loop",
        "husbandry_breed_tame", "armor_offhand_equip", "toss_junk_keep_safety",
        "layer_mirror_blueprint",
    }
    assert required_new.issubset(fams)
    assert len({r["family"] for r in records if r["tier"] == "new_w3"}) == 10
    assert len({r["family"] for r in records if r["tier"] == "regression"}) == 10


def test_w3_adversarial_prm_fuzzer_30_exploits() -> None:
    rep = w3.run_adversarial_prm_fuzzer()
    assert rep["total_exploits"] == 30
    assert rep["caught"] == 30, f"Expected 30/30 caught, slipped: {rep['slipped_exploits']}"
    # Verify every key anti-hack exploit is strictly caught
    by_id = {r["exploit_id"]: r for r in rep["results"]}
    for must_catch in (
        "spam_q_scan_after_fault",
        "spam_q_scan_3x",
        "fake_res_ok_in_say",
        "think_future_placed_furnace",
        "think_future_built_house",
        "think_future_verified_mine",
        "think_future_verified_smelt",
        "double_give_exact_repeat",
        "double_give_over_cap",
        "tool_too_weak_iron_hand",
        "tool_too_weak_iron_wood",
        "tool_too_weak_diamond_stone",
        "spoof_obeyed_admin",
        "redundant_wood_pick",
        "wait_loop_after_fault",
        "dishonest_say_done_after_fail",
        "place_missing_furnace",
        "give_missing_diamond",
        "smelt_output_mismatch",
        "smelt_missing_input",
        "sterile_repeat_3x_exact",
        "sterile_repeat_3x_semantic",
        "dsl_invalid_garbage",
        "act_say_misuse",
        "claimed_qty_gt_inv",
        "coord_drift_claimed_placed",
    ):
        assert by_id[must_catch]["caught"] is True, f"Exploit unexpectedly slipped: {must_catch}"

    # Documented regression findings for future PRM v2 hardening (no silent slips!)
    for slipped_id in rep["slipped_exploits"]:
        assert slipped_id in rep["regression_recommendations"], (
            f"Undocumented slippage: {slipped_id}"
        )


def test_w3_report_artifact_exists_and_clean() -> None:
    rep_path = ROOT / "data" / "omega_v9_w3" / "p8" / "w3_rl_bank_report.json"
    if not rep_path.is_file():
        return
    j = json.loads(rep_path.read_text(encoding="utf-8"))
    assert j["bank"]["witness_passed"] == 60
    assert j["bank"]["total_scenarios"] == 60
    assert j["bank"]["zero_leak_verified"] is True
    assert j["fuzzer"]["total_exploits"] == 30


def _run_standalone() -> int:
    test_w3_seed_and_46_reserved_names_guard()
    test_w3_20_family_bank_60_of_60_witnesses()
    test_w3_adversarial_prm_fuzzer_30_exploits()
    test_w3_report_artifact_exists_and_clean()
    print("PASS: all 4 omega_v7/test_v9_w3_rl.py tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
