"""M2X OMEGA v9.2 — Pillar 8 Test Suite (120/120 Rust RL Bank + HardenedPRM_v92 30/30).

Runs cleanly under `sim/.venv/Scripts/python.exe omega_v7/test_v9_2_rl.py`
and under `pytest`. Seeds STRICTLY inside `740000..749999`.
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

from omega_v7 import v9_2_rl_curriculum_bank as v92  # noqa: E402
from omega_v7.decontamination import RESERVED_PLAYER_NAMES, find_reserved_player_names, find_reserved_seeds_in_text  # noqa: E402


def test_v92_seed_band_and_46_reserved_names() -> None:
    assert len(RESERVED_PLAYER_NAMES) == 58
    v92.assert_v92_rl_seed(740000, player="Noan", text="<obs>\n</obs>")
    v92.assert_v92_rl_seed(749999, player="Zoe", text="<obs>\n</obs>")
    for bad in (739999, 750000, 759999, 700400, 660000, 850000, 860000, 870000, 900000):
        with pytest.raises(ValueError):
            v92.assert_v92_rl_seed(bad)
    for rname in RESERVED_PLAYER_NAMES:
        with pytest.raises(ValueError):
            v92.assert_v92_rl_seed(740010, player=rname)
        with pytest.raises(ValueError):
            v92.assert_v92_rl_seed(740010, text=f"<chat {rname}> hello")


def test_hardened_prm_v92_catches_30_of_30_exploits() -> None:
    fz = v92.run_hardened_prm_fuzzer_check()
    assert fz["total_exploits"] == 30
    assert fz["caught"] == 30, f"Slipped exploits: {fz['slipped_exploits']}"
    assert fz["caught_rate"] == 1.0
    assert fz["slipped_exploits"] == []


def test_v92_120_scenarios_rust_witness_and_zero_leak() -> None:
    records, rep = v92.build_v92_bank(
        per_family=12,
        seed_base=740000,
        use_deepseek=False,
        out_dir=ROOT / "data" / "omega_v9_2" / "p8",
    )
    assert rep["total_families"] == 10
    assert rep["total_scenarios"] == 120
    assert rep["witness_passed"] == 120, f"Failed witnesses: {rep['failed_witnesses'][:5]}"
    assert rep["witness_pass_rate"] == 1.0
    assert rep["witness_prm_crits"] == 0, f"Unexpected PRM crits on clean witnesses: {rep['witness_prm_crits']}"
    assert rep["seed_range_used"] == [740000, 740119]
    assert rep["reserved_names_checked"] == 58
    assert rep["zero_leak_verified"] is True
    assert len(records) == 120

    for rec in records:
        v92.assert_v92_rl_seed(rec["seed"], player=rec["player"], text=rec["prompt"])
        for t in rec["witness_turns"]:
            assert not find_reserved_player_names(t)
            assert not find_reserved_seeds_in_text(t)


def test_v92_artifacts_and_phrasings_clean() -> None:
    base = ROOT / "data" / "omega_v9_2" / "p8"
    phr_p = base / "deepseek_phrasings.json"
    rep_p = base / "p8_v92_report.json"
    if phr_p.is_file():
        phr_obj = json.loads(phr_p.read_text(encoding="utf-8"))
        for fam in v92.TARGET_FAMILIES:
            items = phr_obj["phrasings"].get(fam) or []
            assert len(items) == 12, f"{fam} expected 12 phrasings, got {len(items)}"
            for s in items:
                assert not find_reserved_player_names(s), f"Leak in {fam}: {s}"
                assert not find_reserved_seeds_in_text(s), f"Seed leak in {fam}: {s}"
    if rep_p.is_file():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        assert rep["witness_passed"] == 120
        assert rep["seed_range_used"] == [740000, 740119]


def _run_standalone() -> int:
    test_v92_seed_band_and_46_reserved_names()
    test_hardened_prm_v92_catches_30_of_30_exploits()
    test_v92_120_scenarios_rust_witness_and_zero_leak()
    test_v92_artifacts_and_phrasings_clean()
    print("PASS: all 4 omega_v7/test_v9_2_rl.py tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
