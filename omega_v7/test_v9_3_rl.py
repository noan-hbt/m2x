"""M2X OMEGA v9.3 Colab Ultra — Pillar 8 Test Suite (200/200 Counterfactual RL Bank).

Runs cleanly under `sim/.venv/Scripts/python.exe omega_v7/test_v9_3_rl.py`
and under `pytest`. RL seeds STRICTLY inside `742000..749999`.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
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

from omega_v7 import v9_3_rl_bank_200 as v93  # noqa: E402
from omega_v7.decontamination import RESERVED_PLAYER_NAMES, find_reserved_player_names, find_reserved_seeds_in_text  # noqa: E402


def test_v93_seed_band_and_46_reserved_names() -> None:
    assert len(RESERVED_PLAYER_NAMES) == 58
    v93.assert_v93_rl_seed(742000, player="Noan", text="<obs>\n</obs>")
    v93.assert_v93_rl_seed(749999, player="Hugo", text="<obs>\n</obs>")
    for bad in (741999, 750000, 759999, 740000, 700400, 660000, 850000, 860000, 870000, 900000):
        with pytest.raises(ValueError):
            v93.assert_v93_rl_seed(bad)
    for rname in RESERVED_PLAYER_NAMES:
        with pytest.raises(ValueError):
            v93.assert_v93_rl_seed(742010, player=rname)
        with pytest.raises(ValueError):
            v93.assert_v93_rl_seed(742010, text=f"<chat {rname}> hello")


def test_v93_exact_quotas_and_200_counterfactual_witnesses() -> None:
    expected_quotas = {
        "F04_forest_build": 32,
        "F03_tool_economics": 24,
        "F05_loop_repair": 24,
        "F13_executor_friction": 24,
        "F01_death_memory": 20,
        "F09_multiplayer_coop": 20,
        "F07_tactical_combat": 16,
        "F02_night_pressure": 14,
        "F08_long_horizon_compact": 14,
        "F12_compound_extreme": 12,
    }
    assert dict(v93.FAMILY_QUOTAS) == expected_quotas

    records, rep = v93.build_v93_bank_200(
        seed_base=742000,
        use_deepseek=False,
        out_dir=ROOT / "data" / "omega_v9_3" / "p8",
    )
    assert rep["total_scenarios"] == 200
    assert rep["counterfactual_pairs"] == 100
    assert rep["witness_passed"] == 200, f"Failed witnesses: {rep['failed_witnesses'][:5]}"
    assert rep["witness_pass_rate"] == 1.0
    assert rep["witness_prm_crits"] == 0, f"Unexpected PRM crits: {rep['witness_prm_crits']}"
    assert rep["seed_range_used"] == [742000, 742199]
    assert rep["reserved_names_checked"] == 58
    assert rep["zero_leak_verified"] is True
    assert rep["hardened_prm_fuzzer"]["caught"] == 30
    assert rep["hardened_prm_fuzzer"]["total_exploits"] == 30

    fam_counts = Counter(r["family"] for r in records)
    assert dict(fam_counts) == expected_quotas

    clusters = {}
    for r in records:
        v93.assert_v93_rl_seed(r["seed"], player=r["player"], text=r["prompt"])
        for t in r["witness_turns"]:
            assert not find_reserved_player_names(t)
            assert not find_reserved_seeds_in_text(t)
        clusters.setdefault(r["cluster_id"], {})[r["cf_variant"]] = r
    assert len(clusters) == 100
    for cid, pair in clusters.items():
        assert set(pair.keys()) == {"A", "B"}, f"Incomplete counterfactual pair {cid}"
        assert pair["A"]["prompt"] != pair["B"]["prompt"]


def test_v93_artifacts_clean() -> None:
    base = ROOT / "data" / "omega_v9_3" / "p8"
    sc_p = base / "v93_rl_scenarios_200.jsonl"
    rep_p = base / "p8_v93_report.json"
    if sc_p.is_file():
        lines = [json.loads(ln) for ln in sc_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 200
    if rep_p.is_file():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        assert rep["witness_passed"] == 200
        assert rep["witness_prm_crits"] == 0
        assert rep["seed_range_used"] == [742000, 742199]


def _run_standalone() -> int:
    test_v93_seed_band_and_46_reserved_names()
    test_v93_exact_quotas_and_200_counterfactual_witnesses()
    test_v93_artifacts_clean()
    print("PASS: all 3 omega_v7/test_v9_3_rl.py tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
