"""Unit tests & 100% witness gate for M2X OMEGA BENCH v4 (`870000..879999`).

Run:
    sim/.venv/Scripts/python.exe -B bench_omega_v4/test_bench_v4.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench_omega_v4 import OMEGA_V4_PLAYERS, OMEGA_V4_SEED_MAX, OMEGA_V4_SEED_MIN, V4_FAMILIES  # noqa: E402
from bench_omega_v4.run_omega_v4_sim import run_suite  # noqa: E402
from bench_omega_v4.scenarios_v4 import build_v4_scenarios, verify_v4_namespace_disjoint  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
)


class TestBenchOmegaV4(unittest.TestCase):
    def test_decontamination_registry_registered(self) -> None:
        self.assertIn((OMEGA_V4_SEED_MIN, OMEGA_V4_SEED_MAX), RESERVED_SEED_RANGES)
        self.assertGreaterEqual(len(RESERVED_PLAYER_NAMES), 46)
        for nm in OMEGA_V4_PLAYERS:
            self.assertIn(nm, RESERVED_PLAYER_NAMES)
            self.assertNotIn(nm, SAFE_TRAIN_PLAYERS)
        verify_v4_namespace_disjoint()

    def test_80_scenarios_balanced_and_disjoint(self) -> None:
        scs = build_v4_scenarios()
        self.assertEqual(len(scs), 80)
        fams = {f: sum(1 for s in scs if s.family == f) for f in V4_FAMILIES}
        self.assertEqual(fams, {f: 8 for f in V4_FAMILIES})

    def test_decontamination_index_auto_indexes_v4(self) -> None:
        idx = DecontaminationIndex(root=ROOT)
        sources = idx.summary()["indexed_sources"]
        self.assertTrue(any("bench_omega_v4" in s for s in sources), sources)
        bad = idx.check_record({"id": "leak_v4", "seed": 870001, "text": "<chat Adrien> test\n<eot>"})
        self.assertFalse(bad["ok"])
        self.assertTrue(any("reserved_seed" in r for r in bad["reasons"]))
        self.assertTrue(any("reserved_player" in r for r in bad["reasons"]))

    def test_witness_100_percent(self) -> None:
        rep = run_suite(witness=True)
        print(json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=2, ensure_ascii=False))
        self.assertEqual(rep["passed"], 80, f"Witness failures: {rep['failures']}")
        self.assertEqual(rep["pass_rate_pct"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
