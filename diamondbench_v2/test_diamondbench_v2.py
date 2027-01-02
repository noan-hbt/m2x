"""Offline test suite for DiamondBench v2: schema, zero-leak, and 144/144 real-Rust witnesses.

Run from repository root:
    sim/.venv/Scripts/python.exe -B -m unittest diamondbench_v2/test_diamondbench_v2.py -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diamondbench_v1.engine import witness_policy  # noqa: E402
from diamondbench_v2 import BENCH_VERSION  # noqa: E402
from diamondbench_v2.run_diamondbench_v2 import (  # noqa: E402
    build_report, build_v2_scenarios, run_model, write_reports,
)
from diamondbench_v2.scenarios_endgame import (  # noqa: E402
    V2_ENDGAME_AXES, V2_PLAYERS, V2_SEED_MAX, V2_SEED_MIN, build_endgame_scenarios,
)
from lumen import decontam_69  # noqa: E402

SCENARIOS_ALL = build_v2_scenarios("all")
SCENARIOS_END = build_endgame_scenarios()


class DiamondBenchV2Tests(unittest.TestCase):
    def test_counts_and_axes(self):
        self.assertEqual(BENCH_VERSION, "M2X_DIAMONDBENCH_v2")
        self.assertEqual(len(SCENARIOS_END), 24)
        self.assertEqual(len(SCENARIOS_ALL), 144)
        self.assertEqual(len({s.id for s in SCENARIOS_ALL}), 144)
        for axis in V2_ENDGAME_AXES:
            mine = [s for s in SCENARIOS_END if s.axis == axis]
            self.assertEqual(len(mine), 4, axis)
            self.assertEqual({s.tier for s in mine}, {"L1", "L2", "L3", "L4"}, axis)

    def test_zero_leak_seeds_and_players(self):
        safe_lower = {decontam_69.normalize_text(n, fold_accents=True) for n in decontam_69.SAFE_TRAIN_PLAYERS}
        for name in V2_PLAYERS:
            self.assertNotIn(name.lower(), safe_lower)
        all_forbidden = list(decontam_69.RESERVED_SEED_RANGES_ALL) + list(decontam_69.SAFE_TRAIN_SEED_SHARDS)
        for lo, hi in all_forbidden:
            self.assertTrue(hi < V2_SEED_MIN or lo > V2_SEED_MAX, f"overlap with {(lo, hi)}")
        for sc in SCENARIOS_END:
            self.assertTrue(V2_SEED_MIN <= sc.seed <= V2_SEED_MAX, sc.id)

    def test_all_144_witnesses_pass_and_use_v2_header(self):
        eps = run_model(SCENARIOS_ALL, lambda rep: witness_policy, reps=1, workers=4)
        self.assertEqual(len(eps), 144)
        failures = [(e["scenario_id"], e["reason"]) for e in eps if not e["strict_ok"]]
        self.assertEqual(failures, [], f"Witness failures: {failures}")
        for e in eps:
            stream_txt = "\n".join(e["stream"])
            self.assertIn("<world>\nmode=", stream_txt, e["scenario_id"])
            self.assertIn("mc=1.21.11", stream_txt, e["scenario_id"])
            self.assertNotIn("session serveur (", stream_txt, e["scenario_id"])
        with tempfile.TemporaryDirectory() as td:
            rep = build_report({"witness": eps}, SCENARIOS_ALL, {"suite": "all", "reps": 1})
            out_j = Path(td) / "v2.json"
            out_m = Path(td) / "v2.md"
            out_h = Path(td) / "v2.html"
            write_reports(rep, out_json=out_j, out_md=out_m, out_html=out_h)
            loaded = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertEqual(loaded["models"]["witness"]["summary"]["core_120"]["strict_rate"], 1.0)
            self.assertEqual(loaded["models"]["witness"]["summary"]["endgame_24"]["strict_rate"], 1.0)
            self.assertTrue(out_m.is_file() and out_h.is_file())


if __name__ == "__main__":
    unittest.main()
