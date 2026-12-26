"""Unit tests for `omega_v7/v9_3_pretrain_gate.py`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.v9_3_pretrain_gate import (  # noqa: E402
    build_decontam_index,
    check_decontamination,
    check_dpo_shortcuts,
    check_dsl_coverage,
    check_family_floors,
    collect_score_progression,
)


class TestV93PretrainGate(unittest.TestCase):
    def test_decontam_blocks_reserved_name_and_auto_discovers_v5(self) -> None:
        res_bad = check_decontamination(
            sft_rows=[{"id": "leak1", "seed": 120001, "text": "<chat Adrien> salut\n<eot>"}],
            dpo_rows=[],
            rl_rows=[],
            imatrix_path=None,
        )
        self.assertFalse(res_bad["ok"])
        self.assertGreater(res_bad["total_leaks"], 0)
        self.assertEqual(res_bad["reserved_player_names_count"], 58)

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            v5_dir = fake_root / "bench_omega_v5"
            v5_dir.mkdir(parents=True)
            (v5_dir / "scenarios_v5.py").write_text('MSG = "<chat Noan> unique holdout v5 probe order zebra"\n', encoding="utf-8")
            idx, has_v5 = build_decontam_index(root=fake_root)
            self.assertTrue(has_v5)
            self.assertTrue(any("bench_omega_v5" in s for s in idx.summary()["indexed_sources"]))

    def test_family_floors_detect_starvation_and_pass_balanced(self) -> None:
        bad = check_family_floors([{"family": "F04", "source": "new"} for _ in range(10)])
        self.assertFalse(bad["ok"])
        self.assertTrue(any("F07" in v for v in bad["violations"]))
        self.assertTrue(any("replay" in v for v in bad["violations"]))

        rows = []
        counts = {"F07": 12, "F11": 10, "F12": 10, "F13": 14, "F04": 12, "F01": 10, "F08": 10, "F09": 10, "F05": 12}
        for fam, n in counts.items():
            for i in range(n):
                rows.append({"family": fam, "source": "curated_sft" if i % 2 == 0 else "v9_3_gen"})
        ok = check_family_floors(rows)
        self.assertTrue(ok["ok"], ok["violations"])
        self.assertGreaterEqual(ok["replay_share"], 0.30)

    def test_dpo_shortcut_checks(self) -> None:
        bad_rows = [
            {"prompt": "p1", "chosen": "<think> long chosen text here", "rejected": "short"},
            {"prompt": "p1", "chosen": "<think> long chosen text here", "rejected": "short"},
        ]
        bad = check_dpo_shortcuts(bad_rows)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["exact_duplicates"], 1)
        self.assertEqual(bad["c_longer_frac"], 1.0)
        self.assertEqual(bad["think_parity_gap"], 1.0)

        good_rows = [
            {"prompt": "p1", "chosen": "<think> ok\n<act> a", "rejected": "<think> longer bad\n<act> b"},
            {"prompt": "p2", "chosen": "<think> longer ok\n<act> c", "rejected": "<think> no\n<act> d"},
        ]
        good = check_dpo_shortcuts(good_rows)
        self.assertTrue(good["ok"], good["violations"])

    def test_dsl_coverage_check(self) -> None:
        rep = check_dsl_coverage([{"stream": ["<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s"]}])
        self.assertEqual(rep["total"], 93)
        self.assertGreaterEqual(rep["covered"], 1)
        self.assertFalse(rep["ok"])  # missing 92 others

    def test_score_progression_collector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prog = collect_score_progression(out_dir=Path(tmp))
            self.assertGreaterEqual(prog["models_count"], 5)
            self.assertIsNotNone(prog["best_S_sim_mean"])
            self.assertTrue((Path(tmp) / "score_progression.json").exists())
            self.assertTrue((Path(tmp) / "score_progression.md").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
