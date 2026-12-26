"""CPU Unit & Artifact Tests for M2X OMEGA v9.3 Pillar 7 Meta-ORPO Pool."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.build_v9_3_p7_meta_orpo import rebalance_per_source_strict  # noqa: E402


class TestRebalanceStrict(unittest.TestCase):
    def test_trims_skewed_source_into_band_and_purges_extreme(self) -> None:
        rows = []
        # Skewed 80/20 source -> should trim to inside [0.45, 0.55]
        for i in range(80):
            rows.append({"source": "skewed", "chosen": "a" * 30 + str(i), "rejected": "b" * 20 + str(i)})
        for i in range(20):
            rows.append({"source": "skewed", "chosen": "a" * 20 + str(i), "rejected": "b" * 30 + str(i)})
        # Impossible 100/0 source -> should be purged
        for i in range(50):
            rows.append({"source": "extreme", "chosen": "a" * 30 + str(i), "rejected": "b" * 20 + str(i)})

        kept, stats, purged = rebalance_per_source_strict(rows, lo=0.45, hi=0.55, min_keep=40)
        self.assertIn("extreme", purged)
        self.assertIn("skewed", stats)
        self.assertTrue(0.45 <= stats["skewed"]["c_longer_frac"] <= 0.55)
        self.assertEqual(len(kept), stats["skewed"]["after_count"])


class TestV93ArtifactsWhenPresent(unittest.TestCase):
    def test_meta_orpo_v93_artifacts(self) -> None:
        p7_dir = ROOT / "data" / "omega_v9_3" / "p7"
        rp = p7_dir / "meta_orpo_v93_report.json"
        if not rp.is_file():
            self.skipTest("meta_orpo_v93_report.json not generated yet")
        rep = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(rep["decontam_leaks"], 0)
        self.assertEqual(rep["js_twins_chosen_errors"], 0)
        self.assertEqual(rep["groundedness_twins_chosen_critical"], 0)
        self.assertGreaterEqual(rep["reserved_player_names_count"], 46)

        tw = rep["twins_audit"]
        self.assertEqual(tw["count"], 1000)
        self.assertEqual(tw["c_longer_frac"], 0.5)
        self.assertLessEqual(tw["mean_abs_delta_chars"], 2.5)
        self.assertEqual(tw["tag_parity"]["think"], 1.0)
        # Mathematically zero surface signal across swapped counterfactual twins!
        self.assertLessEqual(abs(tw["surface_shortcut_classifier"]["cv_logreg_acc"] - 0.5), 0.08)

        af = rep["after_audit"]
        self.assertTrue(0.45 <= af["c_longer_frac"] <= 0.55)
        self.assertEqual(af["prompt_duplication"]["exact_dup_pairs"], 0)
        self.assertEqual(af["tag_parity"]["think"], 1.0)
        for src, sm in af["by_source"].items():
            self.assertTrue(0.45 <= sm["c_longer_frac"] <= 0.55, f"{src} out of [0.45, 0.55]: {sm}")

        pool_path = p7_dir / "meta_orpo_v93_pool.jsonl"
        self.assertTrue(pool_path.is_file())
        cnt = 0
        tw_cnt = 0
        with pool_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                cnt += 1
                row = json.loads(line)
                if row.get("source") == "omega_v9_3_cf_twins":
                    tw_cnt += 1
                    self.assertTrue(1620000 <= int(row["seed"]) <= 1639999)
        self.assertEqual(cnt, af["count"])
        self.assertEqual(tw_cnt, 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
