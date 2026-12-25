"""CPU Tests for M2X OMEGA v9 Wave 3 Pillar 7 (Shortcut Red-Teamer + Adv Zero-Shortcut DPO/KTO)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.audit_v9_w3_dpo_shortcuts import audit_dpo_shortcuts  # noqa: E402


class TestShortcutAuditor(unittest.TestCase):
    def test_detects_obvious_length_and_think_shortcut(self) -> None:
        bad = [
            {
                "source": "bad",
                "prompt": f"p{i}",
                "chosen": f"<think> very detailed reasoning here with comma, and colon: ok\n<act> a\n<eot>",
                "rejected": "<act> b\n<eot>",
            }
            for i in range(60)
        ]
        rep = audit_dpo_shortcuts(bad)
        self.assertEqual(rep["c_longer_frac"], 1.0)
        self.assertEqual(rep["tag_parity"]["think"], 0.0)
        self.assertGreaterEqual(rep["surface_shortcut_classifier"]["cv_logreg_acc"], 0.95)
        self.assertEqual(rep["prompt_duplication"]["exact_dup_pairs"], 0)

    def test_balanced_identical_surface_near_random(self) -> None:
        good = [
            {
                "source": "good",
                "prompt": f"p{i}",
                "chosen": "<think> checking state now before acting\n<act> mine oak_log\n<eot>",
                "rejected": "<think> guessing state now before acting\n<act> mine bad_log\n<eot>",
            }
            for i in range(60)
        ]
        rep = audit_dpo_shortcuts(good)
        self.assertEqual(rep["tag_parity"]["think"], 1.0)
        self.assertEqual(rep["mean_abs_delta_chars"], 0.0)
        self.assertLessEqual(abs(rep["surface_shortcut_classifier"]["cv_logreg_acc"] - 0.5), 0.15)


class TestW3ArtifactsWhenPresent(unittest.TestCase):
    def test_w12_shortcut_audit_present(self) -> None:
        p = ROOT / "data" / "omega_v9_w3" / "p7" / "w12_shortcut_audit.json"
        if not p.is_file():
            self.skipTest("w12_shortcut_audit.json not present yet")
        rep = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(rep["count"], 20841)
        self.assertEqual(rep["tag_parity"]["think"], 1.0)
        self.assertIn("cv_logreg_acc", rep["surface_shortcut_classifier"])

    def test_w3_adv_and_kto_artifacts(self) -> None:
        p7_dir = ROOT / "data" / "omega_v9_w3" / "p7"
        rp = p7_dir / "p7_w3_report.json"
        if not rp.is_file():
            self.skipTest("p7_w3_report.json not generated yet")
        rep = json.loads(rp.read_text(encoding="utf-8"))
        self.assertEqual(rep["decontam_leaks"], 0)
        self.assertEqual(rep["js_chosen_errors"], 0)
        self.assertEqual(rep["groundedness_chosen_critical"], 0)
        self.assertGreaterEqual(rep["reserved_player_names_count"], 46)

        aud = rep["adv_zero_shortcut_dpo_audit"]
        self.assertEqual(aud["count"], 1400)
        self.assertTrue(0.47 <= aud["c_longer_frac"] <= 0.53)
        self.assertLessEqual(aud["mean_abs_delta_chars"], 3.0)
        self.assertEqual(aud["tag_parity"]["think"], 1.0)

        dpo_rows = [json.loads(l) for l in (p7_dir / "adv_zero_shortcut_dpo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        kto_rows = [json.loads(l) for l in (p7_dir / "kto_w3_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(dpo_rows), 1400)
        self.assertEqual(len(kto_rows), 600)
        self.assertEqual(sum(1 for r in kto_rows if r["is_desirable"]), 300)
        self.assertEqual(sum(1 for r in kto_rows if not r["is_desirable"]), 300)
        self.assertEqual(len({r["prompt"] for r in kto_rows}), 600)
        for row in dpo_rows:
            self.assertTrue(1370000 <= int(row["seed"]) <= 1389999)
            self.assertTrue("<think>" in row["chosen"] and "<think>" in row["rejected"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
