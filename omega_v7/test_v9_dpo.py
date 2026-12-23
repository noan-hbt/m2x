"""CPU Unit Tests for M2X OMEGA v9 Pillar 7 (`v9_dpo_ops.py` & P7 audit outputs).

Works with or without PyTorch installed (`sim/.venv/Scripts/python.exe` has no torch).
When `torch` is installed, also verifies exact PyTorch tensor parity & gradient flow.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path
from typing import Any, Dict, List

import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.v9_dpo_ops import (  # noqa: E402
    PrefEarlyStopMonitor,
    audit_pair_hygiene,
    balance_c_longer_pairs,
    compute_dpo_sample_weight,
    compute_dpo_sample_weights_batch,
    compute_pref_loss_v9,
    compute_pair_group_stats,
    has_think_block,
    pair_len_ratio_diff,
    pure_pref_loss_v9,
    torch,
)


class TestV9PrefLosses(unittest.TestCase):
    def test_dpo_matches_closed_form(self) -> None:
        r = pure_pref_loss_v9(-10.0, -14.0, -11.0, -13.0, 10, 10, mode="dpo", beta=0.10, len_norm_alpha=0.0)
        # diff = (-10 - -11) - (-14 - -13) = 1 - (-1) = 2.0; margin = 0.2
        expected_margin = 0.2
        expected_loss = math.log1p(math.exp(-expected_margin))
        self.assertAlmostEqual(r["margin"], expected_margin, places=7)
        self.assertAlmostEqual(r["loss"], expected_loss, places=7)
        self.assertEqual(r["pref_acc"], 1.0)
        self.assertEqual(r["nll_term"], 0.0)

    def test_rpo_length_norm_and_nll_anchor(self) -> None:
        # Double chosen length with identical per-token deltas -> margin MUST stay invariant!
        r1 = pure_pref_loss_v9(-10.0, -14.0, -12.0, -13.0, 10, 10, mode="rpo", beta=0.10, len_norm_alpha=1.0, nll_alpha=0.5)
        r2 = pure_pref_loss_v9(-20.0, -14.0, -24.0, -13.0, 20, 10, mode="rpo", beta=0.10, len_norm_alpha=1.0, nll_alpha=0.5)
        self.assertAlmostEqual(r1["margin"], r2["margin"], places=7)
        self.assertAlmostEqual(r1["pref_loss"], r2["pref_loss"], places=7)
        self.assertAlmostEqual(r1["nll_loss"], r2["nll_loss"], places=7)
        self.assertAlmostEqual(r1["loss"], r1["pref_loss"] + 0.5 * 1.0, places=7)
        self.assertAlmostEqual(r1["abs_kl_est"], 0.5 * (0.2**2 + (-0.1) ** 2), places=7)

    def test_ipo_bounded_quadratic_prevents_saturation(self) -> None:
        # Target = 1 / (2*0.10) = 5.0
        at_opt = pure_pref_loss_v9(-10.0, -20.0, -15.0, -20.0, 1, 1, mode="ipo", beta=0.10, len_norm_alpha=1.0)
        overshot = pure_pref_loss_v9(-10.0, -30.0, -20.0, -20.0, 1, 1, mode="ipo", beta=0.10, len_norm_alpha=1.0)
        self.assertAlmostEqual(at_opt["pref_loss"], 0.0, places=7)
        # dc = +10, dr = -10 -> diff = 20 > target = 5 -> (20 - 5)^2 = 225.0 (IPO penalizes over-separation!)
        self.assertAlmostEqual(overshot["pref_loss"], 225.0, places=7)
        self.assertGreater(overshot["loss"], at_opt["loss"])

    def test_simpo_configurable_beta_gamma(self) -> None:
        r = pure_pref_loss_v9(-10.0, -15.0, 0.0, 0.0, 10, 10, mode="simpo", simpo_beta=2.5, simpo_gamma=0.75)
        # c_mean=-1.0, r_mean=-1.5 -> margin = 2.5*0.5 - 0.75 = 0.5
        self.assertAlmostEqual(r["margin"], 0.5, places=7)
        self.assertAlmostEqual(r["loss"], math.log1p(math.exp(-0.5)), places=7)
        self.assertEqual(r["abs_kl_est"], 0.0)
        self.assertEqual(r["pref_acc"], 1.0)

    def test_cdpo_label_smoothing(self) -> None:
        dpo = pure_pref_loss_v9(-5.0, -30.0, -10.0, -10.0, 1, 1, mode="dpo", beta=0.10, len_norm_alpha=1.0)
        cdpo = pure_pref_loss_v9(-5.0, -30.0, -10.0, -10.0, 1, 1, mode="cdpo", beta=0.10, len_norm_alpha=1.0, label_smoothing=0.1)
        # With large positive margin=2.5, smoothed cDPO loss MUST stay bounded above pure DPO loss
        self.assertGreater(cdpo["loss"], dpo["loss"])
        exp = 0.9 * math.log1p(math.exp(-2.5)) + 0.1 * (2.5 + math.log1p(math.exp(-2.5)))
        self.assertAlmostEqual(cdpo["loss"], exp, places=7)

    def test_batch_python_and_optional_torch_parity(self) -> None:
        c = [-10.0, -22.0, -8.0]
        r = [-14.0, -20.0, -12.0]
        rc = [-11.0, -21.0, -10.0]
        rr = [-13.0, -21.0, -10.0]
        nc = [10.0, 20.0, 16.0]
        nr = [10.0, 15.0, 12.0]
        ws = [0.5, 1.5, 1.0]
        for mode in ("dpo", "rpo", "ipo", "simpo", "cdpo"):
            py_vec, py_m = compute_pref_loss_v9(c, r, rc, rr, nc, nr, mode=mode, beta=0.12, sample_weights=ws)
            self.assertEqual(len(py_vec), 3)
            self.assertAlmostEqual(sum(py_vec) / 3.0, py_m["loss"], places=7)
            if torch is not None:
                tc = torch.tensor(c, requires_grad=True)
                tr = torch.tensor(r, requires_grad=True)
                t_vec, t_m = compute_pref_loss_v9(
                    tc, tr,
                    torch.tensor(rc), torch.tensor(rr),
                    torch.tensor(nc), torch.tensor(nr),
                    mode=mode, beta=0.12,
                    sample_weights=torch.tensor(ws),
                )
                for a, b in zip(py_vec, t_vec.detach().tolist()):
                    self.assertAlmostEqual(a, b, places=5)
                self.assertAlmostEqual(py_m["margin"], t_m["margin"], places=5)
                t_vec.mean().backward()
                self.assertTrue(tc.grad is not None and torch.isfinite(tc.grad).all().item())

    def test_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            pure_pref_loss_v9(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, mode="bogus")


class TestSampleWeightsAndMonitor(unittest.TestCase):
    def test_sample_weights_monotonic_and_clamped(self) -> None:
        w_hard = compute_dpo_sample_weight(-3.0)
        w_mid = compute_dpo_sample_weight(0.5)
        w_easy = compute_dpo_sample_weight(3.0)
        w_sat = compute_dpo_sample_weight(20.0)
        self.assertGreater(w_hard, w_mid)
        self.assertAlmostEqual(w_mid, 1.0, places=6)
        self.assertGreater(w_mid, w_easy)
        self.assertEqual(w_sat, 0.2)
        self.assertLessEqual(compute_dpo_sample_weight(-20.0), 2.0)
        batch = compute_dpo_sample_weights_batch([-2.0, 0.5, 5.0])
        self.assertEqual(len(batch), 3)
        self.assertTrue(batch[0] > batch[1] > batch[2])

    def test_monitor_stops_on_val_acc_and_respects_kl_for_best(self) -> None:
        m = PrefEarlyStopMonitor(stop_val_acc=0.88, stop_train_acc=0.90, stop_kl=0.06, max_steps=150)
        d1 = m.update(10, train_loss=0.65, train_pref_acc=0.62, abs_kl_est=0.01, val_loss=0.68, val_pref_acc=0.60, val_kl=0.01)
        self.assertTrue(d1["save_best"])
        self.assertFalse(d1["should_stop"])
        # Lower val loss BUT over KL budget -> must NOT overwrite best!
        d2 = m.update(20, train_loss=0.40, train_pref_acc=0.82, abs_kl_est=0.07, val_loss=0.35, val_pref_acc=0.85, val_kl=0.07)
        self.assertFalse(d2["save_best"])
        self.assertTrue(d2["should_stop"])
        self.assertEqual(d2["stop_reason"], "kl_budget_exceeded")
        self.assertEqual(m.best_step, 10)

        m2 = PrefEarlyStopMonitor(stop_val_acc=0.88, stop_train_acc=0.90, stop_kl=0.06, max_steps=150)
        d = m2.update(30, train_loss=0.30, train_pref_acc=0.84, abs_kl_est=0.03, val_loss=0.32, val_pref_acc=0.88, val_kl=0.03)
        self.assertTrue(d["should_stop"])
        self.assertEqual(d["stop_reason"], "val_pref_acc_cap")

        m3 = PrefEarlyStopMonitor(stop_val_acc=0.88, stop_train_acc=0.90, stop_kl=0.06, max_steps=150)
        d = m3.update(40, train_loss=0.25, train_pref_acc=0.91, abs_kl_est=0.02, val_loss=0.35, val_pref_acc=0.80, val_kl=0.02)
        self.assertTrue(d["should_stop"])
        self.assertEqual(d["stop_reason"], "train_pref_acc_cap")

        m4 = PrefEarlyStopMonitor(stop_val_acc=0.88, stop_train_acc=0.90, stop_kl=0.06, max_steps=50)
        d = m4.update(50, train_loss=0.45, train_pref_acc=0.78, abs_kl_est=0.02, val_loss=0.47, val_pref_acc=0.76, val_kl=0.02)
        self.assertTrue(d["should_stop"])
        self.assertEqual(d["stop_reason"], "max_steps_reached")
        self.assertEqual(m4.summary()["best_step"], 50)


class TestHygieneAndBalanceGates(unittest.TestCase):
    def test_audit_pair_hygiene(self) -> None:
        ok, err = audit_pair_hygiene(
            "<think> sac vide donc bois\n<act> chop n=2\n<eot>",
            "<think> jai deja ma pioche\n<act> mine stone\n<eot>",
        )
        self.assertTrue(ok)
        self.assertIsNone(err)

        ok, err = audit_pair_hygiene(
            "<think> sac vide donc bois\n<act> chop n=2\n<eot>",
            "<act> mine stone\n<eot>",
        )
        self.assertFalse(ok)
        self.assertEqual(err, "think_parity_mismatch")

        ok, err = audit_pair_hygiene(
            "<think> " + "a" * 160 + "\n<act> x\n<eot>",
            "<think> short\n<act> x\n<eot>",
            max_len_ratio_diff=0.35,
        )
        self.assertFalse(ok)
        self.assertEqual(err, "length_ratio_exceeded")

    def test_balance_c_longer_pairs(self) -> None:
        pairs: List[Dict[str, Any]] = []
        for i in range(100):
            pairs.append({"chosen": "<think> longer text here " + str(i), "rejected": "<think> short " + str(i)})
        for i in range(25):
            pairs.append({"chosen": "<think> short " + str(i), "rejected": "<think> longer text here " + str(i)})
        bal = balance_c_longer_pairs(pairs, target_tol=0.12, seed=7)
        st = compute_pair_group_stats(bal)
        self.assertLessEqual(abs(st["c_longer_frac"] - 0.5), 0.12)
        self.assertGreater(st["count"], 40)

    def test_p7_artifacts_when_present(self) -> None:
        p7_dir = ROOT / "data" / "omega_v9" / "p7"
        if not p7_dir.exists():
            self.skipTest("p7 artifacts not generated yet")
        rep = json.loads((p7_dir / "p7_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["audited_balanced"]["decontam_leaks"], 0)
        self.assertEqual(rep["hard_neg_matched"]["decontam_leaks"], 0)
        aud_path = p7_dir / "audited_balanced_dpo.jsonl"
        hn_path = p7_dir / "hard_neg_matched_dpo.jsonl"
        self.assertTrue(aud_path.is_file() and hn_path.is_file())

        aud = [json.loads(l) for l in aud_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        hn = [json.loads(l) for l in hn_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreater(len(aud), 1000)
        self.assertGreaterEqual(len(hn), 1000)

        for row in aud:
            self.assertEqual(has_think_block(row["chosen"]), has_think_block(row["rejected"]))
            self.assertLessEqual(pair_len_ratio_diff(row["chosen"], row["rejected"]), 0.35 + 1e-9)
        for fam, st in rep["audited_balanced"]["after_by_family"].items():
            self.assertLessEqual(abs(st["c_longer_frac"] - 0.5), 0.12 + 1e-9, f"family {fam} imbalanced: {st}")
        for row in hn:
            self.assertTrue(has_think_block(row["chosen"]) and has_think_block(row["rejected"]))
            self.assertLessEqual(pair_len_ratio_diff(row["chosen"], row["rejected"]), 0.35 + 1e-9)
            self.assertTrue(1120000 <= int(row["seed"]) <= 1139999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
