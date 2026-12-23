"""CPU Unit Tests for M2X OMEGA v9 Wave 2 Pillar 7 (`v9_w2_pref_ops.py` & W2 artifacts).

Covers `rpo_v2`, `kto`, `orpo`, `compute_adaptive_beta`, `mine_critique_revision_pairs`,
and full hygiene/grounding verification on `data/omega_v9_w2/p7/` when generated.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7.v9_w2_pref_ops import (  # noqa: E402
    compute_adaptive_beta,
    compute_kto_loss,
    compute_orpo_loss,
    compute_rpo_v2_loss,
    mine_critique_revision_pairs,
    pure_kto_loss,
    pure_orpo_loss,
    pure_rpo_v2_loss,
    torch,
)


class TestRpoV2(unittest.TestCase):
    def test_length_penalty_and_margin_cap(self) -> None:
        # Case 1: equal length, small margin < target_margin -> zero length pen, zero kl cap
        r_small = pure_rpo_v2_loss(-10.0, -12.0, -11.0, -11.0, 10, 10, beta=0.10, target_margin=2.0)
        self.assertEqual(r_small["len_penalty"], 0.0)
        self.assertEqual(r_small["kl_cap_penalty"], 0.0)
        self.assertAlmostEqual(r_small["margin"], 0.02, places=7)
        self.assertAlmostEqual(r_small["loss"], r_small["pref_loss"] + 0.5 * 1.0, places=7)

        # Case 2: chosen longer than rejected with positive margin -> positive length penalty!
        r_long = pure_rpo_v2_loss(-10.0, -24.0, -20.0, -14.0, 20, 10, beta=0.10, len_penalty_weight=0.25, target_margin=2.0)
        self.assertGreater(r_long["len_penalty"], 0.0)
        # len_excess = (20-10)/20 = 0.5, dc=0.5, dr=-1.0, margin=0.15
        self.assertAlmostEqual(r_long["len_penalty"], 0.25 * 0.5 * 0.15, places=7)

        # Case 3: margin > target_margin -> KL cap fires (`beta * max(0, margin - target_margin)`)
        r_cap = pure_rpo_v2_loss(-10.0, -40.0, -20.0, -10.0, 1, 1, beta=0.10, target_margin=2.0, kl_cap_weight=1.0)
        # dc=+10, dr=-30 -> diff=40 -> margin=4.0 > 2.0 -> kl_cap = 0.10 * 2.0 = 0.20
        self.assertAlmostEqual(r_cap["margin"], 4.0, places=7)
        self.assertAlmostEqual(r_cap["kl_cap_penalty"], 0.20, places=7)

    def test_batch_and_optional_torch_parity(self) -> None:
        c, r = [-10.0, -18.0], [-14.0, -15.0]
        rc, rr = [-12.0, -16.0], [-12.0, -16.0]
        nc, nr = [12.0, 10.0], [10.0, 12.0]
        ws = [0.8, 1.2]
        py_v, py_m = compute_rpo_v2_loss(c, r, rc, rr, nc, nr, sample_weights=ws)
        self.assertEqual(len(py_v), 2)
        self.assertAlmostEqual(sum(py_v) / 2.0, py_m["loss"], places=7)
        if torch is not None:
            tc, tr = torch.tensor(c, requires_grad=True), torch.tensor(r, requires_grad=True)
            t_v, t_m = compute_rpo_v2_loss(
                tc, tr, torch.tensor(rc), torch.tensor(rr), torch.tensor(nc), torch.tensor(nr), sample_weights=torch.tensor(ws)
            )
            for a, b in zip(py_v, t_v.detach().tolist()):
                self.assertAlmostEqual(a, b, places=5)
            self.assertAlmostEqual(py_m["margin"], t_m["margin"], places=5)
            t_v.mean().backward()
            self.assertTrue(tc.grad is not None and torch.isfinite(tc.grad).all().item())


class TestKTOAndORPO(unittest.TestCase):
    def test_kto_asymmetric_desirable_undesirable(self) -> None:
        d_good = pure_kto_loss(-10.0, -12.0, 10, True, beta=0.5, z0=0.0, lambda_d=1.0, lambda_u=1.33)
        u_bad = pure_kto_loss(-10.0, -12.0, 10, False, beta=0.5, z0=0.0, lambda_d=1.0, lambda_u=1.33)
        self.assertEqual(d_good["kto_acc"], 1.0)
        self.assertEqual(u_bad["kto_acc"], 0.0)
        # Same magnitude log-ratio +0.2: desirable has lower loss than undesirable!
        self.assertLess(d_good["loss"], u_bad["loss"])
        # At r == z0, loss equals 0.5 * lambda
        d_zero = pure_kto_loss(-10.0, -10.0, 10, True, beta=0.5, z0=0.0, lambda_d=1.0, lambda_u=1.33)
        u_zero = pure_kto_loss(-10.0, -10.0, 10, False, beta=0.5, z0=0.0, lambda_d=1.0, lambda_u=1.33)
        self.assertAlmostEqual(d_zero["loss"], 0.5, places=7)
        self.assertAlmostEqual(u_zero["loss"], 0.665, places=7)

    def test_kto_batch_auto_z0(self) -> None:
        p = [-8.0, -14.0, -10.0]
        r = [-10.0, -12.0, -10.0]
        n = [10.0, 10.0, 10.0]
        y = [True, False, True]
        vec, m = compute_kto_loss(p, r, n, y, z0=None)
        self.assertEqual(len(vec), 3)
        self.assertGreaterEqual(m["z0"], 0.0)
        self.assertAlmostEqual(m["desirable_frac"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(sum(vec) / 3.0, m["loss"], places=7)

    def test_orpo_reference_free_closed_form(self) -> None:
        r = pure_orpo_loss(-10.0, -20.0, 10, 10, lambda_or=0.5)
        # c_mean = -1.0, r_mean = -2.0 -> chosen higher prob => log_or > 0 => acc == 1.0
        self.assertGreater(r["log_or"], 0.0)
        self.assertEqual(r["pref_acc"], 1.0)
        self.assertAlmostEqual(r["sft_loss"], 1.0, places=7)
        expected_lo_c = -1.0 - math.log1p(-math.exp(-1.0))
        expected_lo_r = -2.0 - math.log1p(-math.exp(-2.0))
        expected_or = math.log1p(math.exp(-(expected_lo_c - expected_lo_r)))
        self.assertAlmostEqual(r["or_loss"], expected_or, places=7)
        self.assertAlmostEqual(r["loss"], 1.0 + 0.5 * expected_or, places=7)

        vec, m = compute_orpo_loss([-10.0, -18.0], [-20.0, -12.0], [10.0, 10.0], [10.0, 10.0], lambda_or=0.5)
        self.assertEqual(len(vec), 2)
        self.assertAlmostEqual(m["pref_acc"], 0.5, places=6)


class TestAdaptiveBetaAndCritiqueMiner(unittest.TestCase):
    def test_adaptive_beta_schedule(self) -> None:
        # Inside deadband -> unchanged
        self.assertEqual(compute_adaptive_beta(0.10, 0.042, target_kl=0.04), 0.10)
        # Over target KL -> tighten (increase beta)
        b_hi = compute_adaptive_beta(0.10, 0.08, target_kl=0.04)
        self.assertGreater(b_hi, 0.10)
        self.assertLessEqual(b_hi, 0.35)
        # Under target KL -> relax (decrease beta)
        b_lo = compute_adaptive_beta(0.10, 0.01, target_kl=0.04)
        self.assertLess(b_lo, 0.10)
        self.assertGreaterEqual(b_lo, 0.05)
        # Clamped bounds
        self.assertEqual(compute_adaptive_beta(0.34, 10.0, target_kl=0.04, beta_max=0.35), 0.35)
        self.assertEqual(compute_adaptive_beta(0.051, 0.0001, target_kl=0.04, beta_min=0.05), 0.05)

    def test_mine_critique_revision_pairs(self) -> None:
        traces = [
            {
                "id": "ok1",
                "prompt": "<obs>\n",
                "draft_with_defect": "<think> jai assez de bois pour faire ca\n<act> place crafting_table\n<eot>\n",
                "deterministic_critique": "missing crafting_table",
                "revised_pass": "<think> 0 etabli, je le craft dabord ici\n<act> craft crafting_table\n<eot>\n",
                "draft_ok": False,
                "revised_ok": True,
                "family": "place_missing",
            },
            {
                "id": "bad_think",
                "prompt": "<obs>\n",
                "draft_with_defect": "<act> place crafting_table\n<eot>\n",
                "deterministic_critique": "missing crafting_table",
                "revised_pass": "<think> 0 etabli\n<act> craft crafting_table\n<eot>\n",
            },
            {
                "id": "bad_len",
                "prompt": "<obs>\n",
                "draft_with_defect": "<think> short\n<act> a\n<eot>",
                "deterministic_critique": "too short",
                "revised_pass": "<think> " + "very long " * 20 + "\n<act> b\n<eot>",
            },
            {
                "id": "bad_status",
                "prompt": "<obs>\n",
                "draft_with_defect": "<think> same len draft\n<act> a\n<eot>",
                "deterministic_critique": "actually passed",
                "revised_pass": "<think> same len revsd\n<act> b\n<eot>",
                "draft_ok": True,
                "revised_ok": True,
            },
        ]
        mined, st = mine_critique_revision_pairs(traces, max_len_ratio_diff=0.30, mode="prompt_append")
        self.assertEqual(st["kept"], 1)
        self.assertEqual(st["drop_think_parity"], 1)
        self.assertEqual(st["drop_len_ratio"], 1)
        self.assertEqual(st["drop_status_gate"], 1)
        self.assertIn("<ev> critique missing crafting_table", mined[0]["prompt"])
        self.assertEqual(mined[0]["id"], "ok1")


class TestW2ArtifactsWhenPresent(unittest.TestCase):
    def test_w2_p7_artifacts(self) -> None:
        p7_dir = ROOT / "data" / "omega_v9_w2" / "p7"
        if not (p7_dir / "p7_w2_report.json").is_file():
            self.skipTest("W2 P7 artifacts not built yet")
        rep = json.loads((p7_dir / "p7_w2_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["decontam_leaks"], 0)
        self.assertEqual(rep["js_chosen_errors"], 0)
        self.assertEqual(rep["groundedness_chosen_critical"], 0)
        self.assertGreaterEqual(rep["reserved_player_names_count"], 46)

        dpo_rows = [json.loads(l) for l in (p7_dir / "multiturn_hard_dpo.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        kto_rows = [json.loads(l) for l in (p7_dir / "kto_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(dpo_rows), 1200)
        self.assertEqual(len(kto_rows), 400)
        self.assertEqual(sum(1 for r in kto_rows if r["is_desirable"]), 200)
        self.assertEqual(sum(1 for r in kto_rows if not r["is_desirable"]), 200)

        deltas = []
        for row in dpo_rows:
            self.assertTrue(1250000 <= int(row["seed"]) <= 1269999)
            self.assertTrue(3 <= int(row["prefix_turns"]) <= 6)
            c, r = row["chosen"].strip(), row["rejected"].strip()
            self.assertTrue("<think>" in c and "<think>" in r)
            ratio = abs(len(c) - len(r)) / float(max(1, len(c), len(r)))
            self.assertLessEqual(ratio, 0.30 + 1e-9)
            deltas.append(abs(len(c) - len(r)))
        self.assertLessEqual(sum(deltas) / float(len(deltas)), 15.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
