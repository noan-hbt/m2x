#!/usr/bin/env python3
"""Unit tests for Pillar 9 Wave 2: QAT-LoRA STE, SQNR/outliers, Spec-Decode Estimator & 2048-seq IMatrix."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "data" / "omega_v9_w2" / "p9") not in sys.path:
    sys.path.insert(0, str(ROOT / "data" / "omega_v9_w2" / "p9"))

import spec_decode_estimator as sde  # noqa: E402
from omega_v7 import build_v9_w2_imatrix as im2  # noqa: E402
from omega_v7 import v9_w2_qat_lora as qat  # noqa: E402
from omega_v7.decontamination import RESERVED_PLAYER_NAMES  # noqa: E402


class TestQATLoRA(unittest.TestCase):
    def test_quant_sqnr_ordering_and_non_multiple_shape(self) -> None:
        rng = np.random.default_rng(123)
        w = rng.normal(0.0, 0.025, size=(64, 300)).astype(np.float32)  # not divisible by 256
        rep = qat.estimate_quant_error_report({"layer": w})
        sq8 = rep["layers"]["layer"]["schemes"]["q8_0"]["sqnr_db"]
        sq5 = rep["layers"]["layer"]["schemes"]["q5_k"]["sqnr_db"]
        sq4 = rep["layers"]["layer"]["schemes"]["q4_k"]["sqnr_db"]
        self.assertGreater(sq8, sq5)
        self.assertGreater(sq5, sq4)
        self.assertGreater(sq4, 15.0)
        self.assertGreater(sq8, 40.0)

    def test_ste_forward_backward_passthrough(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(6, 256)).astype(np.float32)
        w = rng.normal(0.0, 0.05, size=(32, 256)).astype(np.float32)
        dy = rng.normal(0.0, 1.0, size=(6, 32)).astype(np.float32)

        y0, dx0, dw0 = qat.ste_linear_forward_backward_np(x, w, dy, "q4_k", alpha=0.0)
        y1, dx1, dw1 = qat.ste_linear_forward_backward_np(x, w, dy, "q4_k", alpha=1.0)
        ym, dxm, dwm = qat.ste_linear_forward_backward_np(x, w, dy, "q4_k", alpha=0.5)

        np.testing.assert_allclose(y0, x @ w.T, atol=1e-5)
        np.testing.assert_allclose(ym, 0.5 * y0 + 0.5 * y1, atol=1e-5)
        # Straight-Through Estimator: dw passes identically regardless of quantization alpha
        np.testing.assert_allclose(dw1, dw0, atol=1e-6)
        np.testing.assert_allclose(dwm, dw0, atol=1e-6)
        # dx uses blended/quantized weight so it differs from FP32 when alpha=1
        self.assertFalse(np.allclose(dx1, dx0))

    def test_warmup_schedule_monotonic(self) -> None:
        self.assertEqual(qat.qat_blend_factor(0, 100, qat_start_frac=0.2, ramp_frac=0.5), 0.0)
        self.assertEqual(qat.qat_blend_factor(20, 100, qat_start_frac=0.2, ramp_frac=0.5), 0.0)
        vals = [qat.qat_blend_factor(s, 100, qat_start_frac=0.2, ramp_frac=0.5) for s in range(20, 75, 5)]
        self.assertTrue(all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1)))
        self.assertEqual(qat.qat_blend_factor(70, 100, qat_start_frac=0.2, ramp_frac=0.5), 1.0)
        self.assertEqual(qat.qat_blend_factor(100, 100, qat_start_frac=0.2, ramp_frac=0.5), 1.0)

    def test_outlier_and_sensitive_layer_flags(self) -> None:
        rng = np.random.default_rng(99)
        w_clean = rng.normal(0.0, 0.02, size=(128, 256)).astype(np.float32)
        w_out = w_clean.copy()
        w_out[:, 3] *= 20.0
        w_out[:, 11] *= 20.0
        w_out[:, 50] *= 20.0
        w_out[:, 99] *= 20.0
        rep = qat.estimate_quant_error_report({"attn.q_proj": w_clean, "mlp.down_proj": w_out, "lm_head": w_out})
        self.assertEqual(rep["layers"]["attn.q_proj"]["recommendation"], "Q4_K_OK")
        self.assertGreater(rep["layers"]["lm_head"]["schemes"]["q4_k"]["outlier_channel_ratio_6sigma"], 0.0)
        self.assertEqual(rep["layers"]["lm_head"]["recommendation"], "KEEP_Q6K_OR_Q8_0")
        self.assertIn(rep["layers"]["mlp.down_proj"]["recommendation"], ("KEEP_Q6K_OR_Q8_0", "QAT_PRIORITY"))


class TestSpecDecodeEstimator(unittest.TestCase):
    def test_expected_tokens_and_speedup_formulas(self) -> None:
        self.assertAlmostEqual(sde.expected_tokens_per_step(0.0, 8), 1.0, places=6)
        self.assertAlmostEqual(sde.expected_tokens_per_step(1.0, 8), 9.0, places=6)
        self.assertAlmostEqual(sde.expected_tokens_per_step(0.8, 4), (1.0 - 0.8 ** 5) / 0.2, places=6)
        sp_zero_cost = sde.estimate_speedup(0.86, 8, draft_cost_ratio_c=0.015, verify_overhead=0.08)
        self.assertGreater(sp_zero_cost, 3.0)

    def test_plan_json_valid_and_zero_vram_winner(self) -> None:
        plan_path = ROOT / "data" / "omega_v9_w2" / "p9" / "speculative_decoding_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        rep = sde.evaluate_plan(plan, calib_path=None)
        self.assertEqual(rep["best_zero_vram_id"], "ministral_3_3b_plus_ngram_cache")
        self.assertGreater(rep["estimates"][0]["weighted_speedup_x"], 2.0)


class TestWave2IMatrix(unittest.TestCase):
    def test_quotas_sum_to_2048(self) -> None:
        self.assertEqual(sum(im2.BUCKET_QUOTAS.values()), 2048)
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)

    def test_dedup_and_zero_leak_870k_and_w2_names(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "synthetic.jsonl"
            out_txt = Path(td) / "out.txt"
            out_man = Path(td) / "man.json"

            clean_mem = (
                "<mem> death at (10,64,10) inv lost\n"
                "<obs>\nt 1d 10:00 day ; pos (0,64,0) plains ; inv oak_planks 4, stone_pickaxe 1\n</obs>\n"
                "<think> durability ok, need 4-2=2 planks, give later\n"
                "<say> On y va pour l'étage supérieur avec du bois et une pioche.\n"
                "<act> give player=Nolan item=oak_planks n=2 expect: ok in 5s\n<eot>"
            )
            clean_en = (
                "<compact> summary floor 1 built\n"
                "<obs>\nt 1d 12:00 day ; pos (2,65,3) forest ; inv iron_pickaxe 1 durability=120\n</obs>\n"
                "<res> failed no_path\n"
                "<think> repair malformed retry path then build second_floor\n"
                "<say> Missing 2 planks, going to build the floor now.\n"
                "<act> place oak_planks expect: ok in 5s\n<eot>"
            )
            rows = [
                {"seed": 460001, "text": clean_mem},
                {"seed": 460001, "text": clean_mem},  # exact duplicate -> must drop!
                {"seed": 460002, "text": clean_en},
                {"seed": 870123, "text": clean_mem + "\n<say> bad seed 870123"},  # W2 reserved seed -> must block!
                {"seed": 460003, "text": clean_mem + "\n<chat Daphne> give me iron"},  # W2 reserved name -> must block!
                {"seed": 460004, "text": clean_en + "\n<chat Adrien> build here"},  # W2 reserved name -> must block!
                {"seed": 460005, "text": clean_en + "\n<chat Gaspard> hello"},  # W2 reserved name -> must block!
            ]
            src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            man = im2.build_v9_w2_imatrix(
                root=ROOT,
                out_txt=out_txt,
                out_manifest=out_man,
                sources=[("w2_p1_synth", src)],
                target_count=20,
                target_tokens=512,
                full_decontam=False,
            )
            self.assertEqual(man["emitted_count"], 20)
            self.assertEqual(man["post_emit_bench_leaks"], 0)
            self.assertEqual(man["dups_dropped"], 1)
            self.assertEqual(man["leaks_blocked_before_emit"], 4)
            emitted_text = out_txt.read_text(encoding="utf-8")
            self.assertNotIn("870123", emitted_text)
            for nm in ("Daphne", "Adrien", "Gaspard"):
                self.assertNotIn(nm, emitted_text)
            self.assertIn("<mem>", emitted_text)
            self.assertIn("durability", emitted_text)


if __name__ == "__main__":
    unittest.main()
