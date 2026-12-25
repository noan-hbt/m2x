#!/usr/bin/env python3
"""Unit tests for Pillar 9 v9.2 quant/speed analyzer & live launch profiles."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7 import v9_2_quant_and_speed_analyzer as qa  # noqa: E402


class TestV92QuantAndSpeed(unittest.TestCase):
    def test_ten_distinct_ds_batches(self) -> None:
        ids = [bid for bid, _ in qa.DS_BATCH_PROMPTS]
        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(qa.DS_MODEL, "opencode-go/deepseek-v4.1-flash-fast")
        self.assertTrue(str(qa.DS_RUNNER_DIR).endswith(".opencode_runner_ds_p9"))

    def test_vram_budget_kv_quant_ordering(self) -> None:
        b_f16 = qa.compute_vram_budget(quant="Q4_K_M_sens_Q6K", ctx=8192, kv_k="f16", kv_v="f16", gpu_vram_gb=4.0)
        b_q8 = qa.compute_vram_budget(quant="Q4_K_M_sens_Q6K", ctx=8192, kv_k="q8_0", kv_v="q8_0", gpu_vram_gb=4.0)
        b_q4 = qa.compute_vram_budget(quant="Q4_K_M_sens_Q6K", ctx=8192, kv_k="q4_0", kv_v="q4_0", gpu_vram_gb=4.0)
        self.assertGreater(b_f16["kv_cache_gib"], b_q8["kv_cache_gib"])
        self.assertGreater(b_q8["kv_cache_gib"], b_q4["kv_cache_gib"])
        # 4K FP16 KV on Ministral-3-3B is verified 416 MiB
        b_4k = qa.compute_vram_budget(quant="Q8_0", ctx=4096, kv_k="f16", kv_v="f16", gpu_vram_gb=8.0)
        self.assertAlmostEqual(b_4k["kv_cache_gib"], 416.0 / 1024.0, places=3)

    def test_all_four_live_profiles_oom_safe_with_ngram_mod(self) -> None:
        payload = qa.build_live_profiles()
        self.assertTrue(payload["all_profiles_oom_safe"])
        expected = ("4gb_fast", "6gb_balanced", "8gb_q8_turbo", "de1_live_viewer")
        for name in expected:
            self.assertIn(name, payload["profiles"])
            prof = payload["profiles"][name]
            self.assertTrue(prof["vram_budget"]["oom_safe"], f"{name} is not OOM safe!")
            self.assertGreaterEqual(prof["vram_budget"]["safety_headroom_gib"], 0.45)
            cli = prof["cli_args"]
            self.assertIn("--spec-type", cli)
            spec_idx = cli.index("--spec-type")
            self.assertEqual(cli[spec_idx + 1], "ngram-mod")
            self.assertIn("-ctk", cli)
            self.assertIn("-ctv", cli)
            self.assertIn("-fa", cli)

    def test_generated_profiles_json_if_present(self) -> None:
        p = ROOT / "data" / "omega_v9_2" / "p9" / "v9_2_live_profiles.json"
        if not p.is_file():
            self.skipTest("v9_2_live_profiles.json not yet generated")
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(data["all_profiles_oom_safe"])
        self.assertEqual(len(data["profiles"]), 4)
        self.assertEqual(data["ds_batches_completed"], 10)


if __name__ == "__main__":
    unittest.main()
