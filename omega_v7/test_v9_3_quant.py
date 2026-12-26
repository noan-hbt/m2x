#!/usr/bin/env python3
"""Unit tests for Pillar 9 v9.3 fast 512-chunk imatrix builder (93/93 DSL symbols, 0 leaks)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7 import build_v9_3_imatrix_512 as im512  # noqa: E402
from omega_v7.decontamination import RESERVED_PLAYER_NAMES  # noqa: E402


class TestV93IMatrix512(unittest.TestCase):
    def test_catalog_has_93_unique_symbols(self) -> None:
        verbs, prims, all_syms = im512.load_catalog_symbols(ROOT / "dsl" / "catalog.json")
        self.assertEqual(len(verbs), 79)
        self.assertEqual(len(prims), 14)
        self.assertEqual(len(all_syms), 93)
        self.assertEqual(len(set(all_syms)), 93)
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)
        self.assertAlmostEqual(sum(im512.RISK_SHARES.values()), 1.0, places=9)

    def test_runtime_estimate_lte_8_5_min(self) -> None:
        est_min = 512 * im512.H200_SEC_PER_CHUNK / 60.0
        self.assertLessEqual(est_min, 8.5)
        self.assertGreater(est_min, 7.0)

    def test_dedup_leak_block_and_symbol_cover_synthetic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "synth.jsonl"
            out_txt = Path(td) / "out.txt"
            out_man = Path(td) / "man.json"
            rec_a = (
                "<obs>\nt 1d 10:00 day ; pos (0,64,0) plains ; inv oak_planks 16, water_bucket 1\n</obs>\n"
                "<meta> project cabin milestone roof note base\n"
                "<meta> save_routine farm_loop\n"
                "<q> recall materials cabin\n"
                "<say> On y va pour l'étage avec palette floor wall room roof pillar stairs window door layer mirror.\n"
                "<act> wait 1s expect: ok in 5s\n<eot>"
            )
            rec_b = (
                "<obs>\nt 1d 22:00 night ; pos (4,65,2) forest ; inv iron_pickaxe 1 durability=40\n</obs>\n"
                "<res> failed no_path\n"
                "<say> Missing mats, switching strategy now.\n"
                "<act> water_bucket_save expect: ok in 5s\n<eot>"
            )
            rows = [
                {"seed": 470001, "text": rec_a},
                {"seed": 470001, "text": rec_a},  # duplicate
                {"seed": 470002, "text": rec_b},
                {"seed": 872345, "text": rec_a + "\n<say> bad seed 872345"},  # reserved seed
                {"seed": 470003, "text": rec_b + "\n<chat Hortense> hello"},  # reserved name
            ]
            src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            man = im512.build_v9_3_imatrix_512(
                root=ROOT,
                out_txt=out_txt,
                out_manifest=out_man,
                sources=[("v93_synth", src)],
                target_count=12,
                target_tokens=512,
            )
            self.assertEqual(man["emitted_count"], 12)
            self.assertEqual(man["dups_dropped"], 1)
            self.assertEqual(man["leaks_blocked_before_emit"], 2)
            self.assertEqual(man["post_emit_bench_leaks"], 0)
            self.assertEqual(man["audit"]["dsl_parse_rate_pct"], 100.0)
            txt = out_txt.read_text(encoding="utf-8")
            self.assertNotIn("872345", txt)
            self.assertNotIn("Hortense", txt)
            self.assertGreater(man["audit"]["symbol_counts"]["water_bucket_save"], 0)
            self.assertGreater(man["audit"]["symbol_counts"]["save_routine"], 0)

    def test_generated_512_artifact_if_present(self) -> None:
        man_p = ROOT / "data" / "omega_v9_3" / "p9" / "imatrix_v9_3_512_manifest.json"
        if not man_p.is_file():
            self.skipTest("imatrix_v9_3_512_manifest.json not yet generated")
        man = json.loads(man_p.read_text(encoding="utf-8"))
        self.assertEqual(man["emitted_count"], 512)
        self.assertEqual(man["post_emit_bench_leaks"], 0)
        self.assertLessEqual(man["estimated_h200_runtime_min"], 8.5)
        self.assertGreaterEqual(man["audit"]["dsl_parse_rate_pct"], 99.5)
        self.assertEqual(man["audit"]["symbols_covered"], 93)
        self.assertEqual(man["audit"]["missing_symbols"], [])


if __name__ == "__main__":
    unittest.main()
