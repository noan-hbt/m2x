#!/usr/bin/env python3
"""Unit tests for M2X OMEGA v9.2 Stratified SFT/DPO Replay & Family Balancer."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omega_v7 import v9_2_replay_balancer as rb  # noqa: E402


def _make_row(fam: str, idx: int, *, replay: bool = False) -> dict:
    return {
        "id": f"{'rep_' if replay else 'cur_'}{fam}_{idx:04d}",
        "family": fam,
        "source": "curated_sft_replay" if replay else "v9_2_targeted",
        "is_replay": replay,
        "prompt": f"<obs> {fam} sample {idx} </obs>\n",
        "text": f"<obs> {fam} sample {idx} </obs>\n<act> wait\n<eot>\n",
    }


class TestV92ReplayBalancer(unittest.TestCase):
    def _build_starved_pool(self) -> tuple[list[dict], list[dict]]:
        # Deliberately replicate sft_v9_w3 starvation: F07/F11/F13 tiny, F06/F10 bloated
        primary: list[dict] = []
        counts = {
            "F01": 60, "F02": 120, "F03": 120, "F04": 80,
            "F05": 100, "F06": 260, "F07": 45, "F08": 60,
            "F09": 60, "F10": 260, "F11": 45, "F12": 60, "F13": 70,
        }
        for fam, n in counts.items():
            for i in range(n):
                primary.append(_make_row(fam, i, replay=False))
        replay: list[dict] = []
        for fam in ("F01", "F04", "F07", "F08", "F09", "F10", "F11", "F12", "F13"):
            for i in range(60):
                replay.append(_make_row(fam, i, replay=True))
        return primary, replay

    def test_enforces_all_hard_family_floors_and_replay_floor(self) -> None:
        primary, replay = self._build_starved_pool()
        res = rb.balance_records(primary, replay_records=replay, target_total=1000, seed=7)
        rep = res["report"]
        self.assertTrue(rep["ok"], f"Unexpected shortfalls: {rep['shortfalls']}")
        self.assertEqual(rep["output_count"], 1000)
        self.assertEqual(rep["shortfalls"], [])
        self.assertTrue(all(rep["floors_met"].values()))

        # Check every single mandated hard floor
        for fam, fl in rb.DEFAULT_FAMILY_FLOORS.items():
            self.assertGreaterEqual(rep["family_shares"][fam], fl - 1e-6, f"{fam} below floor {fl}")
        self.assertGreaterEqual(rep["replay_share"], rb.DEFAULT_REPLAY_FLOOR - 1e-6)

        # Verify actual records match report counts exactly
        actual_fams = Counter(rb.classify_family(r) for r in res["records"])
        self.assertEqual(dict(sorted(actual_fams.items())), rep["family_counts"])
        actual_rep = sum(1 for r in res["records"] if rb.is_replay_record(r))
        self.assertEqual(actual_rep, rep["replay_count"])

    def test_missing_family_strict_raises_and_nonstrict_reports(self) -> None:
        rows = [_make_row("F06", i) for i in range(100)]
        with self.assertRaises(rb.QuotaViolationError):
            rb.balance_records(rows, target_total=100, strict=True)
        res = rb.balance_records(rows, target_total=100, strict=False)
        self.assertFalse(res["report"]["ok"])
        self.assertTrue(any(s.startswith("F07:") for s in res["report"]["shortfalls"]))
        self.assertTrue(any(s.startswith("replay:") for s in res["report"]["shortfalls"]))

    def test_max_upsample_factor_cap_respected(self) -> None:
        # Only 2 F07 items, target 100 -> floor needs 10, max_upsample=3.0 caps at 6!
        primary = [_make_row("F07", i) for i in range(2)]
        for fam in ("F01", "F04", "F08", "F09", "F11", "F12", "F13"):
            primary.extend(_make_row(fam, i, replay=(i % 2 == 0)) for i in range(30))
        with self.assertRaises(rb.QuotaViolationError):
            rb.balance_records(primary, target_total=100, max_upsample_factor=3.0, strict=True)
        res = rb.balance_records(primary, target_total=100, max_upsample_factor=3.0, strict=False)
        f07_cnt = res["report"]["family_counts"]["F07"]
        self.assertEqual(f07_cnt, 6)
        self.assertTrue(any("capped_at_3.0x" in s for s in res["report"]["shortfalls"]))

    def test_determinism_and_seed_variation(self) -> None:
        primary, replay = self._build_starved_pool()
        r1 = rb.balance_records(primary, replay_records=replay, target_total=800, seed=123)
        r2 = rb.balance_records(primary, replay_records=replay, target_total=800, seed=123)
        r3 = rb.balance_records(primary, replay_records=replay, target_total=800, seed=456)
        self.assertEqual([x["id"] for x in r1["records"]], [x["id"] for x in r2["records"]])
        self.assertNotEqual([x["id"] for x in r1["records"]], [x["id"] for x in r3["records"]])

    def test_orthogonal_replay_swap_preserves_family_floors(self) -> None:
        primary = []
        for fam in ("F01", "F04", "F07", "F08", "F09", "F11", "F12", "F13"):
            primary.extend(_make_row(fam, i, replay=False) for i in range(100))
        primary.extend(_make_row("F06", i, replay=False) for i in range(400))

        # Case A (mathematically infeasible): 8 non-F10 floors sum to 72%, so F10-only replay caps at exact 28%
        replay_f10_only = [_make_row("F10", i, replay=True) for i in range(400)]
        with self.assertRaises(rb.QuotaViolationError):
            rb.balance_records(primary, replay_records=replay_f10_only, target_total=1000, replay_floor=0.30, seed=99)
        res_infeas = rb.balance_records(primary, replay_records=replay_f10_only, target_total=1000, replay_floor=0.30, seed=99, strict=False)
        self.assertAlmostEqual(res_infeas["report"]["replay_share"], 0.28, places=6)
        for fam, fl in rb.DEFAULT_FAMILY_FLOORS.items():
            self.assertGreaterEqual(res_infeas["report"]["family_shares"][fam], fl - 1e-6)

        # Case B (feasible overlap): replay spans F10 + F07 + F13 -> satisfies ALL 8 family floors AND replay >= 30%
        replay_mixed = (
            [_make_row("F10", i, replay=True) for i in range(250)]
            + [_make_row("F07", i, replay=True) for i in range(50)]
            + [_make_row("F13", i, replay=True) for i in range(50)]
        )
        res = rb.balance_records(primary, replay_records=replay_mixed, target_total=1000, replay_floor=0.30, seed=99)
        rep = res["report"]
        self.assertTrue(rep["ok"], f"Shortfalls: {rep['shortfalls']}")
        self.assertGreaterEqual(rep["replay_share"], 0.30)
        for fam, fl in rb.DEFAULT_FAMILY_FLOORS.items():
            self.assertGreaterEqual(rep["family_shares"][fam], fl - 1e-6)

    def test_family_and_replay_classifiers(self) -> None:
        self.assertEqual(rb.classify_family({"dpo_family": "F07_tactical_combat"}), "F07")
        self.assertEqual(rb.classify_family({"prompt": "Creeper approaching hp 12/20 attack"}), "F07")
        self.assertEqual(rb.classify_family({"source": "V82_death_regather_no_tool_weak"}), "F01")
        self.assertEqual(rb.classify_family({"category": "blueprint_cabin_roof"}), "F04")
        self.assertEqual(rb.classify_family({"source": "coop_antispoof_give"}), "F09")
        self.assertEqual(rb.classify_family({"text": "executor missing_items server_refused"}), "F13")
        self.assertEqual(rb.classify_family({"text": "hello world"}), "general")
        self.assertTrue(rb.is_replay_record({"source": "curated_sft_anchor"}))
        self.assertFalse(rb.is_replay_record({"source": "v9_2_targeted"}))

    def test_validate_floors_rejects_bad_configs(self) -> None:
        with self.assertRaises(ValueError):
            rb.validate_floors({"F07": 0.6, "F13": 0.5}, 0.3)
        with self.assertRaises(ValueError):
            rb.validate_floors({"F07": -0.1}, 0.3)
        with self.assertRaises(ValueError):
            rb.validate_floors({"F07": 0.1}, 1.5)

    def test_cli_roundtrip(self) -> None:
        primary, replay = self._build_starved_pool()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_in = d / "in.jsonl"
            p_rep = d / "rep.jsonl"
            p_out = d / "out.jsonl"
            p_json = d / "report.json"
            rb._write_jsonl(p_in, primary)
            rb._write_jsonl(p_rep, replay)
            rc = rb.main([
                "--input", str(p_in),
                "--replay", str(p_rep),
                "--out", str(p_out),
                "--out-report", str(p_json),
                "--target-total", "800",
                "--seed", "20260902",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(p_json.read_text(encoding="utf-8"))
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["output_count"], 800)
            self.assertEqual(len(rb._load_jsonl(p_out)), 800)


if __name__ == "__main__":
    unittest.main(verbosity=2)
