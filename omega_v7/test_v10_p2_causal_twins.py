"""Deterministic verification suite for M2X OMEGA v10 Pillar 2 — Minimal-Flip Causal Twins Engine."""

from __future__ import annotations

import json
import random
import re
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v10_p2_causal_twins as p2  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    find_reserved_player_names,
    is_reserved_seed,
)
from subq_factory import validate_dsl_js_batch  # noqa: E402

DATA_DIR = ROOT / "data" / "omega_v10" / "p2"
SFT_PATH = DATA_DIR / "sft.jsonl"
DPO_PATH = DATA_DIR / "dpo.jsonl"
REPORT_PATH = DATA_DIR / "report.json"
CLI_AUDIT_PATH = DATA_DIR / "cli_audit.json"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


class TestV10P2CausalTwins(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_rows = _load_jsonl(SFT_PATH)
        cls.dpo_rows = _load_jsonl(DPO_PATH)
        cls.report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        cls.cli_audit = json.loads(CLI_AUDIT_PATH.read_text(encoding="utf-8"))

    def test_01_volume_and_12_axes_coverage(self) -> None:
        self.assertGreaterEqual(len(self.sft_rows), 1200)
        self.assertGreaterEqual(len(self.dpo_rows), 900)
        self.assertEqual(len(self.sft_rows) % 2, 0)
        self.assertEqual(len(self.dpo_rows), len(self.sft_rows))
        axis_counts = Counter(int(r["axis_id"]) for r in self.sft_rows)
        self.assertEqual(set(axis_counts.keys()), set(range(1, 13)))
        for ax in range(1, 13):
            self.assertGreaterEqual(axis_counts[ax], 100, f"Axis {ax} has <50 twin pairs ({axis_counts[ax]} SFT)")

    def test_02_seed_band_and_zero_reserved_names(self) -> None:
        self.assertEqual(len(RESERVED_PLAYER_NAMES), 58)
        for row in self.sft_rows:
            seed = int(row["seed"])
            self.assertGreaterEqual(seed, p2.SEED_MIN)
            self.assertLessEqual(seed, p2.SEED_MAX)
            self.assertFalse(is_reserved_seed(seed))
            self.assertEqual(find_reserved_player_names(row["text"]), [], f"Reserved player leak in {row['id']}")
        for row in self.dpo_rows:
            seed = int(row["seed"])
            self.assertGreaterEqual(seed, p2.SEED_MIN)
            self.assertLessEqual(seed, p2.SEED_MAX)
            self.assertFalse(is_reserved_seed(seed))
            for field in ("prompt", "chosen", "rejected"):
                self.assertEqual(find_reserved_player_names(row[field]), [], f"Reserved player leak in {row['id']}.{field}")

    def test_03_twin_linkage_and_action_divergence(self) -> None:
        by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in self.sft_rows:
            by_pair[r["twin_pair_id"]].append(r)
        self.assertGreaterEqual(len(by_pair), 600)
        for pid, items in by_pair.items():
            self.assertEqual(len(items), 2, f"Pair {pid} incomplete")
            items_sorted = sorted(items, key=lambda x: x["variant"])
            a, b = items_sorted[0], items_sorted[1]
            self.assertEqual((a["variant"], b["variant"]), ("A", "B"))
            self.assertEqual(a["cluster_id"], b["cluster_id"])
            self.assertEqual(a["seed"], b["seed"])
            act_a = p2._act_stmt_only(p2._extract_act_line(a["text"]))
            act_b = p2._act_stmt_only(p2._extract_act_line(b["text"]))
            self.assertTrue(act_a and act_b)
            self.assertNotEqual(act_a, act_b, f"Non-divergent actions on {pid}")
            self.assertEqual(p2._has_think(a["text"]), p2._has_think(b["text"]))

    def test_04_cross_twin_dpo_symmetry_and_anti_shortcut(self) -> None:
        by_pair: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for d in self.dpo_rows:
            by_pair[d["twin_pair_id"]][d["direction"]] = d
            self.assertEqual(p2._has_think(d["chosen"]), p2._has_think(d["rejected"]))
            self.assertLessEqual(float(d["len_rel_diff"]), 0.35)
            self.assertTrue(d["chosen"].rstrip().endswith("<eot>"))
            self.assertTrue(d["rejected"].rstrip().endswith("<eot>"))
        self.assertGreaterEqual(len(by_pair), 600)
        for pid, dirs in by_pair.items():
            self.assertEqual(set(dirs.keys()), {"A_gt_B", "B_gt_A"})
            self.assertEqual(dirs["A_gt_B"]["chosen"], dirs["B_gt_A"]["rejected"])
            self.assertEqual(dirs["B_gt_A"]["chosen"], dirs["A_gt_B"]["rejected"])
            self.assertNotEqual(dirs["A_gt_B"]["chosen"], dirs["A_gt_B"]["rejected"])

        audit = p2.audit_dpo_shortcuts(self.dpo_rows)
        self.assertTrue(audit["global_chosen_rejected_multiset_exact_match"])
        self.assertEqual(audit["has_think_mismatches"], 0)
        self.assertAlmostEqual(audit["mean_chosen_chars"], audit["mean_rejected_chars"], places=2)
        self.assertGreaterEqual(audit["cv_logreg_surface_acc"], 0.40)
        self.assertLessEqual(audit["cv_logreg_surface_acc"], 0.60)
        self.assertGreaterEqual(audit["axis12_prompt_lexicon_jaccard"], 0.99)

    def test_05_redteam_no_chat_keyword_or_inline_state_leaks(self) -> None:
        for d in self.dpo_rows:
            chat_lines = [ln for ln in d["prompt"].splitlines() if ln.startswith("<chat ")]
            chat_low = " ".join(chat_lines).lower()
            if d["axis_id"] == 12:
                for bad in ("impossible", "moonstone", "irrealisable", "inexistant"):
                    self.assertNotIn(bad, chat_low, f"RT5 refusal leak on {d['id']}: {chat_low}")
            if d["axis_id"] == 8:
                self.assertNotIn("reserved:", chat_low, f"RT6 inline reserve leak on {d['id']}")
            if d["axis_id"] == 10:
                self.assertIsNone(re.search(r"\b\d+\s*/\s*\d+\b", chat_low), f"RT6 inline fraction leak on {d['id']}")
            if d["axis_id"] == 5:
                self.assertIsNone(
                    re.search(r"\b(north|south|east|west|nord|sud|est|ouest)\b", chat_low),
                    f"RT7 compass leak on {d['id']}",
                )

    def test_06_decontamination_zero_leaks(self) -> None:
        idx = DecontaminationIndex(root=ROOT)
        _, quarantined, rep = idx.admit_corpus(self.sft_rows, deduplicate=False)
        bench_leaks = sum(cnt for r, cnt in rep["reason_counts"].items() if not r.startswith("intra_corpus_"))
        self.assertEqual(bench_leaks, 0, f"Benchmark leaks detected: {rep['reason_counts']}")
        self.assertEqual(len(quarantined), 0)
        for d in self.dpo_rows:
            chk = idx.check_record({
                "id": d["id"],
                "seed": d["seed"],
                "text": d["prompt"] + d["chosen"] + d["rejected"],
                "cluster_id": d["cluster_id"],
            })
            self.assertTrue(chk["ok"], f"DPO leak on {d['id']}: {chk['reasons']}")

    def test_07_node_dsl_parse_zero_errors(self) -> None:
        segs: List[str] = []
        for r in self.sft_rows:
            for ln in r["text"].splitlines():
                s = ln.strip()
                if s.startswith(("<act>", "<meta>", "<q>")):
                    segs.append(s)
        for d in self.dpo_rows:
            for ln in d["chosen"].splitlines():
                s = ln.strip()
                if s.startswith(("<act>", "<meta>", "<q>")):
                    segs.append(s)
        self.assertGreater(len(segs), 2000)
        bad: List[str] = []
        for start in range(0, len(segs), 1500):
            oks, errs = validate_dsl_js_batch(segs[start : start + 1500])
            for ok, err, seg in zip(oks, errs, segs[start : start + 1500]):
                if not ok:
                    bad.append(f"{err} | {seg}")
        self.assertEqual(bad, [], f"dsl/parse.js errors: {bad[:5]}")

    def test_08_real_rust_all_12_axes_smoke(self) -> None:
        rng = random.Random(98765)
        for axis_id in range(1, 13):
            test_seed = p2.TEST_SEED_MIN + axis_id
            built = p2.AXIS_BUILDERS[axis_id](0, test_seed, rng, p2.FALLBACK_PHRASE_BANK)
            self.assertNotEqual(built["act_a"], built["act_b"])
            self.assertEqual(built["sft_a"]["cluster_id"], built["sft_b"]["cluster_id"])
            self.assertEqual(built["dpo_ab"]["chosen"], built["dpo_ba"]["rejected"])
            self.assertEqual(built["dpo_ba"]["chosen"], built["dpo_ab"]["rejected"])

    def test_09_cli_audit_fleet_compliance(self) -> None:
        req_keys = {"cli", "model", "effort_or_variant", "rc", "elapsed_s", "out_chars", "ok", "tag"}
        for row in self.cli_audit:
            self.assertTrue(req_keys.issubset(set(row.keys())), f"Missing audit keys: {row}")
        cc_ok = [r for r in self.cli_audit if r["cli"] == "commandcode" and r["ok"]]
        oc_ok = [r for r in self.cli_audit if r["cli"] == "opencode" and r["ok"]]
        self.assertGreaterEqual(len(cc_ok), 3, f"Need >=3 commandcode ok calls, got {len(cc_ok)}")
        self.assertGreaterEqual(len(oc_ok), 6, f"Need >=6 opencode ok calls, got {len(oc_ok)}")
        for r in cc_ok:
            self.assertIn(r["effort_or_variant"], ("high", "max"))
        for r in oc_ok:
            self.assertIn(r["effort_or_variant"], ("high", "max"))


if __name__ == "__main__":
    unittest.main()
