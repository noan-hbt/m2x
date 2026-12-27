"""Unit tests & deterministic verification suite for M2X OMEGA v10 Pillar 3."""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from m2x import World  # noqa: E402
from serialize_omega import weighted_spans_to_targets  # noqa: E402
from v10_p3_world_model import (  # noqa: E402
    ALL_TASKS,
    SEED_MAX,
    SEED_MIN,
    TASK_T1,
    TASK_T2,
    TASK_T3,
    TASK_T4,
    compute_world_delta,
    make_flat_world,
    parse_res_line,
    validate_turns_with_node_js,
)

OUT_DIR = ROOT / "data/omega_v10/p3"
RESERVED_LOW = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _extract_sft_turn(rec: dict) -> str:
    text = rec["text"]
    spans = rec["weighted_spans"]
    first_pos = min(sp[0] for sp in spans)
    return text[first_pos:].strip()


class TestV10P3WorldModelArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sft_path = OUT_DIR / "sft.jsonl"
        cls.dpo_path = OUT_DIR / "dpo.jsonl"
        cls.report_path = OUT_DIR / "report.json"
        cls.audit_path = OUT_DIR / "cli_audit.json"
        cls.sft = _load_jsonl(cls.sft_path)
        cls.dpo = _load_jsonl(cls.dpo_path)
        cls.report = json.loads(cls.report_path.read_text(encoding="utf-8"))
        cls.audit = json.loads(cls.audit_path.read_text(encoding="utf-8"))

    def test_files_and_counts(self) -> None:
        self.assertGreaterEqual(len(self.sft), 1500)
        self.assertGreaterEqual(len(self.dpo), 600)
        sft_tasks = Counter(r["task_type"] for r in self.sft)
        dpo_tasks = Counter(r["task_type"] for r in self.dpo)
        for t in ALL_TASKS:
            self.assertGreaterEqual(sft_tasks[t], 250, f"Low SFT count for {t}: {sft_tasks}")
            self.assertGreaterEqual(dpo_tasks[t], 100, f"Low DPO count for {t}: {dpo_tasks}")
        self.assertEqual(len({r["id"] for r in self.sft}), len(self.sft))
        self.assertEqual(len({r["id"] for r in self.dpo}), len(self.dpo))

    def test_seed_band_and_safe_players(self) -> None:
        for rec in self.sft + self.dpo:
            seed = int(rec["seed"])
            self.assertGreaterEqual(seed, SEED_MIN)
            self.assertLessEqual(seed, SEED_MAX)
            self.assertFalse(is_reserved_seed(seed))
            self.assertTrue(is_valid_train_seed(seed, "sft"))
            for actor in rec["actors"]:
                self.assertIn(actor, SAFE_TRAIN_PLAYERS)
                self.assertNotIn(actor.lower(), RESERVED_LOW)

    def test_zero_leak_decontamination(self) -> None:
        idx = DecontaminationIndex()
        for rec in self.sft:
            chk = idx.check_record(rec)
            self.assertTrue(chk["ok"], f"SFT leak on {rec['id']}: {chk['reasons']}")
        for rec in self.dpo:
            chk = idx.check_record(rec)
            self.assertTrue(chk["ok"], f"DPO leak on {rec['id']}: {chk['reasons']}")

    def test_node_parse_js_zero_errors(self) -> None:
        sft_turns = [_extract_sft_turn(r) for r in self.sft]
        dpo_chosen = [r["chosen"].strip() for r in self.dpo]
        dpo_rejected = [r["rejected"].strip() for r in self.dpo]
        _, e1 = validate_turns_with_node_js(sft_turns)
        _, e2 = validate_turns_with_node_js(dpo_chosen)
        _, e3 = validate_turns_with_node_js(dpo_rejected)
        self.assertEqual(e1, [], f"SFT parse.js errors: {e1[:3]}")
        self.assertEqual(e2, [], f"DPO chosen parse.js errors: {e2[:3]}")
        self.assertEqual(e3, [], f"DPO rejected parse.js errors: {e3[:3]}")

    def test_weighted_spans_and_context_masking(self) -> None:
        for rec in self.sft:
            txt = rec["text"]
            spans = rec["weighted_spans"]
            self.assertTrue(spans)
            first_start = spans[0][0]
            ctx = txt[:first_start]
            self.assertIn("<obs>", ctx)
            self.assertIn("<chat @", ctx)
            prev_end = first_start
            for s, e, w in spans:
                self.assertGreaterEqual(s, prev_end)
                self.assertGreater(e, s)
                self.assertLessEqual(e, len(txt))
                self.assertGreater(w, 0.0)
                prev_end = e
            self.assertEqual(rec["targets"], weighted_spans_to_targets(spans))
            self.assertTrue(rec["rust_verified"])
            self.assertTrue(rec["dsl_valid"])

    def test_dpo_balance_and_integrity(self) -> None:
        for rec in self.dpo:
            self.assertNotEqual(rec["chosen"], rec["rejected"])
            self.assertTrue(rec["has_think"])
            self.assertTrue(rec["rust_verified"])
            self.assertTrue(rec["proven_violation"])
            ratio = float(rec["len_diff_ratio"])
            self.assertLessEqual(ratio, 0.25, f"Unbalanced DPO {rec['id']}: {ratio}")
            c_len = len(rec["chosen"])
            r_len = len(rec["rejected"])
            recomputed = abs(c_len - r_len) / max(c_len, r_len)
            self.assertLessEqual(recomputed, 0.251, f"Recomputed ratio > 0.25 on {rec['id']}")
            tot_c = len(rec["prompt"]) + len(rec["chosen"])
            tot_r = len(rec["prompt"]) + len(rec["rejected"])
            self.assertEqual(rec["chosen_weighted_spans"][-1][1], tot_c)
            self.assertEqual(rec["rejected_weighted_spans"][-1][1], tot_r)
            # Zero internal violation tag leaks inside text (no trivial shortcut giveaways)
            self.assertNotIn(rec["proven_violation"], rec["rejected"], f"Violation tag leaked in {rec['id']}")
            self.assertNotIn("mech=", rec["chosen"])
            self.assertNotIn("mech=", rec["rejected"])

    def test_label_balance_and_diversity(self) -> None:
        langs = Counter(r["lang"] for r in self.sft)
        self.assertGreater(langs["fr"], 100)
        self.assertGreater(langs["en"], 50)
        self.assertGreater(langs["mix"], 30)

        t2 = Counter(r["world_model_meta"]["will_succeed"] for r in self.sft if r["task_type"] == TASK_T2)
        self.assertGreaterEqual(min(t2[True], t2[False]) / sum(t2.values()), 0.25, f"T2 imbalanced: {t2}")

        t4 = Counter(r["world_model_meta"]["verdict"] for r in self.sft if r["task_type"] == TASK_T4)
        self.assertGreaterEqual(min(t4["safe"], t4["violated"]) / sum(t4.values()), 0.35, f"T4 imbalanced: {t4}")

        self.assertGreaterEqual(len(self.report["mechanics_distribution"]), 15)

        t1_statuses = Counter(r["world_model_meta"]["delta"]["status"] for r in self.sft if r["task_type"] == TASK_T1)
        self.assertIn("ok", t1_statuses)
        self.assertIn("failed", t1_statuses)
        self.assertIn("partial", t1_statuses)

        # Verify T3 records all include real <act> repair and Rust-verified repair_res ok
        t3_recs = [r for r in self.sft if r["task_type"] == TASK_T3]
        for r in t3_recs:
            self.assertIn("\n<act> ", r["text"])
            self.assertEqual(r["world_model_meta"]["repair_res"]["status"], "ok")

    def test_cli_audit_dual_fleet(self) -> None:
        cc_ok = [e for e in self.audit if e.get("cli") == "commandcode" and e.get("ok")]
        oc_ok = [e for e in self.audit if e.get("cli") == "opencode" and e.get("ok")]
        self.assertGreaterEqual(len(cc_ok), 3, f"Need >=3 ok commandcode calls, got {len(cc_ok)}")
        self.assertGreaterEqual(len(oc_ok), 6, f"Need >=6 ok opencode calls, got {len(oc_ok)}")
        for e in oc_ok:
            self.assertEqual(e.get("aux_model_leaks", []), [], f"Aux leak in {e}")


class TestV10P3RustPhysicsGroundTruth(unittest.TestCase):
    def test_table_reach_24_vs_25(self) -> None:
        act = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 20s"
        for dist, exp in ((24, "ok"), (25, "failed")):
            w, p = make_flat_world(1539001, radius=4)
            w.setup(cmd="fill", **{"from": [p[0] - 2, p[1] - 1, p[2] - 2], "to": [p[0] + dist + 2, p[1] - 1, p[2] + 2], "block": "grass_block"})
            w.setup(cmd="fill", **{"from": [p[0] - 2, p[1], p[2] - 2], "to": [p[0] + dist + 2, p[1] + 3, p[2] + 2], "block": "air"})
            w.setup(cmd="setblock", pos=[p[0] + dist, p[1], p[2]], block="crafting_table")
            w.setup(cmd="give", item="oak_planks", n=3)
            w.setup(cmd="give", item="stick", n=2)
            ri = parse_res_line(w.do(act))
            self.assertEqual(ri["status"], exp, f"dist={dist} -> {ri}")

    def test_sleep_day_beats_danger_and_night_sets_spawn(self) -> None:
        # Daytime with hostile -> invalid (NOT danger)
        w1, p1 = make_flat_world(1539002, peaceful=False, tod=4000)
        w1.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block="red_bed")
        w1.setup(cmd="spawn", mob="zombie", pos=[p1[0] + 4, p1[1], p1[2]], aggro=True)
        ri1 = parse_res_line(w1.do("<act> sleep expect: day in 20s"))
        self.assertEqual(ri1["status"], "failed")
        self.assertEqual(ri1["cause"], "invalid")

        # Night with hostile -> danger YET spawn_set flagged!
        w2, p2 = make_flat_world(1539003, peaceful=False, tod=15000)
        w2.setup(cmd="setblock", pos=[p2[0] + 2, p2[1], p2[2]], block="red_bed")
        w2.setup(cmd="spawn", mob="zombie", pos=[p2[0] + 4, p2[1], p2[2]], aggro=True)
        s0 = w2.state()
        act = "<act> sleep expect: day in 20s"
        ri2 = parse_res_line(w2.do(act))
        s1 = w2.state()
        d = compute_world_delta(s0, s1, ri2, act_line=act)
        self.assertEqual(d["cause"], "danger")
        self.assertTrue(d["spawn_changed"])
        self.assertIn("spawn_set", d["world_tags"])

    def test_partial_smelt_fuel_and_extinguish_bucket(self) -> None:
        w, p = make_flat_world(1539004)
        w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="furnace")
        w.setup(cmd="give", item="raw_iron", n=4)
        w.setup(cmd="give", item="oak_planks", n=2)
        s0 = w.state()
        ri = parse_res_line(w.do("<act> smelt raw_iron n=4 expect: have(iron_ingot)>=4 in 60s"))
        s1 = w.state()
        d = compute_world_delta(s0, s1, ri, act_line="<act> smelt raw_iron n=4 expect: have(iron_ingot)>=4 in 60s")
        self.assertEqual(d["status"], "partial")
        self.assertEqual(d["cause"], "missing_items")
        self.assertEqual(d["inv_delta"].get("iron_ingot"), 3)
        self.assertEqual(d["inv_delta"].get("raw_iron"), -3)
        self.assertEqual(d["inv_delta"].get("oak_planks"), -2)

        we, _ = make_flat_world(1539005)
        we.setup(cmd="give", item="water_bucket", n=1)
        we.setup(cmd="fire", seconds=6)
        se0 = we.state()
        rie = parse_res_line(we.do("<act> extinguish expect: ok in 10s"))
        se1 = we.state()
        de = compute_world_delta(se0, se1, rie, act_line="<act> extinguish expect: ok in 10s")
        self.assertEqual(de["status"], "ok")
        self.assertEqual(de["inv_delta"].get("water_bucket"), -1)
        self.assertEqual(de["inv_delta"].get("bucket"), 1)
        self.assertIn("fire_out", de["world_tags"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
