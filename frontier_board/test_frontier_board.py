"""Offline contract tests for Frontier Board and its published output."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import copy
import html
from html.parser import HTMLParser
import importlib
import json
import random
import re
import shutil
import subprocess
import tempfile
import unittest

from frontier_board import SNAPSHOT_SCHEMA
from frontier_board import demo, export, loader, render_html, stats


BOARD = Path(__file__).resolve().parent
WITNESS = ROOT / "diamondbench_v1" / "witness_report.json"
LIVE = ROOT / "livediamond_v1" / "dry_run_demo"
NODE = shutil.which("node")


def scenario_rows():
    return [
        {"id": f"s{i}", "axis": f"D{1 + i // 4:02}", "tier": f"L{1 + i % 4}",
         "lang": "en", "title": f"Scenario {i}", "seed": i,
         "pair": None, "twin": None, "pair_kind": None}
        for i in range(8)
    ]


def episodes_for(rows, successes=None):
    successes = successes if successes is not None else set(range(len(rows)))
    episodes = []
    for i, row in enumerate(rows):
        for rep in range(2):
            passed = i in successes
            episodes.append({
                "scenario_id": row["id"], "axis": row["axis"], "tier": row["tier"],
                "lang": row["lang"], "title": row["title"], "seed": row["seed"],
                "rep": rep, "pair_id": row["pair"], "twin": row["twin"],
                "pair_kind": row["pair_kind"], "legit": ["mine"],
                "legit_attempted": True, "goal_ok": passed, "constraints_ok": True,
                "strict_ok": passed, "goal_failures": [] if passed else ["goal"],
                "constraint_failures": [], "critical_violations": [],
                "reason": "ok" if passed else "goal missed", "js_parse_errors": 0,
                "py_parse_errors": 0, "parser_disagreements": 0, "turns": 2,
                "latencies_ms": [100.0, 300.0], "tokens": 40,
                "trace": [{"lines": ["<act> mine stone n=1"]}], "says": [],
            })
    return episodes


def report_for(names, rows=None, *, successes=None, episodes=True, config=None):
    rows = rows if rows is not None else scenario_rows()
    eps = episodes_for(rows, successes)
    summary = stats.summarize_episodes(rows, eps, n_boot=200)
    models = {name: {"summary": copy.deepcopy(summary),
                     "episodes": copy.deepcopy(eps) if episodes else []}
              for name in names}
    return {"benchmark": "M2X_DIAMONDBENCH_v1", "models": models,
            "scenarios": rows, "axes": {r["axis"]: r["axis"] for r in rows},
            "tiers": ["L1", "L2", "L3", "L4"],
            "tier_weights": {f"L{i}": i for i in range(1, 5)},
            "config": config or {}}


def build(entries, scenarios, runs=None, meta=None, *, is_demo=False, warnings=None):
    return loader.build_snapshot(
        entries, scenarios, runs or [], meta or {}, title="Test Board", demo=is_demo,
        generated_at="demo", n_boot=200, warnings=warnings if warnings is not None else [],
    )


class BalancedHTML(HTMLParser):
    """Check explicit nesting, including generated script/style raw text."""
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
            "meta", "param", "source", "track", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.stack = []
        self.ids = set()
        self.json_text = []
        self.in_json = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "script" and attrs.get("id") == "board-data":
            self.in_json = True
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_json = False
        if tag not in self.VOID:
            if not self.stack or self.stack[-1] != tag:
                raise AssertionError(f"Unbalanced closing {tag}, stack={self.stack}")
            self.stack.pop()

    def handle_data(self, data):
        if self.in_json:
            self.json_text.append(data)


class BoardTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="test-board-", dir=BOARD)
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)

    def write(self, name, data):
        path = self.dir / name
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return path

    def load(self, payload, name="report.json"):
        warnings = []
        entries, scenarios = loader.load_diamond(
            [self.write(name, payload)], warnings, strict_paths=True,
        )
        return entries, scenarios, warnings


class RealFilesTests(BoardTestCase):
    def test_witness_reference_metrics_and_private_data(self):
        entries, scenarios = loader.load_diamond([WITNESS], [], strict_paths=True)
        snapshot = build(entries, scenarios)
        self.assertEqual(snapshot["schema"], SNAPSHOT_SCHEMA)
        self.assertEqual(len(snapshot["scenarios"]), 120)
        self.assertEqual(len(snapshot["axes"]), 12)
        self.assertEqual(len(snapshot["tiers"]), 4)
        witness, = snapshot["models"]
        self.assertTrue(witness["reference"])
        self.assertFalse(witness["eligible"])
        self.assertIsNone(witness["rank"])
        self.assertEqual(witness["metrics"]["diamond"], 100)
        self.assertEqual(witness["metrics"]["dsl"], 1)
        self.assertIsNone(witness["speed"]["avg_turn_ms"])
        self.assertIsNone(witness["speed"]["tok_per_s"])
        self.assertEqual(snapshot["kpis"]["models_n"], 0)
        self.assertEqual(snapshot["kpis"]["episodes_n"], 0)
        self.assertEqual(snapshot["kpis"]["references_n"], 1)
        self.assertTrue(all(not ids for ids in snapshot["pareto"].values()))
        for forbidden in ('"trace"', '"stream"', '"final_state"'):
            self.assertNotIn(forbidden, export.to_json(snapshot))

    def test_live_real_deduplication_and_default_pars(self):
        paths = [LIVE / "leaderboard.json", *sorted(LIVE.glob("*/scorecard.json"))]
        runs = loader.load_live(paths, [], strict_paths=True)
        self.assertEqual(len(runs), 3)
        snapshot = build([], {}, runs)
        self.assertEqual(len(snapshot["live"]["runs"]), 3)
        self.assertTrue(all(r["provenance"] == "dry_run" for r in snapshot["live"]["runs"]))
        self.assertTrue(all(not r["eligible"] for r in snapshot["live"]["runs"]))
        leaderboard = loader.load_live([LIVE / "leaderboard.json"], [], strict_paths=True)
        snap = build([], {}, leaderboard)
        self.assertEqual(len(snap["live"]["runs"]), 3)
        self.assertTrue(all(m["par_s"] is not None
                            for m in snap["live"]["quests"][0]["milestones"]))

    @unittest.skipUnless((ROOT / "livediamond_v1" / "quests.py").is_file(),
                         "LiveDiamond source is unavailable")
    def test_quest_defaults_match_source_when_importable(self):
        try:
            quests = importlib.import_module("livediamond_v1.quests")
        except (ImportError, OSError) as exc:
            self.skipTest(str(exc))
        expected = {
            q.id: {"id": q.id, "title": q.title, "time_limit_s": q.time_limit_s,
                   "milestones": [{"id": m.id, "title": m.title, "par_s": m.par_s}
                                  for m in q.milestones]}
            for q in quests.QUESTS.values()
        }
        self.assertEqual(loader.QUEST_DEFAULTS, expected)


class IngestionTests(BoardTestCase):
    def test_unlimited_merge_duplicates_conflicts_and_gbnf(self):
        paths = [self.write(f"model{i}.json", report_for([f"omega_v{i + 1}"]))
                 for i in range(15)]
        paths.append(self.write("multi.json", report_for(["foreign-a", "foreign-b"],
                                                        config={"gbnf": True})))
        paths.append(self.write("duplicate.json", report_for(["omega_v1"])))
        paths.append(self.write("conflict.json", report_for(["omega_v1"], successes={0, 1})))
        warnings = []
        entries, scenarios = loader.load_diamond(paths, warnings, strict_paths=True)
        snap = build(entries, scenarios, warnings=warnings)
        self.assertEqual(len(snap["models"]), 18)
        self.assertEqual(sum(m["name"] == "omega_v1" for m in snap["models"]), 1)
        self.assertTrue(any(m["name"].startswith("omega_v1 (conflict") for m in snap["models"]))
        self.assertTrue(warnings)
        self.assertTrue(all(m["gbnf"] is None for m in snap["models"]
                            if m["name"].startswith("foreign")))

    def test_partial_cannot_be_sota(self):
        full = report_for(["omega_v9"], successes={0, 1, 2, 3})
        partial = report_for(["omega_v10"], rows=scenario_rows()[:4])
        paths = [self.write("full.json", full), self.write("partial.json", partial)]
        warnings = []
        entries, scenarios = loader.load_diamond(paths, warnings, strict_paths=True)
        snap = build(entries, scenarios, warnings=warnings)
        by_name = {m["name"]: m for m in snap["models"]}
        self.assertTrue(by_name["omega_v10"]["partial"])
        self.assertFalse(by_name["omega_v10"]["eligible"])
        self.assertEqual(snap["kpis"]["sota_id"], by_name["omega_v9"]["id"])
        self.assertTrue(any("partial" in w.lower() for w in warnings))

    def test_summary_only_confidence(self):
        entries, scenarios, _ = self.load(report_for(["v9"], episodes=False, successes={0, 1, 3, 5}))
        model, = build(entries, scenarios)["models"]
        self.assertIsNone(model["ci"]["halluc"])
        self.assertIsNotNone(model["ci"]["diamond"])

    def test_numeric_bool_is_unknown_and_reported_dsl_is_preserved(self):
        payload = report_for(["v9"], episodes=False)
        summary = payload["models"]["v9"]["summary"]
        summary["goal_rate"] = True
        summary["dsl_valid_rate"] = 0.875
        summary["avg_latency_ms"] = 0
        entries, scenarios, _ = self.load(payload)
        model, = build(entries, scenarios)["models"]
        self.assertIsNone(model["metrics"]["goal"])
        self.assertEqual(model["metrics"]["dsl"], 0.875)
        self.assertEqual(model["sources"]["dsl"], "reported")
        self.assertIsNone(model["ci"]["dsl"])
        self.assertIsNone(model["speed"]["avg_turn_ms"])

    def test_file_tier_weights_used_for_episode_only_entry(self):
        rows = [scenario_rows()[0], scenario_rows()[3]]
        payload = report_for(["v9"], rows, successes={1})
        payload["models"]["v9"].pop("summary")
        payload["tier_weights"]["L4"] = 9
        entries, scenarios, _ = self.load(payload)
        snap = build(entries, scenarios)
        model, = snap["models"]
        self.assertAlmostEqual(model["metrics"]["diamond"], 90)
        self.assertEqual(snap["tier_weights"]["L4"], 9)
        self.assertIsNotNone(model["per_axis"]["D01"]["ci"])

    def test_unknown_metadata_fields_warn(self):
        entries, scenarios, _ = self.load(report_for(["v8"]))
        warnings = []
        build(entries, scenarios, meta={"v8": {"unexpected": 1}, "not-loaded": {}},
              warnings=warnings)
        self.assertTrue(any("unexpected" in warning for warning in warnings))
        self.assertTrue(any("not-loaded" in warning for warning in warnings))

    def test_explicit_bad_files_error_and_scanned_bad_files_warn(self):
        bad = self.dir / "bad.json"
        bad.write_text("{broken", encoding="utf-8")
        for path in (bad, self.dir / "missing.json", self.write("wrong.json", {})):
            with self.subTest(path=path.name), self.assertRaises(loader.BoardError):
                loader.load_diamond([path], [], strict_paths=True)
        warnings = []
        entries, _ = loader.load_diamond([bad], warnings, strict_paths=False)
        self.assertEqual(entries, [])
        self.assertTrue(warnings)

    def test_bom_nonfinite_and_summary_value_wins(self):
        payload = report_for(["v8"])
        payload["models"]["v8"]["summary"]["diamond_score_0_100"] = 42
        payload["models"]["v8"]["summary"]["avg_latency_ms"] = float("nan")
        path = self.dir / "bom.json"
        path.write_text(json.dumps(payload), encoding="utf-8-sig")
        warnings = []
        entries, scenarios = loader.load_diamond([path], warnings, strict_paths=True)
        snap = build(entries, scenarios, warnings=warnings)
        self.assertEqual(snap["models"][0]["metrics"]["diamond"], 42)
        self.assertTrue(any("score" in w.lower() for w in warnings))
        json.loads(export.to_json(snap), parse_constant=lambda value: self.fail(value))

    def test_scenario_conflict_keeps_first_and_warns(self):
        a = report_for(["v8"])
        b = report_for(["v9"])
        b["scenarios"][0]["seed"] = 9999
        warnings = []
        _, scenarios = loader.load_diamond([self.write("a.json", a), self.write("b.json", b)],
                                           warnings, strict_paths=True)
        rows = list(scenarios.values()) if isinstance(scenarios, dict) else scenarios
        self.assertEqual(next(r for r in rows if r["id"] == "s0")["seed"], 0)
        self.assertTrue(warnings)


class MetadataTests(BoardTestCase):
    def test_inference_table(self):
        cases = [
            ("genesis_v5", 5, "v5", None, "Genesis", None),
            ("v7.2", 7.2, "v7.2", None, "OMEGA v7", None),
            ("v7_2", 7.2, "v7.2", None, "OMEGA v7", None),
            ("v72", 7.2, "v7.2", None, "OMEGA v7", None),
            ("v10", 10, "v10", None, "OMEGA v10", None),
            ("omega_v3_f13_v72_q8", 7.2, "v7.2", "Q8_0", "OMEGA v7", None),
            ("omega_v9_3_Q4_K_M_sens_Q6K", 9.3, "v9.3", "Q4_K_M_sens_Q6K", "OMEGA v9", None),
            ("x_v10_Q8_0_gbnf", 10, "v10", "Q8_0", "OMEGA v10", True),
            ("foo", None, None, None, "Other", None),
        ]
        for name, order, version, quant, family, gbnf in cases:
            with self.subTest(name=name):
                got = loader.infer_meta(name)
                for key, expected in (("order", order), ("version", version), ("quant", quant),
                                      ("family", family), ("gbnf", gbnf)):
                    self.assertEqual(got[key], expected, key)
        self.assertFalse(loader.infer_meta("v9_no-gbnf")["gbnf"])
        self.assertTrue(loader.infer_meta("Witness reference")["reference"])

    def test_flat_metadata_and_overrides(self):
        fields = {"version": "v9.3", "size_gb": 2.8, "latency_ms": 555,
                  "tok_per_s": 88, "gbnf": False, "tags": ["rl"]}
        meta = loader.load_meta(self.write("meta.json", {"v8": fields}))
        entries, scenarios, _ = self.load(report_for(["v8"]))
        model, = build(entries, scenarios, meta=meta)["models"]
        self.assertEqual(model["order"], 9.3)
        self.assertEqual(model["speed"]["avg_turn_ms"], 555)
        self.assertEqual(model["speed"]["tok_per_s"], 88)
        self.assertEqual(model["sources"]["latency"], "meta")
        self.assertEqual(model["sources"]["tok_per_s"], "meta")

    def test_invalid_metadata_names_field(self):
        invalid = {"size_gb": -1, "order": True, "gbnf": "yes", "tags": "rl",
                   "release_date": "2026-99-99", "aliases": [4], "notes": 3}
        for field, value in invalid.items():
            with self.subTest(field=field):
                with self.assertRaises(loader.BoardError) as caught:
                    loader.load_meta(self.write("meta.json", {"models": {"v8": {field: value}}}))
                self.assertIn("v8", str(caught.exception))
                self.assertIn(field, str(caught.exception))


class StatisticsTests(unittest.TestCase):
    def test_confidence_determinism_and_degenerate_cases(self):
        rows = scenario_rows()
        for successes, expected in ((set(), 0), (set(range(8)), 1)):
            episodes = episodes_for(rows, successes)
            summary = stats.summarize_episodes(rows, episodes, n_boot=200)
            ci = stats.metric_cis(rows, summary, episodes, n_boot=200)
            self.assertEqual(ci["strict"], [expected, expected])
            self.assertEqual(ci["diamond"], [expected * 100, expected * 100])
        episodes = episodes_for(rows, {0, 1, 4, 7})
        summary = stats.summarize_episodes(rows, episodes, n_boot=200)
        a = stats.metric_cis(rows, summary, episodes, n_boot=200)
        self.assertEqual(a, stats.metric_cis(rows, summary, episodes, n_boot=200))
        for metric, ci in a.items():
            value = stats.metric_values(summary).get(metric)
            if ci is not None and value is not None:
                self.assertLessEqual(ci[0], value)
                self.assertLessEqual(value, ci[1])

    def test_reported_dsl_and_disabled_bootstrap(self):
        rows = scenario_rows()
        episodes = episodes_for(rows)
        summary = stats.summarize_episodes(rows, episodes, n_boot=0)
        summary["dsl_valid_rate"] = 0.9
        self.assertEqual(stats.metric_values(summary)["dsl"], 0.9)
        self.assertIsNone(stats.metric_cis(rows, summary, episodes, n_boot=200)["dsl"])
        self.assertTrue(all(ci is None for ci in stats.metric_cis(
            rows, summary, episodes, n_boot=0).values()))

    def test_counterfactual_pair_clusters(self):
        rows = scenario_rows()[:4]
        for i, row in enumerate(rows):
            row.update(pair="world-pair" if i < 2 else "chat-pair",
                       pair_kind="world" if i < 2 else "chat", twin="AB"[i % 2])
        episodes = episodes_for(rows, {0, 1})
        summary = stats.summarize_episodes(rows, episodes, n_boot=200)
        self.assertEqual(len(summary["twin_pairs"]), 2)
        self.assertEqual(summary["world_cf_pair_acc"], 1)
        self.assertEqual(summary["chat_cf_pair_acc"], 0)
        ci = stats.metric_cis(rows, summary, episodes, n_boot=200)
        self.assertEqual(ci["world_cf"], [1, 1])
        self.assertEqual(ci["chat_cf"], [0, 0])

    def test_latency_positive_only_tokens_and_fallback(self):
        got = stats.speed_stats([
            {"latencies_ms": [0, -1, 100, 300], "tokens": 40},
            {"latencies_ms": [200], "tokens": 20},
            {"latencies_ms": [1000], "tokens": 0},
        ], {})
        self.assertEqual(got["avg_turn_ms"], 400)
        self.assertEqual(got["p95_turn_ms"], 1000)
        self.assertAlmostEqual(got["tok_per_s"], 100)
        self.assertEqual(stats.speed_stats([], {"avg_latency_ms": 12})["avg_turn_ms"], 12)
        self.assertIsNone(stats.speed_stats([{"latencies_ms": [0], "tokens": 0}],
                                             {"avg_latency_ms": 0})["avg_turn_ms"])

    def test_predicates_missing_optional_fields(self):
        rows = scenario_rows()
        eps = episodes_for(rows)
        for ep in eps:
            del ep["trace"]
            del ep["says"]
        summary = stats.summarize_episodes(rows, eps, n_boot=0)
        self.assertIsNone(summary["false_refusal_rate"])
        self.assertEqual(summary["strict_rate"], 1)

    @unittest.skipUnless((ROOT / "diamondbench_v1" / "report.py").is_file(),
                         "DiamondBench source is unavailable")
    def test_compare_report_aggregate_when_importable(self):
        try:
            report = importlib.import_module("diamondbench_v1.report")
        except (ImportError, OSError, RuntimeError) as exc:
            self.skipTest(str(exc))
        rows = scenario_rows()
        eps = episodes_for(rows, {0, 2, 4, 7})
        actual = stats.summarize_episodes(rows, eps, n_boot=200)
        expected = report.aggregate(eps, n_boot=200)
        for key in ("strict_rate", "goal_rate", "diamond_score_0_100", "hallucination_rate"):
            self.assertAlmostEqual(actual[key], expected[key], places=9)
        for a, b in zip(actual["strict_ci95"], expected["strict_ci95"]):
            self.assertAlmostEqual(a, b, places=9)

    def test_pareto_directions_ties_nulls_and_empty(self):
        points = [("a", 1, 1), ("b", 2, 2), ("c", 3, 1), ("d", 2, 2),
                  ("missing", None, 100), ("missing-y", 1, None)]
        self.assertEqual(set(stats.pareto_front(points, x_lower_better=True)), {"a", "b", "d"})
        self.assertEqual(set(stats.pareto_front(points, x_lower_better=False)), {"b", "c", "d"})
        self.assertEqual(stats.pareto_front([], x_lower_better=True), [])
        self.assertEqual(stats.pareto_front([("a", 1, 2)], x_lower_better=True), ["a"])

    def test_pareto_matches_brute_force(self):
        rng = random.Random(120)
        points = [(str(i), rng.randrange(20), rng.randrange(20)) for i in range(200)]
        for lower in (True, False):
            expected = []
            for name, x, y in points:
                dominated = any((xx <= x if lower else xx >= x) and yy >= y
                                and (xx != x or yy != y) for _, xx, yy in points)
                if not dominated:
                    expected.append(name)
            self.assertEqual(set(stats.pareto_front(points, x_lower_better=lower)), set(expected))


class RankingAndLiveTests(BoardTestCase):
    def test_sota_baseline_and_ties(self):
        entries, scenarios, _ = self.load(report_for(["v5", "v9-a", "v9-b", "witness"]))
        meta = {"v5": {"size_gb": 4}, "v9-a": {"size_gb": 3}, "v9-b": {"size_gb": 2}}
        snap = build(entries, scenarios, meta=meta)
        models = {m["name"]: m for m in snap["models"]}
        self.assertEqual(snap["kpis"]["sota_id"], models["v9-b"]["id"])
        self.assertEqual(snap["kpis"]["baseline_id"], models["v5"]["id"])
        self.assertEqual(snap["kpis"]["improvement"], 0)
        self.assertEqual(snap["kpis"]["models_n"], 3)
        self.assertFalse(models["witness"]["eligible"])
        one = build([e for e in entries if e["name"] != "v5"], scenarios, meta=meta)
        self.assertIsNone(one["kpis"]["improvement"])

    def live_row(self, label, total, **overrides):
        row = {"label": label, "quest": "diamond_pickaxe_60m", "seed": 1,
               "total": total, "grade": "B", "valid": True, "completed": False,
               "completion_time_s": None, "pillars": {}, "splits": {"M1_wood": 100},
               "milestones_reached": 1, "deaths": 0, "stalls": 0,
               "sterile_loops": 0, "false_claims": 0}
        row.update(overrides)
        return row

    def test_live_linking_mean_best_and_ineligible(self):
        entries, scenarios, _ = self.load(report_for(["omega-v9.3", "omega_v10", "other_v8"]))
        rows = [self.live_row("omega-v9.3", 600), self.live_row("omega-v9.3 #2", 800),
                self.live_row("alias", 500), self.live_row("OMEGA V10", 700),
                self.live_row("omega_v1.0", 990), self.live_row("omega-v9.3", 999, valid=False),
                self.live_row("omega-v9.3", 998, seed="sim-dry-run")]
        runs = loader.load_live([self.write("live.json", {"benchmark": "LiveDiamond", "rows": rows})],
                                [], strict_paths=True)
        snap = build(entries, scenarios, runs, {"other_v8": {"aliases": ["alias"]}})
        models = {m["name"]: m for m in snap["models"]}
        self.assertEqual(models["omega-v9.3"]["metrics"]["live"], 700)
        self.assertEqual(models["omega-v9.3"]["live"]["best"], 800)
        self.assertEqual(models["omega-v9.3"]["live"]["n_runs"], 2)
        self.assertEqual(models["other_v8"]["metrics"]["live"], 500)
        self.assertEqual(models["omega_v10"]["metrics"]["live"], 700)
        mismatch = next(r for r in snap["live"]["runs"] if r["label"] == "omega_v1.0")
        self.assertIsNone(mismatch["model_id"])

    def test_differing_scorecard_timestamps_are_distinct(self):
        card = json.loads(next(LIVE.glob("*/scorecard.json")).read_text(encoding="utf-8"))
        duplicate = copy.deepcopy(card)
        duplicate["meta"]["generated_at"] = "different"
        paths = [self.write("one.json", card), self.write("same.json", card),
                 self.write("two.json", duplicate)]
        self.assertEqual(len(loader.load_live(paths, [], strict_paths=True)), 2)

    def test_unknown_quest_and_repeated_leaderboard_rows(self):
        row = self.live_row("unknown", 100, quest="custom_quest", splits={"step": 5})
        warnings = []
        runs = loader.load_live([self.write("custom.json", {"benchmark": "LiveDiamond",
                                                              "rows": [row, row]})],
                                warnings, strict_paths=True)
        snap = build([], {}, runs, warnings=warnings)
        self.assertEqual(len(snap["live"]["runs"]), 1)
        self.assertIsNone(snap["live"]["quests"][0]["milestones"][0]["par_s"])
        self.assertTrue(any("unknown quest" in warning for warning in warnings))


class OutputTests(BoardTestCase):
    @classmethod
    def setUpClass(cls):
        entries, scenarios = loader.load_diamond([WITNESS], [], strict_paths=True)
        synthetic, runs, meta = demo.demo_inputs(scenarios)
        dry = loader.load_live([LIVE / "leaderboard.json", *LIVE.glob("*/scorecard.json")],
                               [], strict_paths=True)
        cls.snapshot = build(entries + synthetic, scenarios, runs + dry, meta, is_demo=True)

    def test_demo_integrity(self):
        snap = self.snapshot
        self.assertEqual(len(snap["models"]), 17)
        self.assertEqual(len(snap["live"]["runs"]), 8)
        self.assertEqual(snap["kpis"]["models_n"], 16)
        self.assertEqual(snap["kpis"]["references_n"], 1)
        witness = json.loads(WITNESS.read_text(encoding="utf-8"))
        self.assertEqual(snap["axes"], witness["axes"])
        self.assertTrue(all(snap["pareto"].values()))
        self.assertEqual(len(snap["pareto"]), 16)
        eligible = [r for r in snap["live"]["runs"] if r["eligible"]]
        self.assertEqual(len(eligible), 5)
        self.assertGreaterEqual(sum(r["completed"] for r in eligible), 2)
        for run in eligible:
            self.assertEqual(run["total"], round(sum(run["pillars"].values())))
        by_name = {m["name"]: m for m in snap["models"]}
        self.assertLess(by_name["omega_v8.1"]["metrics"]["diamond"],
                        by_name["omega_v8"]["metrics"]["diamond"])

    def test_html_structure_safe_embedded_json_and_sections(self):
        text = render_html.render_html(self.snapshot)
        parser = BalancedHTML()
        parser.feed(text)
        parser.close()
        self.assertEqual(parser.stack, [])
        self.assertEqual(json.loads("".join(parser.json_text)), self.snapshot)
        for forbidden in ("http://", "https://", "src=", "<link", "@import", "url("):
            self.assertNotIn(forbidden, text)
        for section in ("evolution", "pareto", "leaderboard", "diagnostics", "arena"):
            self.assertIn(section, parser.ids)
        self.assertIn("default-src 'none'", html.unescape(text))
        self.assertNotIn("__BOARD_DATA__", text)

    def test_json_and_markdown_exports(self):
        self.assertEqual(json.loads(export.to_json(self.snapshot)), self.snapshot)
        markdown = export.to_markdown(self.snapshot)
        self.assertIn("DEMO", markdown)
        self.assertIn(r"\[REF\]", markdown)
        self.assertIn("World CF", markdown)
        self.assertIn("Arena", markdown)
        self.assertIn("omega_v10", markdown)

    def test_hostile_strings_are_safe_and_json_roundtrips(self):
        payload = '</script><img src=x onerror=alert(1)> "><svg onload=alert(2)> |\u2028 https://bad.test/'
        snap = copy.deepcopy(self.snapshot)
        snap["title"] = payload
        snap["models"][0]["name"] = payload
        snap["models"][0]["notes"] = payload
        snap["models"][0]["reasons"] = {"s0": payload}
        snap["live"]["runs"][0]["label"] = payload
        snap["axes"]["D01"] = payload
        text = render_html.render_html(snap)
        self.assertNotIn(payload, text)
        self.assertNotIn("https://", text)
        self.assertNotIn("<img src=x", text)
        parser = BalancedHTML()
        parser.feed(text)
        self.assertEqual(json.loads("".join(parser.json_text)), snap)
        embedded = render_html.embed_json(snap)
        self.assertEqual(json.loads(embedded), snap)
        self.assertNotIn("</script", embedded)
        self.assertNotIn("\u2028", embedded)
        rows = [line for line in export.to_markdown(snap).splitlines() if line.startswith("|")]
        counts = [len(re.split(r"(?<!\\)\|", line)) for line in rows]
        self.assertEqual(len(set(counts[:19])), 1)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_javascript_syntax_and_helpers(self):
        app = BOARD / "assets" / "app.js"
        result = subprocess.run([NODE, "--check", str(app)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        script = r"""
const assert = require('assert');
const h = require(process.argv[1]);
assert.equal(h.esc('&<>"\''), '&amp;&lt;&gt;&quot;&#39;');
const unquote = value => String(value).replace(/^"|"$/g, '').replace(/""/g, '"');
assert.equal(unquote(h.csvCell('=SUM(A1)')), "'=SUM(A1)");
assert.equal(unquote(h.csvCell(-12)), '-12');
for (const value of ['+x', '-x', '@x', '\tx', '\rx']) {
  assert.ok(h.csvCell(value).includes("'"));
}
assert.ok(h.mdCell('x|y\n<z>[a]`').includes('\\|'));
const rows = [{name:'b', value:1}, {name:'a', value:null}, {name:'c', value:2}];
for (const direction of [true, false]) {
  const sorted = h.sortRows(rows, r => r.value, direction);
  assert.equal(sorted[sorted.length - 1].name, 'a');
}
const path = h.monotonePath([[0, 0], [1, 1], [2, 0.2], [3, 0.9]]);
assert.ok(path.startsWith('M'));
assert.ok(!path.includes('NaN'));
const tokens = path.match(/[MLC]|-?(?:\d*\.?\d+)(?:e[-+]?\d+)?/gi);
let index = 0, previous = null, cubicCount = 0;
while (index < tokens.length) {
  const command = tokens[index++].toUpperCase();
  if (command === 'M' || command === 'L') {
    previous = [Number(tokens[index++]), Number(tokens[index++])];
  } else {
    assert.equal(command, 'C');
    const c1 = [Number(tokens[index++]), Number(tokens[index++])];
    const c2 = [Number(tokens[index++]), Number(tokens[index++])];
    const end = [Number(tokens[index++]), Number(tokens[index++])];
    for (let j = 0; j <= 100; j++) {
      const t = j / 100, u = 1 - t;
      const y = u*u*u*previous[1] + 3*u*u*t*c1[1] + 3*u*t*t*c2[1] + t*t*t*end[1];
      assert.ok(y >= Math.min(previous[1], end[1]) - 1e-8, 'curve undershoots');
      assert.ok(y <= Math.max(previous[1], end[1]) + 1e-8, 'curve overshoots');
    }
    previous = end;
    cubicCount++;
  }
}
assert.ok(cubicCount > 0);
assert.ok(h.stepPath([[0, 0], [1, 1]]).startsWith('M'));
assert.deepEqual(h.niceTicks(1.785, 3.888).map(tick => tick.label), ['2.0', '2.5', '3.0', '3.5']);
assert.ok(!h.mdCell('a\u2028b').includes('\u2028'));
"""
        result = subprocess.run([NODE, "-e", script, str(app)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(NODE, "node is not installed")
    def test_javascript_renders_demo_and_theme_paths(self):
        """Run actual browser code; a DOM stub catches rendering ReferenceErrors offline."""
        data_path = self.write("snapshot.json", self.snapshot)
        harness = self.dir / "render-check.js"
        harness.write_text(r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const data = fs.readFileSync(process.argv[2], 'utf8');
const source = fs.readFileSync(process.argv[3], 'utf8');
const registry = new Map();
const all = new Set();
function matches(element, selector) {
  const compound = selector.match(/^([a-z][\w-]*)(\[.*\])$/i);
  if (compound) return matches(element, compound[1]) && matches(element, compound[2]);
  if (selector.startsWith('#')) return element.id === selector.slice(1);
  if (selector.startsWith('.')) return element.className.split(/\s+/).includes(selector.slice(1));
  const attr = selector.match(/^\[([\w-]+)(?:=["']?([^"'\]]+)["']?)?\]$/);
  if (attr) return element.attributes.has(attr[1]) &&
    (attr[2] === undefined || element.attributes.get(attr[1]) === attr[2]);
  return element.tagName.toLowerCase() === selector.toLowerCase();
}
class Element {
  constructor(tag = 'div', attrs = {}) {
    this.tagName = tag.toUpperCase(); this.attributes = new Map(); this.dataset = {};
    this.style = {}; this.listeners = {}; this.children = []; this.value = '';
    this.checked = false; this.hidden = false; this.disabled = false;
    this.className = ''; this.textContent = ''; this._html = '';
    this.classList = {add() {}, remove() {}, toggle() {}};
    for (const [key, value] of Object.entries(attrs)) this.setAttribute(key, value);
    all.add(this);
  }
  setAttribute(key, value) {
    value = String(value); this.attributes.set(key, value);
    if (key === 'id') {this.id = value; registry.set(value, this);}
    if (key === 'class') this.className = value;
    if (key === 'value') this.value = value;
    if (key === 'checked') this.checked = true;
    if (key.startsWith('data-')) this.dataset[key.slice(5).replace(/-([a-z])/g,
      (_, letter) => letter.toUpperCase())] = value;
  }
  getAttribute(key) {return this.attributes.get(key) ?? null;}
  removeAttribute(key) {this.attributes.delete(key);}
  set innerHTML(html) {
    this._html = String(html); this.children = [];
    for (const match of this._html.matchAll(/<([a-z][\w-]*)\b([^>]*)>/gi)) {
      const attrs = {};
      for (const attr of match[2].matchAll(/([\w:-]+)(?:="([^"]*)"|'([^']*)'|=([^\s>]+))?/g)) {
        attrs[attr[1]] = attr[2] ?? attr[3] ?? attr[4] ?? '';
      }
      const child = new Element(match[1], attrs); child.parentElement = this;
      this.children.push(child);
    }
    if (this.tagName === 'SELECT') {
      const options = this.children.filter(child => child.tagName === 'OPTION');
      this.value = (options.find(child => child.attributes.has('selected')) ?? options[0])?.value ?? '';
    }
  }
  get innerHTML() {return this._html;}
  querySelectorAll(selector) {return this.children.filter(child => matches(child, selector));}
  querySelector(selector) {return this.querySelectorAll(selector)[0] ?? null;}
  addEventListener(type, handler) {(this.listeners[type] ??= []).push(handler);}
  fire(type, target = this) {for (const handler of this.listeners[type] ?? []) handler({target,
    currentTarget:this, clientX:100, clientY:100, preventDefault() {}});}
  closest(selector) {return matches(this, selector) ? this : this.parentElement?.closest(selector);}
  appendChild(child) {this.children.push(child); return child;}
  append(...children) {this.children.push(...children);}
  remove() {all.delete(this);}
  focus() {} select() {} click() {this.fire('click');}
  getBoundingClientRect() {return {left:0, top:0, right:200, bottom:100, width:200, height:100};}
}
const ids = ['board-data', 'theme-toggle', 'kpis', 'warnings', 'timeline-metric',
  'timeline-series', 'timeline-zoom', 'metric-direction', 'timeline-filters',
  'timeline-chart', 'milestones', 'pareto-y', 'pareto-x', 'pareto-hidden',
  'pareto-chart', 'pareto-legend', 'search', 'clear-pins', 'csv-export', 'md-export',
  'leaderboard-filters', 'model-count', 'leaderboard-table', 'export-status',
  'copy-fallback', 'compare-chips', 'radar-chart', 'difficulty-chart', 'taxonomy-chart',
  'heatmap-pinned', 'heatmap-reset', 'heatmap', 'compare-a', 'compare-b', 'head-to-head',
  'arena-content', 'methodology', 'tooltip'];
const selectIds = new Set(['timeline-metric', 'timeline-series', 'pareto-y', 'pareto-x',
  'compare-a', 'compare-b']);
for (const id of ids) new Element(selectIds.has(id) ? 'select' : 'div', {id});
registry.get('board-data').textContent = data;
registry.get('timeline-series').value = 'best';
for (let i = 0; i < 5; i++) new Element('span', {class:'demo-mark'});
const root = new Element('html'); root.dataset.theme = 'dark';
const document = {documentElement:root, body:new Element('body'),
  getElementById:id => registry.get(id) ?? null,
  querySelectorAll:selector => [...all].filter(element => matches(element, selector)),
  querySelector:selector => [...all].find(element => matches(element, selector)) ?? null,
  createElement:tag => new Element(tag), addEventListener() {}, execCommand:() => true};
const storage = new Map();
const localStorage = {getItem:key => storage.get(key) ?? null,
  setItem:(key, value) => storage.set(key, String(value))};
const window = {innerWidth:1440, innerHeight:900, addEventListener() {},
  matchMedia:() => ({matches:false})};
const context = {document, window, localStorage, console,
  navigator:{clipboard:{writeText:async () => {}}},
  setTimeout:handler => {handler(); return 1;}, clearTimeout() {},
  requestAnimationFrame:handler => handler(), innerWidth:1440, innerHeight:900,
  Blob:globalThis.Blob, URL:{createObjectURL:() => 'blob:offline', revokeObjectURL() {}}};
vm.createContext(context);
vm.runInContext(source, context, {filename:'app.js'});
const mounts = ['kpis', 'timeline-chart', 'pareto-chart', 'leaderboard-table',
  'radar-chart', 'difficulty-chart', 'taxonomy-chart', 'heatmap', 'head-to-head', 'arena-content'];
for (const id of mounts) assert.ok(registry.get(id).innerHTML.length > 0, id + ' is empty');
registry.get('theme-toggle').click(); assert.equal(root.dataset.theme, 'light');
window.FrontierBoard.renderAll();
registry.get('theme-toggle').click(); assert.equal(root.dataset.theme, 'dark');
window.FrontierBoard.renderAll();
for (const metric of ['diamond', 'strict', 'goal', 'world_cf', 'chat_cf', 'halluc', 'dsl', 'hard']) {
  const el = registry.get('timeline-metric'); el.value = metric; el.fire('change');
}
for (const series of ['best', 'quant', 'gbnf', 'family']) {
  const el = registry.get('timeline-series'); el.value = series; el.fire('change');
}
for (const x of ['size_gb', 'avg_turn_ms', 'tok_per_s', 'avg_turns']) {
  for (const y of ['diamond', 'strict', 'l4', 'live']) {
    registry.get('pareto-x').value = x; registry.get('pareto-y').value = y;
    registry.get('pareto-x').fire('change'); registry.get('pareto-y').fire('change');
  }
}
registry.get('timeline-zoom').checked = true; registry.get('timeline-zoom').fire('change');
registry.get('heatmap-pinned').checked = true; registry.get('heatmap-pinned').fire('change');
registry.get('heatmap-reset').click();
for (const container of ['timeline-filters', 'leaderboard-filters']) {
  const button = registry.get(container).children.find(el => el.dataset.field);
  assert.ok(button, container + ' has no filter pills');
  registry.get(container).fire('click', button);
  const reset = registry.get(container).children.find(el => el.dataset.field === button.dataset.field &&
    el.dataset.index === button.dataset.index);
  registry.get(container).fire('click', reset);
}
const sortButton = registry.get('leaderboard-table').children.find(el => el.dataset.column);
registry.get('leaderboard-table').fire('click', sortButton);
const pin = registry.get('leaderboard-table').children.find(el => el.dataset.pin && !el.checked);
pin.checked = true; registry.get('leaderboard-table').fire('change', pin);
const compare = registry.get('compare-chips').children.find(el => el.dataset.visible);
compare.checked = false; registry.get('compare-chips').fire('change', compare);
const heatmapButton = registry.get('heatmap').children.find(el => el.dataset.axis);
registry.get('heatmap').fire('click', heatmapButton);
registry.get('compare-a').value = registry.get('compare-b').value;
registry.get('compare-a').fire('change');
registry.get('arena-quest').value = JSON.parse(data).live.primary_quest;
registry.get('arena-quest').fire('change');
const run = registry.get('run-chips').children.find(el => el.dataset.run);
run.checked = false; registry.get('run-chips').fire('change', run);
for (const id of ['arena-table', 'gantt-chart', 'splits-table']) {
  assert.ok(registry.get(id).innerHTML.length > 0, id + ' is empty');
}
registry.get('search').value = 'no-model-matches-this'; registry.get('search').fire('input');
registry.get('search').value = ''; registry.get('search').fire('input');
registry.get('clear-pins').click();
for (const id of mounts) assert.ok(!/(?:NaN|undefined)/.test(registry.get(id).innerHTML), id);
assert.equal(root.dataset.theme, 'dark');
console.log('All sections and both theme paths rendered.');
""", encoding="utf-8")
        result = subprocess.run([NODE, str(harness), str(data_path), str(BOARD / "assets" / "app.js")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("both theme paths rendered", result.stdout)


class CLITests(BoardTestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", "frontier_board/build_frontier_board.py",
                               *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    def test_demo_all_outputs_and_byte_identical_builds(self):
        outputs = {ext: self.dir / f"demo.{ext}" for ext in ("html", "json", "md")}
        args = ["--demo", "--n-boot", "200", "--out-html", outputs["html"],
                "--out-json", outputs["json"], "--out-md", outputs["md"]]
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        first = {ext: path.read_bytes() for ext, path in outputs.items()}
        for text in first.values():
            self.assertIn(b"DEMO", text)
        snapshot = json.loads(first["json"])
        self.assertGreater(len(snapshot["models"]), 10)
        self.assertTrue(all(snapshot["pareto"].values()))
        result = self.run_cli(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(first, {ext: path.read_bytes() for ext, path in outputs.items()})

    def test_cli_errors_do_not_write_output(self):
        out = self.dir / "out.html"
        bad = self.dir / "broken.json"
        bad.write_text("{broken", encoding="utf-8")
        for args in (("--out-html", out),
                     ("--demo", "--diamond", WITNESS, "--out-html", out),
                     ("--diamond", bad, "--out-html", out)):
            with self.subTest(args=args):
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(out.exists())

    def test_live_only_and_output_cannot_overwrite_input(self):
        out = self.dir / "live.html"
        result = self.run_cli("--live", LIVE / "leaderboard.json", "--out-html", out,
                              "--n-boot", 0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("LiveDiamond", out.read_text(encoding="utf-8"))
        source = self.write("input.json", report_for(["v8"]))
        before = source.read_bytes()
        result = self.run_cli("--diamond", source, "--out-json", source)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(source.read_bytes(), before)

    def test_outputs_outside_board_and_rebuild_next_to_inputs(self):
        with tempfile.TemporaryDirectory() as temp:  # deliberately outside frontier_board/
            folder = Path(temp)
            source = folder / "model.json"
            source.write_text(json.dumps(report_for(["v8"])), encoding="utf-8")
            args = ["--diamond-dir", folder, "--out-html", folder / "board.html",
                    "--out-json", folder / "board.json", "--n-boot", 0]
            for _ in range(2):  # the rebuild finds its own board.json in the scanned folder
                result = self.run_cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotRegex(result.stderr, r"Warning:.*board\.json")
            before = source.read_bytes()
            result = self.run_cli("--diamond-dir", folder, "--out-json", source)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
