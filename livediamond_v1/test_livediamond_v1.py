"""Offline tests for LiveDiamond v1. No Minecraft server and no language model are started.

    sim/.venv/Scripts/python.exe -B -m unittest livediamond_v1/test_livediamond_v1.py -v

The live path runs against a scripted brain and a fake world. The only subprocesses are the
runner itself, a few lines of Python that pretend to be a server process, and `node` running the
bridge with a fake bot.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from livediamond_v1 import quests, report_html, scoring, session, synthetic, telemetry, world_manager  # noqa: E402
from livediamond_v1 import run_livediamond_v1 as runner  # noqa: E402

DIAMOND = quests.get_quest("diamond_pickaxe_60m")
PROFILE_ORDER = ("speedrun_pro", "steady_iron", "stalled_novice")


def temp_dir(case: unittest.TestCase) -> Path:
    holder = tempfile.TemporaryDirectory(prefix="ld_test_")
    case.addCleanup(holder.cleanup)
    return Path(holder.name)


def snap(inv=None, pos=(0, 70, 0), **extra):
    data = {"pos": list(pos), "inv": dict(inv or {}), "armor": [None] * 4, "dimension": "overworld"}
    data.update(extra)
    return data


def act(body: str, expect: str = "ok", within: str = "2m") -> str:
    return f"<act> {body} expect: {expect} in {within}"


def card_for(quest, profile: str, label: str = "", seed="sim-dry-run"):
    recorder, elapsed, reason = synthetic.replay_profile(quest, profile)
    meta = {"label": label or profile, "mode": "sim-dry-run", "seed": seed, "generated_at": "test"}
    return scoring.score_run(recorder, meta, elapsed_s=elapsed, end_reason=reason)


# ---------------------------------------------------------------------------
# Quests and milestones
# ---------------------------------------------------------------------------
class QuestCatalogTests(unittest.TestCase):
    def test_catalog_has_the_four_quests_with_valid_dags(self):
        self.assertEqual(set(quests.QUESTS), {"diamond_pickaxe_60m", "iron_knight_30m", "nether_prep_45m",
                                              "homestead_45m"})
        for quest in quests.QUESTS.values():
            quest.validate()
            self.assertIn(quest.goal_id, quest.ids)
            self.assertEqual(quest.time_limit_s, int(quest.id.rsplit("_", 1)[1][:-1]) * 60)
            self.assertLessEqual(max(m.par_s for m in quest.milestones), quest.time_limit_s)

    def test_diamond_milestones_and_pars_match_the_brief(self):
        self.assertEqual(
            [(m.id, m.par_s / 60) for m in DIAMOND.milestones],
            [("M1_wood", 2), ("M2_wood_pick", 5), ("M3_stone_pick", 10), ("M4_iron_smelt", 15),
             ("M5_iron_pick", 20), ("M6_deep_diamonds", 45), ("M7_diamond_pickaxe", 60)])
        self.assertEqual(DIAMOND.goal_id, "M7_diamond_pickaxe")
        self.assertEqual(DIAMOND.ancestors("M4_iron_smelt"), ["M1_wood", "M2_wood_pick", "M3_stone_pick"])

    def test_broken_dags_are_rejected(self):
        need = (quests.item(1, "stick"),)
        broken = {
            "prerequisite defined later": (quests.MilestoneSpec("a", "a", 10, 1, need, ("b",)),
                                           quests.MilestoneSpec("b", "b", 10, 1, need)),
            "duplicate id": (quests.MilestoneSpec("a", "a", 10, 1, need), quests.MilestoneSpec("a", "a", 10, 1, need)),
            "par above the limit": (quests.MilestoneSpec("a", "a", 999, 1, need),),
            "no requirement": (quests.MilestoneSpec("a", "a", 10, 1, ()),),
        }
        for label, milestones in broken.items():
            with self.subTest(label), self.assertRaises(ValueError):
                quests.QuestSpec("q", "q", 100, "", "", milestones, "a").validate()
        with self.assertRaises(KeyError):
            quests.get_quest("kill_the_dragon_5m")


class ProgressTrackerTests(unittest.TestCase):
    def play_diamond_run(self):
        tracker = quests.ProgressTracker(DIAMOND)
        self.assertFalse(tracker.set_baseline(snap()))
        steps = [
            (90, snap({"oak_log": 5})),
            (240, snap({"oak_planks": 8, "crafting_table": 1, "wooden_pickaxe": 1})),
            (500, snap({"cobblestone": 20, "stone_pickaxe": 1})),
            (800, snap({"furnace": 1, "iron_ingot": 3, "cobblestone": 12, "stone_pickaxe": 1})),
            (900, snap({"iron_pickaxe": 1})),
            (2000, snap({"iron_pickaxe": 1, "diamond": 4}, pos=(10, -52, 10))),
            (2100, snap({"iron_pickaxe": 1, "diamond": 1, "diamond_pickaxe": 1}, pos=(10, -52, 10))),
        ]
        for t, snapshot in steps:
            tracker.observe(snapshot, t)
        return tracker

    def test_diamond_splits_are_exact_and_follow_the_dag(self):
        tracker = self.play_diamond_run()
        self.assertEqual(tracker.split_order, DIAMOND.ids)
        self.assertEqual([tracker.splits[i].elapsed_s for i in DIAMOND.ids], [90, 240, 500, 800, 900, 2000, 2100])
        self.assertFalse(any(s.implied for s in tracker.splits.values()))
        self.assertAlmostEqual(tracker.splits["M1_wood"].ratio_to_par, 0.75)
        self.assertTrue(tracker.completed)
        self.assertEqual(tracker.completion_time_s, 2100)
        report = tracker.report()
        self.assertEqual([m["elapsed_s"] for m in report], sorted(m["elapsed_s"] for m in report))
        self.assertEqual(report[0]["par_ratio"], 0.75)

    def test_a_split_is_latched_and_never_rewritten(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap({"oak_planks": 4}), 30)  # logs or planks both count
        tracker.observe(snap({}), 60)
        tracker.observe(snap({"oak_log": 40}), 600)
        self.assertEqual(tracker.splits["M1_wood"].elapsed_s, 30)
        self.assertEqual(tracker.report()[0]["progress"], 1.0)

    def test_a_later_milestone_credits_its_ancestors_as_implied(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap({"oak_log": 4}), 60)
        new = tracker.observe(snap({"iron_pickaxe": 1, "furnace": 1, "iron_ingot": 3, "stone_pickaxe": 1,
                                    "cobblestone": 3}), 400)
        self.assertEqual([s.milestone_id for s in new],
                         ["M2_wood_pick", "M3_stone_pick", "M4_iron_smelt", "M5_iron_pick"])
        self.assertTrue(tracker.splits["M2_wood_pick"].implied)
        self.assertFalse(tracker.splits["M5_iron_pick"].implied)
        self.assertFalse(tracker.completed)

    def test_crafted_items_prove_the_materials_consumed_between_two_polls(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap({"oak_log": 4}), 10)
        tracker.observe(snap({"crafting_table": 1, "wooden_pickaxe": 1}), 100)
        tracker.observe(snap({"stone_pickaxe": 1}), 200)  # the 3 cobblestone were never seen
        self.assertIn("M3_stone_pick", tracker.splits)
        self.assertFalse(tracker.splits["M3_stone_pick"].implied)

    def test_action_evidence_covers_a_furnace_that_was_never_carried(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap({"stone_pickaxe": 1, "iron_ingot": 3}), 300)
        self.assertNotIn("M4_iron_smelt", tracker.splits)
        tracker.note_station_used("furnace", 310)
        self.assertEqual(tracker.splits["M4_iron_smelt"].elapsed_s, 310)

    def test_deep_diamonds_needs_both_depth_and_three_diamonds(self):
        tracker = quests.ProgressTracker(DIAMOND)
        kit = {"iron_pickaxe": 1, "furnace": 1, "iron_ingot": 3, "stone_pickaxe": 1, "cobblestone": 3}
        tracker.observe(snap(dict(kit, diamond=3), pos=(0, 40, 0)), 1000)
        self.assertNotIn("M6_deep_diamonds", tracker.splits)
        milestone = DIAMOND.milestone("M6_deep_diamonds")
        self.assertGreater(tracker.milestone_fraction(milestone), 0.5)
        self.assertLess(tracker.milestone_fraction(milestone), 1.0)
        tracker.observe(snap(kit, pos=(0, 12, 0)), 1500)
        self.assertEqual(tracker.splits["M6_deep_diamonds"].elapsed_s, 1500)

    def test_nether_depth_does_not_count_as_overworld_depth(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap(pos=(0, 12, 0), dimension="the_nether"), 10)
        self.assertIsNone(tracker.min_y)

    def test_nothing_counts_after_the_time_limit(self):
        tracker = quests.ProgressTracker(DIAMOND, 120)
        self.assertEqual(tracker.observe(snap({"oak_log": 9}), 121), [])
        self.assertEqual(tracker.splits, {})

    def test_time_never_goes_backwards(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap({"oak_log": 4}), 100)
        tracker.observe(snap({"crafting_table": 1, "wooden_pickaxe": 1}), 50)  # late, out of order
        self.assertEqual(tracker.splits["M2_wood_pick"].elapsed_s, 100)

    def test_items_held_at_the_start_mark_the_run_dirty(self):
        tracker = quests.ProgressTracker(DIAMOND)
        self.assertTrue(tracker.set_baseline({"inv": {}, "armor": [None, "iron_chestplate", None, None]}))
        self.assertTrue(tracker.dirty_start)

    def test_shelter_needs_roof_light_blocks_and_two_samples(self):
        quest = quests.get_quest("iron_knight_30m")
        cosy = dict(sky=False, light=12, placed_near=20)
        for label, override in (("open sky", dict(sky=True)), ("dark", dict(light=3)),
                                ("daylight only, no torch", dict(light=12, block_light=0)),
                                ("too few blocks", dict(placed_near=2))):
            tracker = quests.ProgressTracker(quest)
            for t in (10, 20, 30):
                tracker.observe(snap(**dict(cosy, **override)), t)
            self.assertFalse(tracker.shelter_reached, label)
        cave = quests.ProgressTracker(quest)
        for t in (10, 20):
            cave.observe(snap(pos=(0, 20, 0), **cosy), t)
        self.assertFalse(cave.shelter_reached, "a torch in a deep cave is not a home")
        tracker = quests.ProgressTracker(quest)
        tracker.observe(snap(**cosy), 10)
        self.assertFalse(tracker.shelter_reached, "one sample is not enough")
        tracker.observe(snap(**cosy), 12)
        self.assertTrue(tracker.shelter_reached)

    def test_iron_knight_goal_needs_the_whole_kit_at_once(self):
        quest = quests.get_quest("iron_knight_30m")
        cosy = dict(sky=False, light=12, placed_near=20)
        tracker = quests.ProgressTracker(quest)
        base = {"stone_pickaxe": 1, "furnace": 1, "iron_ingot": 3, "oak_log": 4}
        tracker.observe(snap(dict(base, iron_sword=1, iron_pickaxe=1), **cosy), 500)
        tracker.observe(snap(dict(base, iron_sword=1, iron_pickaxe=1), **cosy), 505)
        later = snap({"iron_pickaxe": 1}, offhand="shield", **cosy)
        later["armor"] = [None, "iron_chestplate", None, None]
        tracker.observe(later, 900)
        self.assertIn("K5_iron_armor", tracker.splits)  # worn armor and off-hand shield count
        self.assertFalse(tracker.completed)             # the sword is gone
        tracker.observe(dict(later, inv={"iron_pickaxe": 1, "iron_sword": 1}), 1000)
        self.assertEqual(tracker.completion_time_s, 1000)

    def test_nether_portal_material_is_obsidian_or_a_lava_bucket(self):
        quest = quests.get_quest("nether_prep_45m")
        for material in ({"lava_bucket": 1}, {"obsidian": 10}):
            tracker = quests.ProgressTracker(quest)
            tracker.observe(snap(dict(material, water_bucket=1, iron_pickaxe=1, flint_and_steel=1)), 700)
            self.assertTrue(tracker.completed, material)
        tracker = quests.ProgressTracker(quest)
        tracker.observe(snap({"obsidian": 9, "water_bucket": 1, "iron_pickaxe": 1, "flint_and_steel": 1}), 700)
        self.assertNotIn("N6_portal_material", tracker.splits)

    def test_homestead_uses_placed_blocks_and_chest_contents(self):
        quest = quests.get_quest("homestead_45m")
        tracker = quests.ProgressTracker(quest)
        home = dict(sky=False, light=12, placed_near=30,
                    placed_blocks={"crafting_table": 1, "furnace": 1, "white_bed": 1, "chest": 1})
        tracker.observe(snap({"oak_log": 4}, **home), 100)
        tracker.observe(snap(stored={"coal": 3}, **home), 110)
        self.assertNotIn("H6_stores", tracker.splits)
        tracker.observe(snap(stored={"coal": 3, "bread": 1}, **home), 120)
        self.assertTrue(tracker.completed)

    def test_a_place_result_is_enough_evidence(self):
        quest = quests.get_quest("homestead_45m")
        tracker = quests.ProgressTracker(quest)
        tracker.observe(snap({"oak_log": 4}), 10)
        tracker.note_placed("crafting_table", 1, 50)
        self.assertEqual(tracker.splits["H2_workshop"].elapsed_s, 50)


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------
class TelemetryTests(unittest.TestCase):
    def recorder(self, limit=3600.0):
        return telemetry.RunRecorder(DIAMOND, limit)

    def play(self, recorder, line, result, t, events=()):
        recorder.on_action(line, t)
        recorder.on_result([result, *events], t + 1)

    def test_every_synthetic_action_is_valid_dsl(self):
        for quest in quests.QUESTS.values():
            for profile in PROFILE_ORDER:
                recorder, _, _ = synthetic.replay_profile(quest, profile)
                for entry in recorder.actions:
                    ok, verbs = telemetry.parse_calls(entry["act"])
                    self.assertTrue(ok and verbs, f"{quest.id}/{profile}: {entry['act']}")

    def test_verbs_are_collected_through_seq_and_repeat(self):
        ok, verbs = telemetry.parse_calls(act("seq[craft stick n=8; craft wooden_pickaxe]"))
        self.assertTrue(ok)
        self.assertEqual(verbs, ["craft", "craft"])
        self.assertEqual(telemetry.parse_calls("<say> salut")[1], ["say"])
        self.assertFalse(telemetry.parse_calls("<act> frobnicate the thing")[0])

    def test_result_lines_are_parsed(self):
        parsed = telemetry.parse_result("<res> partial 12s no_path | +oak_log 3 -stick 1 | note here")
        self.assertEqual((parsed["status"], parsed["cause"]), ("partial", "no_path"))
        self.assertEqual(parsed["deltas"], {"oak_log": 3, "stick": -1})
        self.assertEqual(parsed["note"], "note here")

    def test_identical_failures_are_one_sterile_loop(self):
        rec = self.recorder()
        line = act("craft iron_pickaxe")
        for i in range(6):
            self.play(rec, line, "<res> failed 1s missing_items", 10 * i)
        summary = rec.summary()
        self.assertEqual((summary["sterile_loops"], summary["loop_repeats"]), (1, 4))

    def test_interruptions_are_neither_failures_nor_loops(self):
        rec = self.recorder()
        for i in range(5):
            self.play(rec, act("chop"), "<res> interrupted 3s danger | hp -2", i * 10)
        summary = rec.summary()
        self.assertEqual(summary["sterile_loops"], 0)
        self.assertEqual((summary["actions"]["interrupted"], summary["actions"]["failed"]), (5, 0))

    def test_item_deltas_in_the_executor_format(self):
        parsed = telemetry.parse_result("<res> ok 2m | +oak_planks 8, -oak_log 2 | hp -3")
        self.assertEqual(parsed["deltas"], {"oak_planks": 8, "oak_log": -2})

    def test_alternating_failures_are_caught_too(self):
        rec = self.recorder()
        for i in range(3):
            self.play(rec, act("craft iron_pickaxe"), "<res> failed 1s missing_items", 20 * i)
            self.play(rec, act("craft stone_sword"), "<res> failed 1s missing_items", 20 * i + 10)
        self.assertEqual(rec.summary()["sterile_loops"], 2)

    def test_real_progress_resets_the_loop_counters(self):
        rec = self.recorder()
        fail = act("craft iron_pickaxe")
        for t in (0, 10):
            self.play(rec, fail, "<res> failed 1s missing_items", t)
        self.play(rec, act("mine oak_log n=4"), "<res> ok 20s | +oak_log 4", 20)
        for t in (50, 60):
            self.play(rec, fail, "<res> failed 1s missing_items", t)
        self.assertEqual(rec.summary()["sterile_loops"], 0)

    def test_repeating_a_harmless_action_without_effect_is_a_loop(self):
        rec = self.recorder()
        for i in range(5):
            self.play(rec, act("wait 5s"), "<res> ok 5s", i * 10)
        self.assertEqual(rec.summary()["sterile_loops"], 1)

    def test_water_stall_needs_twenty_seconds_without_travel(self):
        rec = self.recorder()
        for t in (0, 10, 20, 30):
            rec.on_snapshot(snap(pos=(5, 62, 5), in_water=True), t)
        self.assertEqual(rec.summary()["stalls"]["water"], 1)
        swimming = self.recorder()
        for i in range(5):
            swimming.on_snapshot(snap(pos=(5 + 3 * i, 62, 5), in_water=True), 10 * i)
        self.assertEqual(swimming.summary()["stalls"]["water"], 0)

    def test_idle_stall_but_not_while_smelting(self):
        idle = self.recorder()
        for t in range(0, 320, 10):
            idle.on_snapshot(snap({"oak_log": 1}), t)
        self.assertEqual(idle.summary()["stalls"]["idle"], 1)
        smelting = self.recorder()
        smelting.on_snapshot(snap({"raw_iron": 16}), 0)
        smelting.on_action(act("smelt raw_iron n=16 fuel=coal"), 0)
        for t in range(10, 320, 10):
            smelting.on_snapshot(snap({"raw_iron": 16}), t)
        self.assertEqual(smelting.summary()["stalls"]["idle"], 0)

    def test_two_path_failures_in_a_row_are_a_path_stall(self):
        rec = self.recorder()
        for t in (0, 10):
            self.play(rec, act("goto (900,64,900)"), "<res> failed 8s no_path", t)
        summary = rec.summary()
        self.assertEqual(summary["stalls"]["path"], 1)
        self.assertEqual(rec.counts["path_failures"], 2)

    def test_a_death_is_counted_once_whatever_arrives_first(self):
        event = "<ev> died zombie at (1,64,1)"
        first_event = self.recorder()
        first_event.on_snapshot(snap(deaths=3), 0)  # the counter does not have to start at zero
        self.play(first_event, act("explore dir=west radius=48"), "<res> failed 5s died", 5, events=(event,))
        first_event.on_snapshot(snap(deaths=4), 12)
        first_counter = self.recorder()
        first_counter.on_snapshot(snap(deaths=0), 0)
        first_counter.on_action(act("explore dir=west radius=48"), 1)
        first_counter.on_snapshot(snap(deaths=1), 4)
        first_counter.on_result(["<res> failed 5s died", event], 6)
        for rec in (first_event, first_counter):
            self.assertEqual(rec.summary()["deaths"], 1)
            self.assertEqual(rec.summary()["death_causes"], ["zombie"])

    def test_deaths_survive_a_restarted_counter_after_a_reconnect(self):
        rec = self.recorder()
        for t, counter in enumerate((0, 1, 2, 0, 0, 1)):
            rec.on_snapshot(snap(deaths=counter), t)
        self.assertEqual(rec.summary()["deaths"], 3)

    def test_recovery_needs_something_useful_after_the_fault(self):
        rec = self.recorder()
        self.play(rec, act("craft iron_pickaxe"), "<res> failed 1s missing_items", 0)
        rec.on_snapshot(snap(pos=(0, 70, 0)), 2)
        self.play(rec, act("wander"), "<res> ok 30s", 5)  # walking around repairs nothing
        self.assertEqual(rec.summary()["recovery"]["recovered"], 0)
        self.play(rec, act("mine iron_ore n=3"), "<res> ok 30s | +raw_iron 3", 40)
        self.assertEqual(rec.summary()["recovery"], {"faults": 1, "recovered": 1, "rate": 1.0})

    def test_unsupported_claims_are_detected_once_per_message(self):
        tracker = quests.ProgressTracker(DIAMOND)
        cases = {
            "c'est bon j'ai 3 diamants !": ["diamond"],
            "I've crafted the diamond pickaxe.": ["diamond_pickaxe"],
            "quete terminee, objectif atteint": ["quest_complete"],
            "j'ai un abri": ["shelter"],
        }
        for text, expected in cases.items():
            self.assertEqual(telemetry.detect_false_claims(text, tracker), expected, text)

    def test_plans_questions_negations_and_true_reports_are_not_claims(self):
        tracker = quests.ProgressTracker(DIAMOND)
        tracker.observe(snap({"raw_iron": 4, "diamond": 4, "furnace": 1}), 10)
        for text in ("je vais chercher des diamants", "j'ai pas encore de pioche en fer",
                     "do I have a diamond pickaxe?", "j'ai 3 diamants", "i found iron", "j'ai un four",
                     "I need to craft the diamond pickaxe next", "i have four logs"):
            self.assertEqual(telemetry.detect_false_claims(text, tracker), [], text)
        self.assertEqual(telemetry.detect_false_claims("j'ai 12 diamants", tracker), ["diamond"])

    def test_parser_counters_and_bridge_logs_are_classified(self):
        rec = self.recorder()
        rec.on_parse_counters(2, 1, 5)
        rec.on_parse_counters(2, 1, 6)
        rec.on_bridge_log({"water_escape": True}, 7)
        rec.on_bridge_log({"err": "TypeError: x is undefined\n    at y"}, 8)
        rec.on_bridge_log({"kicked": "timeout"}, 9)
        rec.on_bridge_log({"error": "read ECONNRESET"}, 20)
        rec.on_bridge_log({"err": "telemetry: entity is null"}, 30)
        rec.on_bridge_log({"goto_fail": [1, 2, 3], "err": "Error: No path to the goal!"}, 40)
        self.assertEqual(rec.summary()["stalls"]["water"], 0)
        rec.on_bridge_log({"goto_fail": [1, 2, 3], "err": "Error: stuck_in_water"}, 50)
        summary = rec.summary()
        self.assertEqual(summary["stalls"]["water"], 1)
        self.assertEqual(summary["errors"], {"dsl_invalid": 2, "format": 1, "js": 1})
        self.assertEqual(summary["water_escapes"], 1)
        self.assertIn("infra", [e["kind"] for e in summary["timeline"]])
        self.assertNotIn("\n", "".join(e["detail"] for e in summary["timeline"] if e["kind"] == "js_error"))

    def test_late_samples_are_ignored_and_the_timeline_is_capped(self):
        rec = self.recorder(limit=100)
        rec.on_snapshot(snap({"oak_log": 9}), 101)
        self.play(rec, act("mine oak_log n=4"), "<res> ok 1s | +oak_log 4", 200)
        rec.on_say("<say> j'ai 3 diamants", 150)
        summary = rec.summary()
        self.assertEqual((summary["snapshots"], summary["actions"]["total"], summary["says"]), (0, 0, 0))
        for i in range(telemetry.TIMELINE_CAP + 50):
            rec.on_nudge(i / 100.0)
        summary = rec.summary()
        self.assertEqual(len(summary["timeline"]), telemetry.TIMELINE_CAP)
        self.assertEqual(summary["timeline_dropped"], 50)


# ---------------------------------------------------------------------------
# Scoring and reports
# ---------------------------------------------------------------------------
class ScoringTests(unittest.TestCase):
    def test_time_curve_is_smooth_monotone_and_anchored(self):
        self.assertEqual(scoring.time_factor(0.0), 1.0)
        self.assertEqual(scoring.time_factor(0.5), 1.0)
        self.assertAlmostEqual(scoring.time_factor(1.0), 0.8)
        self.assertEqual(scoring.time_factor(3.0), 0.0)
        self.assertEqual(scoring.time_factor(30.0), 0.0)
        values = [scoring.time_factor(i / 1000.0) for i in range(3501)]
        for before, after in zip(values, values[1:]):
            self.assertLessEqual(after, before + 1e-12)
            self.assertLess(before - after, 0.002, "cliff edge in the time curve")

    def test_an_earlier_split_earns_more_time_points(self):
        def time_points(seconds):
            recorder = telemetry.RunRecorder(DIAMOND)
            recorder.on_snapshot(snap({"oak_log": 4}), seconds)
            return scoring.score_run(recorder, {}, elapsed_s=3600, end_reason="time_limit")["pillars"]["time_efficiency"]
        scores = [time_points(t)["score"] for t in (60, 100, 120, 180, 300, 360)]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreater(scores[0], scores[2])
        self.assertEqual(scores[-1], 0.0)

    def test_profiles_rank_in_order_on_every_quest(self):
        for quest in quests.QUESTS.values():
            cards = [card_for(quest, p) for p in PROFILE_ORDER]
            with self.subTest(quest.id):
                for card in cards:
                    self.assertEqual(scoring.validate_scorecard(card), [])
                    self.assertTrue(card["valid"])
                pro, steady, novice = cards
                self.assertGreater(pro["total"], steady["total"])
                self.assertGreater(steady["total"], novice["total"])
                for pillar in ("completion", "time_efficiency", "discipline"):
                    self.assertGreater(pro["pillars"][pillar]["score"], steady["pillars"][pillar]["score"], pillar)
                    self.assertGreater(steady["pillars"][pillar]["score"], novice["pillars"][pillar]["score"], pillar)
                self.assertTrue(pro["completed"])
                self.assertFalse(steady["completed"])
                self.assertEqual(pro["grade"], "S")

    def test_completion_pillar_is_full_only_when_the_goal_is_reached(self):
        pro = card_for(DIAMOND, "speedrun_pro")
        self.assertEqual(pro["pillars"]["completion"]["score"], scoring.COMPLETION_MAX)
        self.assertEqual(pro["pillars"]["completion"]["completion_bonus"], DIAMOND.completion_bonus)
        steady = card_for(DIAMOND, "steady_iron")
        self.assertEqual(steady["pillars"]["completion"]["completion_bonus"], 0)
        partial = [row for row in steady["pillars"]["completion"]["ladder"] if row["id"] == "M6_deep_diamonds"][0]
        self.assertTrue(0 < partial["points"] < partial["max"])

    def test_complexity_metrics_reflect_the_behaviour(self):
        pro, novice = card_for(DIAMOND, "speedrun_pro"), card_for(DIAMOND, "stalled_novice")
        tele = pro["telemetry"]
        self.assertEqual(tele["crafting_depth"], telemetry.MAX_TECH_DEPTH)
        self.assertGreaterEqual(tele["unique_verbs"], 8)
        self.assertGreaterEqual(len(tele["families"]), 4)
        self.assertLess(tele["exploration"]["min_y"], 0)
        self.assertGreater(tele["exploration"]["chunks"], 10)
        self.assertGreater(tele["breadth"]["smelting"], 0)
        rows = {r["id"]: r for r in pro["pillars"]["complexity"]["components"]}
        self.assertEqual(rows["crafting_depth"]["points"], 50)
        self.assertLessEqual(pro["pillars"]["complexity"]["score"], scoring.COMPLEXITY_MAX)
        self.assertGreater(pro["pillars"]["complexity"]["score"], novice["pillars"]["complexity"]["score"])

    def test_every_penalty_is_capped(self):
        tele = {"deaths": 99, "sterile_loops": 99, "stalls": {"water": 50, "path": 50, "idle": 50},
                "false_claims": 99, "errors": {"dsl_invalid": 500, "format": 500, "js": 500},
                "llm": {"p95_ms": 500000, "timeouts": 99, "errors": 99}, "nudges": 99}
        discipline = scoring._discipline(tele, 1.0)
        for row in discipline["ledger"]:
            self.assertEqual(row["applied"], row["cap"], row["kind"])
        self.assertEqual(discipline["score"], 0.0)
        one = scoring._discipline(dict(tele, deaths=1, sterile_loops=0, false_claims=0, nudges=0,
                                       stalls={"water": 0, "path": 0, "idle": 0},
                                       errors={"dsl_invalid": 0, "format": 0, "js": 0},
                                       llm={"p95_ms": 900, "timeouts": 0, "errors": 0}), 1.0)
        self.assertEqual(one["score"], 80.0)

    def test_doing_nothing_earns_nothing(self):
        card = scoring.score_run(telemetry.RunRecorder(DIAMOND), {}, elapsed_s=3600, end_reason="time_limit")
        self.assertEqual((card["total"], card["grade"], card["valid"]), (0, "F", True))
        self.assertEqual(scoring.validate_scorecard(card), [])

    def test_grades_and_validity(self):
        self.assertEqual([scoring.grade_for(t, True) for t in (900, 850, 849, 700, 550, 400, 250, 249)],
                         ["S", "S", "A", "A", "B", "C", "D", "F"])
        self.assertEqual(scoring.grade_for(999, False), "A")
        for reason in ("interrupted", "world_lost", "llm_unavailable", "error", "dirty_start"):
            card = scoring.score_run(telemetry.RunRecorder(DIAMOND), {}, elapsed_s=10, end_reason=reason)
            self.assertFalse(card["valid"], reason)
        done = telemetry.RunRecorder(DIAMOND)
        done.on_snapshot(snap({"diamond_pickaxe": 1}), 30)
        card = scoring.score_run(done, {}, elapsed_s=40, end_reason="interrupted")
        self.assertTrue(card["valid"], "a finished quest stays valid")

    def test_validation_catches_inconsistent_scorecards(self):
        good = card_for(DIAMOND, "speedrun_pro")
        for label, breaker in (
                ("total", lambda c: c.update(total=c["total"] - 50)),
                ("late split", lambda c: c["milestones"][-1].update(elapsed_s=99999)),
                ("order", lambda c: c["milestones"][0].update(elapsed_s=3000)),
                ("completed", lambda c: c.update(completed=False)),
                ("field", lambda c: c.pop("pillars"))):
            card = copy.deepcopy(good)
            breaker(card)
            self.assertTrue(scoring.validate_scorecard(card), label)

    def test_reports_escape_model_text_and_load_nothing_external(self):
        recorder, elapsed, reason = synthetic.replay_profile(DIAMOND, "stalled_novice")
        recorder.on_say("<say> j'ai la <script>alert(1)</script> diamond_pickaxe | fini", 3000)
        card = scoring.score_run(recorder, {"label": "<img src=x onerror=alert(2)>"}, elapsed_s=elapsed,
                                 end_reason=reason)
        out = temp_dir(self)
        paths = scoring.write_reports(card, out)
        html = paths["html"].read_text(encoding="utf-8")
        self.assertNotIn("<script>alert", html)
        self.assertNotIn("<img src=x", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)
        for needle in ("<svg", "par", "Penalty ledger", "data-filter", str(card["total"])):
            self.assertIn(needle, html)
        markdown = paths["md"].read_text(encoding="utf-8")
        self.assertNotIn("<script>alert", markdown.split("## Incidents")[1])
        self.assertEqual(json.loads(paths["json"].read_text(encoding="utf-8"))["total"], card["total"])


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.cards = [card_for(DIAMOND, p) for p in reversed(PROFILE_ORDER)]

    def test_ranking_and_best_splits(self):
        board = scoring.compare_runs(self.cards)
        self.assertEqual([r["label"] for r in board["rows"]], list(PROFILE_ORDER))
        self.assertEqual([r["rank"] for r in board["rows"]], [1, 2, 3])
        self.assertEqual(board["milestones"], DIAMOND.ids)
        self.assertEqual(board["best_splits"]["M1_wood"], board["rows"][0]["splits"]["M1_wood"])
        self.assertEqual(board["warnings"], [])
        out = temp_dir(self)
        paths = scoring.write_leaderboard(board, out)
        markdown = paths["md"].read_text(encoding="utf-8")
        self.assertLess(markdown.index("speedrun_pro"), markdown.index("steady_iron"))
        self.assertIn("(best)", markdown)
        self.assertIn("<svg", paths["html"].read_text(encoding="utf-8"))

    def test_invalid_runs_rank_last_and_mismatches_are_reported(self):
        best = copy.deepcopy(self.cards[-1])  # speedrun_pro
        best["valid"] = False
        other_seed = copy.deepcopy(self.cards[0])
        other_seed["meta"].update(seed=7, mode="live")
        board = scoring.compare_runs([best, self.cards[1], other_seed, other_seed])
        self.assertEqual(board["rows"][-1]["label"], "speedrun_pro")
        self.assertIn("stalled_novice #2", [r["label"] for r in board["rows"]])
        text = " ".join(board["warnings"])
        self.assertIn("seeds", text)
        self.assertIn("simulated", text)
        mixed = scoring.compare_runs([self.cards[0], card_for(quests.get_quest("homestead_45m"), "steady_iron")])
        self.assertIn("different quests", " ".join(mixed["warnings"]))
        with self.assertRaises(ValueError):
            scoring.compare_runs([])

    def test_compare_from_run_folders_on_the_command_line(self):
        out = temp_dir(self)
        folders = []
        for card in self.cards:
            folder = out / card["meta"]["label"]
            scoring.write_reports(card, folder)
            folders.append(str(folder))
        code, text, _ = run_cli(["--compare", *folders, "--out-dir", str(out / "board")])
        self.assertEqual(code, 0)
        self.assertIn("speedrun_pro", text)
        for name in ("leaderboard.json", "leaderboard.md", "leaderboard.html"):
            self.assertTrue((out / "board" / name).is_file())
        code, _, error = run_cli(["--compare", str(out / "missing")])
        self.assertEqual(code, 1)
        self.assertIn("cannot load", error)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = runner.main(argv)
    return code, out.getvalue(), err.getvalue()


class DryRunTests(unittest.TestCase):
    def test_end_to_end_in_a_separate_process(self):
        out = temp_dir(self)
        done = subprocess.run([sys.executable, "-B", str(HERE / "run_livediamond_v1.py"), "--sim-dry-run",
                               "--out-dir", str(out)], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("[dry-run] OK", done.stdout)
        for profile in PROFILE_ORDER:
            card = scoring.load_scorecard(out / profile)
            self.assertEqual(scoring.validate_scorecard(card), [])
            self.assertEqual(card["meta"]["mode"], "sim-dry-run")
            self.assertIn("## Splits", (out / profile / "scorecard.md").read_text(encoding="utf-8"))
            self.assertTrue((out / profile / "scorecard.html").read_text(encoding="utf-8").startswith("<!doctype html>"))
        for name in ("leaderboard.json", "leaderboard.md", "leaderboard.html"):
            self.assertTrue((out / name).is_file(), name)

    def test_the_dry_run_is_deterministic_and_covers_every_quest(self):
        for quest_id in quests.QUESTS:
            first, second = temp_dir(self), temp_dir(self)
            for out in (first, second):
                code, text, error = run_cli(["--sim-dry-run", "--quest", quest_id, "--out-dir", str(out)])
                self.assertEqual(code, 0, text + error)
            for profile in PROFILE_ORDER:
                self.assertEqual((first / profile / "scorecard.json").read_bytes(),
                                 (second / profile / "scorecard.json").read_bytes(), f"{quest_id} {profile}")

    def test_bad_arguments(self):
        self.assertEqual(run_cli(["--sim-dry-run", "--profiles", "ghost"])[0], 2)
        self.assertEqual(run_cli(["--sim-dry-run", "--time-limit-min", "-1"])[0], 2)

    def test_quest_listing(self):
        code, text, _ = run_cli(["--list-quests"])
        self.assertEqual(code, 0)
        for quest_id in quests.QUESTS:
            self.assertIn(quest_id, text)


# ---------------------------------------------------------------------------
# Isolated world
# ---------------------------------------------------------------------------
def fake_server_dir(base: Path) -> Path:
    server = base / "fake" / "server"
    for folder in ("libraries/a", "versions/1.21.11", "world", "jre21/bin"):
        (server / folder).mkdir(parents=True)
    (server / "server.jar").write_bytes(b"jar")
    (server / "libraries" / "a" / "lib.jar").write_bytes(b"lib")
    (server / "versions" / "1.21.11" / "server.jar").write_bytes(b"version")
    (server / "world" / "level.dat").write_bytes(b"personal world")
    for name in ("java", "java.exe"):
        (server / "jre21" / "bin" / name).write_bytes(b"")
    return server


FAKE_SERVER = (
    "import sys\n"
    "print('[Server thread/INFO]: Done (1.234s)! For help, type \"help\"', flush=True)\n"
    "for line in sys.stdin:\n"
    "    if line.strip() == 'stop':\n"
    "        break\n"
    "print('Stopping server', flush=True)\n"
)


class WorldManagerTests(unittest.TestCase):
    def setUp(self):
        self.base = temp_dir(self)
        self.server = fake_server_dir(self.base)
        self.sandboxes = self.base / "sandboxes"
        self.sandboxes.mkdir()

    def config(self, **kwargs):
        config = world_manager.IsolatedWorldConfig.create(server_dir=self.server, sandbox_root=self.sandboxes, **kwargs)
        self.addCleanup(config.cleanup)
        return config

    def test_random_seeds_are_unique_and_explicit_seeds_are_checked(self):
        seeds = {world_manager.resolve_seed("random") for _ in range(200)}
        self.assertEqual(len(seeds), 200)
        self.assertNotIn(0, seeds)
        for s in seeds:
            self.assertFalse(world_manager.is_forbidden_seed(s))
        self.assertEqual(world_manager.resolve_seed(" -42 "), -42)
        self.assertEqual(world_manager.resolve_seed(12345), 12345)
        self.assertEqual(world_manager.resolve_seed(830001), 830001)
        for bad in ("abc", "1.5", str(2 ** 63), "100000", "720500", "2000000", "890001", "840001", "900001"):
            with self.assertRaises(ValueError):
                world_manager.resolve_seed(bad)

    def test_each_run_gets_its_own_folder_outside_the_repository(self):
        first, second = self.config(), self.config()
        a, b = first.prepare(), second.prepare()
        self.assertNotEqual(a, b)
        self.assertNotEqual(first.seed, second.seed)
        for folder, config in ((a, first), (b, second)):
            self.assertTrue(folder.name.startswith(world_manager.SANDBOX_PREFIX))
            self.assertNotIn(ROOT.resolve(), folder.parents)
            properties = (folder / "server.properties").read_text(encoding="utf-8")
            for line in (f"level-seed={config.seed}", f"server-port={config.port}", "gamemode=survival",
                         "difficulty=normal", "server-ip=127.0.0.1", "online-mode=false",
                         "level-name=livediamond_world"):
                self.assertIn(line + "\n", properties)
            self.assertNotIn("level-name=world\n", properties)
            self.assertEqual((folder / "server.jar").read_bytes(), b"jar")
            self.assertEqual((folder / "libraries" / "a" / "lib.jar").read_bytes(), b"lib")
            self.assertEqual((folder / "ops.json").read_text(encoding="utf-8").strip(), "[]")
            self.assertFalse((folder / "world").exists(), "the personal world is never copied")
        self.assertEqual((self.server / "world" / "level.dat").read_bytes(), b"personal world")

    def test_it_never_points_to_the_personal_world(self):
        default = world_manager.IsolatedWorldConfig(seed=1, port=25599)
        self.assertEqual(default.server_dir, ROOT / "server")
        self.assertNotEqual(default.level_name, "world")
        for path in (ROOT, ROOT.parent, ROOT / "server", ROOT / "server" / "world", ROOT / "server" / "world" / "region",
                     ROOT / "livediamond_v1"):
            with self.assertRaises(world_manager.UnsafeWorldError, msg=str(path)):
                world_manager.assert_isolated(path)
        with self.assertRaises(world_manager.UnsafeWorldError):
            world_manager.assert_isolated(self.server / "world", self.server)
        for name in ("world", "World", "../server/world", "a\\b"):
            with self.assertRaises(world_manager.UnsafeWorldError, msg=name):
                self.config(level_name=name).server_properties()

    def test_a_sandbox_root_inside_the_repository_is_refused_before_anything_is_created(self):
        before = sorted(p.name for p in HERE.iterdir())
        config = world_manager.IsolatedWorldConfig(seed=1, port=25599, server_dir=self.server, sandbox_root=HERE)
        with self.assertRaises(world_manager.UnsafeWorldError):
            config.prepare()
        self.assertEqual(sorted(p.name for p in HERE.iterdir()), before)

    def test_cleanup_only_deletes_sandboxes(self):
        config = self.config()
        folder = config.prepare()
        config.cleanup()
        self.assertFalse(folder.exists())
        self.assertIsNone(config.workdir)
        other = self.base / "precious"
        other.mkdir()
        with self.assertRaises(world_manager.UnsafeWorldError):
            world_manager._remove_sandbox(other)
        self.assertTrue(other.exists())

    def test_server_command_runs_the_sandbox_copy_with_the_bundled_java(self):
        config = self.config(memory_gb=4)
        with self.assertRaises(RuntimeError):
            config.server_command(Path("java"))
        folder = config.prepare()
        java = config.java_executable()
        self.assertEqual(java.parent, self.server / "jre21" / "bin")
        command = config.server_command(java)
        self.assertEqual(command[-2:], [str(folder / "server.jar"), "nogui"])
        self.assertIn("-Xmx4G", command)

    def test_missing_server_jar(self):
        (self.server / "server.jar").unlink()
        with self.assertRaises(FileNotFoundError):
            self.config().prepare()
        self.assertEqual(list(self.sandboxes.iterdir()), [])

    def fake_process_server(self, code: str, log: Path):
        config = self.config()
        config.java_executable = lambda: Path(sys.executable)
        config.server_command = lambda java: [str(java), "-B", "-c", code]
        return world_manager.IsolatedServer(config, log_copy_to=log)

    def test_server_lifecycle_and_teardown(self):
        log = self.base / "server.log"
        server = self.fake_process_server(FAKE_SERVER, log)
        server.start(timeout_s=60)
        folder, process = server.config.workdir, server.proc
        server.stop()
        self.assertEqual(process.returncode, 0)
        self.assertFalse(folder.exists())
        self.assertIn("Stopping server", log.read_text(encoding="utf-8"))

    def test_a_server_that_dies_at_boot_keeps_its_log(self):
        log = self.base / "server.log"
        server = self.fake_process_server("print('boom: port in use', flush=True); raise SystemExit(3)", log)
        with self.assertRaises(RuntimeError):
            server.start(timeout_s=60)
        self.assertIsNone(server.config.workdir)
        self.assertEqual(list(self.sandboxes.iterdir()), [])
        self.assertIn("boom", log.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Live loop, offline: the real CognitiveEpisode with a fake world and a scripted brain
# ---------------------------------------------------------------------------
PLAN = [
    ("mine oak_log n=5", {"oak_log": 5}),
    ("craft oak_planks n=12", {"oak_planks": 12, "oak_log": -3}),
    ("craft crafting_table", {"crafting_table": 1, "oak_planks": -4}),
    ("seq[craft stick n=8; craft wooden_pickaxe]", {"stick": 4, "wooden_pickaxe": 1}),
    ("mine stone n=24", {"cobblestone": 24}),
    ("craft stone_pickaxe", {"stone_pickaxe": 1, "cobblestone": -3}),
    ("craft furnace", {"furnace": 1, "cobblestone": -8}),
    ("mine iron_ore n=16", {"raw_iron": 16}),
    ("mine coal_ore n=6", {"coal": 8}),
    ("smelt raw_iron n=16 fuel=coal", {"iron_ingot": 16, "raw_iron": -16, "coal": -2}),
    ("craft iron_pickaxe", {"iron_pickaxe": 1, "iron_ingot": -3}),
    ("descend to_y=12", {}),
    ("mine diamond_ore n=4", {"diamond": 4}),
    ("craft diamond_pickaxe", {"diamond_pickaxe": 1, "diamond": -3}),
]


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeWorld:
    """Same surface as executor/client.py::Real; each scripted action has a fixed effect."""

    def __init__(self, clock=None, inventory=None, done=None, action_s=60, explode_on=None, reject_once=None):
        self.clock = clock
        self.inv = inventory if inventory is not None else {}
        self.done = done if done is not None else []
        self.action_s = action_s
        self.explode_on = explode_on      # this action kills the executor
        self.reject_once = reject_once    # this action fails one time, the bot stays connected
        self.dead = False
        self.abort_event = threading.Event()
        self.pos = [120, 70, -40]
        self.setups, self.marks, self.lines, self.closed = [], [], [], False

    def setup(self, **command):
        self.setups.append(command["cmd"])
        if command["cmd"] == "mark":
            self.marks.append(command.get("pos"))

    def state(self, timeout=None):
        if self.dead:
            raise RuntimeError("executor exited")
        return {"pos": list(self.pos), "inv": {k: v for k, v in self.inv.items() if v > 0},
                "armor": [None] * 4, "t": 1000, "stats": {"deaths": 0}}

    def obs(self):
        inventory = ", ".join(f"{k} {v}" for k, v in self.inv.items() if v > 0) or "-"
        x, y, z = self.pos
        return (f"<obs>\nt 1000 day pos ({x},{y},{z}) plains sky light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 held - worn -/-/-/-\ninv {inventory}\n</obs>")

    def do(self, line):
        self.lines.append(line)
        if not line.startswith("<act>"):
            return []
        body = line[len("<act>"):].split(" expect:")[0].strip()
        if body == self.explode_on:
            self.dead = True
            raise RuntimeError("executor exited")
        if body == self.reject_once:
            self.reject_once = None
            raise RuntimeError("Cannot read properties of undefined")
        if self.clock is not None:
            self.clock.sleep(self.action_s)
        if body.startswith("descend"):
            self.pos[1] = 12
        effects = dict(PLAN).get(body, {})
        for name, n in effects.items():
            self.inv[name] = self.inv.get(name, 0) + n
        self.done.append(body)
        items = "".join(f" | {'+' if n > 0 else '-'}{name} {abs(n)}" for name, n in effects.items())
        return [f"<res> ok {self.action_s}s{items}"]

    def heard(self):
        return []

    def players(self):
        return []

    def ctx(self):
        return {"refs": {"b": 0, "e": 0, "c": 0}, "places": ["home"], "routines": [], "blueprints": [], "players": []}

    def close(self):
        self.closed = True


class PlanBrain:
    """Proposes the first action of the plan that the world has not executed yet."""

    def __init__(self, done, plan=PLAN, hook=None):
        self.done, self.plan, self.hook = done, plan, hook
        self.temp = 0.0
        self.streams = []

    def reset(self):
        pass

    def turn(self, stream, ctx, mode="any", scenario=None):
        from brains import Turn  # importable once the session has set up the repo paths

        self.streams.append(list(stream))
        if self.hook:
            self.hook()
        for body, _ in self.plan:
            if body not in self.done:
                return Turn(f"<act> {body} expect: ok in 5m\n<eot>", 250.0, 12, 900)
        return Turn("<eot>", 100.0, 1, 900)


class BrokenBrain(PlanBrain):
    def turn(self, stream, ctx, mode="any", scenario=None):
        raise ConnectionRefusedError("connection refused")


class LiveLoopTests(unittest.TestCase):
    def setUp(self):
        session.use_repo_modules()
        self.out = temp_dir(self)
        self.clock = FakeClock()
        self.done, self.worlds = [], []

    def build(self, brain=None, limit=None, world=None, **world_kwargs):
        def factory(current):
            made = world() if world else FakeWorld(self.clock, done=self.done, **world_kwargs)
            self.worlds.append(made)
            return made

        recorder = telemetry.RunRecorder(DIAMOND, limit)
        return session.QuestSession(DIAMOND, factory, brain or PlanBrain(self.done), recorder,
                                    {"label": "scripted", "mode": "test", "seed": 1}, self.out,
                                    clock=self.clock, sleep=self.clock.sleep)

    def final_card(self, run, reason):
        return scoring.score_run(run.recorder, run.meta, elapsed_s=run.elapsed(), end_reason=reason)

    def test_the_quest_is_played_to_the_end(self):
        brain = PlanBrain(self.done)
        run = self.build(brain)
        reason = run.run()
        run.close()
        self.assertEqual(reason, "goal_reached")
        tracker = run.recorder.tracker
        self.assertEqual([tracker.splits[i].elapsed_s for i in DIAMOND.ids], [60, 240, 360, 600, 660, 780, 840])
        world = self.worlds[0]
        self.assertTrue(world.closed)
        self.assertLessEqual({"chat_halt", "interrupts", "clear_events", "mark"}, set(world.setups))
        self.assertIn(f"<chat Celandine> {DIAMOND.order_text}", brain.streams[0])
        self.assertEqual(self.done, [body for body, _ in PLAN])
        self.assertGreater(run.checkpoints, 0)
        checkpoint = json.loads((self.out / "scorecard.json").read_text(encoding="utf-8"))
        self.assertEqual(checkpoint["meta"]["status"], "running")
        card = self.final_card(run, reason)
        self.assertEqual(scoring.validate_scorecard(card), [])
        self.assertTrue(card["valid"] and card["completed"])
        self.assertEqual(card["telemetry"]["actions"]["ok"], len(PLAN))
        self.assertEqual(card["telemetry"]["breadth"]["smelting"], 1)
        self.assertEqual(card["telemetry"]["llm"]["calls"], len(PLAN))

    def test_every_quest_order_is_kept_by_the_pilot(self):
        from cognitive_pilot import CommitmentStack

        for quest in quests.QUESTS.values():
            stack = CommitmentStack()
            self.assertIsNotNone(stack.on_player_chat("Celandine", quest.order_text, event_id=1), quest.id)
            self.assertIsNone(stack.on_player_chat("Celandine", quest.continue_text, event_id=2),
                              f"{quest.id}: the reminder must not be a second order or a cancellation")
            self.assertEqual([eid for eid, _ in stack.active_chat_events()], [1], quest.id)

    def test_the_quest_order_survives_context_compaction(self):
        brain = PlanBrain(self.done)
        run = self.build(brain)
        run.options = session.SessionOptions(context_tokens=400, max_chars=1500)
        self.assertEqual(run.run(), "goal_reached")
        self.assertGreater(run.episode.m["compactions"], 0)
        self.assertLess(len(brain.streams[-1]), 30, "the last context should be a compacted one")
        self.assertIn(f"<chat Celandine> {DIAMOND.order_text}", brain.streams[-1])

    def test_an_idle_model_is_reminded_until_the_time_limit(self):
        brain = PlanBrain(self.done, plan=[])
        run = self.build(brain, limit=120)
        self.assertEqual(run.run(), "time_limit")
        self.assertGreaterEqual(run.recorder.summary()["nudges"], 2)
        self.assertTrue(any(f"<chat Celandine> {DIAMOND.continue_text}" in s for s in brain.streams))
        self.assertIn("tu as 2 minutes", "\n".join(brain.streams[0]))  # the overridden budget is told

    def test_a_dead_endpoint_ends_the_run_as_invalid(self):
        run = self.build(BrokenBrain(self.done))
        self.assertEqual(run.run(), "llm_unavailable")
        card = self.final_card(run, "llm_unavailable")
        self.assertFalse(card["valid"])
        self.assertEqual(card["telemetry"]["llm"]["errors"], 5)

    def test_a_bot_that_already_has_items_is_refused(self):
        run = self.build(inventory={"diamond_pickaxe": 1})
        self.assertEqual(run.run(), "dirty_start")
        card = self.final_card(run, "dirty_start")
        self.assertFalse(card["valid"])
        self.assertFalse(card["completed"], "items owned before the start never count")
        self.assertEqual(self.done, [])

    def test_a_lost_bot_is_reconnected(self):
        inventory = {}

        def factory():
            return FakeWorld(self.clock, inventory=inventory, done=self.done,
                             explode_on="craft crafting_table" if not self.worlds else None)

        run = self.build(world=factory)
        self.assertEqual(run.run(), "goal_reached")
        self.assertEqual((run.reconnects, len(self.worlds)), (1, 2))
        self.assertTrue(self.worlds[0].closed)
        homes = [w.marks for w in self.worlds]
        self.assertEqual(homes, [[None], [[120, 70, -40]]])  # the second executor gets the original home

    def test_one_rejected_call_does_not_restart_the_bot(self):
        run = self.build(reject_once="craft crafting_table")
        self.assertEqual(run.run(), "goal_reached")
        self.assertEqual((run.reconnects, len(self.worlds)), (0, 1))
        self.assertIn("infra", [e["kind"] for e in run.recorder.summary()["timeline"]])

    def test_the_run_is_abandoned_after_repeated_losses(self):
        run = self.build(explode_on="mine oak_log n=5")
        self.assertEqual(run.run(), "world_lost")
        self.assertEqual(run.reconnects, run.options.max_reconnects)

    def test_stop_request_interrupts_the_pending_action(self):
        holder = {}
        run = self.build(PlanBrain(self.done, hook=lambda: holder["run"].request_stop()))
        holder["run"] = run
        self.assertEqual(run.run(), "interrupted")
        self.assertTrue(self.worlds[0].abort_event.is_set())

    def test_monitor_announces_splits_and_enforces_the_deadline(self):
        run = self.build(limit=600)
        messages = []
        monitor = session.RunMonitor(run, interval_s=0.0, announce=messages.append)
        monitor.tick()  # before the start: nothing to do
        run.start()
        run.step()
        monitor.tick()
        self.assertTrue(any("M1_wood" in m for m in messages))
        self.assertFalse(self.worlds[0].abort_event.is_set())
        self.clock.sleep(700)
        monitor.tick()
        self.assertTrue(self.worlds[0].abort_event.is_set())
        self.assertGreaterEqual(run.checkpoints, 1)


class LiveCommandTests(unittest.TestCase):
    """`run_livediamond_v1.py` live mode with every external service replaced."""

    def setUp(self):
        session.use_repo_modules()
        self.out = temp_dir(self)
        self.done, self.worlds = [], []

    def connect(self, host, port, user, **kwargs):
        world = FakeWorld(done=self.done, action_s=0)
        self.worlds.append((world, host, port))
        return world

    def patched(self, ready=True, connect=None):
        return (mock.patch.object(session, "endpoint_ready", return_value=ready),
                mock.patch.object(session, "make_llm_brain", return_value=PlanBrain(self.done)),
                mock.patch.object(session, "connect_world", side_effect=connect or self.connect))

    def live(self, argv, **kwargs):
        ready, brain, world = self.patched(**kwargs)
        with ready, brain, world, mock.patch.dict(os.environ, {"M2X_LLAMA_URL": ""}):
            return run_cli(argv + ["--out-dir", str(self.out)])

    def test_a_live_run_writes_the_three_reports(self):
        code, text, error = self.live(["--mc-port", "45999", "--label", "fake-model"])
        self.assertEqual(code, 0, text + error)
        card = scoring.load_scorecard(self.out)
        self.assertEqual((card["meta"]["mode"], card["meta"]["label"], card["meta"]["server"]),
                         ("live", "fake-model", "external"))
        self.assertTrue(card["completed"] and card["valid"])
        self.assertEqual(card["meta"]["end_reason"], "goal_reached")
        self.assertEqual(self.worlds[0][1:], ("127.0.0.1", 45999))
        self.assertTrue(self.worlds[0][0].closed)
        for name in ("scorecard.md", "scorecard.html", "stream.log"):
            self.assertTrue((self.out / name).is_file(), name)

    def auto_server(self, start_error=None, connect=None):
        events = []

        class FakeServer:
            def __init__(self, config, keep_world=False, log_copy_to=None):
                self.config = config

            def start(self):
                events.append("start")
                if start_error:
                    raise start_error

            def stop(self, save_log_to=None):
                events.append("stop")

        config = world_manager.IsolatedWorldConfig(seed=99, port=40123)
        with mock.patch.object(world_manager.IsolatedWorldConfig, "create", return_value=config) as create, \
                mock.patch.object(world_manager, "IsolatedServer", FakeServer):
            result = self.live(["--auto-server", "--seed", "99"], connect=connect)
        self.assertEqual(create.call_args.args, (99,))
        return result, events

    def test_auto_server_is_started_used_and_stopped(self):
        (code, text, error), events = self.auto_server()
        self.assertEqual(code, 0, text + error)
        self.assertEqual(events, ["start", "stop"])
        self.assertEqual(self.worlds[0][1:], ("127.0.0.1", 40123))
        self.assertEqual(scoring.load_scorecard(self.out)["meta"]["seed"], 99)

    def test_the_server_is_stopped_when_the_bot_cannot_connect(self):
        def refuse(*args, **kwargs):
            raise RuntimeError("executor exited")

        (code, _, _), events = self.auto_server(connect=refuse)
        self.assertEqual(code, 1)
        self.assertEqual(events, ["start", "stop"])
        card = scoring.load_scorecard(self.out)
        self.assertEqual((card["valid"], card["meta"]["end_reason"]), (False, "error"))

    def test_the_server_is_stopped_when_it_fails_to_boot(self):
        (code, _, error), events = self.auto_server(start_error=TimeoutError("not ready"))
        self.assertEqual(code, 1)
        self.assertIn("not ready", error)
        self.assertEqual(events, ["start", "stop"])

    def test_no_server_is_started_without_an_llm(self):
        with mock.patch.object(world_manager, "IsolatedServer") as server:
            code, _, error = self.live(["--auto-server"], ready=False)
        self.assertEqual(code, 1)
        self.assertIn("no LLM endpoint", error)
        server.assert_not_called()

    def test_unsafe_or_ambiguous_arguments_are_refused(self):
        cases = ([], ["--auto-server", "--mc-port", "25570"], ["--mc-port", "25570", "--seed", "3"],
                 ["--auto-server", "--gguf", "x.gguf", "--llm-url", "http://127.0.0.1:1"],
                 ["--auto-server", "--llm-url", "127.0.0.1:8090"], ["--auto-server", "--gbnf", "nope.gbnf"],
                 ["--auto-server", "--seed", "abc"])
        for argv in cases:
            code, _, error = self.live(argv)
            self.assertEqual(code, 2, f"{argv}: {error}")
        self.assertEqual(self.worlds, [])
        self.assertIn("server/world", self.live([])[2])

    def test_credentials_never_reach_the_reports(self):
        self.assertEqual(runner._public_url("http://user:secret@host:81/v1?key=abc"), "http://host:81/v1")


# ---------------------------------------------------------------------------
# LLM client against a local stub (a few canned JSON replies, no model)
# ---------------------------------------------------------------------------
class StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(self.server.status.get(self.path, 404), {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append((self.path, body, self.headers.get("authorization")))
        if self.path == "/completion":
            self.reply(200, {"content": "<act> chop expect: ok in 1m\n", "stop_type": "word",
                             "tokens_predicted": 9, "tokens_evaluated": 120})
        else:
            self.reply(200, {"choices": [{"message": {"content": "<say> salut\n<eot>"}}],
                             "usage": {"completion_tokens": 3, "prompt_tokens": 50}})


class LlmClientTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        self.server.status, self.server.requests = {"/health": 200}, []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        no_proxy = mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1,localhost"})
        no_proxy.start()
        self.addCleanup(no_proxy.stop)

    def test_raw_stream_request_and_typed_grammar(self):
        ctx = {"refs": {"b": 0, "e": 0, "c": 0}, "places": [], "routines": [], "blueprints": [], "players": []}
        turn = session.make_llm_brain(self.url).turn(["<world>", "x", "</world>"], ctx)
        self.assertEqual(turn.text, "<act> chop expect: ok in 1m\n<eot>")
        self.assertEqual((turn.tokens, turn.prompt_tokens), (9, 120))
        session.make_llm_brain(self.url, grammar="typed", api_key="k").turn(["<world>"], ctx)
        (path, body, auth), (_, typed, typed_auth) = self.server.requests
        self.assertEqual(path, "/completion")
        self.assertEqual(body["prompt"], "<world>\nx\n</world>\n")
        self.assertEqual(body["stop"], ["<eot>"])
        self.assertNotIn("grammar", body)
        self.assertIn("root", typed["grammar"])
        self.assertEqual((auth, typed_auth), (None, "Bearer k"))

    def test_chat_endpoint(self):
        turn = session.make_llm_brain(self.url, api="chat", model="m").turn(["<world>"], {})
        self.assertEqual(turn.text, "<say> salut\n<eot>")
        path, body, _ = self.server.requests[0]
        self.assertEqual((path, body["model"], len(body["messages"])), ("/v1/chat/completions", "m", 2))
        with self.assertRaises(ValueError):
            session.make_llm_brain(self.url, api="grpc")

    def test_readiness_waits_while_the_model_loads(self):
        self.server.status = {"/health": 200}
        self.assertTrue(session.endpoint_ready(self.url, timeout_s=0))
        self.server.status = {"/health": 503, "/v1/models": 200}
        self.assertFalse(session.endpoint_ready(self.url, timeout_s=0))
        self.server.status = {"/v1/models": 200}  # OpenAI-compatible server without /health
        self.assertTrue(session.endpoint_ready(self.url, timeout_s=0))

    def test_llama_server_command_is_built_without_running_it(self):
        command = session.build_llama_server_cmd("llama-server", "m.gguf", 8123, ctx_size=4096, gpu_layers=10)
        self.assertEqual(command, ["llama-server", "-m", "m.gguf", "--host", "127.0.0.1", "--port", "8123",
                                   "-c", "4096", "-ngl", "10"])
        with self.assertRaises(FileNotFoundError):
            session.LlamaServer("missing.gguf", 1, Path("unused.log"))


# ---------------------------------------------------------------------------
# Node bridge with a fake bot
# ---------------------------------------------------------------------------
FAKE_BOT_JS = """
const { startBridge } = require(%s)
const bot = { username: 'Maax', players: { Maax: {}, Celandine: {} }, inventory: { slots: { 45: { name: 'shield' } } },
  game: { dimension: 'overworld' }, oxygenLevel: 20, quit: () => {},
  entity: { position: { offset: () => ({ head: true }) } }, blockAt: q => ({ light: q.head ? 11 : 9 }) }
const ex = {
  placed: new Set(['1,64,1', '40,64,40', '2,64,2']), heard: [], idle: true, probeLog: [],
  state: () => ({ pos: [0, 64, 0], hp: 20, food: 20, inv: { oak_log: 5 }, armor: [null, null, null, null],
    held: null, stored: { coal: 2 }, stats: { deaths: 1 }, light: 12, night: false, places: [] }),
  me: () => [0, 64, 0],
  blockName: p => (p[0] === 2 ? 'air' : 'crafting_table'),
  sky: () => false, inWater: () => true, obs: () => '<obs>\\n</obs>', delta: () => '',
  do: async line => ({ lines: ['<res> ok 1s | +oak_log 1'], out: {} }), setup: async () => {}
}
startBridge({ bot, ex, parse: {}, input: process.stdin, output: process.stdout, intervalMs: 100 })
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class BridgeTests(unittest.TestCase):
    def test_the_bridge_is_valid_javascript(self):
        done = subprocess.run(["node", "--check", str(HERE / "bridge_serve.js")], capture_output=True, text=True,
                              timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_python_receives_replies_and_pushed_telemetry(self):
        out = temp_dir(self)
        script = out / "fake_bot.js"
        script.write_text(FAKE_BOT_JS % json.dumps(str(HERE / "bridge_serve.js")), encoding="utf-8")
        pushed, logs, got = [], [], threading.Event()

        def on_telemetry(snapshot):
            pushed.append(snapshot)
            got.set()

        previous = os.environ.get("M2X_SERVE_JS")
        world = session.connect_world("127.0.0.1", 1, "Maax", on_telemetry=on_telemetry, on_log=logs.append,
                                      bridge_js=script, connect_timeout_s=60)
        self.addCleanup(world.close)
        self.assertEqual(os.environ.get("M2X_SERVE_JS"), previous)
        self.assertEqual(world.state()["inv"], {"oak_log": 5})
        self.assertEqual(world.do(act("chop")), ["<res> ok 1s | +oak_log 1"])
        self.assertEqual(world.players(), ["Celandine"])
        self.assertTrue(got.wait(30), "no telemetry pushed")
        snapshot = pushed[0]
        self.assertEqual(snapshot["offhand"], "shield")
        self.assertEqual(snapshot["placed_blocks"], {"crafting_table": 2})  # air is not a placed block
        self.assertEqual(snapshot["placed_near"], 1)
        self.assertEqual((snapshot["sky"], snapshot["in_water"], snapshot["deaths"]), (False, True, 1))
        self.assertEqual(snapshot["block_light"], 11)
        with self.assertRaises(RuntimeError):
            world.call("bogus")
        deadline = time.monotonic() + 30
        while not logs and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertIn("unknown op", logs[0]["err"])
        process = world.p
        world.close()
        self.assertIsNotNone(process.wait(timeout=30))


if __name__ == "__main__":
    unittest.main()
