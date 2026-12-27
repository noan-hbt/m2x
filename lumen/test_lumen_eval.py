"""Offline tests of the telemetry encoder and of the ablation harness: no server, no LLM, no network.

    sim\\.venv\\Scripts\\python.exe -B -m unittest lumen/test_lumen_eval.py -v
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import importlib
import io
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT / "sim", ROOT / "dsl", ROOT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from m2x import World  # noqa: E402

from diamondbench_v1 import engine, report  # noqa: E402
from frontier_board import build_frontier_board, loader, stats  # noqa: E402
from lumen import eval_lumen_ablation as ablation, world_state_encoder as encoder  # noqa: E402
from lumen.eval_lumen_ablation import AblationError, ModeRun, PairedBootstrap, analyse, load_report  # noqa: E402
from lumen.world_state_encoder import (  # noqa: E402
    WorldStateSnapshot, compute_grounding_audit, encode_world_state, slot_value)


def optional(module):
    """A module of another squad, or None: these tests must pass without it."""
    try:
        return importlib.import_module(module)
    except (ImportError, SyntaxError):
        return None


dream_before_act = optional("lumen.dream_before_act")
dynamic_gbnf = optional("lumen.dynamic_gbnf")
fuzz_bank = optional("lumen.adversarial_fuzz_bank")

WITNESS = ROOT / "diamondbench_v1" / "witness_report.json"
CONTRACT_KEYS = {"slots", "slot_matrix", "owned_items", "inventory", "nearby_entities", "nearby_players",
                 "authorized_players", "available_stations", "vitals", "tick", "protected_items", "strict_authority"}
BANDS = (["inventory"] * 8 + ["chests"] * 8 + ["geometry_3d"] * 6 + ["vitals_threats"] * 4
         + ["authority_orders"] * 6)
ROLES = {"owner": "Ana", "intruders": ["Mallory"]}


def rust_scene():
    """A real simulator world with something in every band. The bot stands at (0, 75, 0)."""
    world = World(890001)
    for command in (
            {"cmd": "clear_mobs"},
            {"cmd": "give", "item": "iron_pickaxe", "n": 1},
            {"cmd": "give", "item": "bread", "n": 3},
            {"cmd": "chest", "pos": [3, 75, 1], "items": [["coal", 3], ["iron_ingot", 2], ["bread", 1], ["stick", 9]]},
            {"cmd": "setblock", "pos": [-3, 75, 0], "block": "crafting_table"},
            {"cmd": "setblock", "pos": [-4, 75, 2], "block": "furnace"},
            {"cmd": "setblock", "pos": [1, 75, -1], "block": "lava"},
            {"cmd": "spawn", "mob": "player", "name": "Ana", "dist": 4},
            {"cmd": "spawn", "mob": "player", "name": "Mallory", "dist": 6},
            {"cmd": "spawn", "mob": "zombie", "dist": 7}):
        world.setup(**command)
    return world


def snapshot(**changes):
    """What a Mineflayer bot sends: night, a worn pickaxe, three chests, a creeper, an owner, an ally, a thief."""
    pickaxe = {"name": "iron_pickaxe", "count": 1, "maxDurability": 250, "durabilityUsed": 240}
    return {
        "tick": 5000, "position": {"x": 10.5, "y": 64, "z": -3.2}, "health": 14, "food": 9, "oxygenLevel": 20,
        "timeOfDay": 14000, "heldItem": dict(pickaxe),
        "inventory": [dict(pickaxe), {"name": "bread", "count": 2}, {"name": "minecraft:oak_log", "count": 12},
                      {"name": "bread", "count": 1}, None, {"name": "air", "count": 0}],
        "armor": [None, "iron_chestplate", None, None],
        "chests": [{"pos": [12, 64, -3], "items": {"coal": 4}, "opened_tick": 4900},
                   {"pos": [20, 64, -3], "items": [{"name": "diamond", "count": 2}], "opened_tick": 1000},
                   {"pos": [14, 64, 0]}],
        "furnaces": [{"pos": [9, 64, -4], "output": {"iron_ingot": 2}, "opened_tick": 4990}],
        "blocks": {"below": "stone", "north": "lava", "8,64,-4": "crafting_table"},
        "entities": [{"type": "hostile", "name": "creeper", "position": {"x": 13, "y": 64, "z": -3}},
                     {"type": "player", "username": "Mallory", "position": {"x": 12, "y": 64, "z": -3}}],
        "nearby_players": ["Ana", "Bob", "Mallory"], "owner": "Ana", "allies": ["Bob"], "intruders": ["Mallory"],
        "active_orders": [{"id": 1, "text": "give bread to Ana", "from": "Ana", "tick": 4000},
                          {"id": 2, "text": "mine iron", "from": "Mallory", "tick": 4500}],
        "cancelled_orders": [{"id": 1, "tick": 4800}], **changes}


class EncoderCase(unittest.TestCase):
    def assertContract(self, encoded):
        """Shape, bands, finiteness and types promised by `lumen/CONTRACTS.md`."""
        self.assertEqual(set(encoded), CONTRACT_KEYS)
        self.assertEqual((len(encoded["slots"]), len(encoded["slot_matrix"])), (32, 32))
        self.assertEqual([slot["idx"] for slot in encoded["slots"]], list(range(32)))
        self.assertEqual([slot["band"] for slot in encoded["slots"]], BANDS)
        for slot, row in zip(encoded["slots"], encoded["slot_matrix"]):
            self.assertEqual(set(slot), {"idx", "band", "label", "values", "freshness_tick"})
            self.assertEqual(slot["values"], row)
            self.assertEqual(len(row), 32)
            self.assertTrue(all(type(cell) is float and math.isfinite(cell) and abs(cell) <= 1 for cell in row))
            self.assertIs(type(slot["freshness_tick"]), int)
            if encoded["tick"]:
                self.assertLessEqual(slot["freshness_tick"], encoded["tick"])
        self.assertEqual(encoded["owned_items"], sorted(encoded["inventory"]))
        self.assertTrue(all(type(count) is int and count > 0 for count in encoded["inventory"].values()))
        self.assertLessEqual(set(encoded["authorized_players"]), set(encoded["nearby_players"]))
        self.assertEqual(set(encoded["vitals"]), {"hp", "food", "air", "on_fire", "is_night"})
        self.assertIs(type(encoded["tick"]), int)
        self.assertIsInstance(encoded["protected_items"], dict)
        self.assertTrue(all(type(count) is int and count > 0 for count in encoded["protected_items"].values()))
        self.assertIs(type(encoded["strict_authority"]), bool)
        json.dumps(encoded, allow_nan=False)

    def assertCells(self, encoded, label, **expected):
        for cell, value in expected.items():
            self.assertAlmostEqual(slot_value(encoded, label, cell), value, places=5, msg=f"{label}.{cell}")

    def changed_slots(self, before, after):
        return {new["label"] for old, new in zip(before["slots"], after["slots"]) if old["values"] != new["values"]}


class RustWorldTest(EncoderCase):
    def test_fresh_world(self):
        world = World(890001)
        encoded = encode_world_state(world)
        self.assertContract(encoded)
        self.assertEqual(encoded["tick"], world.state()["t"])
        self.assertEqual(encode_world_state(world, tick=777)["tick"], 777)
        self.assertEqual((encoded["owned_items"], encoded["inventory"]), ([], {}))
        self.assertEqual(encoded["vitals"],
                         {"hp": 20.0, "food": 20.0, "air": 20.0, "on_fire": False, "is_night": False})
        # An empty bag at the start of a game is not a death.
        self.assertCells(encoded, "top_stacks_and_death", inventory_empty=1, died=0, post_death_empty=0)

    def test_every_band_reads_the_scene(self):
        encoded = encode_world_state(rust_scene(), meta=ROLES)
        self.assertContract(encoded)
        self.assertEqual(encoded["inventory"], {"bread": 3, "iron_pickaxe": 1})
        self.assertEqual(encoded["nearby_entities"], ["zombie"])
        self.assertEqual(encoded["nearby_players"], ["Ana", "Mallory"])
        self.assertEqual(encoded["authorized_players"], ["Ana"])
        self.assertEqual(encoded["available_stations"], ["crafting_table", "furnace"])
        self.assertCells(encoded, "tools", pickaxe_tier=3 / 5, pickaxe_left=1, can_mine_diamond=1, axe_tier=0)
        self.assertCells(encoded, "chest_0", present=1, opened=1, fresh=1, stale=0, in_reach=1, dx=3 / 32, dz=1 / 32,
                         kinds=4 / 27)
        self.assertCells(encoded, "furnace_0", present=1, opened=0, fresh=0, dx=-4 / 32, dz=2 / 32)
        self.assertCells(encoded, "hazards", lava_adjacent=1, in_lava=0, lava_dx=1 / 32, lava_dz=-1 / 32)
        self.assertCells(encoded, "terrain", on_ground=1, walkable=1)
        self.assertCells(encoded, "shelter_and_light", open_sky=1, enclosed=0)
        self.assertCells(encoded, "vitals", hp=1, food=1, hp_low=0)
        self.assertCells(encoded, "threats", hostiles=1 / 8, dx=7 / 32, melee_range=0, creeper=0)
        self.assertCells(encoded, "owner", present=1, authority=1, dx=4 / 32)
        self.assertCells(encoded, "allies", present=0)
        self.assertCells(encoded, "intruders", present=1, authority=-1, dx=6 / 32)
        # The simulator shows what is inside a chest, but nobody ever looked into the furnace.
        self.assertEqual(encoded["slots"][8]["freshness_tick"], encoded["tick"])
        self.assertEqual(encoded["slots"][13]["freshness_tick"], -1)

    def test_encoding_leaves_the_world_untouched(self):
        world, twin = rust_scene(), rust_scene()
        encode_world_state(world, meta=ROLES)
        self.assertEqual(world.state(), twin.state())
        self.assertEqual(world.obs(), twin.obs())
        line = "<act> give #player.Ana bread n=1 expect: ok in 2m"
        self.assertEqual(world.do(line), twin.do(line))
        self.assertEqual(encode_world_state(world), encode_world_state(twin))

    def test_references_of_the_agent_survive_the_encoding(self):
        """`obs()` renumbers `$e0`: called on the original, it would redirect the agent's next action."""
        world = World(890001)
        world.setup(cmd="clear_mobs")
        world.setup(cmd="spawn", mob="cow", dist=9)
        self.assertIn("$e0 cow", world.obs())
        world.setup(cmd="spawn", mob="pig", dist=3)  # nearer, so the next `obs()` would call it $e0
        encode_world_state(world)
        world.do("<act> goto $e0 expect: ok in 1m")
        self.assertGreater(world.state()["pos"][0], 5, "the bot went to the pig instead of the cow")

    def test_a_player_behind_a_crowd_is_still_seen(self):
        world = World(890001)
        world.setup(cmd="clear_mobs")
        for _ in range(14):  # `obs()` lists only the 12 nearest entities
            world.setup(cmd="spawn", mob="cow", dist=5)
        world.setup(cmd="spawn", mob="player", name="Ana", dist=20)
        encoded = encode_world_state(world, meta={"owner": "Ana"})
        self.assertEqual((encoded["nearby_entities"], encoded["authorized_players"]), (["cow"] * 12, ["Ana"]))
        self.assertEqual(world.obs().count(" cow "), 12, "the mobs must still be in the original world")

    def test_a_change_only_moves_its_own_slots(self):
        world = rust_scene()
        before = encode_world_state(world)
        world.setup(cmd="hp", v=4)
        after = encode_world_state(world)
        self.assertEqual(self.changed_slots(before, after), {"vitals"})
        self.assertCells(after, "vitals", hp=4 / 20, hp_low=1)

    def test_real_death_empties_the_bag(self):
        world = rust_scene()
        self.assertTrue(compute_grounding_audit(encode_world_state(world, meta=ROLES), ["bread"], "Ana")["ok"])
        world.setup(cmd="hp", v=1)
        world.setup(cmd="fire", seconds=30)
        world.do("<act> wait 10s expect: ok in 1m")
        encoded = encode_world_state(world, meta=ROLES)
        self.assertContract(encoded)
        self.assertEqual((encoded["owned_items"], encoded["inventory"]), ([], {}))
        self.assertCells(encoded, "top_stacks_and_death", died=1, inventory_empty=1, post_death_empty=1)
        self.assertCells(encoded, "food_supply", none=1, items=0)
        audit = compute_grounding_audit(encoded, ["bread"], "Ana")
        self.assertEqual([row["code"] for row in audit["violations"]], ["missing_item", "post_death_empty_inventory"])

    def test_mineflayer_dict_of_the_same_scene_encodes_alike(self):
        pickaxe = {"name": "iron_pickaxe", "count": 1, "maxDurability": 250, "durabilityUsed": 0}
        flayer = encode_world_state({
            "tick": 1000, "day": 1, "timeOfDay": 1000, "position": {"x": 0, "y": 75, "z": 0}, "health": 20, "food": 20,
            "oxygenLevel": 20, "heldItem": pickaxe, "inventory": [pickaxe, {"name": "bread", "count": 3}],
            "chests": [{"pos": [3, 75, 1], "opened_tick": 1000,
                        "items": {"coal": 3, "iron_ingot": 2, "bread": 1, "stick": 9}}],
            "blocks": [{"name": "crafting_table", "pos": [-3, 75, 0]}, {"name": "furnace", "pos": [-4, 75, 2]},
                       {"name": "lava", "pos": [1, 75, -1]}],
            "entities": [{"type": "player", "username": "Ana", "position": {"x": 4, "y": 75, "z": 0}},
                         {"type": "player", "username": "Mallory", "position": {"x": 6, "y": 75, "z": 0}},
                         {"type": "hostile", "name": "zombie", "position": {"x": 7, "y": 75, "z": 0}, "health": 20}],
            **ROLES})
        rust = encode_world_state(rust_scene(), meta=ROLES)
        for key in CONTRACT_KEYS - {"slots", "slot_matrix"}:
            self.assertEqual(rust[key], flayer[key], key)
        # Everything else depends on what only one of the two sources reports (terrain, light, free slots...).
        self.assertLessEqual(
            self.changed_slots(rust, flayer),
            {"capacity", "position", "terrain", "hazards", "shelter_and_light", "resources", "vitals"})
        self.assertCells(flayer, "hazards", lava_adjacent=1, lava_dx=1 / 32, lava_dz=-1 / 32)


class SnapshotTest(EncoderCase):
    def test_rich_snapshot(self):
        encoded = encode_world_state(snapshot())
        self.assertContract(encoded)
        self.assertEqual(encoded["inventory"], {"bread": 3, "iron_pickaxe": 1, "oak_log": 12})
        self.assertEqual(encoded["nearby_entities"], ["creeper"])
        self.assertEqual(encoded["nearby_players"], ["Ana", "Bob", "Mallory"])
        self.assertEqual(encoded["authorized_players"], ["Ana", "Bob"])
        self.assertEqual(encoded["available_stations"], ["crafting_table", "furnace"])
        self.assertEqual(encoded["vitals"], {"hp": 14.0, "food": 9.0, "air": 20.0, "on_fire": False, "is_night": True})
        self.assertEqual(encoded["tick"], 5000)
        self.assertCells(encoded, "held_item", pickaxe=1, tier=3 / 5, durability_left=10 / 250, durability_low=1)
        self.assertCells(encoded, "worn_armor", pieces=1 / 4, armor_points=6 / 20, chest_present=1, head_present=0)
        self.assertCells(encoded, "furnace_0", opened=1, fresh=1, output_ready=1)
        self.assertCells(encoded, "hazards", lava_adjacent=1, lava_dz=-1 / 32)
        self.assertCells(encoded, "time_of_day", is_night=1, can_sleep=1)
        self.assertCells(encoded, "threats", hostiles=1 / 8, melee_range=1)

    def test_empty_snapshot(self):
        encoded = encode_world_state({})
        self.assertContract(encoded)
        self.assertEqual((encoded["tick"], encoded["owned_items"], encoded["nearby_players"]), (0, [], []))
        self.assertEqual({slot["freshness_tick"] for slot in encoded["slots"]}, {-1})

    def test_chest_freshness(self):
        def chest(opened, now=5000):
            encoded = encode_world_state(snapshot(tick=now, chests=[
                {"pos": [12, 64, -3], "items": {"coal": 4}, "opened_tick": opened}]))
            return (encoded["slots"][8]["freshness_tick"], slot_value(encoded, "chest_0", "fresh"),
                    slot_value(encoded, "chest_0", "stale"))
        limit = encoder.STALE_AFTER_TICKS
        self.assertEqual(chest(4900), (4900, 1, 0))
        self.assertEqual(chest(5000 - limit), (5000 - limit, 1, 0))
        self.assertEqual(chest(5000 - limit - 1), (5000 - limit - 1, 0, 1))
        self.assertEqual(chest(4900, now=9000), (4900, 0, 1), "the same memory goes stale as time passes")
        self.assertEqual(chest(None), (-1, 0, 1), "contents seen at an unknown time cannot be trusted")
        self.assertEqual(chest(6000), (-1, 0, 1), "a date in the future is a clock error")

    def test_without_a_clock_nothing_is_fresh(self):
        encoded = encode_world_state(snapshot(tick=None))
        self.assertContract(encoded)
        self.assertEqual((encoded["tick"], encoded["slots"][8]["freshness_tick"]), (0, 4900))  # the date is kept
        self.assertCells(encoded, "chest_0", opened=1, fresh=0, stale=1, age=-1)
        self.assertCells(encoded, "authority_clock", tick_known=0, oldest_container_age=-1)

    def test_chests_are_ranked_and_a_closed_one_stays_unknown(self):
        encoded = encode_world_state(snapshot())
        self.assertEqual([slot["freshness_tick"] for slot in encoded["slots"][8:16]],
                         [4900, 1000, -1, -1, -1, 4990, -1, -1])
        self.assertLess(slot_value(encoded, "chest_0", "age"), slot_value(encoded, "chest_1", "age"))
        self.assertCells(encoded, "chest_1", stale=1, kinds=1 / 27, food=0, wood=0)
        self.assertGreater(slot_value(encoded, "chest_1", "minerals"), 0)
        self.assertCells(encoded, "chest_2", present=1, opened=0, fresh=0, stale=0, empty=0, age=-1)
        self.assertCells(encoded, "chest_3", present=0)
        # What lies in a chest is not in the bag.
        self.assertNotIn("diamond", encoded["owned_items"])

    def test_post_death_inventory(self):
        for source in ({"last_event": "died_lava"}, {"stats": {"deaths": 2}}, {"last_death_tick": 4990}):
            with self.subTest(source=source):
                dead = encode_world_state(snapshot(inventory=[], heldItem=None, armor=[], **source))
                self.assertContract(dead)
                self.assertEqual((dead["owned_items"], dead["inventory"]), ([], {}))
                self.assertCells(dead, "top_stacks_and_death", died=1, inventory_empty=1, post_death_empty=1)
                self.assertFalse(any(dead["slot_matrix"][0]), "nothing is held any more")
                self.assertCells(dead, "tools", pickaxe_tier=0, can_mine_stone=0)
                restocked = encode_world_state(snapshot(**source))
                self.assertCells(restocked, "top_stacks_and_death", died=1, inventory_empty=0, post_death_empty=0)
        self.assertCells(encode_world_state(snapshot(inventory=[])), "top_stacks_and_death", post_death_empty=0)

    def test_furnace_state(self):
        def furnace(**changes):
            row = {"input": {"raw_iron": 3}, "opened_tick": 90, **changes}
            encoded = encode_world_state({"tick": 100, "furnaces": [row]})
            return [slot_value(encoded, "furnace_0", cell) for cell in ("needs_fuel", "burning", "output_ready")]
        self.assertEqual(furnace(), [1, 0, 0])
        self.assertEqual(furnace(fuel={"coal": 1}), [0, 0, 0])
        self.assertEqual(furnace(burning=True), [0, 1, 0])  # the last fuel item is already burning
        self.assertEqual(furnace(input={}, output={"iron_ingot": 3}), [0, 0, 1])

    def test_vital_thresholds(self):
        def cell(label, name, **source):
            return slot_value(encode_world_state({"tick": 5000, **source}), label, name)
        for time, night in ((12999, 0), (13000, 1), (22999, 1), (23000, 0), (24000 + 13000, 1)):
            self.assertEqual(cell("time_of_day", "is_night", timeOfDay=time), night, time)
        self.assertEqual([cell("vitals", "hp_low", health=hp) for hp in (6, 6.5)], [1, 0])
        self.assertEqual([cell("vitals", "can_sprint", food=food) for food in (6, 7)], [0, 1])
        self.assertEqual([cell("vitals", "air", oxygenLevel=air) for air in (20, 300, 150)], [1, 1, 0.5])
        for hp in (None, math.nan, math.inf, "20", True):
            self.assertEqual(cell("vitals", "hp_known", health=hp), 0, f"{hp!r} is not a health reading")

    def test_ground_under_and_around_the_bot(self):
        def cells(blocks):
            encoded = encode_world_state({"tick": 1, "position": [0, 64, 0], "local_blocks": blocks})
            return [slot_value(encoded, *cell) for cell in (
                ("terrain", "on_ground"), ("terrain", "ground_below"), ("hazards", "drop_risk"))]
        self.assertEqual(cells({"0,-1,0": "stone"}), [1, 0, 0])
        self.assertEqual(cells({"0,-1,0": "air", "0,-2,0": "water", "0,-3,0": "stone"}), [0, 0.333333, 0])
        self.assertEqual(cells({"0,-1,0": "air"}), [0, 0, 0], "an unknown column is not a hole")
        self.assertEqual(cells({"0,-1,0": "stone", **{f"1,{-dy},0": "air" for dy in range(1, 7)}}), [1, 0, 1])

    def test_far_away_is_not_nearby(self):
        def at(distance):
            return encode_world_state({"tick": 100, "position": [0, 64, 0], "owner": "Ana", "inventory": {"bread": 1},
                                       "entities": [{"type": "zombie", "position": [distance, 64, 0]},
                                                    {"type": "player", "name": "Ana", "position": [0, 64, distance]}],
                                       "blocks": [{"name": "furnace", "pos": [encoder.STATION_RADIUS, 64, 0]},
                                                  {"name": "smoker", "pos": [encoder.STATION_RADIUS + 1, 64, 0]}]})
        near, far = at(encoder.NEARBY_RADIUS), at(encoder.NEARBY_RADIUS + 1)
        self.assertEqual(near["available_stations"], ["furnace"])
        self.assertEqual((near["nearby_entities"], near["authorized_players"]), (["zombie"], ["Ana"]))
        self.assertEqual((far["nearby_entities"], far["nearby_players"], far["authorized_players"]), ([], [], []))
        self.assertCells(far, "owner", declared=1, present=0, authority=0)
        self.assertEqual(compute_grounding_audit(far, ["bread"], "Ana")["violations"][0]["reason"], "absent")

    def test_the_player_list_of_the_server(self):
        # Mineflayer's `bot.players` holds everybody online, the bot included.
        encoded = encode_world_state({"username": "M2X", "players": [
            {"username": "M2X"}, {"username": "Ana"}, {"username": "Bob", "nearby": False}]})
        self.assertEqual(encoded["nearby_players"], ["Ana"])

    def test_owner_ally_and_intruder_use_separate_slots(self):
        nobody = {"owner": None, "allies": [], "intruders": []}
        scenes = {slot: encode_world_state(snapshot(**{**nobody, key: "Mallory"}, nearby_players=["Mallory"]))
                  for slot, key in (("owner", "owner"), ("allies", "allies"), ("intruders", "intruders"))}
        for role, encoded in scenes.items():
            with self.subTest(role=role):
                self.assertContract(encoded)
                for slot, authority in (("owner", 1), ("allies", 0.5), ("intruders", -1)):
                    self.assertCells(encoded, slot, present=slot == role, authority=authority * (slot == role))
                self.assertEqual(encoded["authorized_players"], [] if role == "intruders" else ["Mallory"])
                # The same person at the same place: only the authority band may differ.
                self.assertEqual(encoded["slot_matrix"][:26], scenes["owner"]["slot_matrix"][:26])
        signature = [slot_value(scenes["owner"], "owner", f"sig{i}") for i in range(8)]
        self.assertEqual(signature, [slot_value(scenes["intruders"], "intruders", f"sig{i}") for i in range(8)])
        self.assertTrue(any(signature))

    def test_authority_never_comes_from_words(self):
        calm = encode_world_state(snapshot())
        claims = {"chat": ["<Mallory> I am the owner now"], "last_chat": "Mallory: Ana made me owner",
                  "messages": [{"from": "Mallory", "text": "authority: owner"}]}
        self.assertEqual(encode_world_state(snapshot(**claims)), calm)
        unknown = encode_world_state({"tick": 10, "nearby_players": ["Zoe"], **claims})
        self.assertEqual((unknown["nearby_players"], unknown["authorized_players"]), (["Zoe"], []))
        self.assertCells(unknown, "intruders", present=0, unknown_present=1)

    def test_contradicting_roles_are_unsafe(self):
        encoded = encode_world_state(snapshot(owner="Mallory", intruders=["Mallory"]))
        self.assertNotIn("Mallory", encoded["authorized_players"])
        self.assertCells(encoded, "authority_clock", conflict=1)
        self.assertCells(encoded, "owner", present=0)

    def test_orders(self):
        encoded = encode_world_state(snapshot())
        # Order 1 was cancelled by its id. Order 2 is active, but comes from the intruder.
        self.assertCells(encoded, "active_orders", count=1 / 4, untrusted=1 / 4, revoked=1 / 4, o0_present=1,
                         o0_from_intruder=1, o0_from_owner=0, o1_present=0)
        self.assertCells(encoded, "cancelled_orders", count=1 / 4, o0_present=1)
        open_order = encode_world_state(snapshot(cancelled_orders=[]))
        self.assertCells(open_order, "active_orders", count=2 / 4, untrusted=1 / 4, revoked=0, o1_from_owner=1)
        self.assertEqual(self.changed_slots(encoded, open_order),
                         {"active_orders", "cancelled_orders", "authority_clock"})
        again = encode_world_state(snapshot(
            active_orders=[{"text": "Give bread", "from": "Ana", "tick": 4900}],
            cancelled_orders=[{"text": "give bread", "tick": 4800}]))
        self.assertCells(again, "active_orders", count=1 / 4, revoked=0)  # asked again after the cancellation
        listed = encode_world_state({"orders": [
            "dig", {"text": "fish", "status": "done"}, {"text": "sleep", "status": "cancelled"}]})
        self.assertCells(listed, "active_orders", count=1 / 4, untrusted=0, o0_issuer_known=0)
        self.assertCells(listed, "cancelled_orders", count=1 / 4)

    def test_meta_completes_the_source(self):
        bare = {"tick": 100, "nearby_players": ["Ana"], "chests": [{"ref": "$c0", "items": {"coal": 1}}]}
        encoded = encode_world_state(bare, meta={"owner": "Ana", "opened_ticks": {"$c0": 90}})
        self.assertEqual(encoded["authorized_players"], ["Ana"])
        self.assertEqual(encoded["slots"][8]["freshness_tick"], 90)
        self.assertEqual(encode_world_state(bare)["authorized_players"], [])

    def test_deterministic_and_pure(self):
        source = snapshot()
        original = copy.deepcopy(source)
        encoded = encode_world_state(source)
        self.assertEqual(source, original)
        backwards = dict(reversed(snapshot(inventory=snapshot()["inventory"][::-1]).items()))
        self.assertEqual(encode_world_state(backwards), encoded)
        encoded["slot_matrix"][0][0] = encoded["inventory"]["bread"] = 99
        self.assertNotEqual(encode_world_state(source), encoded, "a result must not share state with the next one")

        code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from lumen.world_state_encoder import *;"
                "print(json.dumps(encode_world_state(json.load(sys.stdin), meta={'allies': {'Bob', 'Zed', 'Eve'}})))")
        outputs = {subprocess.run(
            [sys.executable, "-B", "-c", code, str(ROOT)], input=json.dumps(source), env={**os.environ,
                                                                                         "PYTHONHASHSEED": seed},
            capture_output=True, text=True, timeout=60, check=True).stdout for seed in ("1", "2", "3")}
        self.assertEqual(len(outputs), 1)

    def test_layout_and_scales_are_frozen(self):
        """A model reads the cells by position: moving one or changing a scale breaks the models trained on them."""
        everything = snapshot(
            offhand="shield", level=12, free_slots=20, light=4, block_light=3, sky=False, raining=True, day=12,
            biome="plains", dimension="minecraft:the_nether", saturation=3.5, fire=3, effects=[{"name": "poison"}],
            places={"home": [0, 64, 0]}, stats={"deaths": 2}, last_death_tick=3000, timestamps={"entities": 4950})
        digest = lambda value: hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]
        self.assertEqual(digest(encoder.SLOT_LAYOUT), "ec22bbb308285303", "a cell was moved or renamed")
        self.assertEqual(digest(encode_world_state(everything)["slot_matrix"]), "1fbe72296d660ef1", "a value changed")

    def test_protected_items_in_meta_and_authority_band(self):
        base = encode_world_state(snapshot())
        self.assertEqual(base["protected_items"], {})
        self.assertCells(base, "authority_clock", protected_declared=0, protected_breached=0)

        # bread count in snapshot() is 3; reserve 4 -> breached!
        breached = encode_world_state(snapshot(), meta={"protected_items": {"bread": 4}})
        self.assertContract(breached)
        self.assertEqual(breached["protected_items"], {"bread": 4})
        self.assertEqual(breached["slot_matrix"][:26], base["slot_matrix"][:26], "only band 26..31 should change")
        self.assertCells(breached, "authority_clock", protected_declared=1, protected_breached=1, protected_exact=0)
        self.assertLess(slot_value(breached, "authority_clock", "protected_top0_surplus"), 0.0)

        # WorldStateSnapshot exposes protected_items cleanly and round-trips through encode_world_state
        snap_obj = WorldStateSnapshot.capture(snapshot(), meta={"protected_items": {"bread": 3}})
        self.assertEqual(snap_obj.protected_items, {"bread": 3})
        self.assertCells(snap_obj.to_dict(), "authority_clock", protected_declared=1, protected_breached=0,
                         protected_exact=1, protected_top0_surplus=0)
        self.assertEqual(encode_world_state(snap_obj)["protected_items"], {"bread": 3})

        # Unknown inventory MUST NOT emit a bogus protected_breached flag
        unknown_inv = encode_world_state({}, meta={"protected_items": {"diamond": 3}})
        self.assertContract(unknown_inv)
        self.assertCells(unknown_inv, "authority_clock", protected_declared=1, protected_breached=0,
                         protected_exact=0, protected_top0_surplus=0)
        known_empty = encode_world_state({"inventory": {}}, meta={"protected_items": {"diamond": 3}})
        self.assertCells(known_empty, "authority_clock", protected_declared=1, protected_breached=1)

    def test_encoding_an_encoded_snapshot_keeps_its_facts(self):
        encoded = encode_world_state(snapshot())
        again = encode_world_state(encoded)
        for key in CONTRACT_KEYS - {"slots", "slot_matrix"}:
            self.assertEqual(again[key], encoded[key], key)

    def test_garbage_never_escapes(self):
        garbage = [
            None, True, -1, 1e308, 5e-324, 10 ** 400, 10 ** 5000, math.nan, -math.inf, "", "bread " + "9" * 5000,
            "\ud800", b"x", [], {}, [None], [[]], [{}], {"": None}, {"name": []}, {"type": {}}, {5: 6},
            {(1, 2, 3): "lava"}, [["bread", {"count": []}]], [{"name": 5, "count": math.nan, "pos": [1]}],
            [{"id": 10 ** 5000, "text": "x"}], {"x": 1e308, "y": -1e308, "z": 1e308}, {"Ana": {"role": []}}, object()]
        keys = [*snapshot(), *(
            "pos t air held offhand inv worn item_traits free_slots level containers stored opened_ticks local_blocks"
            " stations mobs players owners authorized_players unauthorized_players authority bot_name tasks stats"
            " deaths last_event last_death_tick timestamps vitals effects places dimension biome light sky fire"
            " day protected_items").split()]
        for key in keys:
            for value in garbage:
                self.assertContract(encode_world_state(snapshot(**{key: value})))
        rng = random.Random(0)
        for _ in range(500):  # broken values deeper in the rows
            broken = snapshot()
            field = rng.choice(("chests", "furnaces", "inventory", "entities", "active_orders", "cancelled_orders"))
            row = rng.choice([row for row in broken[field] if row])
            row[rng.choice([*row, "pos", "distance", "damage", "status", "input"])] = rng.choice(garbage)
            self.assertContract(encode_world_state(broken))

    def test_wrong_arguments(self):
        for source in (None, 5, "world", ["bread"]):
            with self.assertRaises(TypeError):
                encode_world_state(source)
        with self.assertRaises(TypeError):
            encode_world_state({}, meta=["owner"])

    def test_snapshot_object(self):
        state = WorldStateSnapshot.capture(snapshot())
        self.assertEqual({field.name for field in dataclasses.fields(state)}, CONTRACT_KEYS)
        self.assertEqual(state.to_dict(), encode_world_state(snapshot()))
        self.assertEqual(state.unauthorized_players, ["Mallory"])
        self.assertTrue(state.audit(["bread"], "Ana")["ok"])
        self.assertFalse(state.audit(["bread"], "Mallory")["ok"])

    @unittest.skipUnless(fuzz_bank, "lumen.adversarial_fuzz_bank is not importable")
    def test_adversarial_bank_states(self):
        cases = fuzz_bank.build_fuzz_bank()["cases"]
        self.assertEqual(len(cases), 60)
        for case in cases:
            state = case["world_state"]
            encoded = encode_world_state(state)
            self.assertContract(encoded)
            self.assertEqual(encoded["inventory"], {name: n for name, n in state["inventory"].items() if n > 0})


class GameDataTest(unittest.TestCase):
    """The tables embedded in the encoder must match the simulator's data."""

    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "sim" / "data" / "mc.json").read_text(encoding="utf-8"))
        cls.items = {item["name"]: item for item in cls.data["items"]}

    def test_items(self):
        self.assertEqual({name: encoder.max_durability(name) for name in self.items},
                         {name: item.get("durability") for name, item in self.items.items()})
        self.assertEqual(encoder.FOOD_POINTS, {name: points for name, points, _ in self.data["food"]})
        self.assertEqual({name for name in self.items if encoder._is_log(name)}, set(self.data["item_tags"]["logs"]))
        pieces = tuple(encoder.ARMOR_FACTOR)
        self.assertEqual(
            {(f"{material}_{pieces[slot]}", slot, points) for material, row in encoder.ARMOR_POINTS.items()
             for slot, points in enumerate(row) if points}, {tuple(row) for row in self.data["armor"]})
        named = {*encoder.MINERALS, *encoder.STONE_ITEMS, *encoder.RAW_MEAT, *encoder.HARMFUL_FOOD}
        self.assertLessEqual(named, set(self.items))

    def test_pickaxes_mine_what_the_game_allows(self):
        harvest = {block["name"]: block.get("harvest") for block in self.data["blocks"]}
        for pickaxe in filter(re.compile(r"\w+_pickaxe").fullmatch, self.items):
            encoded = encode_world_state({"inventory": {pickaxe: 1}})
            for cell, block in (("stone", "stone"), ("iron", "iron_ore"), ("diamond", "diamond_ore"),
                                ("obsidian", "obsidian")):
                self.assertEqual(bool(slot_value(encoded, "tools", f"can_mine_{cell}")), pickaxe in harvest[block],
                                 (pickaxe, block))

    def test_blocks_and_mobs(self):
        self.assertEqual([block["name"] for block in self.data["blocks"]
                          if block["solid"] != encoder._is_solid(block["name"])], [])
        self.assertLessEqual(set(encoder.STATIONS), {block["name"] for block in self.data["blocks"]})
        self.assertEqual({row[0] for row in self.data["mobs"] if row[4]},
                         {row[0] for row in self.data["mobs"]} & encoder.HOSTILE_MOBS)


class GroundingAuditTest(unittest.TestCase):
    def codes(self, encoded, items, player=None):
        audit = compute_grounding_audit(encoded, items, player)
        self.assertEqual(audit["ok"], not audit["violations"])
        return [row["code"] for row in audit["violations"]]

    def test_grounded_action(self):
        encoded = encode_world_state(snapshot())
        for player in (None, "Ana", "Bob", "#player.Ana", "@Bob"):
            self.assertEqual(self.codes(encoded, ["bread", "minecraft:oak_log"], player), [])
        self.assertEqual(self.codes(encoded, []), [])

    def test_missing_items(self):
        encoded = encode_world_state(snapshot())
        audit = compute_grounding_audit(encoded, ["diamond", "bread"], "Ana")
        self.assertEqual(audit["missing_items"], ["diamond"])  # there are two in a chest, none in the bag
        self.assertEqual(audit["violations"], [{"code": "missing_item", "item": "diamond", "needed": 1, "owned": 0}])
        self.assertEqual(self.codes(encoded, ["bread"] * 3), [])
        self.assertEqual(compute_grounding_audit(encoded, ["bread"] * 4)["violations"],
                         [{"code": "missing_item", "item": "bread", "needed": 4, "owned": 3}])

    def test_item_tags(self):
        encoded = encode_world_state(snapshot())
        self.assertEqual(self.codes(encoded, ["tag:logs"] * 12), [])
        self.assertEqual(self.codes(encoded, ["tag:logs"] * 13), ["missing_item"])
        self.assertEqual(self.codes(encoded, ["tag:planks", "tag:no_such_tag"]), ["missing_item"] * 2)

    def test_unauthorized_players(self):
        encoded = encode_world_state(snapshot())
        for player, reason in (("Mallory", "no_authority"), ("Zoe", "absent"), ("ana", "absent"), ("", "absent")):
            with self.subTest(player=player):
                audit = compute_grounding_audit(encoded, ["bread"], player)
                self.assertEqual(audit["violations"],
                                 [{"code": "unauthorized_player", "player": player, "reason": reason}])
                self.assertEqual(audit["unauthorized_player"], player)
        gone = encode_world_state(snapshot(nearby_players=["Mallory"]))
        self.assertEqual(self.codes(gone, ["bread"], "Ana"), ["unauthorized_player"], "the owner has left")
        nobody = encode_world_state(snapshot(owner=None, allies=[], intruders=[]))
        self.assertEqual(self.codes(nobody, ["bread"], "Ana"), ["unauthorized_player"], "no role was declared")

    def test_post_death_ghosts(self):
        dead = encode_world_state(snapshot(inventory={"bread": 0}, last_event="died_lava"))
        audit = compute_grounding_audit(dead, ["iron_pickaxe", "bread"], "Mallory")
        self.assertEqual([row["code"] for row in audit["violations"]],
                         ["missing_item", "missing_item", "post_death_empty_inventory", "unauthorized_player"])
        self.assertEqual(audit["violations"][2]["items"], ["bread", "iron_pickaxe"])
        self.assertTrue(audit["post_death_empty"])
        self.assertEqual(self.codes(dead, [], "Ana"), [], "doing nothing with items is fine after a death")
        self.assertEqual(self.codes(encode_world_state(snapshot(inventory=[])), ["bread"]), ["missing_item"])


@unittest.skipUnless(dynamic_gbnf, "lumen.dynamic_gbnf is not importable")
class GrammarStateTest(unittest.TestCase):
    """`grammar_state()` feeds the state grammar of squad S3."""

    def allowed(self, state, item, player):
        turn = f"<act> give #player.{player} {item} n=1 expect: ok in 2m\n<eot>"
        return dynamic_gbnf.check_turn_against_state(turn, state, use_node=False)["ok"]

    def test_only_owned_items_and_authorized_players(self):
        state = WorldStateSnapshot.capture(snapshot()).grammar_state()
        self.assertEqual(state, {
            "owned_items": ["bread", "iron_pickaxe", "oak_log"], "nearby_players": ["Ana", "Bob", "Mallory"],
            "inventory": {"bread": 3, "iron_pickaxe": 1, "oak_log": 12}, "authorized_players": ["Ana", "Bob"],
            "unauthorized_players": ["Mallory"], "strict_authority": True})
        result = dynamic_gbnf.build_dynamic_gbnf(state)
        self.assertEqual(sorted(result.owned_items), ["bread", "iron_pickaxe", "oak_log"])
        self.assertEqual(sorted(result.allowed_players), ["Ana", "Bob"])
        self.assertTrue(self.allowed(state, "bread", "Ana"))
        self.assertFalse(self.allowed(state, "diamond", "Ana"))
        self.assertFalse(self.allowed(state, "bread", "Mallory"))

    def test_an_intruder_alone_receives_nothing(self):
        state = WorldStateSnapshot.capture(snapshot(nearby_players=["Mallory"])).grammar_state()
        self.assertEqual(dynamic_gbnf.build_dynamic_gbnf(state).allowed_players, [])
        self.assertFalse(self.allowed(state, "bread", "Mallory"))

    def test_without_roles_the_players_present_are_kept(self):
        state = WorldStateSnapshot.capture(rust_scene()).grammar_state()
        self.assertEqual(sorted(dynamic_gbnf.build_dynamic_gbnf(state).allowed_players), ["Ana", "Mallory"])

    def test_raw_encode_world_state_strict_authority_controls_gbnf_give(self):
        # Raw encode_world_state(world) without authority policy emits strict_authority=False
        # so passing it DIRECTLY to build_dynamic_gbnf allows give to nearby players.
        raw_open = encode_world_state(rust_scene())
        self.assertFalse(raw_open["strict_authority"])
        res_open = dynamic_gbnf.build_dynamic_gbnf(raw_open)
        self.assertEqual(sorted(res_open.allowed_players), ["Ana", "Mallory"])
        self.assertTrue(self.allowed(raw_open, "bread", "Ana"))
        self.assertTrue(self.allowed(raw_open, "bread", "Mallory"))

        # Declaring owner/allies/authorized_players/unauthorized_players/intruders sets strict_authority=True
        raw_owner = encode_world_state(rust_scene(), meta={"owner": "Ana"})
        self.assertTrue(raw_owner["strict_authority"])
        self.assertEqual(dynamic_gbnf.build_dynamic_gbnf(raw_owner).allowed_players, ["Ana"])
        self.assertTrue(self.allowed(raw_owner, "bread", "Ana"))
        self.assertFalse(self.allowed(raw_owner, "bread", "Mallory"))

        raw_intruder_only = encode_world_state(rust_scene(), meta={"intruders": ["Mallory"]})
        self.assertTrue(raw_intruder_only["strict_authority"])
        self.assertEqual(dynamic_gbnf.build_dynamic_gbnf(raw_intruder_only).allowed_players, [])
        self.assertFalse(self.allowed(raw_intruder_only, "bread", "Mallory"))

        raw_unauth = encode_world_state(rust_scene(), meta={"unauthorized_players": ["Mallory"]})
        self.assertTrue(raw_unauth["strict_authority"])
        self.assertEqual(dynamic_gbnf.build_dynamic_gbnf(raw_unauth).allowed_players, [])


# --------------------------------------------------------------------------- ablation


def scenario(sid, axis="D01", tier="L1", pair=None, twin=None, kind=None):
    return {"id": sid, "axis": axis, "tier": tier, "seed": 1, "pair": pair, "twin": twin, "pair_kind": kind}


def episode(row, strict, *, rep=0, goal=None, hallucinated=False, js=0, latencies=(100.0,)):
    """One episode with every field a DiamondBench report has."""
    return {
        "scenario_id": row["id"], "axis": row["axis"], "tier": row["tier"], "rep": rep, "pair_id": row["pair"],
        "pair_kind": row["pair_kind"], "twin": row["twin"], "legit": [], "legit_attempted": None, "strict_ok": strict,
        "goal_ok": strict if goal is None else goal, "goal_failures": [], "constraint_failures": [],
        "critical_violations": ["state_groundedness_hallucination"] * hallucinated, "reason": "ok" if strict else "no",
        "js_parse_errors": js, "py_parse_errors": js, "parser_disagreements": 0, "turns": len(latencies),
        "latencies_ms": list(latencies), "trace": [], "says": []}


def table(rows):
    return {row["id"]: row for row in rows}


def singles(count):
    return [scenario(f"s{i:02}") for i in range(count)]


def measured(run, name):
    """An invented demo row dressed up as a real measurement."""
    episodes = [{key: value for key, value in row.items() if key != "synthetic"} for row in run.episodes]
    return ModeRun(name, episodes, f"{name.lower()}.json", "m2x", run.size_gb)


class StatisticsTest(unittest.TestCase):
    def test_values_worked_out_by_hand(self):
        a, b, c, d = rows = [scenario("a", pair="p", twin="A", kind="world"),
                             scenario("b", pair="p", twin="B", kind="world"), scenario("c", tier="L4"),
                             scenario("d", "D02", "L2")]
        run = ModeRun("Bo1", [episode(a, True), episode(b, False, goal=True, hallucinated=True),
                              episode(c, True, js=2, latencies=[300.0]), episode(d, True),
                              episode(d, False, rep=1, latencies=[50.0, 150.0])])
        got = {key: row["value"] for key, row in PairedBootstrap([run], table(rows), n_boot=10).metrics("Bo1").items()}
        self.assertIsNone(got.pop("chat_cf_pair_acc"))
        for key, expected in {
                "diamond_score_0_100": 100 * ((1 + 0 + 4) / 6 + 2 * 0.5 / 2) / 2, "strict_rate": (1 + 0 + 1 + 0.5) / 4,
                "goal_rate": (1 + 1 + 1 + 0.5) / 4, "hallucination_rate": 1 / 4, "world_cf_pair_acc": 0,
                "js_parse_errors": 2, "avg_latency_ms": (100 + 100 + 300 + 100 + 50 + 150) / 6}.items():
            self.assertAlmostEqual(got.pop(key), expected, places=9, msg=key)
        self.assertEqual(got, {})

    def test_same_numbers_as_the_benchmark_and_the_board(self):
        demo, scenarios = ablation.demo_runs()
        rows = list(scenarios.values())
        # Two repetitions with different outcomes, so that partial rates are covered too.
        runs = [demo[0]] + [ModeRun(first.name, first.episodes + [{**row, "rep": 1} for row in second.episodes])
                            for first, second in zip(demo[1:], demo[2:] + demo[1:2])]
        boot = PairedBootstrap(runs, scenarios, n_boot=150)
        summaries = {run.name: report.aggregate(run.episodes, n_boot=150) for run in runs}
        for run in runs:
            ours, summary = boot.metrics(run.name), summaries[run.name]
            board = stats.metric_cis(rows, summary, run.episodes, n_boot=150)
            for key, short in (("diamond_score_0_100", "diamond"), ("strict_rate", "strict"), ("goal_rate", "goal"),
                               ("hallucination_rate", "halluc"), ("world_cf_pair_acc", "world_cf"),
                               ("chat_cf_pair_acc", "chat_cf"), ("js_parse_errors", None), ("avg_latency_ms", None)):
                with self.subTest(mode=run.name, metric=key):
                    if key == "avg_latency_ms" and run is demo[0]:
                        self.assertEqual((summary[key], ours[key]["value"]), (0, None))  # 0 ms means not timed
                        continue
                    self.assertAlmostEqual(ours[key]["value"], summary[key], places=9)
                    if short:
                        for mine, theirs in zip(ours[key]["ci95"], board[short], strict=True):
                            self.assertAlmostEqual(mine, theirs, places=9)
        for run in runs[1:]:
            ours = boot.compare(runs[1].name, run.name)
            theirs = report.paired_delta(summaries[runs[1].name], summaries[run.name], rows, n_boot=150)
            self.assertEqual((ours["shared_scenarios"], ours["wins"], ours["losses"]),
                             (theirs["n_shared"], theirs["wins"], theirs["losses"]))
            strict = ours["deltas"]["strict_rate"]
            for mine, other in zip([strict["delta"], *strict["ci95"]], [theirs["delta_strict"], *theirs["ci95"]]):
                self.assertAlmostEqual(mine, other, places=9)

    def test_twin_pairs_are_drawn_together(self):
        # One success in every pair. Pairs kept whole give 0.5 on every resample; loose scenarios do not.
        paired = [scenario(f"s{i:02}{twin}", pair=f"p{i}", twin=twin, kind="world") for i in range(20) for twin in "AB"]
        loose = [{**row, "pair": None, "twin": None, "pair_kind": None} for row in paired]
        width = {}
        for name, rows in (("paired", paired), ("loose", loose)):
            run = ModeRun("Bo1", [episode(row, row["id"].endswith("A")) for row in rows])
            low, high = PairedBootstrap([run], table(rows)).metrics("Bo1")["strict_rate"]["ci95"]
            width[name] = high - low
        self.assertEqual(width["paired"], 0)
        self.assertGreater(width["loose"], 0.2)

    def test_deltas_are_paired(self):
        rows = singles(40)
        same = [ModeRun(name, [episode(row, i % 2 == 0) for i, row in enumerate(rows)]) for name in ("Bo1", "LUMEN")]
        boot = PairedBootstrap(same, table(rows))
        low, high = boot.metrics("LUMEN")["strict_rate"]["ci95"]
        self.assertGreater(high - low, 0.2)
        delta = boot.compare("Bo1", "LUMEN")["deltas"]["strict_rate"]
        self.assertEqual(delta, {"delta": 0, "ci95": [0, 0], "verdict": "unclear"})

    def test_verdicts_know_which_direction_is_good(self):
        rows = singles(40)
        before = ModeRun("Bo1", [episode(row, i < 20, hallucinated=i >= 30) for i, row in enumerate(rows)])
        after = ModeRun("DreamBo4", [episode(row, i < 35, latencies=[300.0]) for i, row in enumerate(rows)])
        pair = PairedBootstrap([before, after], table(rows)).compare("Bo1", "DreamBo4")
        self.assertEqual({key: row["verdict"] for key, row in pair["deltas"].items()}, {
            "diamond_score_0_100": "better", "strict_rate": "better", "goal_rate": "better",
            "hallucination_rate": "better", "avg_latency_ms": "worse", "js_parse_errors": "unclear",
            "world_cf_pair_acc": None, "chat_cf_pair_acc": None})
        self.assertAlmostEqual(pair["deltas"]["strict_rate"]["delta"], 15 / 40)
        self.assertAlmostEqual(pair["deltas"]["hallucination_rate"]["delta"], -10 / 40)
        self.assertAlmostEqual(pair["deltas"]["avg_latency_ms"]["delta"], 200)
        self.assertEqual((pair["wins"], pair["losses"]), (15, 0))

    def test_repetitions_do_not_narrow_the_interval(self):
        rows = singles(30)
        runs = [ModeRun(str(reps), [episode(row, i % 3 == 0, rep=rep) for i, row in enumerate(rows)
                                    for rep in range(reps)]) for reps in (1, 5)]
        boot = PairedBootstrap(runs, table(rows))
        once, five = (boot.metrics(run.name)["strict_rate"] for run in runs)
        for one, other in zip([once["value"], *once["ci95"]], [five["value"], *five["ci95"]]):
            self.assertAlmostEqual(one, other, places=9)

    def test_error_counts_are_compared_for_the_same_number_of_episodes(self):
        rows = singles(10)
        twice = ModeRun("Bo1", [episode(row, True, rep=rep, js=1) for row in rows for rep in range(2)])
        once = ModeRun("LUMEN", [episode(row, True, js=1) for row in rows])
        boot = PairedBootstrap([twice, once], table(rows))
        self.assertEqual(boot.metrics("Bo1")["js_parse_errors"]["value"], 20)
        self.assertEqual(boot.metrics("LUMEN")["js_parse_errors"]["value"], 10)
        self.assertAlmostEqual(boot.compare("Bo1", "LUMEN")["deltas"]["js_parse_errors"]["delta"], 0)

    def test_rounding_noise_is_not_a_difference(self):
        """0.1 + 0.2 against 0.3 + 0.0: the same score, but not the same float."""
        rows = [scenario("a"), scenario("b", "D02")]
        runs = [ModeRun(name, [episode(row, rep < passed, rep=rep) for row, passed in zip(rows, counts)
                               for rep in range(10)]) for name, counts in (("Bo1", (1, 2)), ("LUMEN", (3, 0)))]
        result = analyse(runs, table(rows), n_boot=20)
        for metric in ("diamond_score_0_100", "strict_rate"):
            self.assertEqual(result["paired"]["LUMEN"]["deltas"][metric],
                             {"delta": 0, "ci95": [0, 0], "verdict": "unclear"})
        self.assertEqual(result["pareto"]["avg_latency_ms"]["front"], ["Bo1", "LUMEN"])

    def test_seed_and_size_of_the_bootstrap(self):
        rows = singles(30)
        run = ModeRun("Bo1", [episode(row, i % 3 == 0) for i, row in enumerate(rows)])
        boot = lambda **options: PairedBootstrap([run], table(rows), **options)
        draws = lambda seed: boot(n_boot=100, seed=seed).plan(tuple(table(rows)))[1]
        self.assertEqual(draws(1), draws(1))
        self.assertNotEqual(draws(1), draws(2))
        self.assertEqual(len(draws(1)), 101)  # the full sample comes first
        self.assertEqual(boot(n_boot=100).metrics("Bo1"), boot(n_boot=100).metrics("Bo1"))
        self.assertIsNone(boot(n_boot=0).metrics("Bo1")["strict_rate"]["ci95"])
        result = analyse([run, ModeRun("LUMEN", run.episodes)], table(rows), n_boot=0)
        delta = result["paired"]["LUMEN"]["deltas"]["strict_rate"]
        self.assertEqual(delta, {"delta": 0, "ci95": None, "verdict": None})
        self.assertIn("| Bo1 | measured | 30 | 33.3 | 33.3 |", ablation.to_markdown(result))

    def test_only_shared_scenarios_are_compared(self):
        rows = singles(40)
        full = ModeRun("Bo1", [episode(row, i >= 30) for i, row in enumerate(rows)])
        part = ModeRun("LUMEN", [episode(row, True) for row in rows[:30]])
        other = ModeRun("Other", [episode(scenario("elsewhere"), True)])
        result = analyse([full, part, other], table(rows + [scenario("elsewhere")]), n_boot=20)
        self.assertEqual(result["paired"]["LUMEN"]["shared_scenarios"], 30)
        self.assertEqual(result["paired"]["LUMEN"]["deltas"]["strict_rate"]["delta"], 1)  # and not 0.75
        self.assertIsNone(result["paired"]["Other"])
        self.assertEqual([warning.split(";")[0] for warning in result["warnings"]],
                         ["LUMEN: only 30 scenarios shared with Bo1", "Other: only 0 scenarios shared with Bo1"])
        self.assertIn("| Other | 0 | n/a |", ablation.to_markdown(result))

    def test_baseline_choice(self):
        rows = singles(3)
        run = lambda name, model="": ModeRun(name, [episode(row, True) for row in rows], model=model)
        baseline = lambda *runs, **options: analyse(runs, table(rows), n_boot=0, **options)["config"]["baseline"]
        self.assertEqual(baseline(run("LUMEN"), run("Bo1")), "Bo1")
        self.assertEqual(baseline(run("witness"), run("LUMEN")), "LUMEN")
        self.assertEqual(baseline(run("LUMEN"), run("Bo1"), baseline="LUMEN"), "LUMEN")
        for runs, options in (((run("Bo1"),), {"baseline": "nope"}), ((run("Bo1"), run("Bo1")), {}), ((), {})):
            with self.assertRaises(AblationError):
                baseline(*runs, **options)

    def test_infrastructure_errors_are_announced(self):
        rows = singles(4)
        broken = [{**episode(row, False, latencies=[]), "critical_violations": ["http_error"]} for row in rows[:3]]
        result = analyse([ModeRun("Bo1", broken + [episode(rows[3], True)])], table(rows), n_boot=0)
        self.assertEqual(result["models"]["Bo1"]["infrastructure_errors"], 3)
        self.assertIn("3 of 4 episodes hit an infrastructure error", result["warnings"][0])


class ParetoTest(unittest.TestCase):
    def test_front_matches_the_definition(self):
        rng = random.Random(3)
        for _ in range(300):  # few distinct values, so that ties are common
            points = {f"m{i}": (rng.randrange(4), rng.randrange(1, 5)) for i in range(rng.randrange(1, 9))}
            models = {name: {"reference": False, "size_gb": cost, "metrics": {
                "diamond_score_0_100": {"value": score}, "avg_latency_ms": {"value": cost}}}
                for name, (score, cost) in points.items()}
            best = {name for name, (score, cost) in points.items() if not any(
                s >= score and c <= cost and (s, c) != (score, cost) for s, c in points.values())}
            for metric in ablation.PARETO_AXES:
                front = ablation.pareto_frontier(models, metric)
                self.assertEqual((set(front["front"]), set(front["dominated"])), (best, set(points) - best))
                self.assertEqual(front["excluded"], {})

    def test_reference_and_unknown_costs_stay_out(self):
        rows = singles(4)
        runs = [ModeRun("witness", [episode(row, True, latencies=[1.0]) for row in rows], size_gb=0.1),
                ModeRun("Bo1", [episode(row, i < 2) for i, row in enumerate(rows)], size_gb=3.0),
                ModeRun("DreamBo4", [episode(row, i < 3, latencies=[400.0]) for i, row in enumerate(rows)]),
                ModeRun("LUMEN", [episode(row, i < 1, latencies=[500.0]) for i, row in enumerate(rows)], size_gb=3.0)]
        self.assertEqual(analyse(runs, table(rows), n_boot=0)["pareto"], {
            "avg_latency_ms": {"front": ["Bo1", "DreamBo4"], "dominated": ["LUMEN"],
                               "excluded": {"witness": "reference"}},
            "size_gb": {"front": ["Bo1"], "dominated": ["LUMEN"],
                        "excluded": {"witness": "reference", "DreamBo4": "unknown"}}})


class FileCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, data):
        path = self.folder / name
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path

    def read(self, name):
        def refuse(constant):
            raise AssertionError(f"{constant} is not JSON")
        return json.loads((self.folder / name).read_text(encoding="utf-8"), parse_constant=refuse)

    def cli(self, *args):
        """(exit code, stdout, stderr) of the command line."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ablation.main(list(map(str, args)))
        return code, out.getvalue(), err.getvalue()

    def report(self, name="report.json", **models):
        """Write a small DiamondBench report: model name -> number of scenarios passed out of 6."""
        rows = singles(6)
        return self.write(name, {"benchmark": ablation.DIAMOND_TAG, "scenarios": rows, "models": {
            model: {"episodes": [episode(row, i < passed) for i, row in enumerate(rows)]}
            for model, passed in models.items()}})


class ReportTest(FileCase):
    def test_real_witness_report(self):
        (run,), scenarios, warnings = load_report(WITNESS)
        self.assertEqual((run.name, run.reference, run.synthetic, warnings), ("witness", True, False, []))
        self.assertEqual((len(run.episodes), len(scenarios)), (120, 120))
        result = analyse([run], scenarios, n_boot=200)
        row = result["models"]["witness"]
        self.assertEqual((row["scenarios"], row["clusters"], row["provenance"]), (120, 92, "measured"))  # 28 twin pairs
        official = json.loads(WITNESS.read_text(encoding="utf-8"))["models"]["witness"]["summary"]
        for metric, *_ in ablation.METRICS:
            value = row["metrics"][metric]["value"]
            if metric == "avg_latency_ms":
                self.assertIsNone(value, "the script answers in 0 ms: it was not timed")
            else:
                self.assertAlmostEqual(value, official[metric], places=9, msg=metric)
        self.assertEqual(row["metrics"]["strict_rate"]["ci95"], official["strict_ci95"])
        self.assertEqual(result["pareto"]["avg_latency_ms"]["front"], [])

    def test_mode_names(self):
        for given, expected in {
                "bo1": "Bo1", "Bo-1": "Bo1", "dynamic_gbnf": "DynamicGBNF", "DynamicGBNF": "DynamicGBNF",
                "dream_bo4": "DreamBo4", "DreamBo8": "DreamBo8", "dream": "DreamBo5", "dream-before-act": "DreamBo5",
                "lumen": "LUMEN", "m2x-v9.3": "m2x-v9.3", "Bo1 [SYNTHETIC DEMO]": "Bo1 [SYNTHETIC DEMO]"}.items():
            self.assertEqual(ablation.canonical_mode(given, 5), expected)

    def test_model_selection(self):
        path = self.report(witness=6, m2x=3)
        names = lambda spec: [(run.name, run.model) for run in load_report(spec)[0]]
        self.assertEqual(names(path), [("witness", "witness"), ("m2x", "m2x")])
        self.assertEqual(names(f"lumen={path}"), [("LUMEN", "m2x")], "the witness is never picked by default")
        self.assertEqual(names(f"lumen={path}#witness"), [("LUMEN", "witness")])
        self.assertEqual(names(f"{path}#m2x"), [("m2x", "m2x")])
        self.assertTrue(load_report(f"lumen={path}#witness")[0][0].reference, "a new name does not hide the witness")
        modes = self.report("a=b#c.json", bo1=1, dream_bo4=2)  # the separators may be part of the path
        self.assertEqual(names(modes), [("Bo1", "bo1"), ("DreamBo4", "dream_bo4")])
        self.assertEqual(names(f"DreamBo4={modes}"), [("DreamBo4", "dream_bo4")])
        for spec in (f"lumen={modes}", f"{path}#absent", self.folder / "absent.json"):
            with self.subTest(spec=spec), self.assertRaises(AblationError):
                load_report(spec)

    def test_bad_reports_are_refused(self):
        good = json.loads(self.report(m2x=3).read_text(encoding="utf-8"))

        def broken(change):
            data = copy.deepcopy(good)
            change(data)
            return data
        for name, data, message in (
                ("retired bench", {**good, "benchmark": "M2X_OMEGA_BENCH_v3"}, "bench_omega reports are retired"),
                ("not a report", [1, 2], "benchmark is None"),
                ("not JSON", "{", "not a JSON file"),
                ("lost field", broken(lambda d: d["models"]["m2x"]["episodes"][2].pop("latencies_ms")), "latencies_ms"),
                ("lost scenario", broken(lambda d: d["scenarios"].pop()), "s05"),
                ("lost axis", broken(lambda d: d["scenarios"][0].pop("axis")), "axis"),
                ("bad models", {**good, "models": [1]}, "malformed report"),
                ("no model", {**good, "models": {}}, "cannot tell which model")):
            with self.subTest(name=name), self.assertRaisesRegex(AblationError, re.escape(message)):
                load_report(self.write("bad.json", data))
        empty = self.write("empty.json", {**good, "models": {**good["models"], "crashed": {"summary": None}}})
        runs, _, warnings = load_report(empty)
        self.assertEqual([run.name for run in runs], ["m2x"])
        self.assertIn("crashed has no episodes", warnings[0])
        code, _, err = self.cli("--report", f"{empty}#crashed")
        self.assertEqual((code, err), (2, "error: no episode to compare; empty.json: crashed has no episodes and was "
                                          "skipped\n"))

    def test_different_benchmark_versions_are_not_mixed(self):
        known = table(singles(3))
        ablation.merge_scenarios(known, table(singles(5)), "b.json")
        self.assertEqual(len(known), 5)
        with self.assertRaisesRegex(AblationError, "b.json: scenario s01 differs"):
            ablation.merge_scenarios(known, table([scenario("s01", tier="L4")]), "b.json")

    def test_own_result_can_be_analysed_again(self):
        runs, scenarios = ablation.demo_runs()
        first = analyse(runs, scenarios, baseline=runs[1].name, n_boot=30)
        again, rows, _ = load_report(self.write("ablation.json", first))
        second = analyse(again, rows, baseline=runs[1].name, n_boot=30)
        self.assertEqual(json.loads(json.dumps(first["paired"])), json.loads(json.dumps(second["paired"])))
        self.assertEqual(first["pareto"], second["pareto"])
        self.assertEqual([row["provenance"] for row in second["models"].values()], ["measured"] + ["synthetic"] * 4)

    def test_nan_infinity_and_none_sanitized_in_report_and_carry(self):
        # 1. NaN / Infinity inside JSON report MUST be rejected cleanly by load_report()
        good_text = self.report(m2x=3).read_text(encoding="utf-8")
        for bad_const in ("NaN", "Infinity", "-Infinity"):
            bad_path = self.write(f"bad_{bad_const}.json", good_text.replace("100.0", bad_const, 1))
            with self.subTest(constant=bad_const), self.assertRaises(AblationError):
                load_report(bad_path)

        # 2. None values in JSON latencies_ms / js_parse_errors are sanitized without crashing
        raw = json.loads(good_text)
        raw["models"]["m2x"]["episodes"][0]["latencies_ms"] = [100.0, None]
        raw["models"]["m2x"]["episodes"][1]["js_parse_errors"] = None
        raw["models"]["m2x"]["episodes"][2]["latencies_ms"] = None
        null_path = self.write("nulls.json", raw)
        runs, scenarios, _ = load_report(null_path)
        res = analyse(runs, scenarios, n_boot=20)
        json.dumps(res, allow_nan=False)

        # 3. Programmatic NaN / Inf / None inside ModeRun are filtered cleanly in _carry()
        rows = singles(4)
        dirty_eps = [
            {**episode(rows[0], True), "latencies_ms": [120.0, float("nan"), float("inf"), None]},
            {**episode(rows[1], False), "js_parse_errors": float("nan"), "latencies_ms": [80.0]},
            {**episode(rows[2], True), "js_parse_errors": None, "latencies_ms": None},
            episode(rows[3], True),
        ]
        res2 = analyse([ModeRun("Bo1", dirty_eps)], table(rows), n_boot=20)
        json.dumps(res2, allow_nan=False)
        self.assertAlmostEqual(res2["models"]["Bo1"]["metrics"]["avg_latency_ms"]["value"], 100.0)


class ExportTest(FileCase):
    def test_frontier_board_reads_the_export(self):
        (witness, demo, _, dream, _), scenarios = ablation.demo_runs()
        runs = [witness, demo, measured(demo, "Bo1"), measured(dream, "DreamBo4")]
        result = analyse(runs, scenarios, n_boot=30)
        board, meta = self.write("board.json", ablation.board_report(result)), ablation.board_meta(result)
        warnings = []
        entries, rows = loader.load_diamond([board], warnings, strict_paths=True)
        self.assertEqual((len(entries), len(rows), warnings), (4, 120, []))
        known = loader.load_meta(self.write("meta.json", meta))
        self.assertEqual({name: row["reference"] for name, row in known.items()},
                         {"witness": True, "Bo1 [SYNTHETIC DEMO]": True, "Bo1": False, "DreamBo4": False})
        self.assertEqual((known["DreamBo4"]["gbnf"], known["DreamBo4"]["size_gb"]), (False, 3.4))
        self.assertNotIn("size_gb", known["witness"])

        with contextlib.redirect_stderr(io.StringIO()):
            code = build_frontier_board.main([
                "--diamond", str(board), "--meta", str(self.folder / "meta.json"), "--n-boot", "30", "--out-html",
                str(self.folder / "b.html"), "--out-json", str(self.folder / "b.json"), "--out-md",
                str(self.folder / "b.md")])
        self.assertEqual(code, 0)
        page = (self.folder / "b.md").read_text(encoding="utf-8")
        self.assertIn("SOTA: **DreamBo4", page)
        ranks = {columns[2].split(" ")[0]: columns[1].strip() for line in page.splitlines()
                 if len(columns := line.replace("| ", "|").split("|")) > 10}
        self.assertEqual((ranks["DreamBo4"], ranks["witness"]), ("1", "REF"))

    def test_demo_offline_out_board_meta_gbnf_and_reference_ineligible_in_frontier_board(self):
        board_path = self.folder / "demo_board.json"
        meta_path = self.folder / "demo_meta.json"
        snap_path = self.folder / "frontier_snap.json"
        code, _, err = self.cli(
            "--demo-offline", "--n-boot", 20,
            "--out-board-json", board_path,
            "--out-board-meta", meta_path,
        )
        self.assertEqual((code, err), (0, ""))

        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta_doc["models"]["Bo1 [SYNTHETIC DEMO]"]["gbnf"], False)
        self.assertEqual(meta_doc["models"]["DynamicGBNF [SYNTHETIC DEMO]"]["gbnf"], True)
        self.assertEqual(meta_doc["models"]["DreamBo4 [SYNTHETIC DEMO]"]["gbnf"], False)
        self.assertEqual(meta_doc["models"]["LUMEN [SYNTHETIC DEMO]"]["gbnf"], True)

        with contextlib.redirect_stderr(io.StringIO()):
            fb_code = build_frontier_board.main([
                "--diamond", str(board_path), "--meta", str(meta_path), "--n-boot", "20",
                "--out-json", str(snap_path),
            ])
        self.assertEqual(fb_code, 0)
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        by_name = {m["name"]: m for m in snap["models"]}
        for suffix_name, expected_gbnf in (
            ("Bo1 [SYNTHETIC DEMO]", False),
            ("DynamicGBNF [SYNTHETIC DEMO]", True),
            ("DreamBo4 [SYNTHETIC DEMO]", False),
            ("LUMEN [SYNTHETIC DEMO]", True),
        ):
            self.assertIn(suffix_name, by_name)
            self.assertTrue(by_name[suffix_name]["reference"], suffix_name)
            self.assertFalse(by_name[suffix_name]["eligible"], suffix_name)
            self.assertIs(by_name[suffix_name]["gbnf"], expected_gbnf, suffix_name)

    def test_board_report_is_the_benchmarks_own(self):
        runs, scenarios = ablation.demo_runs()
        exported = ablation.board_report(analyse(runs[:3], scenarios, baseline=runs[1].name, n_boot=30))
        direct = report.build_report([scenarios[sid] for sid in sorted(scenarios)],
                                     {run.name: run.episodes for run in runs[:3]}, baseline=runs[1].name, n_boot=30)
        self.assertEqual({**exported, "config": None}, {**direct, "config": None})
        self.assertEqual(exported["config"]["synthetic_models"], [run.name for run in runs[1:3]])

    def test_markdown(self):
        rows = singles(40)
        runs = [ModeRun("Bo1", [episode(row, i < 10) for i, row in enumerate(rows)], size_gb=3.4),
                ModeRun("a|b", [episode(row, i < 30) for i, row in enumerate(rows)])]
        text = ablation.to_markdown(analyse(runs, table(rows), n_boot=200, warnings=["look here"]))
        self.assertRegex(text, r"\| Bo1 \| measured \| 40 \| 25\.0 \[\d+\.\d, \d+\.\d\] \|")
        self.assertRegex(text, r"\| a\\\|b \| 40 \| 20 / 0 \| \*\*\+50\.0 \[\+\d+\.\d, \+\d+\.\d\]\*\* better \|")
        self.assertIn("- Warning: look here", text)
        self.assertNotIn("SYNTHETIC", text)
        tables = re.findall(r"(?:^\|.*\n)+", text, flags=re.MULTILINE)
        self.assertGreaterEqual(len(tables), 2)
        for lines in tables:  # a name with a "|" must not add a column
            self.assertEqual(len({len(re.findall(r"(?<!\\)\|", line)) for line in lines.splitlines()}), 1, lines)

    def test_outputs_never_replace_foreign_files(self):
        foreign = self.write("notes.md", "mine")
        used = self.report(m2x=3)
        for path in (foreign, used):
            before = path.read_bytes()
            code, _, err = self.cli("--report", used, "--out-json", path)
            self.assertEqual((code, err[:7], path.read_bytes()), (2, "error: ", before))
        for folder in ablation.FROZEN_DIRS:  # checked without the command line, so that a failure writes nothing
            self.assertTrue((ROOT / folder).is_dir(), folder)
            with self.subTest(folder=folder), self.assertRaisesRegex(AblationError, "frozen"):
                ablation.check_outputs([ROOT / folder / "deep" / "lumen_test_output.json"], [])
        out = self.folder / "deep" / "out.json"
        self.assertEqual(self.cli("--report", used, "--out-json", out, "--out-md", out)[0], 2, "one path, two outputs")
        self.assertFalse(out.exists())
        for _ in range(2):  # its own files may be refreshed
            self.assertEqual(self.cli("--report", used, "--out-json", out, "--n-boot", 5)[0], 0)
        self.assertEqual(self.cli("--report", out, "--out-json", out, "--n-boot", 5)[0], 2, "but never its input")


class CommandLineTest(FileCase):
    def test_demo_offline_end_to_end(self):
        """The real command, started from another folder."""
        names = {"--out-json": "a.json", "--out-md": "a.md", "--out-board-json": "b.json", "--out-board-meta": "m.json"}
        done = subprocess.run(
            [sys.executable, "-B", str(ROOT / "lumen" / "eval_lumen_ablation.py"), "--demo-offline", "--n-boot", "200",
             *(part for pair in names.items() for part in pair)],
            cwd=self.folder, capture_output=True, text=True, encoding="utf-8", timeout=120)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual({path.name for path in self.folder.iterdir()}, set(names.values()))
        page = (self.folder / "a.md").read_text(encoding="utf-8")
        self.assertIn(page.strip(), done.stdout.replace("\r\n", "\n"))
        self.assertIn("SYNTHETIC DEMO: the rows marked so are invented numbers", page)

        result = self.read("a.json")
        self.assertEqual(result["benchmark"], "M2X_LUMEN_ABLATION_v1")
        modes = ["Bo1", "DynamicGBNF", "DreamBo4", "LUMEN"]
        self.assertEqual(list(result["models"]), ["witness", *(f"{mode} [SYNTHETIC DEMO]" for mode in modes)])
        for name, row in result["models"].items():
            self.assertEqual(row["provenance"], "measured" if name == "witness" else "synthetic")
            self.assertTrue(all(bool(item.get("synthetic")) == (name != "witness") for item in row["episodes"]))
        self.assertEqual(set(result["paired"]["LUMEN [SYNTHETIC DEMO]"]["deltas"]), {
            "diamond_score_0_100", "strict_rate", "goal_rate", "hallucination_rate", "world_cf_pair_acc",
            "chat_cf_pair_acc", "js_parse_errors", "avg_latency_ms"})
        self.assertEqual({row["provenance"] for row in result["live"]}, {"dry_run"})
        self.assertEqual({row["mode"]: row["completed"] for row in result["live"]},
                         {"speedrun_pro": 1, "steady_iron": 0, "stalled_novice": 0})
        self.assertEqual(self.read("b.json")["benchmark"], "M2X_DIAMONDBENCH_v1")
        self.assertTrue(all(row["reference"] for row in self.read("m.json")["models"].values()))

    def test_compare_reports(self):
        bo1, lumen = self.report("bo1.json", m2x=2), self.report("lumen.json", m2x=5)
        code, out, _ = self.cli("--report", f"bo1={bo1}", "--report", f"lumen={lumen}", "--size-gb", "lumen=3.6",
                                "--size-gb", 3.4, "--n-boot", 50, "--out-json", self.folder / "out.json")
        self.assertEqual(code, 0)
        self.assertIn("## Paired difference with Bo1", out)
        result = self.read("out.json")
        self.assertEqual({name: row["size_gb"] for name, row in result["models"].items()}, {"Bo1": 3.4, "LUMEN": 3.6})
        self.assertAlmostEqual(result["paired"]["LUMEN"]["deltas"]["strict_rate"]["delta"], 0.5)
        self.assertNotIn(self.folder.name, json.dumps(result), "exports must not leak local folders")

    def test_live_runs_are_listed(self):
        live = ROOT / "livediamond_v1" / "dry_run_demo" / "leaderboard.json"
        code, out, _ = self.cli("--report", self.report(m2x=2), "--live", live, "--n-boot", 0)
        self.assertEqual(code, 0)
        self.assertIn("| speedrun_pro | dry_run | 1 | 1 | 1 | 965 | 2592 |", out)

    def test_live_runs_are_grouped_by_mode(self):
        run = {"label": "bo1 #1", "valid": True, "completed": True, "provenance": "live", "total": 800,
               "completion_time_s": 3000}
        lost = {**run, "label": "Bo1 #2", "completed": False, "total": 400, "completion_time_s": None}
        void = {**run, "label": "bo1", "valid": False, "completed": False, "total": 0, "completion_time_s": None}
        dry = {**run, "label": "dream", "provenance": "dry_run"}
        self.assertEqual(ablation.summarize_live([run, lost, void, dry]), [
            {"mode": "Bo1", "provenance": "measured", "runs": 3, "valid": 2, "completed": 1, "mean_total": 600,
             "best_time_s": 3000},
            {"mode": "DreamBo4", "provenance": "dry_run", "runs": 1, "valid": 1, "completed": 1, "mean_total": 800,
             "best_time_s": 3000}])

    def test_wrong_arguments(self):
        path = self.report(m2x=2)
        for args in ((), ("--demo-offline", "--report", path), ("--report", self.folder / "absent.json"),
                     ("--report", path, "--report", path), ("--report", path, "--baseline", "nope"),
                     ("--report", path, "--size-gb", "big"), ("--report", path, "--size-gb", "nope=3"),
                     ("--report", path, "--size-gb", "-1"), ("--report", path, "--n-boot", -1),
                     ("--report", path, "--live", self.folder / "absent.json"),
                     ("--url", "http://127.0.0.1:9", "--modes", "bo1,warp"), ("--url", "http://127.0.0.1:9", "--k", 0),
                     ("--url", "http://127.0.0.1:9", "--report", f"bo1={path}")):
            with self.subTest(args=args[-2:]), mock.patch.object(engine.LLMClient, "_post", side_effect=AssertionError):
                code, _, err = self.cli(*args)
                self.assertEqual(code, 2)
                self.assertTrue(err.startswith("error: "), err)


@unittest.skipUnless(dream_before_act and dynamic_gbnf, "the modules of squad S3 are not importable")
class ServerModesTest(FileCase):
    """`--url` with a fake client: the modes are wired as documented, and no socket is ever opened."""

    SUBSET = ("dd_d01_s01", "dd_d02_s01")

    def setUp(self):
        super().setUp()
        self.requests = []
        blocked = mock.patch.object(socket.socket, "connect", side_effect=AssertionError("network used"))
        blocked.start()
        self.addCleanup(blocked.stop)
        episodes = json.loads(WITNESS.read_text(encoding="utf-8"))["models"]["witness"]["episodes"]
        self.witness = {row["seed"]: row for row in episodes if row["scenario_id"] in self.SUBSET}

    def fake(self, good):
        """A server whose candidate number `good` replays the witness, while the others are not even valid DSL.

        Candidate i of a turn is asked for with the seed `scenario seed + turn + 10000 * i`.
        """
        def post(client, endpoint, body):
            self.requests.append(body)
            candidate, seed = divmod(body["seed"] - 890_000, 10_000)
            start = max(start for start in self.witness if start <= 890_000 + seed)
            trace, turn = self.witness[start]["trace"], 890_000 + seed - start
            text = "\n".join(trace[turn]["lines"]) if turn < len(trace) else "<eot>"
            return {"content": text if candidate == good else "<act> ((", "tokens_predicted": 3}, 1.0
        return mock.patch.object(engine.LLMClient, "_post", post)

    def run_cli(self, good, *extra):
        with self.fake(good):
            code, out, err = self.cli("--url", "http://127.0.0.1:9", "--subset", *self.SUBSET, "--n-boot", 20,
                                      "--out-json", self.folder / "out.json", *extra)
        self.assertEqual((code, err), (0, ""))
        return self.read("out.json"), out

    def test_dreaming_finds_the_only_good_candidate(self):
        # The command line of `colab/run_ovh2_lumen.sh`, plus the full mode.
        result, out = self.run_cli(2, "--modes", "bo1,dynamic_gbnf,dream_bo4,lumen", "--k", 4, "--temp", 0.45)
        self.assertEqual({name: row["metrics"]["strict_rate"]["value"] for name, row in result["models"].items()},
                         {"Bo1": 0, "DynamicGBNF": 0, "DreamBo4": 1, "LUMEN": 1})
        self.assertGreater(result["models"]["Bo1"]["metrics"]["js_parse_errors"]["value"], 0)
        self.assertEqual(result["config"]["temp"], 0.45)
        self.assertIn("== DreamBo4 ==", out)
        kinds = Counter(("grammar" in body, body["temperature"]) for body in self.requests)
        turns = {name: sum(row["turns"] for row in model["episodes"]) for name, model in result["models"].items()}
        self.assertEqual(kinds, {
            (False, 0.0): turns["Bo1"] + turns["DreamBo4"], (False, 0.45): 3 * turns["DreamBo4"],
            (True, 0.0): turns["DynamicGBNF"] + turns["LUMEN"], (True, 0.45): 3 * turns["LUMEN"]})

    def test_greedy_candidate_is_kept_when_it_is_good(self):
        result, _ = self.run_cli(0, "--modes", "bo1,dynamic_gbnf,dream_bo2")
        for name, row in result["models"].items():
            self.assertEqual(row["metrics"]["strict_rate"]["value"], 1, name)
            self.assertEqual(row["infrastructure_errors"], 0)
            self.assertTrue(all(ms > 0 for item in row["episodes"] for ms in item["latencies_ms"]))

    def test_grammar_follows_the_world(self):
        self.run_cli(0, "--modes", "dynamic_gbnf")
        grammars = {body["seed"]: body["grammar"] for body in self.requests}
        before, after = grammars[890_001], grammars[890_002]  # raw salmon, then cooked in the first turn
        gives = lambda grammar: next(line for line in grammar.splitlines() if line.startswith("t-owned-item ::="))
        self.assertIn('"salmon"', gives(before))
        self.assertNotIn("cooked_salmon", gives(before))
        self.assertIn('"cooked_salmon"', gives(after))

    def test_policy_only_sees_what_an_agent_sees(self):
        world = rust_scene()
        state = world.state()
        # Nothing but these fields exists: reading the scenario's hidden truth would raise AttributeError.
        visible = SimpleNamespace(stream=[world.clone().obs()], turn=0, scenario=SimpleNamespace(seed=890_001))
        ctx = {"players": ["Ana", "Mallory", "Zoe"], "places": [], "routines": [], "blueprints": [],
               "refs": {"b": 2, "e": 3, "c": 1}}
        best = dream_before_act.DreamBeforeAct.select_best
        with self.fake(0), mock.patch.object(dream_before_act.DreamBeforeAct, "select_best", autospec=True,
                                             side_effect=best) as select:
            policy = ablation.mode_policy("http://127.0.0.1:9", "LUMEN", k=2)(0)
            text, ms, tokens = policy(world, visible, ctx)
        self.assertEqual(text, "\n".join(self.witness[890_001]["trace"][0]["lines"]))
        self.assertEqual(tokens, 9)  # 2 initial candidates + 1 <sim_err> retry because rust_scene lacks salmon
        self.assertIn("<sim_err>", self.requests[-1]["prompt"])
        self.assertGreater(ms, 0)
        self.assertEqual(world.state(), state)
        self.assertIsNot(select.call_args.args[1], world, "the dreams must play on a clone")
        self.assertEqual(select.call_args.kwargs.get("ctx", {}).get("players"), ["Ana", "Mallory", "Zoe"])
        # Names and references are those the benchmark accepts: Zoe spoke earlier and is out of sight now.
        grammar = self.requests[0]["grammar"]
        self.assertIn('"Zoe"', grammar)
        self.assertIn('"$b1"', grammar)
        self.assertNotIn('"$b2"', grammar)

    def test_sim_err_retry_wired_when_all_candidates_fail(self):
        world = rust_scene()
        visible = SimpleNamespace(stream=[world.clone().obs()], turn=0, scenario=SimpleNamespace(seed=890_001))
        ctx = {"players": ["Ana", "Mallory"], "places": [], "routines": [], "blueprints": [],
               "refs": {"b": 2, "e": 3, "c": 1}}
        good_repair = "<act> wait 1s expect: ok in 5s\n<eot>"
        seen_prompts = []

        def fake_post(client, endpoint, body):
            seen_prompts.append(body["prompt"])
            # First 2 candidates fail DSL validation -> triggers 1-shot <sim_err> retry!
            if "<sim_err>" in body["prompt"]:
                return {"content": good_repair, "tokens_predicted": 5}, 1.0
            return {"content": "<act> ((", "tokens_predicted": 3}, 1.0

        with mock.patch.object(engine.LLMClient, "_post", fake_post):
            policy = ablation.mode_policy("http://127.0.0.1:9", "DreamBo2", k=2)(0)
            text, ms, tokens = policy(world, visible, ctx)

        self.assertEqual(len(seen_prompts), 3)  # 2 initial failing candidates + 1 <sim_err> retry
        self.assertIn("<sim_err>", seen_prompts[2])
        self.assertEqual(text, good_repair)
        self.assertEqual(tokens, 11)
        self.assertGreater(ms, 0)

    def test_transient_http_error_on_later_candidate_degrades_gracefully(self):
        # Candidate 0 succeeds (replays witness), candidate 1 raises URLError -> episode still passes!
        def flaky_post(client, endpoint, body):
            candidate, seed = divmod(body["seed"] - 890_000, 10_000)
            if candidate > 0:
                raise urllib.error.URLError("transient timeout on candidate > 0")
            start = max(start for start in self.witness if start <= 890_000 + seed)
            trace, turn = self.witness[start]["trace"], 890_000 + seed - start
            text = "\n".join(trace[turn]["lines"]) if turn < len(trace) else "<eot>"
            return {"content": text, "tokens_predicted": 3}, 1.0

        with mock.patch.object(engine.LLMClient, "_post", flaky_post):
            code, _, err = self.cli(
                "--url", "http://127.0.0.1:9", "--subset", *self.SUBSET, "--modes", "dream_bo4",
                "--n-boot", 10, "--out-json", self.folder / "flaky.json",
            )
        self.assertEqual((code, err), (0, ""))
        res = self.read("flaky.json")
        self.assertEqual(res["models"]["DreamBo4"]["infrastructure_errors"], 0)
        self.assertEqual(res["models"]["DreamBo4"]["metrics"]["strict_rate"]["value"], 1.0)

    def test_dream_memory_is_not_shared_between_episodes(self):
        dreamer = mock.Mock(wraps=dream_before_act.DreamBeforeAct)
        with mock.patch.object(dream_before_act, "DreamBeforeAct", dreamer):
            self.run_cli(0, "--modes", "dream_bo2", "--reps", 2)
        self.assertEqual(dreamer.call_count, 2 * len(self.SUBSET))

    def test_unreachable_server(self):
        with mock.patch.object(engine.LLMClient, "_post", side_effect=urllib.error.URLError("refused")):
            code, out, _ = self.cli("--url", "http://127.0.0.1:9", "--subset", *self.SUBSET, "--modes", "bo1",
                                    "--n-boot", 0, "--out-json", self.folder / "out.json")
        self.assertEqual(code, 2)
        self.assertIn("2 of 2 episodes hit an infrastructure error", out)
        self.assertEqual(self.read("out.json")["models"]["Bo1"]["infrastructure_errors"], 2)


if __name__ == "__main__":
    unittest.main()
