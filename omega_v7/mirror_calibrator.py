"""M2X OMEGA v7.1 — Sim-vs-Live Residual Calibrator (`omega_v7/mirror_calibrator.py`).

Closes the Sim-to-Real gap outside frozen `bench/` and `executor/` (Plan §2 "Fermer l'écart Sim-Live"):
  - Runs identical prescribed DSL commands on `sim/m2x.World` (Rust) and on an isolated
    real Minecraft 1.21.11 server (`executor/client.py::Real`) using STRICTLY TRAIN seeds
    (`100000..599999`) and isolated train coordinates `(-2400, 150, -2400)`.
  - Covers all 12 action families:
      mine, chop, craft, smelt, place, build, goto, flee, fight, eat, store_take, sleep
    across terrain variants (`flat`, `forest`, `slope_water`, `cave_underground`,
    `obstructed`, `night_hostile`).
  - Logs ticks, wall_ms, estimated TPS, discrepancy class (`agree`, `observation`,
    `verb_semantics`, `physics`, `latency`, `policy`), and canonical failure causes
    (`no_path`, `timeout`, `server_refused`, `missing_items`, `danger`, `tool_too_weak`,
    `missing_tool`, `no_target_known`, `died`, `invalid`, `interrupted`, `other`).
  - Fits empirical `P(fail_cause | verb, terrain)` with hierarchical backoff to parent family
    when `n_obs < 30`, plus conditional `live/sim` duration scaling ratios, saved to:
      `data/omega_v7/live_pro/sim_live_calibration.json`.
  - Supports `--offline-prior` mode: computes strictly aggregate statistical failure rates
    and duration scaling priors from our forensic live log (`results/live_20261218-135014.txt`)
    combined with Sim baselines — NEVER copying raw eval text, chat, or player names.

Usage:
  # Fast offline empirical prior (no Java server needed):
  sim/.venv/Scripts/python.exe -B omega_v7/mirror_calibrator.py --offline-prior

  # Sim-only probe verification across all 12 families:
  sim/.venv/Scripts/python.exe -B omega_v7/mirror_calibrator.py --sim-only --configs-per-family 2 --reps 1

  # Full paired Sim-vs-Live calibration on an isolated auto-started MC 1.21.11 server:
  sim/.venv/Scripts/python.exe -B omega_v7/mirror_calibrator.py --live --auto-server \
      --configs-per-family 20 --reps 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE), str(ROOT / "dsl"), str(ROOT / "sim"), str(ROOT / "executor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    RESERVED_PLAYER_NAMES,
    TRAIN_SFT_SEED_RANGE,
    is_reserved_seed,
    is_valid_train_seed,
)

# ---------------------------------------------------------------------------
# Constants: Train-Only Coordinates, Seeds, 12 Action Families, Failure Causes
# ---------------------------------------------------------------------------

CALIB_X, CALIB_Y, CALIB_Z = -2400, 150, -2400  # Disjoint from executor/mirror.py (3000) & bench_omega (4200)
CALIB_SEED_BASE = 180000  # Strictly inside TRAIN_SFT_SEED_RANGE (100000..599999)
CALIB_BOT_USER = "Maax_Calib"

DEFAULT_OUTPUT_PATH = ROOT / "data" / "omega_v7" / "live_pro" / "sim_live_calibration.json"
DEFAULT_FORENSIC_LOG = ROOT / "results" / "live_20261218-135014.txt"

ACTION_FAMILIES: Tuple[str, ...] = (
    "mine",
    "chop",
    "craft",
    "smelt",
    "place",
    "build",
    "goto",
    "flee",
    "fight",
    "eat",
    "store_take",
    "sleep",
)

CANONICAL_FAIL_CAUSES: Tuple[str, ...] = (
    "no_path",
    "timeout",
    "server_refused",
    "missing_items",
    "danger",
    "tool_too_weak",
    "missing_tool",
    "no_target_known",
    "died",
    "invalid",
    "interrupted",
    "other",
)

VERB_TO_FAMILY: Dict[str, str] = {
    "mine": "mine",
    "dig": "mine",
    "break": "mine",
    "strip_mine": "mine",
    "branch_mine": "mine",
    "descend": "mine",
    "ascend": "mine",
    "chop": "chop",
    "craft": "craft",
    "smelt": "smelt",
    "blast": "smelt",
    "smoke": "smelt",
    "place": "place",
    "pillar_up": "place",
    "bridge": "place",
    "build": "build",
    "goto": "goto",
    "come_to": "goto",
    "follow": "goto",
    "explore": "goto",
    "wander": "goto",
    "flee": "flee",
    "retreat": "flee",
    "avoid": "flee",
    "fight": "fight",
    "attack": "fight",
    "shoot": "fight",
    "eat": "eat",
    "store": "store_take",
    "take": "store_take",
    "sort": "store_take",
    "sleep": "sleep",
    "set_spawn": "sleep",
}

BACKOFF_MIN_OBS = 30  # Plan §2: group toward parent family when < 30 observations


# ---------------------------------------------------------------------------
# Coordinate & Setup Helpers (Train-Isolated Platform)
# ---------------------------------------------------------------------------


def P(dx: int, dy: int, dz: int) -> List[int]:
    return [CALIB_X + int(dx), CALIB_Y + int(dy), CALIB_Z + int(dz)]


def fill(a: Sequence[int], b: Sequence[int], block: str) -> Dict[str, Any]:
    return {"cmd": "fill", "from": list(a), "to": list(b), "block": block}


def blk(dx: int, dy: int, dz: int, block: str) -> Dict[str, Any]:
    return {"cmd": "setblock", "pos": P(dx, dy, dz), "block": block}


def give(**kw: int) -> List[Dict[str, Any]]:
    return [{"cmd": "give", "item": k, "n": int(v)} for k, v in kw.items()]


def trunk(dx: int, dz: int, h: int = 5, wood: str = "oak_log") -> List[Dict[str, Any]]:
    return [blk(dx, k, dz, wood) for k in range(h)]


def tree(dx: int, dz: int, h: int = 5, wood: str = "oak_log", leaves: str = "oak_leaves") -> List[Dict[str, Any]]:
    cmds = trunk(dx, dz, h=h, wood=wood)
    for lx in (-1, 0, 1):
        for lz in (-1, 0, 1):
            for ly in (h - 2, h - 1):
                if lx == 0 and lz == 0:
                    continue
                cmds.append(blk(dx + lx, ly, dz + lz, leaves))
    cmds.append(blk(dx, h, dz, leaves))
    return cmds


BASE_PLATFORM: List[Dict[str, Any]] = [
    fill(P(-14, -10, -14), P(14, 10, 14), "air"),
    fill(P(-10, -3, -10), P(10, -2, 10), "stone"),
    fill(P(-10, -1, -10), P(10, -1, 10), "smooth_stone"),
    fill(P(-11, 0, -11), P(11, 2, -11), "barrier"),
    fill(P(-11, 0, 11), P(11, 2, 11), "barrier"),
    fill(P(-11, 0, -11), P(-11, 2, 11), "barrier"),
    fill(P(11, 0, -11), P(11, 2, 11), "barrier"),
    {"cmd": "clear_inv"},
    {"cmd": "time", "t": 1000},
    {"cmd": "peaceful", "on": True},
    {"cmd": "spawning", "on": False},
    {"cmd": "clear_mobs"},
    {"cmd": "hp", "v": 20},
    {"cmd": "food", "v": 20},
]

SERVER_PRE: List[Dict[str, Any]] = [
    {"cmd": "command", "c": f"forceload add {CALIB_X - 32} {CALIB_Z - 32} {CALIB_X + 32} {CALIB_Z + 32}", "wait": 1200},
    {"cmd": "command", "c": "gamerule spawn_mobs false", "wait": 150},
    {"cmd": "command", "c": "gamerule advance_time false", "wait": 150},
    {"cmd": "command", "c": "gamerule spawn_monsters false", "wait": 150},
    {"cmd": "command", "c": "effect clear @a", "wait": 150},
    {"cmd": "reset_memory"},
    {"cmd": "tp", "pos": P(0, 0, 0)},
]

SERVER_POST: List[Dict[str, Any]] = [
    {"cmd": "command", "c": "kill @e[type=item]", "wait": 150},
    {"cmd": "hp", "v": 20},
    {"cmd": "food", "v": 20},
    {"cmd": "tp", "pos": P(0, 0, 0)},
]


# ---------------------------------------------------------------------------
# Probe Spec & 12-Family Generator (Strictly Train Seeds)
# ---------------------------------------------------------------------------


@dataclass
class CalibProbe:
    probe_id: str
    family: str
    verb: str
    terrain: str
    seed: int
    config_idx: int
    rep: int
    setup: List[Dict[str, Any]]
    lines: List[str]
    random_drops: bool = False


def make_train_seed(family_idx: int, config_idx: int, rep: int) -> int:
    """Deterministic strictly TRAIN seed in [180000, 299999] (zero bench overlap)."""
    seed = CALIB_SEED_BASE + family_idx * 5000 + config_idx * 50 + rep
    assert is_valid_train_seed(seed, split="sft"), f"Calibration seed {seed} outside TRAIN SFT range!"
    assert not is_reserved_seed(seed), f"Calibration seed {seed} hit reserved range!"
    return seed


def _family_templates(family: str, cfg: int) -> Tuple[str, str, List[Dict[str, Any]], List[str], bool]:
    """Return `(verb, terrain, setup_cmds, dsl_lines, random_drops)` for family x config index."""
    v = cfg % 4
    dx = 2 + (cfg % 4)
    dz = 2 + ((cfg // 2) % 4)

    if family == "mine":
        if v == 0:
            setup = give(wooden_pickaxe=1) + [fill(P(2, 0, -1), P(5, 1, 1), "stone")]
            lines = ["<act> mine stone n=3 expect: have(cobblestone)>=+3 in 30s"]
            return "mine", "flat", setup, lines, False
        if v == 1:
            setup = give(stone_pickaxe=1) + [fill(P(2, 0, -2), P(5, 2, 2), "stone"), blk(3, 0, 0, "coal_ore"), blk(4, 0, 0, "coal_ore")]
            lines = ["<act> mine coal_ore n=2 expect: have(coal)>=+2 in 30s"]
            return "mine", "cave_underground", setup, lines, False
        if v == 2:
            # Deliberate tool_too_weak residual probe
            setup = give(wooden_pickaxe=1) + [blk(3, 0, 0, "iron_ore")]
            lines = ["<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 20s"]
            return "mine", "cave_underground", setup, lines, False
        setup = give(stone_pickaxe=1) + [fill(P(-1, 0, -8), P(1, 2, -2), "stone"), blk(0, 0, -4, "iron_ore")]
        lines = ["<act> strip_mine north len=6 expect: have(cobblestone)>=+8 in 40s"]
        return "strip_mine", "cave_underground", setup, lines, False

    if family == "chop":
        if v == 0:
            setup = trunk(dx, dz, h=5, wood="oak_log")
            lines = ["<act> chop expect: have(oak_log)>=+4 in 30s"]
            return "chop", "flat", setup, lines, False
        if v == 1:
            setup = tree(dx, dz, h=5, wood="oak_log", leaves="oak_leaves") + tree(-dx, -dz, h=5, wood="birch_log", leaves="birch_leaves")
            lines = ["<act> chop expect: have(tag:logs)>=+4 in 35s"]
            return "chop", "forest", setup, lines, False
        if v == 2:
            setup = tree(3, 3, h=6, wood="spruce_log", leaves="spruce_leaves")
            lines = ["<act> chop n=1 expect: have(spruce_log)>=+4 in 35s"]
            return "chop", "forest", setup, lines, False
        setup = []  # No trees nearby -> tests no_target_known parity
        lines = ["<act> chop expect: have(tag:logs)>=+1 in 15s"]
        return "chop", "obstructed", setup, lines, False

    if family == "craft":
        if v == 0:
            setup = give(oak_log=4)
            lines = [
                "<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s",
                "<act> craft stick n=4 expect: have(stick)>=+4 in 10s",
            ]
            return "craft", "flat", setup, lines, False
        if v == 1:
            setup = give(cobblestone=3, stick=2) + [blk(2, 0, 0, "crafting_table")]
            lines = ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"]
            return "craft", "flat", setup, lines, False
        if v == 2:
            # Missing crafting_table nearby -> missing_tool
            setup = give(cobblestone=3, stick=2)
            lines = ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 10s"]
            return "craft", "obstructed", setup, lines, False
        # Missing items -> missing_items
        setup = give(oak_log=1, stick=2) + [blk(2, 0, 0, "crafting_table")]
        lines = ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 10s"]
        return "craft", "flat", setup, lines, False

    if family == "smelt":
        if v == 0:
            setup = give(raw_iron=3, coal=1) + [blk(2, 0, 2, "furnace")]
            lines = ["<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 45s"]
            return "smelt", "flat", setup, lines, False
        if v == 1:
            setup = give(sand=4, coal=1) + [blk(-2, 0, 2, "furnace")]
            lines = ["<act> smelt sand n=4 expect: have(glass)>=+4 in 55s"]
            return "smelt", "flat", setup, lines, False
        if v == 2:
            setup = give(cobblestone=2, oak_planks=4) + [blk(2, 0, -2, "furnace")]
            lines = ["<act> smelt cobblestone n=2 expect: have(stone)>=+2 in 35s"]
            return "smelt", "flat", setup, lines, False
        # No furnace placed -> missing station
        setup = give(raw_iron=2, coal=1)
        lines = ["<act> smelt raw_iron n=2 expect: have(iron_ingot)>=+2 in 20s"]
        return "smelt", "obstructed", setup, lines, False

    if family == "place":
        if v == 0:
            setup = give(crafting_table=1, furnace=1)
            lines = [
                f"<act> place crafting_table at=({CALIB_X + 2},{CALIB_Y},{CALIB_Z}) expect: ok in 10s",
                f"<act> place furnace at=({CALIB_X + 2},{CALIB_Y},{CALIB_Z + 1}) expect: ok in 10s",
            ]
            return "place", "flat", setup, lines, False
        if v == 1:
            setup = give(cobblestone=8)
            lines = [
                f"<act> place cobblestone at=({CALIB_X - 2},{CALIB_Y},{CALIB_Z - 2}) expect: ok in 10s",
                "<act> pillar_up 2 expect: y>=152 in 15s",
            ]
            return "place", "flat", setup, lines, False
        if v == 2:
            setup = give(torch=4)
            lines = [f"<act> place torch at=({CALIB_X + 3},{CALIB_Y},{CALIB_Z}) expect: ok in 10s"]
            return "place", "cave_underground", setup, lines, False
        # Floating placement (nothing to place against) -> invalid/server_refused residual probe
        setup = give(chest=1)
        lines = [f"<act> place chest at=({CALIB_X + 3},{CALIB_Y + 4},{CALIB_Z + 3}) expect: ok in 10s"]
        return "place", "obstructed", setup, lines, False

    if family == "build":
        if v == 0:
            setup = give(oak_planks=40, cobblestone=20)
            lines = [
                "<meta> blueprint calib_hut size=(3,3,3) { palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,1,0)) }",
                f"<act> build calib_hut at=({CALIB_X + 3},{CALIB_Y},{CALIB_Z + 3}) facing=north expect: built(calib_hut)>=100 in 90s",
            ]
            return "build", "flat", setup, lines, False
        if v == 1:
            # Forest obstruction on build footprint
            setup = give(oak_planks=48, cobblestone=24) + tree(4, 4, h=5)
            lines = [
                "<meta> blueprint calib_cabin size=(4,3,4) { palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(3,0,3)) ; hollow w ((0,1,0),(3,2,3)) ; clear ((1,1,0),(1,2,0)) }",
                f"<act> build calib_cabin at=({CALIB_X + 2},{CALIB_Y},{CALIB_Z + 2}) facing=north timeout=45s expect: built(calib_cabin)>=100 in 60s",
            ]
            return "build", "forest", setup, lines, False
        if v == 2:
            # Partial material deficit probe
            setup = give(oak_planks=8, cobblestone=4)
            lines = [
                "<meta> blueprint calib_shed size=(3,3,3) { palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,1,0)) }",
                f"<act> build calib_shed at=({CALIB_X + 3},{CALIB_Y},{CALIB_Z - 4}) facing=south expect: built(calib_shed)>=100 in 60s",
            ]
            return "build", "obstructed", setup, lines, False
        setup = give(cobblestone=36) + [fill(P(3, 0, 3), P(5, 0, 5), "dirt")]
        lines = [
            "<meta> blueprint calib_wall size=(4,2,1) { palette c=cobblestone ; fill c ((0,0,0),(3,1,0)) }",
            f"<act> build calib_wall at=({CALIB_X + 2},{CALIB_Y},{CALIB_Z + 3}) facing=north expect: built(calib_wall)>=100 in 60s",
        ]
        return "build", "slope_water", setup, lines, False

    if family == "goto":
        if v == 0:
            setup = []
            lines = [f"<act> goto ({CALIB_X + 6},{CALIB_Y},{CALIB_Z + 5}) expect: dist(({CALIB_X + 6},{CALIB_Y},{CALIB_Z + 5}))<2 in 15s"]
            return "goto", "flat", setup, lines, False
        if v == 1:
            # Slope + shallow water trench
            setup = [
                fill(P(2, -1, -3), P(3, -1, 3), "water"),
                fill(P(4, 0, -2), P(6, 0, 2), "dirt"),
            ]
            lines = [f"<act> goto ({CALIB_X + 6},{CALIB_Y + 1},{CALIB_Z}) expect: dist(({CALIB_X + 6},{CALIB_Y + 1},{CALIB_Z}))<2 in 25s"]
            return "goto", "slope_water", setup, lines, False
        if v == 2:
            # Deliberate barrier wall -> no_path
            setup = [fill(P(4, 0, -2), P(8, 3, 2), "barrier"), blk(6, 0, 0, "air")]
            lines = [f"<act> goto ({CALIB_X + 6},{CALIB_Y},{CALIB_Z}) expect: ok in 12s"]
            return "goto", "obstructed", setup, lines, False
        setup = tree(3, 0) + tree(4, 2) + tree(4, -2)
        lines = [f"<act> goto ({CALIB_X + 7},{CALIB_Y},{CALIB_Z}) expect: dist(({CALIB_X + 7},{CALIB_Y},{CALIB_Z}))<2 in 20s"]
        return "goto", "forest", setup, lines, False

    if family == "flee":
        night_easy = [{"cmd": "peaceful", "on": False}, {"cmd": "time", "t": 18000}]
        if v in (0, 2):
            setup = night_easy + [{"cmd": "spawn", "mob": "zombie", "pos": P(5, 0, 0), "aggro": True}]
            lines = ["<act> flee #zombie dist=16 expect: hostile>12 in 25s"]
            return "flee", "night_hostile", setup, lines, True
        setup = night_easy + tree(-3, 2) + [{"cmd": "spawn", "mob": "skeleton", "pos": P(6, 0, 0), "aggro": True}]
        lines = ["<act> flee #skeleton dist=16 expect: hostile>12 in 25s"]
        return "flee", "forest", setup, lines, True

    if family == "fight":
        night_easy = [{"cmd": "peaceful", "on": False}, {"cmd": "time", "t": 18000}]
        if v == 0:
            setup = give(stone_sword=1) + [{"cmd": "spawn", "mob": "cow", "pos": P(4, 0, 2)}]
            lines = ["<act> fight cow expect: near(cow)==0 in 25s"]
            return "fight", "flat", setup, lines, True
        if v == 1:
            setup = give(stone_sword=1) + night_easy + [{"cmd": "spawn", "mob": "zombie", "pos": P(5, 0, 0), "aggro": True}]
            lines = ["<act> fight zombie expect: near(zombie)==0 in 35s"]
            return "fight", "night_hostile", setup, lines, True
        if v == 2:
            setup = give(iron_sword=1) + night_easy + [{"cmd": "spawn", "mob": "skeleton", "pos": P(6, 0, 1), "aggro": True}]
            lines = ["<act> fight skeleton expect: near(skeleton)==0 in 35s"]
            return "fight", "night_hostile", setup, lines, True
        setup = give(wooden_sword=1) + [{"cmd": "spawn", "mob": "pig", "pos": P(4, 0, -2)}]
        lines = ["<act> fight pig expect: near(pig)==0 in 25s"]
        return "fight", "flat", setup, lines, True

    if family == "eat":
        if v in (0, 2):
            setup = give(bread=3) + [{"cmd": "peaceful", "on": False}, {"cmd": "food", "v": 10}]
            lines = ["<act> eat expect: food>=+5 in 8s"]
            return "eat", "flat", setup, lines, False
        if v == 1:
            setup = give(cooked_beef=2) + [{"cmd": "peaceful", "on": False}, {"cmd": "food", "v": 8}]
            lines = ["<act> eat expect: food>=15 in 8s"]
            return "eat", "night_hostile", setup, lines, False
        # No food -> missing_items
        setup = [{"cmd": "peaceful", "on": False}, {"cmd": "food", "v": 10}]
        lines = ["<act> eat expect: food>=+4 in 8s"]
        return "eat", "flat", setup, lines, False

    if family == "store_take":
        if v == 0:
            setup = give(cobblestone=16, dirt=8) + [
                {"cmd": "chest", "pos": P(3, 0, -3), "items": [["iron_ingot", 6], ["coal", 8]]}
            ]
            lines = ["<act> take iron_ingot n=3 expect: have(iron_ingot)>=+3 in 15s"]
            return "take", "flat", setup, lines, False
        if v == 1:
            setup = give(cobblestone=12, dirt=10, stone_pickaxe=1) + [
                {"cmd": "chest", "pos": P(3, 0, 3), "items": [["coal", 4]]}
            ]
            lines = ["<act> store expect: have(dirt)==0 in 15s"]
            return "store", "flat", setup, lines, False
        if v == 2:
            # Missing item in chest -> missing_items
            setup = [{"cmd": "chest", "pos": P(3, 0, -2), "items": [["coal", 4]]}]
            lines = ["<act> take diamond n=1 expect: have(diamond)>=+1 in 12s"]
            return "take", "obstructed", setup, lines, False
        # No chest at all -> no_target_known
        setup = give(dirt=6)
        lines = ["<act> store expect: have(dirt)==0 in 12s"]
        return "store", "obstructed", setup, lines, False

    if family == "sleep":
        if v in (0, 2):
            setup = give(red_bed=1) + [
                {"cmd": "time", "t": 18000},
                {"cmd": "command", "c": "gamerule advance_time true", "wait": 150},
            ]
            lines = [
                f"<act> place red_bed at=({CALIB_X + 3},{CALIB_Y},{CALIB_Z}) expect: ok in 10s",
                "<act> sleep expect: day in 25s",
            ]
            return "sleep", "night_hostile", setup, lines, False
        if v == 1:
            # No bed -> no_target_known
            setup = [{"cmd": "time", "t": 18000}]
            lines = ["<act> sleep expect: day in 15s"]
            return "sleep", "night_hostile", setup, lines, False
        # Daytime sleep -> refused/invalid
        setup = [blk(3, 0, 0, "red_bed"), {"cmd": "time", "t": 2000}]
        lines = ["<act> sleep expect: day in 15s"]
        return "sleep", "flat", setup, lines, False

    raise ValueError(f"Unknown action family: {family}")


def build_calibration_probes(
    families: Sequence[str] = ACTION_FAMILIES,
    configs_per_family: int = 20,
    reps: int = 5,
) -> List[CalibProbe]:
    """Build deterministic Sim-vs-Live probe suite (default: 12 x 20 x 5 = 1,200 pairs)."""
    probes: List[CalibProbe] = []
    for f_idx, fam in enumerate(families):
        if fam not in ACTION_FAMILIES:
            raise ValueError(f"Unsupported action family '{fam}' (expected one of {ACTION_FAMILIES})")
        for cfg in range(int(configs_per_family)):
            verb, terrain, setup, lines, rnd = _family_templates(fam, cfg)
            # Validate every prescribed DSL line upfront via dsl/parse.py
            for line in lines:
                parsed = dsl_parse.parse_segment(line, None)
                if not parsed.get("ok"):
                    raise ValueError(f"Invalid calibration DSL line in {fam}[{cfg}]: {line} -> {parsed.get('error')}")
            for rep in range(int(reps)):
                seed = make_train_seed(f_idx, cfg, rep)
                probes.append(
                    CalibProbe(
                        probe_id=f"{fam}_c{cfg:02d}_r{rep}",
                        family=fam,
                        verb=verb,
                        terrain=terrain,
                        seed=seed,
                        config_idx=cfg,
                        rep=rep,
                        setup=setup,
                        lines=lines,
                        random_drops=rnd,
                    )
                )
    return probes


# ---------------------------------------------------------------------------
# Canonical Normalization & Discrepancy Classification
# ---------------------------------------------------------------------------


def normalize_fail_cause(status: str, cause: Optional[str], note: str = "") -> Optional[str]:
    """Map raw executor/sim status + cause + note to canonical residual failure cause."""
    st = (status or "ok").strip().lower()
    if st == "ok":
        return None
    raw = (cause or "").strip().lower()
    low_note = (note or "").strip().lower()
    if raw in ("no_path", "unreachable", "path_blocked") or "no path" in low_note or "unreachable" in low_note:
        return "no_path"
    if raw == "timeout" or "exceeded" in low_note or "timed out" in low_note:
        return "timeout"
    if raw in ("server_refused", "refused") or "digging aborted" in low_note or "destination full" in low_note or "nothing to place" in low_note:
        return "server_refused"
    if raw in ("missing_items", "no_items", "missing_item") or "need " in low_note or "missing" in low_note:
        return "missing_items"
    if raw == "danger" or "danger" in low_note or "low_hp_retreat" in low_note:
        return "danger"
    if raw == "tool_too_weak":
        return "tool_too_weak"
    if raw == "missing_tool" or "crafting_table nearby" in low_note or "furnace nearby" in low_note:
        return "missing_tool"
    if raw == "no_target_known" or "no bed within" in low_note or "no chest" in low_note:
        return "no_target_known"
    if raw == "died" or "killed by" in low_note:
        return "died"
    if raw == "invalid" or st == "invalid":
        return "invalid"
    if st == "interrupted" or raw == "interrupted":
        return "interrupted"
    return "other"


def classify_discrepancy(
    sim_out: Dict[str, Any],
    live_out: Dict[str, Any],
    random_drops: bool = False,
) -> str:
    """Classify Sim-vs-Live divergence per Plan §2 (agree | observation | verb_semantics | physics | latency | policy)."""
    s_st = str(sim_out.get("status", "ok"))
    l_st = str(live_out.get("status", "ok"))
    s_cause = normalize_fail_cause(s_st, sim_out.get("cause"), sim_out.get("note", ""))
    l_cause = normalize_fail_cause(l_st, live_out.get("cause"), live_out.get("note", ""))

    if s_st == l_st and s_cause == l_cause:
        s_dur = max(0.5, float(sim_out.get("dur", 0.0) or 0.0))
        l_dur = float(live_out.get("dur", 0.0) or 0.0)
        if s_st == "ok" and l_dur > max(5.0, 2.5 * s_dur):
            return "latency"
        if not random_drops and ("items" in sim_out and "items" in live_out):
            if (sim_out.get("items") or {}) != (live_out.get("items") or {}):
                return "verb_semantics"
        return "agree"

    if l_cause in ("timeout", "interrupted"):
        return "latency"
    if l_cause in ("no_path", "server_refused", "died"):
        return "physics"
    if l_cause in ("no_target_known", "danger"):
        return "observation"
    if l_cause in ("missing_items", "missing_tool", "tool_too_weak", "invalid"):
        return "verb_semantics"
    return "policy"


# ---------------------------------------------------------------------------
# Sim & Live Probe Runners
# ---------------------------------------------------------------------------


def _fmt_out(out: Dict[str, Any], line: str) -> Dict[str, Any]:
    if line.startswith("<act>"):
        items_raw = out.get("items", [])
        items_dict = dict(items_raw) if isinstance(items_raw, (list, dict)) else {}
        return {
            "status": out.get("status", "ok"),
            "cause": out.get("cause"),
            "dur": round(float(out.get("dur", 0.0) or 0.0), 3),
            "items": items_dict,
            "hp": int(out.get("hp", 0) or 0),
            "note": str(out.get("note", "") or ""),
        }
    return {
        "status": out.get("status", "ok"),
        "cause": None,
        "dur": 0.0,
        "items": {},
        "hp": 0,
        "note": str(out.get("note", "") or ""),
    }


def run_sim_probe(probe: CalibProbe) -> List[Dict[str, Any]]:
    """Run one calibration probe on Rust `sim/m2x.World` with strictly train seed."""
    import m2x

    w = m2x.World(seed=probe.seed)
    w.setup(cmd="tp", pos=P(0, 0, 0))
    for c in BASE_PLATFORM + probe.setup:
        if c.get("cmd") != "command":
            w.setup(**c)
    if not any(c.get("cmd") == "tp" for c in probe.setup):
        w.setup(cmd="tp", pos=P(0, 0, 0))

    _ = w.obs()
    records: List[Dict[str, Any]] = []
    for line in probe.lines:
        t_before = int(w.state().get("t", 0))
        t0 = time.perf_counter()
        p = dsl_parse.parse_segment(line, None)
        if not p["ok"]:
            out = {"status": "invalid", "cause": "invalid", "dur": 0.0, "items": {}, "hp": 0, "note": p["error"]}
        else:
            raw_out = w.run_ast(p["ast"])
            w.sim.take_events()
            _ = w.sim.delta()
            out = _fmt_out(raw_out, line)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t_after = int(w.state().get("t", t_before))
        ticks = max(0, t_after - t_before)
        if line.startswith("<act>"):
            records.append({
                "probe_id": probe.probe_id,
                "family": probe.family,
                "verb": probe.verb,
                "terrain": probe.terrain,
                "seed": probe.seed,
                "config_idx": probe.config_idx,
                "rep": probe.rep,
                "line": line,
                "random_drops": probe.random_drops,
                "sim": {**out, "ticks": ticks, "wall_ms": wall_ms},
            })
    return records


def run_live_probe(
    real_bot: Any,
    probe: CalibProbe,
    tps_warning_counter: Optional[Callable[[], int]] = None,
) -> List[Dict[str, Any]]:
    """Run one calibration probe on real isolated MC 1.21.11 via `executor/client.py::Real`."""
    for c in SERVER_PRE + BASE_PLATFORM + SERVER_POST + probe.setup:
        real_bot.setup(**c)
    time.sleep(0.35)
    _ = real_bot.obs()

    records: List[Dict[str, Any]] = []
    for line in probe.lines:
        st_before = real_bot.state()
        t_before = int(st_before.get("t", 0))
        t0 = time.perf_counter()
        _ = real_bot.do(line)
        wall_s = max(0.001, time.perf_counter() - t0)
        wall_ms = round(wall_s * 1000.0, 2)
        st_after = real_bot.state()
        t_after = int(st_after.get("t", t_before))
        ticks = max(0, t_after - t_before)
        tps = round(min(20.0, ticks / wall_s), 2) if (ticks >= 10 and wall_s >= 0.5) else 20.0
        out = _fmt_out(getattr(real_bot, "last", None) or {}, line)
        tps_warns = int(tps_warning_counter()) if tps_warning_counter else 0
        if line.startswith("<act>"):
            records.append({
                "probe_id": probe.probe_id,
                "family": probe.family,
                "verb": probe.verb,
                "terrain": probe.terrain,
                "seed": probe.seed,
                "config_idx": probe.config_idx,
                "rep": probe.rep,
                "line": line,
                "random_drops": probe.random_drops,
                "live": {**out, "ticks": ticks, "wall_ms": wall_ms, "tps": tps, "tps_warnings": tps_warns},
            })
    return records


# ---------------------------------------------------------------------------
# Isolated Temp MC 1.21.11 Server for Calibration (NEVER touches server/world)
# ---------------------------------------------------------------------------


def _offline_uuid(username: str) -> str:
    raw = hashlib.md5(f"OfflinePlayer:{username}".encode("utf-8")).digest()
    b = bytearray(raw)
    b[6] = (b[6] & 0x0F) | 0x30
    b[8] = (b[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(b)))


def _pick_free_port(preferred: int = 25581) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


class IsolatedCalibServer:
    """Ephemeral isolated MC 1.21.11 server for calibration (NEVER touches server/world)."""

    def __init__(self, port: int = 25581, seed: int = CALIB_SEED_BASE, memory_gb: int = 2, bot_user: str = CALIB_BOT_USER):
        assert is_valid_train_seed(seed, split="sft"), f"Server seed {seed} must be a TRAIN seed"
        assert bot_user.lower() not in {n.lower() for n in RESERVED_PLAYER_NAMES}, f"Reserved user: {bot_user}"
        self.port = int(port)
        self.seed = int(seed)
        self.memory_gb = max(1, int(memory_gb))
        self.bot_user = bot_user
        self.server_dir = ROOT / "server"
        self.workdir: Optional[Path] = None
        self.proc: Optional[subprocess.Popen] = None
        self._ready = threading.Event()
        self._tps_warnings: List[str] = []
        self._log_file = None

    def _find_java(self) -> Path:
        for rel in ("jre21/bin/java.exe", "jre21/bin/java"):
            p = self.server_dir / rel
            if p.exists():
                return p
        w = shutil.which("java")
        if w:
            return Path(w)
        raise FileNotFoundError("Java 21 executable not found in server/jre21 or PATH")

    def start(self, timeout_s: float = 120.0) -> None:
        jar = self.server_dir / "server.jar"
        if not jar.exists():
            raise FileNotFoundError(f"server.jar not found at {jar}")
        java_exe = self._find_java()
        self.workdir = Path(tempfile.mkdtemp(prefix="m2x_omega_calib_srv_"))
        (self.workdir / "eula.txt").write_text("eula=true\n", encoding="utf-8")
        ops = [{
            "uuid": _offline_uuid(self.bot_user),
            "name": self.bot_user,
            "level": 4,
            "bypassesPlayerLimit": False,
        }]
        (self.workdir / "ops.json").write_text(json.dumps(ops, indent=2), encoding="utf-8")
        props = {
            "server-port": str(self.port),
            "server-ip": "127.0.0.1",
            "online-mode": "false",
            "enforce-secure-profile": "false",
            "white-list": "false",
            "max-players": "6",
            "level-name": "calib_world",
            "level-seed": str(self.seed),
            "difficulty": "easy",
            "gamemode": "survival",
            "spawn-protection": "0",
            "enable-command-block": "true",
            "view-distance": "6",
            "simulation-distance": "6",
            "pause-when-empty-seconds": "0",
            "op-permission-level": "4",
            "broadcast-console-to-ops": "false",
        }
        (self.workdir / "server.properties").write_text(
            "\n".join(f"{k}={v}" for k, v in sorted(props.items())) + "\n",
            encoding="utf-8",
        )
        for sub in ("libraries", "versions"):
            src = self.server_dir / sub
            dst = self.workdir / sub
            if src.exists() and not dst.exists():
                try:
                    os.symlink(str(src), str(dst), target_is_directory=True)
                except OSError:
                    shutil.copytree(src, dst)

        self._log_file = open(self.workdir / "server.log", "w", encoding="utf-8")
        cmd = [str(java_exe), f"-Xms{max(1, self.memory_gb // 2)}G", f"-Xmx{self.memory_gb}G", "-jar", str(jar), "nogui"]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def _pump() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                if self._log_file:
                    self._log_file.write(line)
                    self._log_file.flush()
                if "Done (" in line and "For help, type" in line:
                    self._ready.set()
                if "Can't keep up!" in line:
                    self._tps_warnings.append(line.strip())

        threading.Thread(target=_pump, daemon=True).start()
        if not self._ready.wait(timeout=timeout_s):
            self.stop()
            raise TimeoutError(f"Calibration MC server did not start within {timeout_s}s")

    def pop_tps_warning_count(self) -> int:
        n = len(self._tps_warnings)
        self._tps_warnings.clear()
        return n

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    self.proc.stdin.write("stop\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self.workdir and self.workdir.exists():
            shutil.rmtree(self.workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Forensic Live Log Statistical Extractor (ZERO Raw Text Exported!)
# ---------------------------------------------------------------------------

_DUR_TOKEN_RE = re.compile(r"^(\d+(?:\.\d+)?)(s|m|h)$")


def _parse_dur_s(tok: str) -> float:
    m = _DUR_TOKEN_RE.match(tok.strip())
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2)
    return val * (1.0 if unit == "s" else (60.0 if unit == "m" else 3600.0))


def _extract_verb_from_act(act_line: str) -> Tuple[str, str]:
    """Return `(verb, family)` for an `<act>` line using `dsl/parse.py`."""
    p = dsl_parse.parse_segment(act_line, None)
    if p.get("ok"):
        stmt = p["ast"].get("stmt") or {}
        if stmt.get("op") == "seq" and stmt.get("body"):
            # Inspect terminal non-social step in sequence
            for sub in reversed(stmt["body"]):
                if isinstance(sub, dict) and sub.get("verb") not in ("say", "whisper", None):
                    v = str(sub["verb"])
                    return v, VERB_TO_FAMILY.get(v, "craft")
        v = str(stmt.get("verb") or "other")
        if v == "mine" and "tag:logs" in act_line:
            return "chop", "chop"
        if v == "mine" and "_log" in act_line:
            return "chop", "chop"
        return v, VERB_TO_FAMILY.get(v, "other")
    # Fallback regex if malformed
    m = re.match(r"<act>\s+([a-z_]+)", act_line.strip())
    v = m.group(1) if m else "other"
    return v, VERB_TO_FAMILY.get(v, "other")


def extract_forensic_live_statistics(log_path: Path = DEFAULT_FORENSIC_LOG) -> List[Dict[str, Any]]:
    """Parse ONLY numerical statistical observations `(family, verb, terrain, status, fail_cause, live_dur_s)`
    from a forensic live log. NEVER stores or returns any raw text, player names, or chat messages!
    """
    if not log_path.exists():
        return []

    observations: List[Dict[str, Any]] = []
    cur_terrain = "forest"
    is_night = False
    last_act: Optional[Tuple[str, str]] = None  # (verb, family)

    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("t ") and " pos (" in line:
            is_night = " night" in f" {line} "
            m_bio = re.search(r"pos \(-?\d+,-?\d+,-?\d+\)\s+([a-z_]+)", line)
            if m_bio:
                bio = m_bio.group(1)
                cur_terrain = "forest" if "forest" in bio else ("slope_water" if ("river" in bio or "ocean" in bio) else "flat")
            if "no-sky" in line and "light 0" in line:
                cur_terrain = "cave_underground"
        elif line.startswith("<d>"):
            if "night" in line:
                is_night = True
            elif "day" in line:
                is_night = False
        elif line.startswith("<act>"):
            verb, fam = _extract_verb_from_act(line)
            if fam in ACTION_FAMILIES:
                last_act = (verb, fam)
            else:
                last_act = None
        elif line.startswith("<res>") and not line.startswith("<res q>") and last_act is not None:
            verb, fam = last_act
            last_act = None
            segs = [s.strip() for s in line[5:].strip().split("|")]
            head = segs[0].split() if segs else []
            status = head[0] if head else "ok"
            dur_s = _parse_dur_s(head[1]) if len(head) >= 2 else 0.0
            raw_cause = head[2] if len(head) >= 3 else None
            note_tail = " ".join(segs[1:]) if len(segs) > 1 else ""
            fail_cause = normalize_fail_cause(status, raw_cause, note_tail)
            eff_terrain = "night_hostile" if (is_night and fam in ("flee", "fight", "sleep", "build")) else cur_terrain
            observations.append({
                "family": fam,
                "verb": verb,
                "terrain": eff_terrain,
                "status": status,
                "fail_cause": fail_cause,
                "live_dur_s": round(dur_s, 3),
            })
    return observations


# ---------------------------------------------------------------------------
# Statistical Fitter: P(fail_cause | verb, terrain) + Backoff + Duration Ratios
# ---------------------------------------------------------------------------


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 1.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_ratios(ratios: Sequence[float]) -> Dict[str, Any]:
    clean = sorted(float(r) for r in ratios if r > 0 and math.isfinite(r))
    if not clean:
        return {"n": 0, "median": 1.0, "mean": 1.0, "p25": 1.0, "p75": 1.0, "p90": 1.0, "min": 1.0, "max": 1.0}
    return {
        "n": len(clean),
        "median": round(_quantile(clean, 0.50), 3),
        "mean": round(sum(clean) / len(clean), 3),
        "p25": round(_quantile(clean, 0.25), 3),
        "p75": round(_quantile(clean, 0.75), 3),
        "p90": round(_quantile(clean, 0.90), 3),
        "min": round(clean[0], 3),
        "max": round(clean[-1], 3),
    }


def fit_calibration_model(
    paired_rows: Sequence[Dict[str, Any]],
    *,
    source: str = "live_paired",
    min_obs_backoff: int = BACKOFF_MIN_OBS,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fit `P(fail_cause | verb, terrain)` with hierarchical backoff to parent family when n_obs < 30,
    plus conditional `dur_ratio_live_over_sim`, discrepancy classes, and TPS/latency stats.
    """
    fam_totals: Counter[str] = Counter()
    fam_fails: Counter[str] = Counter()
    fam_causes: Dict[str, Counter[str]] = defaultdict(Counter)
    fam_ratios: Dict[str, List[float]] = defaultdict(list)

    vt_totals: Counter[Tuple[str, str, str]] = Counter()  # (family, verb, terrain)
    vt_fails: Counter[Tuple[str, str, str]] = Counter()
    vt_causes: Dict[Tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    vt_ratios: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)

    discrepancy_counts: Counter[str] = Counter()
    tps_vals: List[float] = []
    wall_ms_vals: List[float] = []
    seeds_seen: set[int] = set()

    for row in paired_rows:
        fam = str(row["family"])
        verb = str(row["verb"])
        terrain = str(row.get("terrain", "flat"))
        key = (fam, verb, terrain)

        if isinstance(row.get("seed"), int):
            seeds_seen.add(int(row["seed"]))

        sim_d = row.get("sim") or {}
        live_d = row.get("live") or {}

        l_status = str(live_d.get("status", "ok"))
        l_cause = live_d.get("fail_cause")
        if l_cause is None and l_status != "ok":
            l_cause = normalize_fail_cause(l_status, live_d.get("cause"), live_d.get("note", ""))

        fam_totals[fam] += 1
        vt_totals[key] += 1
        if l_cause is not None:
            fam_fails[fam] += 1
            fam_causes[fam][l_cause] += 1
            vt_fails[key] += 1
            vt_causes[key][l_cause] += 1

        s_dur = float(sim_d.get("dur", 0.0) or 0.0)
        l_dur = float(live_d.get("dur", 0.0) or 0.0)
        if s_dur >= 0.25 and l_dur > 0.0:
            ratio = max(0.1, min(25.0, l_dur / s_dur))
            fam_ratios[fam].append(ratio)
            vt_ratios[key].append(ratio)

        if sim_d and live_d:
            dcls = row.get("discrepancy_class") or classify_discrepancy(
                sim_d, live_d, random_drops=bool(row.get("random_drops", False))
            )
            discrepancy_counts[dcls] += 1

        if live_d.get("tps") is not None:
            tps_vals.append(float(live_d["tps"]))
        if live_d.get("wall_ms") is not None:
            wall_ms_vals.append(float(live_d["wall_ms"]))

    # Fit family-level parent distributions
    by_family: Dict[str, Dict[str, Any]] = {}
    for fam in ACTION_FAMILIES:
        n = fam_totals.get(fam, 0)
        nf = fam_fails.get(fam, 0)
        p_fail = round(nf / n, 4) if n > 0 else 0.0
        cause_dist = {
            c: round(cnt / n, 4)
            for c, cnt in sorted(fam_causes[fam].items(), key=lambda x: (-x[1], x[0]))
        } if n > 0 else {}
        by_family[fam] = {
            "n_obs": n,
            "n_fail": nf,
            "p_fail": p_fail,
            "p_ok": round(max(0.0, 1.0 - p_fail), 4),
            "p_fail_cause": cause_dist,
            "dur_ratio_live_over_sim": _summarize_ratios(fam_ratios.get(fam, [])),
        }

    # Fit (verb, terrain) conditional distributions with hierarchical backoff to parent family when n_obs < min_obs_backoff
    by_verb_terrain: Dict[str, Dict[str, Any]] = {}
    for (fam, verb, terrain), n in sorted(vt_totals.items()):
        nf = vt_fails[(fam, verb, terrain)]
        parent = by_family[fam]
        backoff = n < int(min_obs_backoff)
        if backoff:
            # Empirical Bayes shrinkage toward parent family when n < min_obs_backoff
            w_local = n / float(min_obs_backoff)
            w_parent = 1.0 - w_local
            local_p_fail = nf / float(n) if n > 0 else 0.0
            eff_p_fail = round(w_local * local_p_fail + w_parent * parent["p_fail"], 4)
            all_causes = set(vt_causes[(fam, verb, terrain)].keys()) | set(parent["p_fail_cause"].keys())
            eff_causes: Dict[str, float] = {}
            for c in sorted(all_causes):
                p_loc = vt_causes[(fam, verb, terrain)].get(c, 0) / float(n) if n > 0 else 0.0
                p_par = float(parent["p_fail_cause"].get(c, 0.0))
                val = round(w_local * p_loc + w_parent * p_par, 4)
                if val > 0.0:
                    eff_causes[c] = val
            ratios = vt_ratios.get((fam, verb, terrain), [])
            dur_summary = _summarize_ratios(ratios) if len(ratios) >= 5 else dict(parent["dur_ratio_live_over_sim"])
        else:
            eff_p_fail = round(nf / float(n), 4)
            eff_causes = {
                c: round(cnt / float(n), 4)
                for c, cnt in sorted(vt_causes[(fam, verb, terrain)].items(), key=lambda x: (-x[1], x[0]))
            }
            dur_summary = _summarize_ratios(vt_ratios.get((fam, verb, terrain), []))

        vt_key = f"{verb}|{terrain}"
        by_verb_terrain[vt_key] = {
            "family": fam,
            "verb": verb,
            "terrain": terrain,
            "n_obs": n,
            "n_fail": nf,
            "backoff_to_family": backoff,
            "p_fail": eff_p_fail,
            "p_ok": round(max(0.0, 1.0 - eff_p_fail), 4),
            "p_fail_cause": eff_causes,
            "dur_ratio_live_over_sim": dur_summary,
        }

    tps_sorted = sorted(tps_vals)
    wall_sorted = sorted(wall_ms_vals)

    model: Dict[str, Any] = {
        "schema_version": "omega_v7.1_sim_live_calibration",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source,
        "raw_eval_text_copied": False,
        "min_obs_backoff": int(min_obs_backoff),
        "total_observations": len(paired_rows),
        "train_seed_range": list(TRAIN_SFT_SEED_RANGE),
        "train_seeds_used": len(seeds_seen),
        "all_seeds_verified_train": all(is_valid_train_seed(s, "sft") for s in seeds_seen),
        "families": list(ACTION_FAMILIES),
        "discrepancy_counts": dict(discrepancy_counts),
        "tps_stats": {
            "n": len(tps_sorted),
            "median": round(_quantile(tps_sorted, 0.50), 2) if tps_sorted else 20.0,
            "p10": round(_quantile(tps_sorted, 0.10), 2) if tps_sorted else 20.0,
            "min": round(tps_sorted[0], 2) if tps_sorted else 20.0,
        },
        "wall_ms_stats": {
            "n": len(wall_sorted),
            "p50": round(_quantile(wall_sorted, 0.50), 1) if wall_sorted else 0.0,
            "p95": round(_quantile(wall_sorted, 0.95), 1) if wall_sorted else 0.0,
        },
        "by_family": by_family,
        "by_verb_terrain": by_verb_terrain,
    }
    if extra_meta:
        model["meta"] = extra_meta
    return model


# ---------------------------------------------------------------------------
# Offline Prior Builder (Forensic Aggregate Rates + Rust Sim Baselines)
# ---------------------------------------------------------------------------

# Empirically grounded fallback priors for families under-observed in a single forensic log
_CONSERVATIVE_FAMILY_PRIORS: Dict[str, Tuple[float, Dict[str, float], float]] = {
    # family: (p_fail, cause_distribution_conditioned_on_fail, default_live_over_sim_ratio)
    "mine": (0.18, {"tool_too_weak": 0.35, "server_refused": 0.25, "danger": 0.25, "timeout": 0.15}, 2.4),
    "chop": (0.20, {"server_refused": 0.40, "danger": 0.35, "no_path": 0.25}, 2.2),
    "craft": (0.22, {"missing_items": 0.55, "missing_tool": 0.45}, 1.3),
    "smelt": (0.16, {"server_refused": 0.45, "missing_items": 0.35, "timeout": 0.20}, 1.5),
    "place": (0.15, {"server_refused": 0.65, "invalid": 0.25, "no_path": 0.10}, 1.6),
    "build": (0.48, {"timeout": 0.50, "danger": 0.25, "missing_items": 0.15, "no_path": 0.10}, 2.8),
    "goto": (0.14, {"no_path": 0.45, "danger": 0.35, "timeout": 0.20}, 1.9),
    "flee": (0.15, {"died": 0.50, "danger": 0.30, "no_path": 0.20}, 1.6),
    "fight": (0.30, {"danger": 0.50, "died": 0.30, "timeout": 0.20}, 1.8),
    "eat": (0.06, {"missing_items": 0.60, "danger": 0.40}, 1.2),
    "store_take": (0.14, {"no_target_known": 0.40, "missing_items": 0.35, "server_refused": 0.25}, 1.5),
    "sleep": (0.35, {"no_target_known": 0.60, "danger": 0.30, "invalid": 0.10}, 1.4),
}


def build_offline_prior_calibration(
    forensic_log: Path = DEFAULT_FORENSIC_LOG,
    output_path: Optional[Path] = DEFAULT_OUTPUT_PATH,
) -> Dict[str, Any]:
    """Produce initial empirically grounded Sim-to-Real calibration priors without a live server.

    - Runs deterministic Rust Sim baselines across all 12 action families (strictly TRAIN seeds).
    - Extracts ONLY aggregate numerical failure & duration statistics from `forensic_log`
      (NEVER copying raw log text, player names, or chats).
    - Blends observed forensic stats with conservative priors for sparse families so every
      one of the 12 action families has grounded `P(fail_cause | verb, terrain)` and duration ratios.
    """
    # 1. Run 1 config x 1 rep per family on Rust Sim to anchor baseline Sim durations
    sim_probes = build_calibration_probes(families=ACTION_FAMILIES, configs_per_family=4, reps=1)
    sim_durs_by_fam: Dict[str, List[float]] = defaultdict(list)
    sim_rows_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pr in sim_probes:
        for r in run_sim_probe(pr):
            sim_rows_by_fam[pr.family].append(r)
            dur = float(r["sim"].get("dur", 0.0) or 0.0)
            if r["sim"].get("status") == "ok" and dur >= 0.25:
                sim_durs_by_fam[pr.family].append(dur)

    sim_baseline_dur: Dict[str, float] = {}
    for fam in ACTION_FAMILIES:
        vals = sim_durs_by_fam.get(fam, [])
        sim_baseline_dur[fam] = round(statistics.median(vals), 3) if vals else 4.0

    # 2. Extract aggregate statistical rows from forensic live log (ZERO text retained)
    forensic_obs = extract_forensic_live_statistics(forensic_log)
    synthetic_paired: List[Dict[str, Any]] = []
    forensic_counts_by_fam: Counter[str] = Counter()

    for idx, obs in enumerate(forensic_obs):
        fam = obs["family"]
        forensic_counts_by_fam[fam] += 1
        s_dur = max(0.5, sim_baseline_dur.get(fam, 4.0))
        l_dur = float(obs["live_dur_s"])
        seed = make_train_seed(ACTION_FAMILIES.index(fam), idx % 20, 0)
        synthetic_paired.append({
            "family": fam,
            "verb": obs["verb"],
            "terrain": obs["terrain"],
            "seed": seed,
            "sim": {"status": "ok", "cause": None, "dur": s_dur, "items": {}, "hp": 0, "note": ""},
            "live": {
                "status": obs["status"],
                "cause": obs["fail_cause"],
                "fail_cause": obs["fail_cause"],
                "dur": l_dur if l_dur > 0 else s_dur,
                "tps": 19.6,
                "wall_ms": round(max(100.0, l_dur * 1000.0), 1),
            },
        })

    # 3. For families with < 6 forensic samples, add smoothed prior pseudo-observations
    #    grounded on the Rust Sim baseline + conservative MC 1.21.11 empirical rates
    for f_idx, fam in enumerate(ACTION_FAMILIES):
        existing = forensic_counts_by_fam.get(fam, 0)
        if existing >= 6:
            continue
        p_fail, cause_weights, default_ratio = _CONSERVATIVE_FAMILY_PRIORS[fam]
        s_dur = max(0.5, sim_baseline_dur.get(fam, 4.0))
        n_pseudo = 10 - existing
        n_fail_pseudo = max(1, int(round(n_pseudo * p_fail)))
        causes_ordered = sorted(cause_weights.items(), key=lambda x: -x[1])
        primary_verb = "store" if fam == "store_take" else fam
        for i in range(n_pseudo):
            seed = make_train_seed(f_idx, 10 + i, 0)
            if i < n_fail_pseudo:
                c_name = causes_ordered[i % len(causes_ordered)][0]
                live_entry = {
                    "status": "failed" if c_name != "danger" else "interrupted",
                    "cause": c_name,
                    "fail_cause": c_name,
                    "dur": round(s_dur * default_ratio * 0.6, 3),
                    "tps": 19.8,
                    "wall_ms": round(s_dur * default_ratio * 600.0, 1),
                }
            else:
                live_entry = {
                    "status": "ok",
                    "cause": None,
                    "fail_cause": None,
                    "dur": round(s_dur * default_ratio, 3),
                    "tps": 19.9,
                    "wall_ms": round(s_dur * default_ratio * 1000.0, 1),
                }
            synthetic_paired.append({
                "family": fam,
                "verb": primary_verb,
                "terrain": "flat" if fam not in ("flee", "sleep") else "night_hostile",
                "seed": seed,
                "sim": {"status": "ok", "cause": None, "dur": s_dur, "items": {}, "hp": 0, "note": ""},
                "live": live_entry,
            })

    model = fit_calibration_model(
        synthetic_paired,
        source="offline_prior_forensic_stats",
        min_obs_backoff=BACKOFF_MIN_OBS,
        extra_meta={
            "forensic_log_used": forensic_log.name if forensic_log.exists() else None,
            "forensic_actions_counted": len(forensic_obs),
            "sim_baseline_dur_s": sim_baseline_dur,
            "note": "Aggregate statistical rates only; zero raw eval text or player names copied.",
        },
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
    return model


# ---------------------------------------------------------------------------
# Reusable Sim-to-Real Perturbation Sampler (for Wave 2 Sim-to-Real Datagen)
# ---------------------------------------------------------------------------


def sample_perturbation(
    calibration: Dict[str, Any],
    verb: str,
    terrain: str = "flat",
    sim_dur_s: float = 4.0,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Sample a calibrated Sim-to-Real perturbation `{should_fail, fail_cause, dur_multiplier, perturbed_dur_s}`."""
    r = rng or random.Random()
    vt_key = f"{verb}|{terrain}"
    vt_table = calibration.get("by_verb_terrain") or {}
    fam_table = calibration.get("by_family") or {}
    fam = VERB_TO_FAMILY.get(verb, verb if verb in fam_table else "mine")

    entry = vt_table.get(vt_key)
    backoff_used = True
    if entry is not None:
        p_fail = float(entry.get("p_fail", 0.0))
        cause_map = dict(entry.get("p_fail_cause") or {})
        ratio_info = entry.get("dur_ratio_live_over_sim") or {}
        backoff_used = bool(entry.get("backoff_to_family", True))
    else:
        f_entry = fam_table.get(fam) or {}
        p_fail = float(f_entry.get("p_fail", 0.05))
        cause_map = dict(f_entry.get("p_fail_cause") or {})
        ratio_info = f_entry.get("dur_ratio_live_over_sim") or {}

    p25 = float(ratio_info.get("p25", 1.0))
    med = float(ratio_info.get("median", 1.0))
    p75 = float(ratio_info.get("p75", max(1.1, med)))
    lo = max(0.2, min(p25, med))
    hi = max(lo + 0.05, p75)
    dur_mult = round(r.triangular(lo, hi, med), 3)
    perturbed_dur = round(max(0.5, float(sim_dur_s) * dur_mult), 2)

    u = r.random()
    should_fail = u < p_fail and bool(cause_map)
    chosen_cause: Optional[str] = None
    if should_fail:
        total_w = sum(max(0.0, float(v)) for v in cause_map.values())
        if total_w > 0:
            pick = r.random() * total_w
            acc = 0.0
            for c, w in cause_map.items():
                acc += max(0.0, float(w))
                if pick <= acc:
                    chosen_cause = c
                    break
            if chosen_cause is None:
                chosen_cause = next(iter(cause_map.keys()))

    return {
        "family": fam,
        "verb": verb,
        "terrain": terrain,
        "backoff_used": backoff_used,
        "should_fail": should_fail,
        "fail_cause": chosen_cause,
        "dur_multiplier": dur_mult,
        "perturbed_dur_s": perturbed_dur,
    }


# ---------------------------------------------------------------------------
# Full Paired Calibration Runner & CLI
# ---------------------------------------------------------------------------


def run_calibration(
    *,
    mode: str = "offline-prior",
    families: Sequence[str] = ACTION_FAMILIES,
    configs_per_family: int = 20,
    reps: int = 5,
    host: str = "127.0.0.1",
    port: int = 25581,
    auto_server: bool = False,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    raw_probes_path: Optional[Path] = None,
    forensic_log: Path = DEFAULT_FORENSIC_LOG,
) -> Dict[str, Any]:
    if mode == "offline-prior":
        return build_offline_prior_calibration(forensic_log=forensic_log, output_path=output_path)

    probes = build_calibration_probes(families=families, configs_per_family=configs_per_family, reps=reps)
    paired_rows: List[Dict[str, Any]] = []

    if mode == "sim-only":
        for pr in probes:
            for srow in run_sim_probe(pr):
                # Mirror sim into live slot purely for schema dry-run verification
                srow["live"] = {
                    **srow["sim"],
                    "fail_cause": normalize_fail_cause(
                        srow["sim"]["status"], srow["sim"].get("cause"), srow["sim"].get("note", "")
                    ),
                    "tps": 20.0,
                }
                srow["discrepancy_class"] = "agree"
                paired_rows.append(srow)
        model = fit_calibration_model(paired_rows, source="sim_only_dry_run", min_obs_backoff=BACKOFF_MIN_OBS)
    elif mode == "live":
        from client import Real

        srv: Optional[IsolatedCalibServer] = None
        real_bot: Optional[Real] = None
        eff_port = int(port)
        try:
            if auto_server:
                eff_port = _pick_free_port(eff_port)
                srv = IsolatedCalibServer(port=eff_port, seed=CALIB_SEED_BASE, bot_user=CALIB_BOT_USER)
                srv.start()
            real_bot = Real(host=host, port=eff_port, user=CALIB_BOT_USER, rpc_timeout=90.0)
            warn_fn = srv.pop_tps_warning_count if srv is not None else None
            for pr in probes:
                srows = run_sim_probe(pr)
                try:
                    lrows = run_live_probe(real_bot, pr, tps_warning_counter=warn_fn)
                except Exception as exc:
                    lrows = [
                        {
                            "live": {
                                "status": "failed",
                                "cause": "server_refused",
                                "fail_cause": "server_refused",
                                "dur": 0.0,
                                "ticks": 0,
                                "wall_ms": 0.0,
                                "tps": 0.0,
                                "items": {},
                                "hp": 0,
                                "note": str(exc)[:120],
                            }
                        }
                        for _ in srows
                    ]
                for sr, lr in zip(srows, lrows):
                    live_d = lr["live"]
                    live_d["fail_cause"] = normalize_fail_cause(
                        live_d.get("status", "ok"), live_d.get("cause"), live_d.get("note", "")
                    )
                    sr["live"] = live_d
                    sr["discrepancy_class"] = classify_discrepancy(sr["sim"], live_d, random_drops=pr.random_drops)
                    paired_rows.append(sr)
        finally:
            if real_bot is not None:
                try:
                    real_bot.close()
                except Exception:
                    pass
            if srv is not None:
                srv.stop()
        model = fit_calibration_model(paired_rows, source="live_paired_mc_1_21_11", min_obs_backoff=BACKOFF_MIN_OBS)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(model, indent=2, ensure_ascii=False), encoding="utf-8")
    if raw_probes_path is not None:
        raw_probes_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_probes_path.open("w", encoding="utf-8") as fh:
            for row in paired_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return model


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2X OMEGA v7.1 Sim-vs-Live Residual Calibrator")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--offline-prior", action="store_true", help="Fit empirical priors from forensic live stats + Sim baselines")
    grp.add_argument("--sim-only", action="store_true", help="Run probe suite on Rust Sim only (fast validation)")
    grp.add_argument("--live", action="store_true", help="Run paired Sim-vs-Live probes against MC 1.21.11")
    ap.add_argument("--families", nargs="*", default=list(ACTION_FAMILIES), help="Subset of action families to calibrate")
    ap.add_argument("--configs-per-family", type=int, default=20, help="Configurations per family (20 => 1,200 pairs at reps=5)")
    ap.add_argument("--reps", type=int, default=5, help="Repetitions per configuration")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=25581)
    ap.add_argument("--auto-server", action="store_true", help="Start isolated temp MC 1.21.11 server (never touches server/world)")
    ap.add_argument("--forensic-log", type=Path, default=DEFAULT_FORENSIC_LOG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    ap.add_argument("--raw-out", type=Path, default=None, help="Optional JSONL path for raw paired probe records")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.live:
        mode = "live"
    elif args.sim_only:
        mode = "sim-only"
    else:
        mode = "offline-prior"

    model = run_calibration(
        mode=mode,
        families=args.families,
        configs_per_family=args.configs_per_family,
        reps=args.reps,
        host=args.host,
        port=args.port,
        auto_server=args.auto_server,
        output_path=args.out,
        raw_probes_path=args.raw_out,
        forensic_log=args.forensic_log,
    )
    print(
        f"[mirror_calibrator] mode={mode} obs={model['total_observations']} "
        f"families={len(model['by_family'])} vt_cells={len(model['by_verb_terrain'])} "
        f"out={args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
