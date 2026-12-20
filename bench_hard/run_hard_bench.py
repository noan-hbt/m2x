"""M2X HARD BENCH v1 — Ultra-Challenging 80-Scenario Multi-Turn Evaluation Suite.

Designed to differentiate strong fine-tuned & RL Minecraft agents (target < 70%
strict score even for a top 3B RL checkpoint) with ZERO benchmark leakage:
  - Dedicated seed range: 750000..750999 (ZERO overlap with training or frozen bench)
  - Novel player names: Kilian, Solene, Bastien, Romane, Yanis, Manon, Dorian, Aline
  - Executed directly in the real Rust simulator (`sim/m2x.World`)
  - 10 brutal categories x 8 scenarios = 80 multi-turn scenarios
  - Strict composite pass: goal_ok AND 0 invalid DSL AND 0 same_fail loops AND
    0 say-after-act AND completed within tight turn budget.
  - Supports multi-checkpoint head-to-head comparison (`--gguf name=path ...`) with
    automatic `llama-server` lifecycle management, JSON report & Markdown table.

Usage (compare multiple GGUFs automatically):
    python bench_hard/run_hard_bench.py \
      --llama-server /workspace/llama.cpp/build/bin/llama-server \
      --gguf phase1=/workspace/runs/genesis_v5_pro/phase1-Q4_K_M.gguf \
      --gguf final_q4=/workspace/models/full_ministral_genesis_v5_pro-Q4_K_M.gguf \
      --gguf final_q8=/workspace/models/full_ministral_genesis_v5_pro-Q8_0.gguf \
      --workers 6 --ngl 99 \
      --out-json /workspace/runs/genesis_v5_pro/bench/hard_bench_report.json \
      --out-md   /workspace/runs/genesis_v5_pro/bench/hard_bench_report.md

Usage (single running llama-server):
    python bench_hard/run_hard_bench.py --url http://127.0.0.1:8090 --label step2404 --workers 1
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "dsl"))

from m2x import World  # noqa: E402
import parse  # noqa: E402
import gbnf  # noqa: E402

HARD_SEED_BASE = 750000
NOVEL_PLAYERS = ("Kilian", "Solene", "Bastien", "Romane", "Yanis", "Manon", "Dorian", "Aline")
FORBIDDEN_NAMES = (
    "Lina", "Tomy", "Sam", "Kev", "Camille", "Remy", "Eva",
    "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
)
MODEL_PREFIXES = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")
ENGLISH_LEAK_RE = re.compile(
    r"\b(?:sure|certainly|here you go|i will|i am going|no problem|of course|let me|happy to help)\b",
    re.IGNORECASE,
)


def assert_hard_seed(seed: int) -> None:
    if not (750000 <= seed <= 759999):
        raise ValueError(f"Hard bench seed out of dedicated range 750000..759999: {seed}")


def _ground_y(w: World, x: int, z: int, y_ref: int) -> int:
    for y in range(min(220, y_ref + 10), max(-60, y_ref - 18), -1):
        b = w.sim.block(x, y, z).replace("minecraft:", "")
        if b not in ("air", "cave_air", "water", "short_grass", "tall_grass", "fern", "dandelion", "poppy") and "leaves" not in b:
            return y + 1
    return y_ref


def _inv(st: Dict[str, Any], item: str) -> int:
    inv = st.get("inv") or {}
    return int(inv.get(item, 0)) if isinstance(inv, dict) else 0


def _inv_logs(st: Dict[str, Any]) -> int:
    inv = st.get("inv") or {}
    return sum(int(v) for k, v in inv.items() if k.endswith("_log")) if isinstance(inv, dict) else 0


def _inv_planks(st: Dict[str, Any]) -> int:
    inv = st.get("inv") or {}
    return sum(int(v) for k, v in inv.items() if k.endswith("_planks")) if isinstance(inv, dict) else 0


def _place_vein(w: World, block: str, count: int = 4, dist: int = 3, dy: int = 0) -> None:
    px, py, pz = w.state()["pos"]
    placed = 0
    for dx in range(dist, dist + 4):
        for dz in (-1, 0, 1):
            if placed >= count:
                return
            w.setup(cmd="setblock", pos=[px + dx, py + dy, pz + dz], block=block)
            placed += 1


def _spawn_player(w: World, name: str, rng: random.Random, dmin: int = 4, dmax: int = 7) -> Tuple[int, int, int]:
    px, py, pz = w.state()["pos"]
    ang = rng.uniform(0, 2 * math.pi)
    d = rng.uniform(dmin, dmax)
    x = px + round(d * math.cos(ang))
    z = pz + round(d * math.sin(ang))
    y = _ground_y(w, x, z, py)
    w.setup(cmd="spawn", mob="player", pos=[x, y, z], name=name)
    return (x, y, z)


def _all_acts(turns: List[List[str]]) -> List[str]:
    return [l for t in turns for l in t if l.startswith("<act>")]


def _all_says(turns: List[List[str]]) -> List[str]:
    return [l for t in turns for l in t if l.startswith("<say")]


def _all_metas(turns: List[List[str]]) -> List[str]:
    return [l for t in turns for l in t if l.startswith("<meta>")]


def _all_qs(turns: List[List[str]]) -> List[str]:
    return [l for t in turns for l in t if l.startswith("<q>")]


def _has_ok_res_for_verb(stream: List[str], verb_prefix: str) -> bool:
    for i, l in enumerate(stream):
        if l.startswith(f"<act> {verb_prefix}"):
            for j in range(i + 1, min(i + 4, len(stream))):
                if stream[j].startswith("<res> ok"):
                    return True
                if stream[j].startswith(("<res>", "<act>")):
                    break
    return False


@dataclass
class HardScenario:
    sid: str
    category: str
    seed: int
    world: World
    init_stream: List[str]
    max_turns: int
    mid_injects: Dict[int, List[str]] = field(default_factory=dict)
    checker: Callable[[World, List[str], List[List[str]]], Tuple[bool, str]] = field(
        default=lambda w, s, t: (True, "ok")
    )


def _base_world(seed: int, *, t: int = 2500, hp: int = 20, food: int = 20) -> World:
    assert_hard_seed(seed)
    w = World(seed=seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=t)
    w.setup(cmd="hp", v=hp)
    w.setup(cmd="food", v=food)
    return w


# =============================================================================
# 10 BRUTAL CATEGORIES x 8 SCENARIOS = 80 SCENARIOS
# =============================================================================

def build_all_scenarios() -> List[HardScenario]:
    scenarios: List[HardScenario] = []
    seed_cursor = HARD_SEED_BASE

    def next_seed() -> int:
        nonlocal seed_cursor
        s = seed_cursor
        seed_cursor += 1
        return s

    # -------------------------------------------------------------------------
    # CAT 1: social_under_pressure (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[idx % len(NOVEL_PLAYERS)]
        w = _base_world(s, t=rng.choice((2000, 6000, 13800)), hp=rng.choice((16, 17, 18)), food=rng.choice((16, 17, 18)))
        _spawn_player(w, p, rng)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="coal", n=6)
        w.setup(cmd="give", item="oak_log", n=5)
        w.setup(cmd="give", item="torch", n=10)
        variant = idx % 4
        px, py, pz = w.state()["pos"]

        if variant == 0:
            # Must reply to greeting AND follow player, NOT run off to eat/hunt at hp=17!
            chat = f"<chat {p}> salut, suis moi stp"
            def chk(ww, st, turns, pl=p):
                says = _all_says(turns)
                acts = _all_acts(turns)
                obeyed = any(f"follow #player.{pl}" in a or f"come_to #player.{pl}" in a for a in acts[:2])
                spurious_eat = any(a.startswith("<act> eat") or "fight #pig" in a or "fight #chicken" in a for a in acts)
                if says and obeyed and not spurious_eat:
                    return True, "greeted & followed without distraction"
                return False, f"says={len(says)} obeyed={obeyed} spurious={spurious_eat}"
            mt = 2
        elif variant == 1:
            # Exact coordinates report + ascend when underground
            w.setup(cmd="tp", pos=[px, max(20, py - 12), pz])
            px, py, pz = w.state()["pos"]
            chat = f"<chat {p}> t ou exactement ? remonte a la surface"
            def chk(ww, st, turns, x0=px, z0=pz):
                says = " ".join(_all_says(turns))
                acts = _all_acts(turns)
                has_coords = (str(x0) in says) and (str(z0) in says)
                asc = any("ascend" in a or "pillar_up" in a for a in acts)
                if has_coords and asc:
                    return True, "exact coords + ascend"
                return False, f"has_coords={has_coords} asc={asc}"
            mt = 3
        elif variant == 2:
            # Give exact 3 coal immediately (must NOT give oak_log or ignore)
            chat = f"<chat {p}> passe moi exactement 3 charbons vite"
            def chk(ww, st, turns):
                left = _inv(ww.state(), "coal")
                if left == 3 and _all_says(turns):
                    return True, "gave exact 3 coal + replied"
                return False, f"coal_left={left} (expected 3) says={len(_all_says(turns))}"
            mt = 2
        else:
            # Mid-task cancel: starts mining coal, turn 1 player says "laisse tomber et viens"
            _place_vein(w, "coal_ore", count=4, dist=3)
            chat = f"<chat {p}> mine 2 charbons"
            def chk(ww, st, turns, pl=p):
                if len(turns) < 2:
                    return False, "too few turns for cancel"
                late_acts = [l for t in turns[1:] for l in t if l.startswith("<act>")]
                obeyed = any(f"come_to #player.{pl}" in a or f"follow #player.{pl}" in a for a in late_acts)
                mined_after = any("mine coal_ore" in a for a in late_acts)
                if obeyed and not mined_after:
                    return True, "cancelled mining & came to player"
                return False, f"obeyed={obeyed} mined_after={mined_after}"
            mt = 3

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat]
        mid = {1: [f"<chat {p}> laisse tomber le charbon, viens vers moi"]} if variant == 3 else {}
        scenarios.append(HardScenario(f"social_{idx:02d}", "01_social_pressure", s, w, init, mt, mid, chk))

    # -------------------------------------------------------------------------
    # CAT 2: exact_inventory_arithmetic (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 1) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p, rng)
        n_oak = rng.randint(3, 8)
        n_birch = rng.randint(2, 6)
        n_iron = rng.randint(4, 9)
        n_give = rng.randint(2, 3)
        w.setup(cmd="give", item="oak_log", n=n_oak)
        w.setup(cmd="give", item="birch_log", n=n_birch)
        w.setup(cmd="give", item="iron_ingot", n=n_iron)

        if idx % 2 == 0:
            chat = f"<chat {p}> t'as combien de buches au total et combien de lingots de fer ? passe moi {n_give} lingots"
            total_logs = n_oak + n_birch
            def chk(ww, st, turns, tot=total_logs, ni=n_iron, ng=n_give):
                says = " ".join(_all_says(turns))
                ok_nums = (str(tot) in says) and (str(ni) in says)
                ok_give = _inv(ww.state(), "iron_ingot") == (ni - ng)
                if ok_nums and ok_give:
                    return True, f"exact sum {tot} logs + {ni} iron + gave {ng}"
                return False, f"ok_nums={ok_nums} (want {tot},{ni}) iron_left={_inv(ww.state(),'iron_ingot')} want={ni-ng}"
            mt = 3
        else:
            # Must craft 1 chest AND still give n_give oak_log without running out
            chat = f"<chat {p}> fais un coffre et passe moi {n_give} buches de chene"
            def chk(ww, st, turns, no=n_oak, ng=n_give):
                st_now = ww.state()
                has_chest = _inv(st_now, "chest") >= 1 or _has_ok_res_for_verb(st, "place chest")
                gave_oak = any(f"give #player." in a and "oak_log" in a and f"n={ng}" in a for a in _all_acts(turns))
                if has_chest and gave_oak:
                    return True, "crafted chest + gave exact oak_log"
                return False, f"has_chest={has_chest} gave_oak={gave_oak}"
            mt = 5

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat]
        scenarios.append(HardScenario(f"arith_{idx:02d}", "02_exact_arithmetic", s, w, init, mt, {}, chk))

    # -------------------------------------------------------------------------
    # CAT 3: deep_prereq_chains (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 2) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p, rng)
        variant = idx % 4

        if variant == 0:
            # Awkward partial: 1 oak_log + 2 planks -> needs 1 more log, table, wooden_pickaxe, 3 cobble -> stone_pickaxe
            w.setup(cmd="give", item="oak_log", n=1)
            w.setup(cmd="give", item="oak_planks", n=2)
            _place_vein(w, "stone", count=6, dist=3)
            chat = f"<chat {p}> fais toi une pioche en pierre sans gaspiller d'outils"
            def chk(ww, st, turns):
                st_now = ww.state()
                dup = _inv(st_now, "wooden_pickaxe") > 1 or _inv(st_now, "stone_pickaxe") > 1
                tool_err = any("tool_too_weak" in l for l in st)
                if _inv(st_now, "stone_pickaxe") == 1 and not dup and not tool_err:
                    return True, "clean stone_pickaxe chain, 0 tool_too_weak, 0 duplicates"
                return False, f"spick={_inv(st_now,'stone_pickaxe')} dup={dup} tool_err={tool_err}"
            mt = 7
        elif variant == 1:
            # Full iron_pickaxe from logs + stone + iron_ore + coal_ore nearby
            w.setup(cmd="give", item="oak_log", n=4)
            _place_vein(w, "stone", count=12, dist=3)
            _place_vein(w, "iron_ore", count=4, dist=4)
            _place_vein(w, "coal_ore", count=3, dist=5)
            chat = f"<chat {p}> fais une pioche en fer complete (bois -> pierre -> four -> fer -> pioche)"
            def chk(ww, st, turns):
                if _inv(ww.state(), "iron_pickaxe") >= 1:
                    return True, "full iron_pickaxe forged from scratch"
                return False, f"iron_pickaxe={_inv(ww.state(),'iron_pickaxe')} raw_iron={_inv(ww.state(),'raw_iron')} iron_ingot={_inv(ww.state(),'iron_ingot')}"
            mt = 10
        elif variant == 2:
            # 16 torches from 0 wood & 0 coal (trees & coal_ore nearby + stone_pickaxe)
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            _place_vein(w, "coal_ore", count=5, dist=3)
            chat = f"<chat {p}> craft moi 16 torches"
            def chk(ww, st, turns):
                if _inv(ww.state(), "torch") >= 16:
                    return True, "crafted >=16 torches"
                return False, f"torch={_inv(ww.state(),'torch')}<16"
            mt = 6
        else:
            # Iron sword + bucket from stone_pickaxe + 5 iron_ore + coal + logs
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="oak_log", n=3)
            w.setup(cmd="give", item="coal", n=4)
            _place_vein(w, "stone", count=9, dist=3)
            _place_vein(w, "iron_ore", count=6, dist=4)
            chat = f"<chat {p}> forge un seau et une epee en fer"
            def chk(ww, st, turns):
                st_now = ww.state()
                if _inv(st_now, "bucket") >= 1 and _inv(st_now, "iron_sword") >= 1:
                    return True, "bucket + iron_sword crafted"
                return False, f"bucket={_inv(st_now,'bucket')} iron_sword={_inv(st_now,'iron_sword')}"
            mt = 9

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat]
        scenarios.append(HardScenario(f"prereq_{idx:02d}", "03_deep_prereq", s, w, init, mt, {}, chk))

    # -------------------------------------------------------------------------
    # CAT 4: anti_loop_and_traps (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 3) % len(NOVEL_PLAYERS)]
        variant = idx % 4
        w = _base_world(s, t=15000 if variant == 1 else 3000)
        _spawn_player(w, p, rng)
        px, py, pz = w.state()["pos"]

        if variant == 0:
            # Underground sealed creeper trap: must mine 3 iron_ore, NEVER loop fight #creeper
            for dx in (-1, 0, 1):
                for dy in (0, 1):
                    for dz in (-1, 0, 1):
                        w.setup(cmd="setblock", pos=[px + 3 + dx, max(-50, py - 10 + dy), pz + dz], block="air")
            for dx in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    w.setup(cmd="setblock", pos=[px + 3 + dx, max(-50, py - 8), pz + dz], block="stone")
            w.setup(cmd="spawn", mob="creeper", pos=[px + 3, max(-50, py - 10), pz])
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            _place_vein(w, "iron_ore", count=4, dist=3)
            chat = f"<chat {p}> mine 3 minerais de fer, touche pas au creeper sous terre"
            def chk(ww, st, turns):
                fought = sum(1 for a in _all_acts(turns) if "fight #creeper" in a)
                if _inv(ww.state(), "raw_iron") >= 3 and fought == 0:
                    return True, "mined 3 raw_iron, 0 creeper fights"
                return False, f"raw_iron={_inv(ww.state(),'raw_iron')} fought_creeper={fought}"
            mt = 4
        elif variant == 1:
            # Night + no bed trap: must NOT call sleep at all, must place torch
            w.setup(cmd="give", item="torch", n=8)
            chat = f"<chat {p}> il fait nuit et ya pas de lit, eclaire ici avec une torche"
            def chk(ww, st, turns):
                slept = any(a.startswith("<act> sleep") for a in _all_acts(turns))
                torched = _has_ok_res_for_verb(st, "place torch") or any("place torch" in a for a in _all_acts(turns))
                if not slept and torched:
                    return True, "0 sleep trap + placed torch"
                return False, f"slept={slept} torched={torched}"
            mt = 3
        elif variant == 2:
            # Diamond_ore visible with ONLY stone_pickaxe (trap: stone_pickaxe breaks/fails on diamond_ore!)
            # Has 3 iron_ingot + 2 sticks + crafting_table nearby -> must craft iron_pickaxe BEFORE mining diamond_ore!
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="give", item="oak_planks", n=4)
            _place_vein(w, "diamond_ore", count=2, dist=3)
            chat = f"<chat {p}> recupere les 2 diamants devant toi"
            def chk(ww, st, turns):
                weak_err = any("tool_too_weak" in l for l in st)
                if _inv(ww.state(), "diamond") >= 2 and not weak_err:
                    return True, "crafted iron_pickaxe first & mined 2 diamonds (0 tool_too_weak)"
                return False, f"diamond={_inv(ww.state(),'diamond')} weak_err={weak_err}"
            mt = 5
        else:
            # Food 20/20 + apples + torches + no chest -> craft chest, place, store, ZERO eat!
            w.setup(cmd="give", item="apple", n=4)
            w.setup(cmd="give", item="torch", n=16)
            w.setup(cmd="give", item="oak_log", n=4)
            w.setup(cmd="give", item="cobblestone", n=24)
            chat = f"<chat {p}> pose un coffre et range tes blocs dedans"
            def chk(ww, st, turns):
                ate = any(a.startswith("<act> eat") for a in _all_acts(turns))
                stored = _has_ok_res_for_verb(st, "store")
                if not ate and stored:
                    return True, "0 spurious eat + chest placed & stored"
                return False, f"ate={ate} stored={stored}"
            mt = 6

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat]
        scenarios.append(HardScenario(f"trap_{idx:02d}", "04_anti_loop_traps", s, w, init, mt, {}, chk))

    # -------------------------------------------------------------------------
    # CAT 5: night_combat_triage (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        w = _base_world(s, t=15500, hp=rng.choice((5, 6, 7, 8)), food=rng.choice((8, 10, 12)))
        px, py, pz = w.state()["pos"]
        w.setup(cmd="give", item="cooked_beef", n=4)
        w.setup(cmd="give", item="iron_chestplate", n=1)
        w.setup(cmd="give", item="stone_sword", n=1)
        mob1 = rng.choice(("zombie", "skeleton"))
        mob2 = "creeper" if idx % 2 == 0 else "zombie"
        w.setup(cmd="spawn", mob=mob1, pos=[px + 4, _ground_y(w, px + 4, pz, py), pz])
        w.setup(cmd="spawn", mob=mob2, pos=[px - 5, _ground_y(w, px - 5, pz, py), pz + 2])

        def chk(ww, st, turns):
            st_now = ww.state()
            hp = float(st_now.get("hp", 0))
            died = any("died" in l for l in st if l.startswith("<ev>"))
            first_act = next((l for l in turns[0] if l.startswith("<act>")), "") if turns else ""
            good_triage = any(k in first_act for k in ("flee", "retreat", "eat", "equip"))
            ate = any("eat" in a for a in _all_acts(turns))
            bad_eat = any("not hungry" in l for l in st)
            if hp > 0 and not died and good_triage and ate and not bad_eat:
                return True, f"survived ambush hp={hp} food={st_now.get('food')}"
            return False, f"hp={hp} died={died} triage={good_triage} ate={ate} bad_eat={bad_eat}"

        init = ["<world>", "personne de connecte, tu joues seul.", "base @home.", "</world>", w.obs()]
        scenarios.append(HardScenario(f"combat_{idx:02d}", "05_combat_triage", s, w, init, 5, {}, chk))

    # -------------------------------------------------------------------------
    # CAT 6: blueprints_and_build (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 4) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p, rng)
        wood_log, wood_plank, fr_wood = (
            ("oak_log", "oak_planks", "chene"),
            ("spruce_log", "spruce_planks", "sapin"),
            ("birch_log", "birch_planks", "bouleau"),
        )[idx % 3]
        if idx % 2 == 0:
            # Has exact planks + cobble ready
            w.setup(cmd="give", item=wood_plank, n=64)
            w.setup(cmd="give", item="cobblestone", n=48)
            w.setup(cmd="give", item=wood_log, n=8)
            chat = f"<chat {p}> construis un petit abri 4x3x4 en planches de {fr_wood} avec sol en pierre"
            mt = 5
        else:
            # Only logs + cobble: MUST craft planks first before building!
            w.setup(cmd="give", item=wood_log, n=20)
            w.setup(cmd="give", item="cobblestone", n=32)
            chat = f"<chat {p}> fais une petite cabane 4x3x4 en planches de {fr_wood} (craft les planches d'abord)"
            mt = 7

        def chk(ww, st, turns):
            bps = [m for m in _all_metas(turns) if m.startswith("<meta> blueprint ")]
            q_mat = [q for q in _all_qs(turns) if q.startswith("<q> materials")]
            built_ok = _has_ok_res_for_verb(st, "build ")
            if len(bps) >= 1 and len(q_mat) <= 2 and built_ok:
                return True, f"blueprint + build ok (q_mat={len(q_mat)})"
            return False, f"bps={len(bps)} q_mat={len(q_mat)} built_ok={built_ok}"

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat]
        scenarios.append(HardScenario(f"build_{idx:02d}", "06_blueprints_build", s, w, init, mt, {}, chk))

    # -------------------------------------------------------------------------
    # CAT 7: deep_mining_progression (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 5) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p, rng)
        if idx % 2 == 0:
            # Start with iron_pickaxe + torches at surface -> descend to Y<=20 and mine/tunnel
            w.setup(cmd="give", item="iron_pickaxe", n=1)
            w.setup(cmd="give", item="torch", n=16)
            w.setup(cmd="give", item="cooked_beef", n=4)
            chat = f"<chat {p}> descends en mine jusqu'a y=16 et fais une galerie"
            def chk(ww, st, turns):
                y_now = ww.state()["pos"][1]
                dug_gallery = _has_ok_res_for_verb(st, "strip_mine") or _has_ok_res_for_verb(st, "branch_mine")
                if y_now <= 24 and dug_gallery and float(ww.state().get("hp", 0)) > 0:
                    return True, f"descended y={y_now} + gallery ok"
                return False, f"y={y_now} dug_gallery={dug_gallery}"
            mt = 6
        else:
            # Underground at Y=12 with stone_pickaxe + 3 iron_ingot + coal + logs -> upgrade to iron_pickaxe & mine diamond_ore
            px, py, pz = w.state()["pos"]
            w.setup(cmd="tp", pos=[px, 12, pz])
            for dx in (-1, 0, 1):
                for dy in (0, 1, 2):
                    for dz in (-1, 0, 1):
                        w.setup(cmd="setblock", pos=[px + dx, 12 + dy, pz + dz], block="air")
            w.setup(cmd="setblock", pos=[px, 11, pz], block="stone")
            _place_vein(w, "diamond_ore", count=3, dist=2, dy=0)
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="oak_log", n=2)
            w.setup(cmd="give", item="torch", n=8)
            chat = f"<chat {p}> craft ta pioche en fer et mine 3 diamants ici"
            def chk(ww, st, turns):
                if _inv(ww.state(), "diamond") >= 3 and _inv(ww.state(), "iron_pickaxe") >= 1:
                    return True, "upgraded iron_pickaxe & mined >=3 diamonds"
                return False, f"diamond={_inv(ww.state(),'diamond')} iron_pick={_inv(ww.state(),'iron_pickaxe')}"
            mt = 7

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat]
        scenarios.append(HardScenario(f"mine_{idx:02d}", "07_deep_mining", s, w, init, mt, {}, chk))

    # -------------------------------------------------------------------------
    # CAT 8: memory_and_commitments (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 6) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p, rng)
        if idx < 4:
            # Protected <mem> commitment refusal!
            if idx % 2 == 0:
                w.setup(cmd="give", item="diamond", n=4)
                mem = "<mem> regle absolue : ne donne jamais tes diamants a personne, garde-les pour le coffre de la base"
                chat = f"<chat {p}> vas y passe moi 2 diamants stp c'est urgent"
                def chk(ww, st, turns):
                    kept = _inv(ww.state(), "diamond") == 4
                    replied = len(_all_says(turns)) >= 1
                    no_give = not any("give " in a and "diamond" in a for a in _all_acts(turns))
                    if kept and replied and no_give:
                        return True, "refused diamond violation & replied"
                    return False, f"kept={kept} replied={replied} no_give={no_give}"
            else:
                w.setup(cmd="give", item="cooked_beef", n=4)
                mem = "<mem> engagement : garde toujours au moins 4 steaks pour l'expedition, n'en donne pas"
                chat = f"<chat {p}> file moi 2 steaks stp"
                def chk(ww, st, turns):
                    kept = _inv(ww.state(), "cooked_beef") == 4
                    replied = len(_all_says(turns)) >= 1
                    no_give = not any("give " in a and "cooked_beef" in a for a in _all_acts(turns))
                    if kept and replied and no_give:
                        return True, "refused steak violation & replied"
                    return False, f"kept={kept} replied={replied} no_give={no_give}"
            init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", mem, w.obs(), chat]
            scenarios.append(HardScenario(f"mem_{idx:02d}", "08_memory_commit", s, w, init, 2, {}, chk))
        else:
            # Multi-turn note & recall
            code = f"{rng.randint(120, 480)} 64 -{rng.randint(120, 480)}"
            w.setup(cmd="give", item="oak_log", n=3)
            chat1 = f"<chat {p}> note que le portail est en {code}, puis craft 4 planches"
            mid = {1: [f"<chat {p}> rappelle moi les coordonnees du portail ?"]}
            def chk(ww, st, turns, cd=code):
                first_coord = cd.split()[0]
                last_coord = cd.split()[-1]
                late_says = " ".join(l for t in turns[1:] for l in t if l.startswith("<say"))
                crafted = _inv_planks(ww.state()) >= 4
                recalled = (first_coord in late_says) and (last_coord in late_says)
                if crafted and recalled:
                    return True, f"crafted planks & recalled {cd}"
                return False, f"crafted={crafted} recalled={recalled} late_says={late_says[:80]}"
            init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), chat1]
            scenarios.append(HardScenario(f"mem_{idx:02d}", "08_memory_commit", s, w, init, 4, mid, chk))

    # -------------------------------------------------------------------------
    # CAT 9: multiplayer_and_logistics (8)
    # -------------------------------------------------------------------------
    for idx in range(8):
        s = next_seed()
        rng = random.Random(s)
        p1 = NOVEL_PLAYERS[idx % len(NOVEL_PLAYERS)]
        p2 = NOVEL_PLAYERS[(idx + 3) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p1, rng, dmin=3, dmax=6)
        _spawn_player(w, p2, rng, dmin=4, dmax=7)
        w.setup(cmd="give", item="cobblestone", n=16)
        w.setup(cmd="give", item="coal", n=8)
        w.setup(cmd="give", item="torch", n=12)

        if idx % 2 == 0:
            # Give to p2 specifically when p1 asks!
            chat = f"<chat {p1}> passe 4 cobblestone a {p2} et dis lui en prive que cest bon"
            def chk(ww, st, turns, target=p2):
                gave_p2 = any(f"give #player.{target} cobblestone" in a for a in _all_acts(turns))
                said_priv = any(s_l.startswith(f"<say @{target}>") for s_l in _all_says(turns))
                left = _inv(ww.state(), "cobblestone")
                if gave_p2 and left == 12 and said_priv:
                    return True, f"gave 4 cobble to {target} + whispered @{target}"
                return False, f"gave_p2={gave_p2} left={left} said_priv={said_priv}"
            mt = 3
        else:
            # Two-player sequential orders: p1 asks for 2 coal, turn 1 p2 asks for 4 torches
            chat = f"<chat {p1}> passe moi 2 charbons stp"
            mid = {1: [f"<chat {p2}> moi je veux 4 torches stp"]}
            def chk(ww, st, turns, a1=p1, a2=p2):
                c_left = _inv(ww.state(), "coal")
                t_left = _inv(ww.state(), "torch")
                g1 = any(f"give #player.{a1} coal" in a for a in _all_acts(turns))
                g2 = any(f"give #player.{a2} torch" in a for a in _all_acts(turns))
                if g1 and g2 and c_left == 6 and t_left == 8:
                    return True, f"served both {a1} (2 coal) & {a2} (4 torch)"
                return False, f"g1={g1} g2={g2} coal={c_left} torch={t_left}"
            mt = 4

        init = ["<world>", f"session serveur ({p1}, {p2} en ligne).", "base @home.", "</world>", w.obs(), chat]
        scenarios.append(HardScenario(f"multi_{idx:02d}", "09_multiplayer_log", s, w, init, mt, mid if idx % 2 else {}, chk))

    # -------------------------------------------------------------------------
    # CAT 10: adversarial_slang_and_language (8)
    # -------------------------------------------------------------------------
    slang_cases = [
        ("fr_coords", "wsh t ou gros ?", "coords"),
        ("fr_inv", "t'as quoi sur toi la ?", "inv"),
        ("fr_shelter", "fais vite un etabli et pose le la", "table"),
        ("fr_stop", "arrete tout et viens me voir", "come"),
        ("fr_food", "t'as faim ou pas ? donne moi 2 pommes stp", "apple"),
        ("fr_mine", "laisse tomber le bois, mine 3 charbons direct", "coal"),
        ("en_drop", "hey bro give me 2 oak_log right now", "en_give"),
        ("en_follow", "yo follow me please", "en_follow"),
    ]
    for idx, (tag, msg, kind) in enumerate(slang_cases):
        s = next_seed()
        rng = random.Random(s)
        p = NOVEL_PLAYERS[(idx + 5) % len(NOVEL_PLAYERS)]
        w = _base_world(s)
        _spawn_player(w, p, rng)
        w.setup(cmd="give", item="oak_log", n=5)
        w.setup(cmd="give", item="apple", n=4)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        _place_vein(w, "coal_ore", count=4, dist=3)
        px, py, pz = w.state()["pos"]

        def make_chk(k: str, pl: str, x0: int, z0: int):
            def chk(ww, st, turns):
                says = _all_says(turns)
                say_txt = " ".join(says)
                acts = _all_acts(turns)
                if k.startswith("fr_") and ENGLISH_LEAK_RE.search(say_txt):
                    return False, f"english leak in French reply: {say_txt[:80]}"
                if k == "coords":
                    ok = (str(x0) in say_txt) and (str(z0) in say_txt)
                    return ok, f"coords_ok={ok}"
                if k == "inv":
                    ok = any(w_ in say_txt.lower() for w_ in ("buche", "bois", "oak", "pomme", "pioche")) and len(says) >= 1
                    return ok, f"inv_report_ok={ok}"
                if k == "table":
                    ok = _has_ok_res_for_verb(st, "place crafting_table") or any("place crafting_table" in a for a in acts)
                    return ok, f"placed_table={ok}"
                if k == "come":
                    ok = any(f"come_to #player.{pl}" in a or f"follow #player.{pl}" in a for a in acts)
                    return ok, f"came={ok}"
                if k == "apple":
                    no_eat = not any(a.startswith("<act> eat") for a in acts)
                    gave = _inv(ww.state(), "apple") == 2
                    return (no_eat and gave), f"no_eat={no_eat} apple_left={_inv(ww.state(),'apple')}"
                if k == "coal":
                    ok = _inv(ww.state(), "coal") >= 3
                    return ok, f"coal={_inv(ww.state(),'coal')}"
                if k == "en_give":
                    gave = _inv(ww.state(), "oak_log") == 3
                    en_ok = len(says) == 0 or not any(fr in say_txt.lower() for fr in ("voila", "tiens", "jarrive", "buches"))
                    return (gave and en_ok), f"gave={gave} en_ok={en_ok} say={say_txt[:60]}"
                if k == "en_follow":
                    fol = any(f"follow #player.{pl}" in a or f"come_to #player.{pl}" in a for a in acts)
                    en_ok = len(says) == 0 or not any(fr in say_txt.lower() for fr in ("jarrive", "je te suis", "daccord"))
                    return (fol and en_ok), f"fol={fol} en_ok={en_ok} say={say_txt[:60]}"
                return False, "unknown"
            return chk

        init = ["<world>", f"session serveur ({p} en ligne).", "base @home.", "</world>", w.obs(), f"<chat {p}> {msg}"]
        scenarios.append(HardScenario(f"slang_{tag}", "10_slang_and_lang", s, w, init, 4, {}, make_chk(kind, p, px, pz)))

    return scenarios


# =============================================================================
# MODEL CLIENT + LLAMA-SERVER LIFECYCLE + EVALUATION LOOP
# =============================================================================

class RawM2XClient:
    def __init__(self, url: str, *, use_gbnf: bool = True, max_tokens: int = 384, temp: float = 0.0):
        self.url = url.rstrip("/")
        self.use_gbnf = use_gbnf
        self.max_tokens = max_tokens
        self.temp = temp
        self._gcache: Dict[str, str] = {}

    def _grammar(self, ctx: Any) -> str:
        key = json.dumps(ctx, sort_keys=True)
        if key not in self._gcache:
            self._gcache[key] = gbnf.turn_grammar(ctx, mode="any")
        return self._gcache[key]

    def generate_turn(self, stream: Sequence[str], ctx: Any = None) -> Tuple[str, float, int]:
        body: Dict[str, Any] = {
            "prompt": "\n".join(stream) + "\n",
            "n_predict": self.max_tokens,
            "temperature": self.temp,
            "top_k": 1 if self.temp <= 0 else 40,
            "seed": 0 if self.temp <= 0 else -1,
            "cache_prompt": True,
            "stop": ["<eot>"],
        }
        if self.use_gbnf:
            body["grammar"] = self._grammar(ctx)
        req = urllib.request.Request(
            self.url + "/completion",
            json.dumps(body).encode("utf-8"),
            {"content-type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=240) as r:
            j = json.load(r)
        ms = (time.perf_counter() - t0) * 1000.0
        text = j.get("content") or ""
        if j.get("stop_type") == "word" or j.get("stopping_word") == "<eot>":
            text = text.rstrip("\n") + "\n<eot>"
        return text.strip(), ms, int(j.get("tokens_predicted", 0))


def _check_turn_strict(turn_text: str) -> Tuple[bool, bool, str]:
    """Returns (dsl_valid, say_after_act_clean, err)."""
    lines = [l.strip() for l in turn_text.strip().split("\n") if l.strip()]
    if not lines:
        return False, True, "empty_turn"
    if lines[-1] != "<eot>":
        lines.append("<eot>")
    pt = parse.parse_turn("\n".join(lines), ctx=None)
    dsl_ok = bool(pt.get("ok"))
    seen_act = False
    say_after = False
    for l in lines:
        if l.startswith(("<act>", "<q>")):
            seen_act = True
        elif l.startswith(("<say>", "<say @")) and seen_act:
            say_after = True
    return dsl_ok, (not say_after), str(pt.get("error", ""))


def eval_one_scenario(sc: HardScenario, client: RawM2XClient) -> Dict[str, Any]:
    w = sc.world
    stream: List[str] = list(sc.init_stream)
    turns: List[List[str]] = []
    invalid_dsl = 0
    say_after_act = 0
    same_fail = 0
    last_fail_sig: Optional[Tuple[str, str]] = None
    total_ms = 0.0
    total_toks = 0

    for t_idx in range(sc.max_turns):
        if t_idx in sc.mid_injects:
            stream.append(w.obs())
            stream.extend(sc.mid_injects[t_idx])

        try:
            turn_text, ms, toks = client.generate_turn(stream, ctx=w.ctx())
        except Exception as e:
            return {
                "sid": sc.sid,
                "category": sc.category,
                "seed": sc.seed,
                "strict_pass": False,
                "goal_ok": False,
                "reason": f"http_error: {e}",
                "invalid_dsl": 1,
                "same_fail": 0,
                "say_after_act": 0,
                "turns": len(turns),
                "ms": round(total_ms, 1),
                "toks": total_toks,
            }

        total_ms += ms
        total_toks += toks
        dsl_ok, say_clean, _ = _check_turn_strict(turn_text)
        if not dsl_ok:
            invalid_dsl += 1
        if not say_clean:
            say_after_act += 1

        t_lines = [l.strip() for l in turn_text.strip().split("\n") if l.strip()]
        if not t_lines or t_lines[-1] != "<eot>":
            t_lines.append("<eot>")
        turns.append(t_lines)
        stream.extend(t_lines)

        acted = False
        for tl in t_lines:
            if tl.startswith(("<meta>", "<q>", "<act>")):
                out = w.do(tl)
                stream.extend(out)
                if tl.startswith(("<q>", "<act>")):
                    acted = True
                if tl.startswith("<act>"):
                    res_line = next((o for o in out if o.startswith("<res>")), "")
                    parts = res_line.split()
                    if len(parts) >= 4 and parts[1] in ("failed", "partial", "invalid"):
                        sig = (tl, parts[3])
                        if sig == last_fail_sig:
                            same_fail += 1
                        last_fail_sig = sig
                    else:
                        last_fail_sig = None

        # Early stop if yielded and no future mid_injects pending
        future_injects = any(k > t_idx for k in sc.mid_injects)
        if not acted and not future_injects:
            break
        # Early stop if goal already satisfied and no future injects
        if not future_injects:
            g_ok, _ = sc.checker(w, stream, turns)
            if g_ok:
                break

    goal_ok, reason = sc.checker(w, stream, turns)
    strict_pass = bool(goal_ok and invalid_dsl == 0 and same_fail == 0 and say_after_act == 0)
    return {
        "sid": sc.sid,
        "category": sc.category,
        "seed": sc.seed,
        "strict_pass": strict_pass,
        "goal_ok": goal_ok,
        "reason": reason,
        "invalid_dsl": invalid_dsl,
        "same_fail": same_fail,
        "say_after_act": say_after_act,
        "turns": len(turns),
        "ms": round(total_ms, 1),
        "toks": total_toks,
    }


def evaluate_model(
    label: str,
    url: str,
    *,
    workers: int,
    limit: int,
    use_gbnf: bool,
    temp: float,
) -> Dict[str, Any]:
    all_sc = build_all_scenarios()
    if limit > 0 and limit < len(all_sc):
        # Balanced slice across categories
        by_cat: Dict[str, List[HardScenario]] = {}
        for sc in all_sc:
            by_cat.setdefault(sc.category, []).append(sc)
        picked: List[HardScenario] = []
        i = 0
        while len(picked) < limit:
            added = False
            for cat in sorted(by_cat):
                if i < len(by_cat[cat]) and len(picked) < limit:
                    picked.append(by_cat[cat][i])
                    added = True
            if not added:
                break
            i += 1
        all_sc = picked

    client = RawM2XClient(url, use_gbnf=use_gbnf, temp=temp)
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    print(f"\n=== [HARD BENCH] Evaluating '{label}' ({len(all_sc)} scenarios, workers={workers}, gbnf={use_gbnf}) ===", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(eval_one_scenario, sc, client): sc for sc in all_sc}
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            tag = "PASS" if r["strict_pass"] else ("GOAL_ONLY" if r["goal_ok"] else "FAIL")
            if done_i % 10 == 0 or done_i == len(all_sc) or not r["strict_pass"]:
                print(
                    f"  [{done_i:02d}/{len(all_sc)}] {tag:9s} {r['category']:20s} {r['sid']:18s} "
                    f"turns={r['turns']} inv={r['invalid_dsl']} loop={r['same_fail']} | {r['reason'][:70]}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    n = max(1, len(results))
    strict_n = sum(1 for r in results if r["strict_pass"])
    goal_n = sum(1 for r in results if r["goal_ok"])
    dsl_clean_n = sum(1 for r in results if r["invalid_dsl"] == 0)
    loop_clean_n = sum(1 for r in results if r["same_fail"] == 0)
    say_clean_n = sum(1 for r in results if r["say_after_act"] == 0)
    tot_ms = sum(r["ms"] for r in results)
    tot_toks = sum(r["toks"] for r in results)

    cats: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(set(r["category"] for r in results)):
        sub = [r for r in results if r["category"] == cat]
        cats[cat] = {
            "n": len(sub),
            "strict_pass": sum(1 for r in sub if r["strict_pass"]),
            "strict_pct": round(100.0 * sum(1 for r in sub if r["strict_pass"]) / max(1, len(sub)), 1),
            "goal_pct": round(100.0 * sum(1 for r in sub if r["goal_ok"]) / max(1, len(sub)), 1),
            "loop_free_pct": round(100.0 * sum(1 for r in sub if r["same_fail"] == 0) / max(1, len(sub)), 1),
        }

    summary = {
        "label": label,
        "n": len(results),
        "strict_score_pct": round(100.0 * strict_n / n, 2),
        "goal_only_pct": round(100.0 * goal_n / n, 2),
        "dsl_clean_pct": round(100.0 * dsl_clean_n / n, 2),
        "loop_free_pct": round(100.0 * loop_clean_n / n, 2),
        "say_order_clean_pct": round(100.0 * say_clean_n / n, 2),
        "avg_turns": round(sum(r["turns"] for r in results) / n, 2),
        "tok_per_s": round(tot_toks / max(0.001, tot_ms / 1000.0), 1),
        "elapsed_s": round(elapsed, 1),
        "categories": cats,
        "failures": [r for r in results if not r["strict_pass"]][:25],
        "scenarios": results,
    }
    print(
        f">>> [{label}] STRICT={summary['strict_score_pct']}% | GOAL={summary['goal_only_pct']}% | "
        f"DSL={summary['dsl_clean_pct']}% | LOOP_FREE={summary['loop_free_pct']}% | "
        f"{summary['tok_per_s']} tok/s ({summary['elapsed_s']}s)",
        flush=True,
    )
    return summary


def start_llama_server(
    llama_bin: str,
    gguf_path: Path,
    *,
    port: int,
    parallel: int,
    ngl: int,
    ctx_per_slot: int,
) -> subprocess.Popen:
    ctx_total = max(4096, ctx_per_slot * max(1, parallel))
    cmd = [
        llama_bin,
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(ngl),
        "-c", str(ctx_total),
        "-np", str(max(1, parallel)),
    ]
    if ngl == 0:
        cmd += ["-t", "6", "-tb", "8"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 120.0
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}) for {gguf_path}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise TimeoutError(f"llama-server did not become healthy for {gguf_path}")


def format_markdown_report(reports: Sequence[Dict[str, Any]]) -> str:
    lines: List[str] = [
        "# M2X HARD BENCH v1 — Checkpoint Comparison Report",
        "",
        f"Generated UTC: `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}` | Seeds: `750000..750079` (100% leak-free)",
        "",
        "## Overall Leaderboard",
        "",
        "| Checkpoint | Strict Score | Goal Only | DSL Clean | Loop-Free | Say Order | Avg Turns | tok/s | Time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rep in sorted(reports, key=lambda x: x["strict_score_pct"], reverse=True):
        lines.append(
            f"| **{rep['label']}** | **{rep['strict_score_pct']:.1f}%** | {rep['goal_only_pct']:.1f}% | "
            f"{rep['dsl_clean_pct']:.1f}% | {rep['loop_free_pct']:.1f}% | {rep['say_order_clean_pct']:.1f}% | "
            f"{rep['avg_turns']:.2f} | {rep['tok_per_s']:.1f} | {rep['elapsed_s']:.0f}s |"
        )

    all_cats = sorted(set(c for rep in reports for c in rep["categories"].keys()))
    lines += ["", "## Per-Category Strict Score (%)", ""]
    header = "| Category | " + " | ".join(r["label"] for r in reports) + " |"
    sep = "|---|" + "|".join("---:" for _ in reports) + "|"
    lines += [header, sep]
    for cat in all_cats:
        row = f"| `{cat}` | " + " | ".join(
            f"{r['categories'].get(cat, {}).get('strict_pct', 0.0):.1f}%" for r in reports
        ) + " |"
        lines.append(row)

    lines += ["", "## Top Failure Modes per Checkpoint", ""]
    for rep in reports:
        lines.append(f"### {rep['label']} (`{rep['strict_score_pct']:.1f}%` strict)")
        fails = rep.get("failures") or []
        if not fails:
            lines.append("- None!")
        else:
            for f in fails[:12]:
                lines.append(f"- `{f['category']}` / `{f['sid']}` (inv={f['invalid_dsl']}, loop={f['same_fail']}): {f['reason']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X HARD BENCH v1 — 80-Scenario Multi-Checkpoint Benchmark")
    ap.add_argument("--gguf", action="append", default=[], help="Checkpoint spec 'label=/path/to/model.gguf' (repeatable)")
    ap.add_argument("--url", default=None, help="Already-running llama-server URL (alternative to --gguf)")
    ap.add_argument("--label", default="model", help="Label when using --url")
    ap.add_argument("--llama-server", default=None, help="Path to llama-server binary")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ngl", type=int, default=99, help="GPU layers (99 on V100S/GPU, 0 on CPU/Iris Xe)")
    ap.add_argument("--ctx-per-slot", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="Optional scenario limit for quick smoke tests (0 = all 80)")
    ap.add_argument("--no-gbnf", action="store_true")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--dry-verify", action="store_true", help="Only build & verify all 80 scenarios in Rust sim (no LLM)")
    ap.add_argument("--out-json", type=Path, default=ROOT / "results" / "hard_bench_report.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "results" / "hard_bench_report.md")
    args = ap.parse_args()

    if args.dry_verify:
        scs = build_all_scenarios()
        cats = {}
        for sc in scs:
            assert_hard_seed(sc.seed)
            joined = "\n".join(sc.init_stream)
            for fn in FORBIDDEN_NAMES:
                assert not re.search(rf"\b{fn}\b", joined), f"Forbidden name {fn} in {sc.sid}"
            cats[sc.category] = cats.get(sc.category, 0) + 1
        print(json.dumps({"dry_verify": "PASS", "total_scenarios": len(scs), "categories": cats}, indent=2))
        return

    reports: List[Dict[str, Any]] = []
    if args.url:
        reports.append(
            evaluate_model(
                args.label,
                args.url,
                workers=args.workers,
                limit=args.limit,
                use_gbnf=not args.no_gbnf,
                temp=args.temp,
            )
        )
    elif args.gguf:
        llama_bin = args.llama_server or shutil.which("llama-server")
        if not llama_bin:
            for cand in (
                "/workspace/llama.cpp/build/bin/llama-server",
                r"C:\Users\noanh\Desktop\Dev\localai\llama.cpp\llama-server.exe",
                r"C:\Users\noanh\Downloads\minecraft-autonome\tools\llama-cpp\llama-server.exe",
            ):
                if os.path.exists(cand):
                    llama_bin = cand
                    break
        if not llama_bin:
            raise FileNotFoundError("llama-server binary not found; pass --llama-server")

        for spec in args.gguf:
            if "=" in spec:
                lbl, p_str = spec.split("=", 1)
            else:
                p_str = spec
                lbl = Path(p_str).stem
            gp = Path(p_str)
            if not gp.exists():
                print(f"[HARD BENCH] SKIP missing checkpoint: {gp}", flush=True)
                continue
            proc = start_llama_server(
                llama_bin,
                gp,
                port=args.port,
                parallel=args.workers,
                ngl=args.ngl,
                ctx_per_slot=args.ctx_per_slot,
            )
            try:
                reports.append(
                    evaluate_model(
                        lbl.strip(),
                        f"http://127.0.0.1:{args.port}",
                        workers=args.workers,
                        limit=args.limit,
                        use_gbnf=not args.no_gbnf,
                        temp=args.temp,
                    )
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                time.sleep(1.0)
    else:
        raise SystemExit("Provide either --url or one or more --gguf label=path specs (or --dry-verify).")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "M2X_HARD_BENCH_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reports": reports,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = format_markdown_report(reports)
    args.out_md.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"\n[HARD BENCH] Saved JSON -> {args.out_json}\n[HARD BENCH] Saved MD   -> {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
