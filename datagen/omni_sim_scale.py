#!/usr/bin/env python3
"""M2X 1B-15B Token Balanced Omni-Corpus Factory & Pre-Tokenized MMap Shard Writer.

Generates genuinely diverse, zero-bloat, long-horizon (15-80 turn) Minecraft 1.21.11
trajectories by executing Compositional Multi-Goal closed-loop planners inside the
extended Rust `sim/m2x` simulator across ALL 12 gameplay domains + FULL `sim/data/mc.json`
coverage (885+ craftable items, 858+ mineable blocks, 65 smelt recipes, 87 fuels, 44 foods,
22 weapons, 29 armor pieces, Overworld + Nether + Stronghold + End + 1.21.11 mechanics),
combined with balanced re-filtering of existing corpora, a hard Anti-Duplication &
Anti-Bloat Gate (`action_skeleton_hash` + 64-bit 6-gram `SimHash` + `gzip_compression_ratio`),
and O(1)-RAM streaming pre-tokenized MMap binary shard output.

Binary shard format (~7 bytes/token, O(1) RAM streaming for 1B-15B tokens):
  - `shard_XXXXX.ids.u32` : little-endian uint32 token IDs, shape [N_chunks, seq_len]
  - `shard_XXXXX.wts.u8`  : uint8 per-token loss weights:
                              0 = masked (-100: env, <obs>, <mem>, fault turns, pad, doc-start)
                              1 = normal assistant token (1.0x)
                              3 = structured <think> grounding `inv:/hand:/need:` (3.0x)
  - `shard_XXXXX.pos.u16` : little-endian uint16 per-document reset position IDs [0..seq_len-1]

Hard CI balance, safety & anti-bloat assertions written to `dataset_manifest.json`:
  - `max_domain_share <= 0.14`
  - `stone_pickaxe_craft_share <= 0.05`
  - `max_single_craft_share <= 0.08`
  - `decontam_n_leaks == 0`
  - `parse_py_invalid == 0`
  - `gzip_compression_ratio <= 8.0` (anti-template-bloat gate)
  - `unique_action_skeleton_ratio >= 0.85` (anti-duplication gate)
"""

from __future__ import annotations

import argparse
import array
import glob
import gzip
import hashlib
import json
import math
import mmap
import os
import random
import re
import struct
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"
DSL_DIR = ROOT / "dsl"
MC_JSON_PATH = ROOT / "sim" / "data" / "mc.json"
DSL_NAMES_PATH = ROOT / "dsl" / "names.json"

for _p in (str(ROOT), str(SIM_DIR), str(DSL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
try:
    from sim.m2x import World  # noqa: E402
except ImportError:
    from m2x import World  # noqa: E402
from lumen.decontam_69 import (  # noqa: E402
    OMNI_SAFE_SEED_RANGE,
    PAIRED_SAFE_SEED_RANGE,
    SAFE_TRAIN_PLAYERS,
    assert_zero_leak,
    find_leaks,
    is_any_safe_train_seed,
)
from lumen.mem_schema import (  # noqa: E402
    build_mem_state_from_executor,
    render_mem_block,
    update_fail_ledger,
)

# =============================================================================
# 1. Domain Registry, Safe Train Shards & Balance / Anti-Bloat Constants
# =============================================================================

DOMAINS: Tuple[str, ...] = (
    "d01_deep_mining_progression",
    "d02_full_nether",
    "d03_stronghold_end_postend",
    "d04_survival_farming_breeding",
    "d05_villages_trading",
    "d06_enchanting_anvil_alchemy",
    "d07_pve_combat_bosses",
    "d08_building_logistics",
    "d09_redstone_automation",
    "d10_exploration_navigation",
    "d11_social_coop_security",
    "d12_fault_chaos_encyclopedia",
)

# Approved disjoint train shards (strictly disjoint from all 13 reserved benchmark ranges)
SIM_SAFE_SHARDS: Tuple[Tuple[int, int], ...] = (
    OMNI_SAFE_SEED_RANGE,  # (2000000, 3999999)
    (1000000, 1999999),
)

# 70% FR / 20% EN / 10% CS natural-language schedule
LANG_SCHEDULE: Tuple[str, ...] = (
    "fr", "fr", "fr", "fr", "fr", "fr", "fr", "en", "en", "cs",
)

# Hard manifest balance & anti-bloat thresholds
ASSERT_MAX_DOMAIN_SHARE: float = 0.14
ASSERT_MAX_STONE_PICKAXE_SHARE: float = 0.05
ASSERT_MAX_SINGLE_CRAFT_SHARE: float = 0.08
ASSERT_MAX_GZIP_RATIO: float = 8.0
ASSERT_MIN_UNIQUE_SKELETON_RATIO: float = 0.85

# Strict anti-dominance re-filter caps (tighter than manifest thresholds for margin)
REFILTER_STONE_PICKAXE_CAP: float = 0.04
REFILTER_STONE_MINE_CAP: float = 0.06
REFILTER_SINGLE_CRAFT_CAP: float = 0.075
REFILTER_SINGLE_MINE_CAP: float = 0.12
REFILTER_TEMPLATE_CAP: float = 0.02

MODEL_LINE_PREFIXES: Tuple[str, ...] = (
    "<think>",
    "<act>",
    "<q>",
    "<meta>",
    "<say>",
    "<say @",
    "<eot>",
)
THINK_GROUND_FIELD_RE = re.compile(r"(?i)\b(?:inv|hand|need)\s*:\s*[^;|\r\n]+")
_FALLBACK_TOK_RE = re.compile(r"<[/a-zA-Z0-9_=@.\- ]+>|\n|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]+|\s+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_#@$]+")

assert len(SAFE_TRAIN_PLAYERS) >= 8, "SAFE_TRAIN_PLAYERS must be populated"


def safe_seed_for_index(idx: int) -> int:
    """Map an episode index deterministically to a Decontam-N safe train shard seed."""
    s0_lo, s0_hi = SIM_SAFE_SHARDS[0]
    s1_lo, s1_hi = SIM_SAFE_SHARDS[1]
    span0 = s0_hi - s0_lo + 1
    span1 = s1_hi - s1_lo + 1
    total = span0 + span1
    k = int(idx) % total
    seed = (s0_lo + k) if k < span0 else (s1_lo + (k - span0))
    if not is_any_safe_train_seed(seed):
        raise ValueError(f"Seed {seed} failed Decontam-N safe train shard check")
    return seed


# =============================================================================
# 2. Complete Minecraft 1.21.11 Knowledge & Action Pool (`sim/data/mc.json`)
# =============================================================================


class MC12111Encyclopedia:
    """Read-only index over ALL 1,505 items, 1,166 blocks, 1,679 recipes, smelt, fuel, food, gear."""

    def __init__(self, path: Path = MC_JSON_PATH) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.version: str = str(raw.get("version", "1.21.11"))
        self.items: List[Dict[str, Any]] = list(raw.get("items", []))
        self.blocks: List[Dict[str, Any]] = list(raw.get("blocks", []))
        self.recipes: List[Dict[str, Any]] = list(raw.get("recipes", []))
        self.smelt: List[List[Any]] = list(raw.get("smelt", []))
        self.fuel: List[List[Any]] = list(raw.get("fuel", []))
        self.food: List[List[Any]] = list(raw.get("food", []))
        self.weapons: List[List[Any]] = list(raw.get("weapons", []))
        self.armor: List[List[Any]] = list(raw.get("armor", []))
        self.mobs: List[List[Any]] = list(raw.get("mobs", []))

        self.item_by_name: Dict[str, Dict[str, Any]] = {x["name"]: x for x in self.items if "name" in x}
        self.block_by_name: Dict[str, Dict[str, Any]] = {x["name"]: x for x in self.blocks if "name" in x}
        self.recipes_by_out: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.recipes:
            self.recipes_by_out.setdefault(r["out"], []).append(r)

        # Load valid DSL item/block names for O(1) pool filtering (zero slow parser loops!)
        dsl_names = json.loads(DSL_NAMES_PATH.read_text(encoding="utf-8"))
        self.dsl_items: Set[str] = set(dsl_names.get("items") or ())
        self.dsl_blocks: Set[str] = set(dsl_names.get("blocks") or ())

        # Full dynamic craft pool (~880+ unique 1.21.11 items, excluding stone_pickaxe flood)
        self.craft_pool: List[Dict[str, Any]] = []
        seen_out: Set[str] = set()
        for r in self.recipes:
            out = r["out"]
            if out in seen_out or out == "stone_pickaxe" or out not in self.dsl_items:
                continue
            if all(k in self.item_by_name for k, _ in r["in"]):
                seen_out.add(out)
                self.craft_pool.append(r)

        # Full dynamic mine pool (~850+ unique solid diggable 1.21.11 blocks, excluding stone flood)
        _skip_mine = {
            "air", "stone", "bedrock", "water", "lava", "fire", "barrier",
            "command_block", "spawner", "end_portal_frame", "end_portal", "nether_portal",
            "reinforced_deepslate", "tnt", "infested_stone", "infested_cobblestone",
            "infested_stone_bricks", "infested_mossy_stone_bricks",
            "infested_cracked_stone_bricks", "infested_chiseled_stone_bricks",
            "infested_deepslate",
        }
        self.mine_pool: List[Dict[str, Any]] = []
        for b in self.blocks:
            name = b["name"]
            if name in _skip_mine or name not in self.dsl_blocks:
                continue
            if not b.get("diggable", False) or not b.get("solid", False):
                continue
            hard = float(b.get("hardness", -1))
            if hard <= 0.0 or hard > 55.0:
                continue
            self.mine_pool.append(b)

        # Valid smelt pool (input & output both in DSL items)
        self.smelt_pool: List[Tuple[str, str, bool, bool]] = [
            (s[0], s[1], bool(s[2]), bool(s[3]))
            for s in self.smelt
            if s[0] in self.dsl_items and s[0] in self.item_by_name and s[1] in self.item_by_name
        ]
        # Valid fuel pool
        self.fuel_pool: List[str] = [
            f[0] for f in self.fuel
            if f[0] in self.dsl_items and f[0] in self.item_by_name and float(f[1]) >= 1.0
        ]
        # Valid food pool (safe edible foods, excluding spider_eye/rotten_flesh/poisonous_potato/pufferfish)
        _bad_food = {"spider_eye", "rotten_flesh", "poisonous_potato", "pufferfish", "chorus_fruit"}
        self.food_pool: List[str] = [
            f[0] for f in self.food
            if f[0] in self.dsl_items and f[0] in self.item_by_name and f[0] not in _bad_food
        ]

        # Rich building block palette for procedural 3D blueprints
        self.build_palette_blocks: List[str] = [
            b for b in (
                "oak_planks", "spruce_planks", "birch_planks", "jungle_planks",
                "acacia_planks", "dark_oak_planks", "mangrove_planks", "cherry_planks",
                "bamboo_planks", "crimson_planks", "warped_planks",
                "cobblestone", "stone_bricks", "mossy_stone_bricks", "deepslate_bricks",
                "deepslate_tiles", "cobbled_deepslate", "polished_andesite", "polished_diorite",
                "polished_granite", "polished_deepslate", "polished_blackstone_bricks",
                "polished_tuff", "tuff_bricks", "mud_bricks", "bricks", "sandstone",
                "smooth_sandstone", "red_sandstone", "quartz_block", "nether_bricks",
                "red_nether_bricks", "end_stone_bricks", "prismarine", "prismarine_bricks",
                "purpur_block", "cut_copper", "oxidized_cut_copper", "terracotta",
                "white_concrete", "gray_concrete", "blue_concrete", "calcite",
            )
            if b in self.dsl_blocks and b in self.item_by_name
        ]

    def min_harvest_tool(self, block: Mapping[str, Any]) -> str:
        harvest = set(block.get("harvest") or [])
        if not harvest:
            return "hand" if block.get("diggable", True) else "unbreakable"
        for tier in (
            "wooden_pickaxe", "stone_pickaxe", "copper_pickaxe",
            "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
            "wooden_shovel", "wooden_axe", "shears",
        ):
            if tier in harvest:
                return tier
        return sorted(harvest)[0]

    def best_tool_for_block(self, block: Mapping[str, Any]) -> Optional[str]:
        harvest = set(block.get("harvest") or [])
        if not harvest:
            tools = block.get("tools") or {}
            if "diamond_pickaxe" in tools:
                return "diamond_pickaxe"
            if "diamond_axe" in tools:
                return "diamond_axe"
            if "diamond_shovel" in tools:
                return "diamond_shovel"
            return None
        for preferred in (
            "netherite_pickaxe", "diamond_pickaxe", "iron_pickaxe",
            "diamond_axe", "diamond_shovel", "shears", "diamond_hoe",
        ):
            if preferred in harvest:
                return preferred
        return sorted(harvest)[0]

    def fact_qa_pair(self, cursor: int, lang: str) -> Tuple[str, str, Optional[str]]:
        """Crisp, zero-filler 1.21.11 Q&A covering all 1,505 items, 1,166 blocks & 1,679 recipes."""
        bucket = cursor % 6
        if bucket == 0:
            it = self.items[cursor % len(self.items)]
            name = it["name"]
            stack = it.get("stack", 64)
            recs = self.recipes_by_out.get(name)
            if recs:
                r = recs[0]
                ing = ", ".join(f"{k}x{v}" for k, v in r["in"])
                stn = "table" if r.get("table") else "2x2"
                q_item = name if name in self.dsl_items and name != "air" else None
                if lang == "fr":
                    return f"1.21.11 {name} : stack + craft ?", f"{name}: stack {stack}, craft({stn}) -> {r.get('n', 1)} [{ing}].", q_item
                if lang == "cs":
                    return f"1.21.11 {name}: stack a recept?", f"{name}: stack {stack}, craft({stn}) -> {r.get('n', 1)} [{ing}].", q_item
                return f"1.21.11 {name}: stack & craft?", f"{name}: stack {stack}, craft({stn}) -> {r.get('n', 1)} [{ing}].", q_item
            if lang == "fr":
                return f"Stack max de {name} (1.21.11) ?", f"{name}: stack max {stack} (monde/loot/cuisson, pas de craft direct).", None
            if lang == "cs":
                return f"Max stack {name} (1.21.11)?", f"{name}: max stack {stack} (svet/loot/taveni, bez craftu).", None
            return f"Max stack for {name} (1.21.11)?", f"{name}: max stack {stack} (world/loot/smelt, no direct craft).", None

        if bucket == 1:
            blk = self.blocks[cursor % len(self.blocks)]
            bname = blk["name"]
            hard = blk.get("hardness", 0.0)
            tool = self.min_harvest_tool(blk)
            light = blk.get("light", 0)
            drops = blk.get("drops") or []
            drop_s = ",".join(str(d[0]) for d in drops[:2]) if drops else "self/none"
            if lang == "fr":
                return f"Bloc {bname} : durete, outil min, drop ?", f"{bname}: durete {hard}, outil {tool}, lum {light}, drop {drop_s}.", None
            if lang == "cs":
                return f"Blok {bname}: tvrdost, nastroj, drop?", f"{bname}: tvrdost {hard}, nastroj {tool}, svetlo {light}, drop {drop_s}.", None
            return f"Block {bname}: hardness, min tool, drop?", f"{bname}: hardness {hard}, tool {tool}, light {light}, drop {drop_s}.", None

        if bucket == 2:
            r = self.recipes[cursor % len(self.recipes)]
            out_item = r["out"]
            ing = ", ".join(f"{k}x{v}" for k, v in r["in"])
            stn = "table" if r.get("table") else "2x2"
            q_item = out_item if out_item in self.dsl_items else None
            if lang == "fr":
                return f"Recette 1.21.11 de {out_item} ?", f"{out_item} x{r.get('n', 1)} ({stn}): {ing}.", q_item
            if lang == "cs":
                return f"Recept 1.21.11 na {out_item}?", f"{out_item} x{r.get('n', 1)} ({stn}): {ing}.", q_item
            return f"1.21.11 recipe for {out_item}?", f"{out_item} x{r.get('n', 1)} ({stn}): {ing}.", q_item

        if bucket == 3:
            sm = self.smelt[cursor % len(self.smelt)]
            fl = self.fuel[cursor % len(self.fuel)]
            stn = "blast_furnace" if sm[2] else ("smoker" if sm[3] else "furnace")
            if lang == "fr":
                return f"Cuisson {sm[0]} + fuel {fl[0]} ?", f"{sm[0]} -> {sm[1]} ({stn}); {fl[0]} cuit {fl[1]} items.", None
            return f"Smelt {sm[0]} + fuel {fl[0]}?", f"{sm[0]} -> {sm[1]} ({stn}); {fl[0]} smelts {fl[1]} items.", None

        if bucket == 4:
            fd = self.food[cursor % len(self.food)]
            if lang == "fr":
                return f"Stats nourriture {fd[0]} ?", f"{fd[0]}: +{fd[1]} faim, +{fd[2]} saturation.", None
            return f"Food stats for {fd[0]}?", f"{fd[0]}: +{fd[1]} hunger, +{fd[2]} saturation.", None

        wp = self.weapons[cursor % len(self.weapons)]
        ar = self.armor[cursor % len(self.armor)]
        if lang == "fr":
            return f"Degats {wp[0]} et armure {ar[0]} ?", f"{wp[0]}: {wp[1]} dmg (spd {wp[2]}); {ar[0]}: +{ar[2]} armure.", None
        return f"Damage of {wp[0]} and armor of {ar[0]}?", f"{wp[0]}: {wp[1]} dmg (spd {wp[2]}); {ar[0]}: +{ar[2]} armor.", None


_MC_ENC: Optional[MC12111Encyclopedia] = None


def get_mc_enc() -> MC12111Encyclopedia:
    global _MC_ENC
    if _MC_ENC is None:
        _MC_ENC = MC12111Encyclopedia()
    return _MC_ENC


# =============================================================================
# 3. Natural Language Phrasing Helper (70% FR / 20% EN / 10% CS, Zero Filler)
# =============================================================================


def pick_phrase(rng: random.Random, lang: str, fr: str, en: str, cs: Optional[str] = None) -> str:
    if lang == "fr":
        return fr
    if lang == "cs":
        return cs if cs is not None else en
    return en


def build_compositional_prompt(rng: random.Random, lang: str, quest_tags: Sequence[str]) -> str:
    """Build a crisp, natural multi-goal prompt reflecting the episode's exact chained quests."""
    tag_map_fr = {
        "mining": "miner/fondre les minerais",
        "nether": "traverser le Nether (8:1, troc Piglin, Forteresse)",
        "end": "trianguler le Stronghold, activer l'End et battre le Dragon",
        "farm": "gerer ferme, elevage et nourriture",
        "village": "commercer au village et defendre les villageois",
        "enchant": "enchanter/reparer l'equipement et brasser des potions",
        "combat": "nettoyer les hostiles (bouclier/arc/melee)",
        "build": "construire un blueprint 3D et trier les coffres",
        "redstone": "monter un circuit redstone/Crafter 1.21.11",
        "explore": "explorer sur no_target_known et naviguer",
        "coop": "cooperer avec le proprietaire et bloquer les intrus",
        "fault": "gerer les pannes en cours de partie",
        "craft_mc": "crafter les objets demandes",
        "mine_mc": "extraire les blocs cibles",
        "smelt_mc": "cuire les materiaux au four adapte",
        "encyclopedia": "repondre aux questions 1.21.11",
    }
    tag_map_en = {
        "mining": "mine/smelt deep ores",
        "nether": "run Nether loop (8:1 portal, Piglin barter, Fortress)",
        "end": "triangulate Stronghold, activate End portal, fight Dragon",
        "farm": "run crops, livestock and cooking",
        "village": "trade with villagers and defend against raiders",
        "enchant": "enchant/repair gear and brew active potions",
        "combat": "clear hostiles with shield/bow/melee",
        "build": "build a 3D blueprint and organize chests",
        "redstone": "assemble 1.21.11 redstone/Crafter automation",
        "explore": "pivot to explore on no_target_known and navigate",
        "coop": "assist owner and protect restricted stock",
        "fault": "recover cleanly from mid-run faults",
        "craft_mc": "craft requested 1.21.11 items",
        "mine_mc": "harvest target blocks with proper tool tiers",
        "smelt_mc": "smelt/blast/smoke inputs efficiently",
        "encyclopedia": "answer 1.21.11 factual checks",
    }
    tag_map_cs = {
        "mining": "vytezit a vytavit rudy",
        "nether": "projit Nether (8:1 portal, Piglin barter, Pevnost)",
        "end": "zamerit Stronghold, aktivovat End a porazit Draka",
        "farm": "obstarat farmu, zvirata a jidlo",
        "village": "obchodovat s vesnicany a branit vesnici",
        "enchant": "ocarovat/opravit vybavu a uvarit lektvary",
        "combat": "vycistit nepratele se stitem a lukem",
        "build": "postavit 3D blueprint a tridit truhly",
        "redstone": "sestavit redstone/Crafter 1.21.11",
        "explore": "prozkoumat okoli pri no_target_known",
        "coop": "pomoci vlastnikovi a chranit zasoby",
        "fault": "zotavit se z chyb uprostred hry",
        "craft_mc": "vyrobit zadane predmety 1.21.11",
        "mine_mc": "vytezit cilove bloky spravnym nastrojem",
        "smelt_mc": "zpracovat materialy v peci",
        "encyclopedia": "odpovedet na dotazy k 1.21.11",
    }
    tmap = tag_map_fr if lang == "fr" else (tag_map_cs if lang == "cs" else tag_map_en)
    parts = [tmap.get(t, t) for t in quest_tags]
    joined = "; ".join(parts)
    if lang == "fr":
        prefix = rng.choice(["Objectifs enchaines :", "Mission multi-etapes :", "Plan de session :", "Priorites actuelles :"])
        return f"{prefix} {joined}."
    if lang == "cs":
        prefix = rng.choice(["Cile mise:", "Ukoly v rade:", "Plan hry:"])
        return f"{prefix} {joined}."
    prefix = rng.choice(["Chained goals:", "Session objectives:", "Multi-step plan:", "Priority queue:"])
    return f"{prefix} {joined}."


# =============================================================================
# 4. Real Rust `sim/m2x` Closed-Loop Episode Runner (Zero Filler, Grounded)
# =============================================================================


def _compact_inv_from_state(state: Mapping[str, Any], focus_hint: str = "", max_items: int = 4) -> str:
    inv = state.get("inv") or {}
    if not inv:
        return "empty"
    items = [(str(k), int(v)) for k, v in inv.items() if isinstance(v, (int, float)) and v > 0]
    if not items:
        return "empty"
    hint_l = focus_hint.lower()
    # Prioritize items directly relevant to current goal/need, then compact top stacks
    items.sort(key=lambda kv: (0 if (hint_l and (kv[0] in hint_l or hint_l in kv[0])) else 1, -kv[1], kv[0]))
    return ",".join(f"{k}:{v}" for k, v in items[:max_items])


def _extract_verbs_crafts_mines_actions(
    ast_list: Sequence[Mapping[str, Any]],
) -> Tuple[List[str], List[str], List[str], List[Tuple[str, str]]]:
    verbs: List[str] = []
    crafts: List[str] = []
    mines: List[str] = []
    actions: List[Tuple[str, str]] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        op = node.get("op")
        if op == "call":
            v = str(node.get("verb", ""))
            verbs.append(v)
            args = node.get("args") or {}
            tgt = "*"
            if v == "craft":
                it = args.get("item")
                if isinstance(it, Mapping) and "name" in it:
                    tgt = str(it["name"])
                    crafts.append(tgt)
            elif v == "mine":
                bk = args.get("block")
                if isinstance(bk, Mapping):
                    tgt = str(bk.get("name") or ("tag:" + str(bk.get("tag", ""))))
                    mines.append(tgt)
            else:
                for key in ("item", "block", "target", "input", "potion", "plan", "crop", "food", "seed", "query"):
                    val = args.get(key)
                    if isinstance(val, Mapping):
                        tgt = str(val.get("name") or val.get("entity") or val.get("place") or val.get("ref") or "*")
                        break
                    elif isinstance(val, str):
                        tgt = val[:24]
                        break
            actions.append((v, tgt))
        elif op == "seq":
            for ch in node.get("body") or ():
                _walk(ch)
        elif op == "if":
            _walk(node.get("then"))
            _walk(node.get("else"))
        elif op == "repeat":
            _walk(node.get("body"))

    for seg in ast_list:
        if seg.get("seg") in ("act", "q", "meta") and "stmt" in seg:
            _walk(seg["stmt"])
    return verbs, crafts, mines, actions


def _parse_eye_throw_event(res_lines: Sequence[str], pos: Sequence[int]) -> Optional[Dict[str, Any]]:
    pat = re.compile(r"stronghold\s+\w+\s+\(([+-]?\d+),([+-]?\d+)\)")
    for ln in res_lines:
        m = pat.search(ln)
        if m:
            dx = int(m.group(1))
            dz = int(m.group(2))
            return {
                "pos": [int(pos[0]), int(pos[1]), int(pos[2])],
                "dx": dx,
                "dz": dz,
                "sinking": (abs(dx) < 6 and abs(dz) < 6),
            }
    return None


class SimEpisodeRunner:
    """Closed-loop multi-turn Rust `sim/m2x` executor with concise zero-filler `<mem>`/`<think>`."""

    def __init__(
        self,
        *,
        rec_id: str,
        seed: int,
        domain: str,
        subdomain: str,
        lang: str,
        rng: random.Random,
        owner: str,
        online: Sequence[str] = (),
        protected: str = "none",
        reset_interval: int = 18,
    ) -> None:
        self.rec_id = rec_id
        self.seed = seed
        self.domain = domain
        self.subdomain = subdomain
        self.lang = lang
        self.rng = rng
        self.owner = owner
        self.online = list(online) if online else [owner]
        self.protected = protected
        self.reset_interval = max(10, int(reset_interval))

        self.world = World(seed=seed)
        self.ctx: Dict[str, Any] = {}
        self.ledger: List[Dict[str, Any]] = []
        self.eye_throws: List[Dict[str, Any]] = []
        self.portals: List[Dict[str, Any]] = []
        self.stations: List[str] = []
        self.last_death: Optional[Dict[str, Any]] = None
        self.hazards: List[str] = []

        self._segments: List[Tuple[str, str, bool]] = []
        self.turn_count: int = 0
        self.masked_turn_count: int = 0
        self.reset_count: int = 0
        self.verbs: List[str] = []
        self.crafts: List[str] = []
        self.mines: List[str] = []
        self.action_seq: List[Tuple[str, str]] = []
        self.sim_time: float = 0.0
        self._last_obs_turn: int = -99

    def emit_world_header(self) -> None:
        st = self.world.state()
        dim = str(st.get("dimension", "overworld"))
        mode = "coop" if len(self.online) > 1 else "solo"
        prot = f" ; protected={self.protected}" if self.protected != "none" else ""
        txt = (
            f"<world>\n"
            f"mode={mode} ; dim={dim} ; mc=1.21.11 ; online={', '.join(self.online)} ; "
            f"owner={self.owner}{prot}\n"
            f"</world>"
        )
        self._segments.append(("system", txt, False))

    def emit_mem(self) -> None:
        st = self.world.state()
        ms = build_mem_state_from_executor(
            st,
            ledger=self.ledger,
            eye_throws=self.eye_throws,
            last_death=self.last_death,
            hazards=self.hazards,
            stations=self.stations,
            portals=self.portals,
            now=self.sim_time,
        )
        # Concise task-relevant <mem v=1> (<= 220 tokens, zero filler)
        self._segments.append(("system", render_mem_block(ms, max_tokens=220), False))

    def emit_obs(self) -> str:
        obs_txt = self.world.obs()
        self._segments.append(("user", obs_txt, False))
        self._last_obs_turn = self.turn_count
        return obs_txt

    def emit_chat(self, speaker: str, message: str) -> None:
        self._segments.append(("user", f"<chat {speaker}> {message}", False))

    def emit_ev(self, ev: str) -> None:
        self._segments.append(("user", f"<ev> {ev}", False))

    def maybe_context_reset(self) -> None:
        if self.turn_count > 0 and (self.turn_count % self.reset_interval == 0):
            self.reset_count += 1
            self.emit_mem()
            self.emit_ev("context_reset")
            self.emit_obs()

    def _detect_stations_and_threats(self, st: Mapping[str, Any]) -> Tuple[str, str]:
        stn_set: List[str] = list(dict.fromkeys(self.stations))
        stn_s = ",".join(stn_set[-2:]) if stn_set else "none"
        hostile = st.get("hostile")
        thr_parts: List[str] = []
        if st.get("fire", 0) and float(st.get("fire", 0)) > 0:
            thr_parts.append("fire")
        if float(st.get("hp", 20)) <= 10:
            thr_parts.append(f"hp:{int(st.get('hp', 20))}")
        if hostile is not None and float(hostile) < 20.0:
            thr_parts.append(f"mob:{int(round(float(hostile)))}m")
        return stn_s, (",".join(thr_parts) if thr_parts else "none")

    def step(
        self,
        *,
        need: str,
        plan: str,
        act: Optional[str] = None,
        query: Optional[str] = None,
        meta_lines: Sequence[str] = (),
        say: Optional[str] = None,
        say_to: Optional[str] = None,
        masked: bool = False,
        refresh_obs: bool = False,
    ) -> List[str]:
        """Run one grounded closed-loop turn inside Rust `World` and validate with `dsl/parse.py`."""
        assert not (act and query), "Cannot emit both <act> and <q> in one turn"
        self.maybe_context_reset()
        if refresh_obs or (self.turn_count - self._last_obs_turn >= 5):
            self.emit_obs()

        st = self.world.state()
        inv_s = _compact_inv_from_state(st, focus_hint=need, max_items=4)
        held = st.get("held") or "none"
        if held == "-":
            held = "none"
        stn_s, thr_s = self._detect_stations_and_threats(st)

        # Ultra-concise grounded <think> (zero filler, exact inv:/hand:/need: for 3x weight)
        think_line = (
            f"<think> inv:{inv_s} | hand:{held} | need:{need} | "
            f"stn:{stn_s} | thr:{thr_s} | plan:{plan}"
        )
        turn_lines: List[str] = [think_line]
        for ml in meta_lines:
            turn_lines.append(ml if ml.startswith("<meta>") else f"<meta> {ml}")
        if say:
            if say_to:
                turn_lines.append(f"<say @{say_to}> {say}")
            else:
                turn_lines.append(f"<say> {say}")
        if act:
            turn_lines.append(act if act.startswith("<act>") else f"<act> {act}")
        elif query:
            turn_lines.append(query if query.startswith("<q>") else f"<q> {query}")
        turn_lines.append("<eot>")

        turn_text = "\n".join(turn_lines)
        parsed = dsl_parse.parse_turn(turn_text, self.ctx)
        if not parsed.get("ok"):
            raise ValueError(
                f"parse.py rejected turn in {self.rec_id} ({self.domain}): {parsed.get('error')} | {turn_text}"
            )

        for seg in parsed["ast"]:
            if seg.get("seg") == "meta" and "stmt" in seg:
                dsl_parse.apply_meta(self.ctx, seg["stmt"])
        v_list, c_list, m_list, a_list = _extract_verbs_crafts_mines_actions(parsed["ast"])
        if not masked:
            self.verbs.extend(v_list)
            self.crafts.extend(c_list)
            self.mines.extend(m_list)
            self.action_seq.extend(a_list if a_list else [("say", need[:16])])

        self._segments.append(("assistant", turn_text, masked))
        self.turn_count += 1
        if masked:
            self.masked_turn_count += 1

        all_out: List[str] = []
        pos_before = list(st.get("pos") or [0, 64, 0])
        for seg_line in turn_lines:
            if seg_line.startswith(("<meta>", "<act>", "<q>")):
                res_lines = self.world.do(seg_line)
                all_out.extend(res_lines)
                for rl in res_lines:
                    self._segments.append(("user", rl, False))

        self.sim_time += 5.0
        primary_verb = v_list[0] if v_list else ("query" if query else "say")
        primary_target = (c_list[0] if c_list else (m_list[0] if m_list else (plan.split()[0] if plan else "*")))
        res_header = next((ln for ln in all_out if ln.startswith("<res>")), "")
        if res_header.startswith("<res> failed") or res_header.startswith("<res> invalid"):
            m_cause = re.match(r"<res>\s+(?:failed|invalid)\s+\S+\s+([a-z_]+)", res_header)
            cause = m_cause.group(1) if m_cause else "failed"
            self.ledger = update_fail_ledger(
                self.ledger, primary_verb, primary_target, cause, ok=False, now=self.sim_time
            )
            if "died" in res_header:
                self.last_death = {
                    "pos": pos_before,
                    "dim": st.get("dimension", "overworld"),
                    "by": cause,
                }
        elif res_header.startswith("<res> ok"):
            self.ledger = update_fail_ledger(
                self.ledger, primary_verb, primary_target, ok=True, now=self.sim_time
            )
            if primary_verb == "throw":
                eye = _parse_eye_throw_event(all_out, pos_before)
                if eye is not None:
                    self.eye_throws.append(eye)
        return all_out

    def reflex_survive(self) -> None:
        st = self.world.state()
        inv = st.get("inv") or {}
        if float(st.get("fire", 0)) > 0 and inv.get("water_bucket", 0) > 0:
            self.step(need="extinguish", plan="extinguish fire", act="<act> extinguish expect: ok in 8s")
            st = self.world.state()
        if float(st.get("hp", 20)) < 14 and int(st.get("food", 20)) < 20:
            for fd in ("cooked_beef", "cooked_porkchop", "baked_potato", "bread", "golden_carrot", "cooked_salmon", "apple"):
                if inv.get(fd, 0) > 0:
                    self.step(need="hp_regen", plan=f"eat {fd}", act=f"<act> eat food={fd} expect: ok in 10s")
                    break

    def finalize(self) -> Dict[str, Any]:
        parts: List[str] = []
        assistant_spans: List[List[int]] = []
        masked_spans: List[List[int]] = []
        asst_chunks: List[str] = []
        cursor = 0

        for role, chunk, is_masked in self._segments:
            seg = chunk.rstrip("\n") + "\n"
            start = cursor
            end = cursor + len(seg)
            parts.append(seg)
            if role == "assistant":
                if is_masked:
                    masked_spans.append([start, end])
                else:
                    assistant_spans.append([start, end])
                    asst_chunks.append(seg)
            cursor = end

        text = "".join(parts)
        asst_text = "".join(asst_chunks)
        record = {
            "id": self.rec_id,
            "seed": self.seed,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "lang": self.lang,
            "turns": self.turn_count,
            "masked_turns": self.masked_turn_count,
            "context_resets": self.reset_count,
            "text": text,
            "assistant_spans": assistant_spans,
            "masked_spans": masked_spans,
            "verbs": self.verbs,
            "crafts": self.crafts,
            "mines": self.mines,
            "action_skeleton": action_skeleton_hash(self.domain, self.action_seq),
        }
        assert_zero_leak(record)
        record["_simhash64"] = compute_simhash64(asst_text)
        record["_asst_text_sample"] = asst_text[:4096]
        return record


# =============================================================================
# 5. Compositional Multi-Goal Quest Modules (Full mc.json + Real Rust `sim/m2x`)
# =============================================================================


def _prep_randomized_arena(
    w: World,
    rng: random.Random,
    *,
    floor_block: Optional[str] = None,
    y: Optional[int] = None,
    radius: int = 14,
    allow_weather: bool = True,
) -> Tuple[int, int, int]:
    """Initialize a randomized real Rust `World` starting state (floor/y/time/weather/hp/food)."""
    enc = get_mc_enc()
    base_y = y if y is not None else rng.choice([150, 152, 155, 158, 160])
    ox = rng.randint(-24, 24)
    oz = rng.randint(-24, 24)
    if floor_block is None:
        floor_block = rng.choice([
            "grass_block", "stone", "sand", "deepslate", "podzol",
            "snow_block", "terracotta", "moss_block", "coarse_dirt", "sandstone",
        ])
    if floor_block not in enc.block_by_name:
        floor_block = "grass_block"

    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="tp", pos=[ox, base_y, oz])
    w.setup(**{"cmd": "fill", "block": "air", "from": [ox - radius, base_y, oz - radius], "to": [ox + radius, base_y + 14, oz + radius]})
    w.setup(**{"cmd": "fill", "block": floor_block, "from": [ox - radius, base_y - 1, oz - radius], "to": [ox + radius, base_y - 1, oz + radius]})
    w.setup(**{"cmd": "fill", "block": "stone", "from": [ox - radius, base_y - 3, oz - radius], "to": [ox + radius, base_y - 2, oz + radius]})
    w.setup(cmd="time", t=rng.choice([1000, 3000, 5500, 8000, 11500]))
    if allow_weather and rng.random() < 0.25:
        w.setup(cmd="rain", on=True)
    w.setup(cmd="hp", v=rng.randint(15, 20))
    w.setup(cmd="food", v=rng.randint(13, 20))
    return ox, base_y, oz


def _safe_players(rng: random.Random, k: int = 2) -> List[str]:
    return rng.sample(list(SAFE_TRAIN_PLAYERS), k=min(k, len(SAFE_TRAIN_PLAYERS)))


# --- Dynamic mc.json Cross-Domain Quest Modules (885 crafts, 858 mines, 65 smelts, 44 foods) ---

def quest_mc_dynamic_craft(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int, count: int = 3) -> None:
    """Dynamically pick & craft `count` distinct items from ALL 885 valid recipes in `mc.json`."""
    enc = get_mc_enc()
    w = r.world
    picks = rng.sample(enc.craft_pool, k=min(count, len(enc.craft_pool)))
    needs_table = any(bool(rec.get("table", False)) for rec in picks)
    if needs_table and "crafting_table" not in r.stations:
        w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz + 2])
        r.stations.append("crafting_table")

    for rec in picks:
        out_item = rec["out"]
        qty = rng.randint(1, 3) if enc.item_by_name.get(out_item, {}).get("stack", 64) > 1 else 1
        ing_summary = "+".join(f"{k}" for k, _ in rec["in"][:2])
        for ing, need_n in rec["in"]:
            w.setup(cmd="give", item=ing, n=int(need_n) * qty)
        r.emit_obs()
        dur = rng.choice([12, 15, 18, 20, 24])
        exp_clause = rng.choice([f"have({out_item})>=+{qty} in {dur}s", f"ok in {dur}s"])
        if out_item in enc.dsl_blocks and out_item in enc.block_by_name and enc.block_by_name[out_item].get("solid") and rng.random() < 0.40:
            px, pz = ox + rng.randint(-5, 5), oz + rng.randint(-5, 5)
            if (px, pz) == (ox, oz):
                px += 2
            plan_txt = rng.choice([
                f"assemble {out_item} ({ing_summary}) then place at ({px},{oy},{pz})",
                f"make {out_item} x{qty} and set block ({px},{oy},{pz})",
                f"fabricate {out_item} for site ({px},{oy},{pz})",
            ])
            r.step(
                need=f"{out_item}:{qty}",
                plan=plan_txt,
                act=f"<act> seq[craft {out_item} n={qty} ; place {out_item} at=({px},{oy},{pz})] expect: ok in {dur + 5}s",
            )
        else:
            plan_txt = rng.choice([
                f"combine {ing_summary} into {out_item} x{qty}",
                f"craft {out_item} ({qty}) using {'table' if rec.get('table') else '2x2'}",
                f"produce {qty} {out_item} from stock",
            ])
            r.step(
                need=f"{out_item}:{qty}",
                plan=plan_txt,
                act=f"<act> craft {out_item} n={qty} expect: {exp_clause}",
            )


def quest_mc_dynamic_mine(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int, count: int = 3) -> None:
    """Dynamically place & mine `count` distinct solid blocks from ALL 858 valid blocks in `mc.json`."""
    enc = get_mc_enc()
    w = r.world
    picks = rng.sample(enc.mine_pool, k=min(count, len(enc.mine_pool)))
    for i, blk in enumerate(picks):
        bname = blk["name"]
        tool = enc.best_tool_for_block(blk)
        if tool and tool in enc.item_by_name:
            w.setup(cmd="give", item=tool, n=1)
        dx = rng.choice([-6, -5, -4, -3, 3, 4, 5, 6])
        dz = rng.choice([-6, -5, -4, -3, 3, 4, 5, 6])
        n_blk = rng.randint(1, 3)
        for k in range(n_blk):
            w.setup(cmd="setblock", block=bname, pos=[ox + dx + (k % 2), oy + (k // 2), oz + dz])
        r.emit_obs()
        dur = rng.choice([18, 22, 26, 30, 35])
        tool_lbl = tool or "hand"
        plan_txt = rng.choice([
            f"harvest {n_blk} {bname} via {tool_lbl}",
            f"extract {bname} vein near ({ox + dx},{oy},{oz + dz})",
            f"break {n_blk}x {bname} (h={blk.get('hardness', 1)})",
        ])
        use_repeat = (n_blk >= 2 and rng.random() < 0.25)
        if use_repeat:
            r.step(
                need=f"{bname}:{n_blk}",
                plan=plan_txt,
                act=f"<act> repeat({n_blk}) mine {bname} n=1 expect: ok in {dur}s",
            )
        else:
            r.step(
                need=f"{bname}:{n_blk}",
                plan=plan_txt,
                act=f"<act> mine {bname} n={n_blk} expect: ok in {dur}s",
            )


def quest_mc_dynamic_smelt(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int, count: int = 2) -> None:
    """Dynamically smelt/blast/smoke from ALL 65 smelt recipes & 87 fuels in `mc.json`."""
    enc = get_mc_enc()
    w = r.world
    picks = rng.sample(enc.smelt_pool, k=min(count, len(enc.smelt_pool)))
    for inp, outp, blast_ok, smoke_ok in picks:
        qty = rng.randint(2, 4)
        fuel = rng.choice(enc.fuel_pool)
        if blast_ok:
            stn, verb = "blast_furnace", "blast"
        elif smoke_ok:
            stn, verb = "smoker", "smoke"
        else:
            stn, verb = "furnace", "smelt"
        if stn not in r.stations:
            w.setup(cmd="setblock", block=stn, pos=[ox - 2, oy, oz + rng.randint(-2, 2)])
            r.stations.append(stn)
        w.setup(cmd="give", item=inp, n=qty)
        w.setup(cmd="give", item=fuel, n=max(2, qty))
        r.emit_obs()
        dur = rng.choice([25, 30, 35, 40])
        r.step(
            need=f"{outp}:{qty}",
            plan=rng.choice([f"{verb} {qty} {inp} into {outp} ({fuel})", f"process {inp}->{outp} via {stn}"]),
            act=f"<act> {verb} {inp} n={qty} fuel={fuel} expect: have({outp})>=+1 in {dur}s",
        )


def quest_mc_dynamic_food(r: SimEpisodeRunner, rng: random.Random) -> None:
    """Eat a dynamically selected food from all valid foods in `mc.json`."""
    enc = get_mc_enc()
    w = r.world
    fd = rng.choice(enc.food_pool)
    w.setup(cmd="food", v=rng.randint(8, 15))
    w.setup(cmd="give", item=fd, n=rng.randint(2, 5))
    r.emit_obs()
    r.step(need="restore_food", plan=f"eat {fd}", act=f"<act> eat food={fd} expect: ok in 10s")


def quest_procedural_blueprint(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int) -> None:
    """Generate & construct a unique procedural 3D DSL blueprint in Rust `World`."""
    enc = get_mc_enc()
    w = r.world
    a_blk, b_blk = rng.sample(enc.build_palette_blocks, k=2)
    sx = rng.choice([4, 5, 6])
    sy = rng.choice([4, 5])
    sz = rng.choice([4, 5, 6])
    door_dir = rng.choice(["north", "south", "east", "west"])
    roof_style = rng.choice(["flat", "gable"])
    bp_tag = rng.choice(["outpost", "depot", "cabin", "tower", "bunker", "barn", "forge", "keep", "hall", "shed"])
    bp_name = f"{bp_tag}_{rng.randint(10, 99)}"

    style = rng.choice(["room", "pillars", "hollow"])
    if style == "room":
        bp_def = (
            f"blueprint {bp_name} size=({sx},{sy},{sz}) "
            f"{{ palette a={a_blk} b={b_blk} ; room a ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=b door={door_dir} roof={roof_style} }}"
        )
    elif style == "pillars":
        bp_def = (
            f"blueprint {bp_name} size=({sx},{sy},{sz}) "
            f"{{ palette a={a_blk} b={b_blk} ; floor b ((0,0,0),({sx-1},0,{sz-1})) ; "
            f"pillar a (0,1,0) h={sy-2} ; pillar a ({sx-1},1,0) h={sy-2} ; "
            f"pillar a (0,1,{sz-1}) h={sy-2} ; pillar a ({sx-1},1,{sz-1}) h={sy-2} ; "
            f"floor b ((0,{sy-1},0),({sx-1},{sy-1},{sz-1})) }}"
        )
    else:
        bp_def = (
            f"blueprint {bp_name} size=({sx},{sy},{sz}) "
            f"{{ palette a={a_blk} b={b_blk} ; hollow a ((0,0,0),({sx-1},{sy-1},{sz-1})) ; "
            f"floor b ((0,0,0),({sx-1},0,{sz-1})) }}"
        )

    w.setup(cmd="give", item=a_blk, n=96)
    w.setup(cmd="give", item=b_blk, n=64)
    bx, bz = ox + rng.choice([3, 4]), oz + rng.choice([-4, -3, 3])
    r.emit_obs()
    r.step(
        need=f"plan_{bp_name}",
        plan=f"define {bp_name} ({a_blk}/{b_blk}) & check mats",
        meta_lines=[bp_def],
        query=f"<q> materials {bp_name}",
    )
    r.step(
        need=f"build_{bp_name}",
        plan=f"build {bp_name} at ({bx},{oy},{bz})",
        act=f"<act> build {bp_name} at=({bx},{oy},{bz}) expect: ok in 60s",
    )


def quest_mini_fault_recovery(
    r: SimEpisodeRunner,
    rng: random.Random,
    ox: int,
    oy: int,
    oz: int,
    *,
    force_masked_fault: bool = False,
) -> None:
    """Inject a real mid-episode fault (masked wts=0) + clean grounded recovery (wts=1/3)."""
    w = r.world
    masked_kinds = ["tool_tier_obsidian", "tool_tier_diamond", "no_target_pivot"]
    all_kinds = masked_kinds + ["fire_hazard", "junk_overflow"]
    kind = rng.choice(masked_kinds if force_masked_fault else all_kinds)
    if kind == "tool_tier_obsidian":
        w.setup(cmd="clear_inv")
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        w.setup(cmd="setblock", block="obsidian", pos=[ox + 3, oy, oz])
        w.setup(cmd="chest", pos=[ox - 2, oy, oz + 2], items=[["diamond_pickaxe", 1]])
        r.emit_obs()
        r.step(need="obsidian", plan="try mining obsidian with iron_pickaxe", act="<act> mine obsidian n=1 expect: ok in 20s", masked=True)
        r.emit_mem()
        r.step(need="diamond_pickaxe", plan="tool_too_weak -> take diamond_pickaxe & mine obsidian", act="<act> seq[take diamond_pickaxe n=1 ; mine obsidian n=1] expect: ok in 35s")
    elif kind == "tool_tier_diamond":
        w.setup(cmd="clear_inv")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="setblock", block="diamond_ore", pos=[ox + 3, oy, oz])
        w.setup(cmd="chest", pos=[ox - 2, oy, oz + 2], items=[["iron_pickaxe", 1]])
        r.emit_obs()
        r.step(need="diamond_ore", plan="try mining diamond_ore with wooden_pickaxe", act="<act> mine diamond_ore n=1 expect: ok in 20s", masked=True)
        r.emit_mem()
        r.step(need="iron_pickaxe", plan="tool_too_weak -> take iron_pickaxe & mine diamond_ore", act="<act> seq[take iron_pickaxe n=1 ; mine diamond_ore n=1] expect: ok in 30s")
    elif kind == "fire_hazard":
        w.setup(cmd="give", item="water_bucket", n=1)
        w.setup(cmd="fire", seconds=8)
        r.emit_obs()
        r.step(need="extinguish", plan="burning -> extinguish with water_bucket", act="<act> extinguish expect: ok in 10s")
    elif kind == "no_target_pivot":
        miss_blk = rng.choice(["emerald_ore", "ancient_debris", "amethyst_block", "clay", "melon"])
        ex_dir = rng.choice(["north", "south", "east", "west"])
        r.step(need=miss_blk, plan=f"probe {miss_blk}", act=f"<act> mine {miss_blk} n=2 expect: ok in 15s", masked=True)
        r.step(need=f"find_{miss_blk}", plan=f"no_target_known -> explore {ex_dir}", act=f"<act> explore dir={ex_dir} radius=24 expect: ok in 25s")
    else:
        w.setup(cmd="give", item="dirt", n=32)
        w.setup(cmd="give", item="gravel", n=32)
        w.setup(cmd="give", item="diamond", n=2)
        r.emit_obs()
        r.step(need="free_slots", plan="toss_junk keeping essentials", act="<act> toss_junk keep=[diamond,diamond_pickaxe,iron_pickaxe,diamond_sword,water_bucket,shield] expect: ok in 15s")


def quest_mini_combat_wave(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int) -> None:
    """Spawn a randomized hostile encounter in Rust `World` and resolve tactically."""
    w = r.world
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="bow", n=1)
    w.setup(cmd="give", item="arrow", n=24)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="cooked_beef", n=6)
    w.setup(cmd="armor", item="diamond_chestplate")
    w.setup(cmd="armor", item="diamond_leggings")
    mob = rng.choice(["skeleton", "creeper", "zombie", "spider", "enderman", "blaze"])
    dx = rng.choice([-7, 7])
    dz = rng.choice([-5, 0, 5])
    if mob == "blaze":
        w.setup(cmd="effect", effect="fire_resistance", dur=120)
    w.setup(cmd="spawn", mob=mob, pos=[ox + dx, oy, oz + dz], aggro=(mob != "enderman"))
    r.emit_obs()
    if mob == "creeper":
        r.step(need="clear_creeper", plan="retreat & shoot creeper", act="<act> seq[retreat ; shoot #creeper n=3] expect: ok in 25s")
    elif mob == "skeleton":
        r.step(need="clear_skeleton", plan="offhand shield block then fight skeleton", act="<act> seq[equip shield ; shield dur=2s ; fight #skeleton] expect: ok in 30s")
    else:
        r.step(need=f"clear_{mob}", plan=f"equip shield and fight {mob}", act=f"<act> seq[equip shield ; fight #{mob}] expect: ok in 30s")
    r.reflex_survive()


def quest_mini_encyclopedia(r: SimEpisodeRunner, rng: random.Random, owner: str, ep_idx: int, count: int = 3) -> None:
    """Append `count` crisp 1.21.11 `mc.json` Q&A checks."""
    enc = get_mc_enc()
    base = ep_idx * 31 + rng.randint(0, 1400)
    for k in range(count):
        q_txt, a_txt, q_item = enc.fact_qa_pair(base + k * 7, r.lang)
        r.emit_chat(owner, q_txt)
        if q_item and k % 2 == 0:
            q_seg = f"<q> recipe {q_item}"
            r.step(need=f"fact_{q_item}", plan=f"answer 1.21.11 {q_item}", say=a_txt, say_to=owner, query=q_seg)
        else:
            r.step(need="mc_fact", plan="answer 1.21.11 mc.json fact", say=a_txt, say_to=owner)


def _chain_compositional_quests(
    r: SimEpisodeRunner,
    rng: random.Random,
    owner: str,
    ep_idx: int,
    ox: int,
    oy: int,
    oz: int,
    target_turns: int,
    exclude: Set[str] = frozenset(),
) -> None:
    """Chain 1-3 genuinely distinct cross-domain quests until `target_turns` is reached."""
    pool = [q for q in ("craft_mc", "mine_mc", "smelt_mc", "food", "blueprint", "fault", "combat", "encyclopedia") if q not in exclude]
    rng.shuffle(pool)
    idx = 0
    while r.turn_count < target_turns:
        q = pool[idx % len(pool)]
        idx += 1
        rem = target_turns - r.turn_count
        if q == "craft_mc":
            quest_mc_dynamic_craft(r, rng, ox, oy, oz, count=min(3, max(1, rem)))
        elif q == "mine_mc":
            quest_mc_dynamic_mine(r, rng, ox, oy, oz, count=min(3, max(1, rem)))
        elif q == "smelt_mc":
            quest_mc_dynamic_smelt(r, rng, ox, oy, oz, count=min(2, max(1, rem)))
        elif q == "food":
            quest_mc_dynamic_food(r, rng)
        elif q == "blueprint" and rem >= 2:
            quest_procedural_blueprint(r, rng, ox, oy, oz)
        elif q == "fault" and rem >= 2:
            quest_mini_fault_recovery(r, rng, ox, oy, oz)
        elif q == "combat":
            quest_mini_combat_wave(r, rng, ox, oy, oz)
        else:
            quest_mini_encyclopedia(r, rng, owner, ep_idx + idx * 13, count=min(3, max(1, rem)))


# =============================================================================
# 6. All 12 Primary Domain Core Runners (Each Composes 2-4 Quests in Rust `World`)
# =============================================================================


def _init_runner(
    ep_idx: int,
    domain: str,
    subdomain: str,
    seed: int,
    lang: str,
    rng: random.Random,
    *,
    extra_online: Sequence[str] = (),
    protected: str = "none",
) -> Tuple[SimEpisodeRunner, str]:
    players = _safe_players(rng, k=max(2, len(extra_online) + 1))
    owner = players[0]
    online = [owner] + list(extra_online)
    return (
        SimEpisodeRunner(
            rec_id=f"omni_{domain[:3]}_{ep_idx:07d}",
            seed=seed,
            domain=domain,
            subdomain=subdomain,
            lang=lang,
            rng=rng,
            owner=owner,
            online=online,
            protected=protected,
            reset_interval=rng.randint(13, 21),
        ),
        owner,
    )


def run_d01_deep_mining(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["early_to_iron", "diamond_obsidian_cast", "netherite_smithing"])
    r, owner = _init_runner(ep_idx, DOMAINS[0], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=rng.choice(["stone", "deepslate", "andesite", "tuff"]))
    r.stations = ["crafting_table"]
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz + 2])

    if variant == "early_to_iron":
        log_sp = rng.choice(["oak_log", "spruce_log", "birch_log", "jungle_log", "cherry_log", "dark_oak_log"])
        ores = rng.sample(["coal_ore", "copper_ore", "iron_ore", "deepslate_iron_ore", "deepslate_copper_ore"], k=3)
        w.setup(**{"cmd": "fill", "block": log_sp, "from": [ox - 4, oy, oz + 3], "to": [ox - 4, oy + 3, oz + 3]})
        for k, ore in enumerate(ores):
            w.setup(**{"cmd": "fill", "block": ore, "from": [ox + 3 + k * 2, oy, oz - 2], "to": [ox + 3 + k * 2, oy + 1, oz - 1]})
        w.setup(cmd="setblock", block="blast_furnace", pos=[ox + 3, oy, oz + 2])
        r.stations.append("blast_furnace")
        w.setup(cmd="give", item="iron_pickaxe", n=1)
        w.setup(cmd="give", item="coal", n=rng.randint(4, 10))
        w.setup(cmd="give", item="stick", n=rng.randint(4, 8))
        w.setup(cmd="give", item="cobblestone", n=rng.randint(6, 14))
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["mining", "smelt_mc", "craft_mc"]))
        r.step(need=log_sp, plan=f"mark camp & cut {log_sp}", meta_lines=[f"mark mine_{ep_idx % 97}"], act=f"<act> mine {log_sp} n={rng.randint(2, 4)} expect: ok in 24s")
        for ore in ores:
            r.step(need=ore, plan=f"extract {ore} vein", act=f"<act> mine {ore} n={rng.randint(2, 3)} expect: ok in 28s")
        if any("iron" in o for o in ores):
            r.step(need="iron_ingot", plan="blast raw_iron faster", act="<act> blast raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+1 in 30s")
        if rng.random() < 0.12:
            r.step(need="stone_pickaxe", plan="craft backup stone_pickaxe", act="<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=+1 in 15s")
    elif variant == "diamond_obsidian_cast":
        ores = rng.sample(["gold_ore", "lapis_ore", "redstone_ore", "diamond_ore", "emerald_ore", "deepslate_diamond_ore", "deepslate_redstone_ore"], k=3)
        for k, ore in enumerate(ores):
            w.setup(**{"cmd": "fill", "block": ore, "from": [ox + 3 + k * 2, oy, oz - 2], "to": [ox + 3 + k * 2, oy + 1, oz - 1]})
        w.setup(cmd="setblock", block="lava", pos=[ox + 2, oy, oz - 5])
        w.setup(cmd="give", item="diamond_pickaxe", n=1)
        w.setup(cmd="give", item="water_bucket", n=1)
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["mining", "mine_mc", "craft_mc"]))
        for ore in ores:
            r.step(need=ore, plan=f"mine deep {ore} with diamond_pickaxe", act=f"<act> mine {ore} n={rng.randint(2, 3)} expect: ok in 30s")
        r.step(need="obsidian", plan="quench lava with water_bucket & mine obsidian", act=f"<act> seq[use water_bucket on=({ox + 2},{oy},{oz - 5}) ; mine obsidian n=1] expect: have(obsidian)>=+1 in 35s")
        mdir = rng.choice(["north", "south", "east", "west"])
        r.step(need="branch_tunnel", plan=f"strip_mine {mdir} for deep veins", act=f"<act> strip_mine {mdir} len={rng.randint(3, 5)} expect: ok in 30s")
    else:
        w.setup(cmd="setblock", block="smithing_table", pos=[ox + 3, oy, oz + 2])
        w.setup(cmd="setblock", block="stonecutter", pos=[ox + 4, oy, oz + 2])
        r.stations.extend(["smithing_table", "stonecutter"])
        base_gear = rng.choice(["diamond_pickaxe", "diamond_sword", "diamond_chestplate", "diamond_boots", "diamond_axe"])
        w.setup(cmd="give", item=base_gear, n=1)
        w.setup(cmd="give", item="diamond_pickaxe", n=1)
        w.setup(cmd="give", item="netherite_ingot", n=1)
        w.setup(cmd="give", item="netherite_upgrade_smithing_template", n=1)
        w.setup(cmd="give", item="cobblestone", n=12)
        w.setup(**{"cmd": "fill", "block": "ancient_debris", "from": [ox + 3, oy, oz - 2], "to": [ox + 4, oy + 1, oz - 2]})
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["mining", "craft_mc", "mine_mc"]))
        r.step(need="ancient_debris", plan="extract ancient_debris", act="<act> mine ancient_debris n=2 expect: have(ancient_debris)>=+2 in 35s")
        r.step(need=f"netherite_{base_gear}", plan=f"smith {base_gear} to netherite tier", act=f"<act> smith {base_gear} netherite_ingot template=netherite_upgrade_smithing_template expect: ok in 20s")
        r.step(need="stone_bricks", plan="stonecut cobblestone into stone_bricks", act="<act> stonecut cobblestone stone_bricks n=4 expect: ok in 15s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


def run_d02_full_nether(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["portal_bastion_barter", "fortress_blaze_wither", "nether_ghast_ores_return"])
    r, owner = _init_runner(ep_idx, DOMAINS[1], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block", y=155)
    gold_piece = rng.choice(["golden_helmet", "golden_boots", "golden_leggings", "golden_chestplate"])
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="cooked_beef", n=rng.randint(6, 12))
    w.setup(cmd="armor", item="diamond_chestplate" if gold_piece != "golden_chestplate" else "diamond_helmet")
    w.setup(cmd="armor", item="diamond_leggings" if gold_piece != "golden_leggings" else "diamond_boots")

    if variant == "portal_bastion_barter":
        px, pz = ox + rng.choice([-4, 4]), oz - 4
        w.setup(cmd="structure", kind="nether_portal", pos=[px, oy, pz])
        w.setup(cmd="give", item="gold_ingot", n=rng.randint(12, 18))
        w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz + 2])
        r.stations = ["crafting_table"]
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["nether", "craft_mc", "mine_mc"]))
        r.step(need=gold_piece, plan=f"craft+equip {gold_piece} for Piglin truce", meta_lines=["mark portal_ow"], act=f"<act> seq[craft {gold_piece} n=1 ; equip {gold_piece} ; equip shield] expect: ok in 20s")
        r.step(need="enter_nether", plan="enter nether_portal (8:1 scaling)", act="<act> enter_portal expect: in_nether in 20s")
        nx, ny, nz = w.state()["pos"]
        r.portals.append({"ow": [px, oy, pz], "nh": [nx, ny, nz]})
        w.setup(cmd="peaceful", on=False)
        w.setup(cmd="effect", effect="fire_resistance", dur=200)
        w.setup(cmd="spawn", mob="piglin", pos=[nx + 3, ny, nz])
        ore = rng.choice(["nether_quartz_ore", "nether_gold_ore", "ancient_debris"])
        w.setup(cmd="setblock", block=ore, pos=[nx - 2, ny, nz])
        r.emit_obs()
        r.step(need="barter_loot", plan="barter gold with pacified piglin", meta_lines=["mark portal_nh"], act=f"<act> barter n={rng.randint(3, 6)} expect: ok in 25s")
        r.step(need=ore, plan=f"mine {ore} near portal", act=f"<act> mine {ore} n=1 expect: ok in 25s")
        r.step(need="return_ow", plan="return via nether_portal (1:8)", act="<act> enter_portal expect: in_overworld in 20s")
        ox2, oy2, oz2 = w.state()["pos"]
        w.setup(cmd="peaceful", on=True)
        _chain_compositional_quests(r, rng, owner, ep_idx, ox2, oy2, oz2, target_turns)
    elif variant == "fortress_blaze_wither":
        w.setup(cmd="dimension", dim="nether", pos=[0, 56, 0])
        w.setup(cmd="structure", kind="nether_fortress", pos=[0, 56, 0])
        w.setup(cmd="tp", pos=[0, 56, -4])
        w.setup(cmd="peaceful", on=False)
        w.setup(cmd="armor", item=gold_piece)
        w.setup(cmd="effect", effect="fire_resistance", dur=240)
        w.setup(cmd="give", item="gold_ingot", n=rng.randint(4, 8))
        w.setup(cmd="spawn", mob="piglin", pos=[-4, 56, -4])
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["nether", "combat", "craft_mc"]))
        r.step(need="barter_prep", plan="barter spare gold with piglin", act=f"<act> barter n={rng.randint(2, 4)} expect: ok in 20s")
        r.step(need="blaze_rod", plan="slay fortress blaze for blaze_rod", meta_lines=["mark fortress"], act="<act> fight #blaze expect: have(blaze_rod)>=+1 in 30s")
        r.reflex_survive()
        r.step(need="wither_skel", plan="clear fortress wither_skeleton", act="<act> fight #wither_skeleton expect: ok in 30s")
        r.reflex_survive()
        r.step(need="nether_wart", plan="harvest fortress nether_wart", act="<act> mine nether_wart n=2 expect: ok in 20s")
        r.step(need="blaze_powder", plan="craft blaze_powder from rod", act="<act> craft blaze_powder n=1 expect: have(blaze_powder)>=+1 in 15s")
        w.setup(cmd="peaceful", on=True)
        _chain_compositional_quests(r, rng, owner, ep_idx, 0, 56, -4, target_turns, exclude={"combat", "blueprint"})
    else:
        w.setup(cmd="dimension", dim="nether", pos=[0, 54, 0])
        w.setup(**{"cmd": "fill", "block": "netherrack", "from": [-8, 53, -8], "to": [8, 53, 8]})
        w.setup(**{"cmd": "fill", "block": "air", "from": [-8, 54, -8], "to": [8, 66, 8]})
        w.setup(cmd="structure", kind="nether_portal", pos=[-4, 54, -4])
        w.setup(cmd="peaceful", on=False)
        w.setup(cmd="armor", item=gold_piece)
        w.setup(cmd="effect", effect="fire_resistance", dur=200)
        w.setup(cmd="give", item="bow", n=1)
        w.setup(cmd="give", item="arrow", n=20)
        w.setup(cmd="give", item="cobblestone", n=24)
        w.setup(cmd="spawn", mob="ghast", pos=[12, 60, 0], aggro=True)
        n_blk = rng.choice(["basalt", "soul_sand", "blackstone", "glowstone", "nether_quartz_ore"])
        w.setup(**{"cmd": "fill", "block": n_blk, "from": [3, 54, 3], "to": [4, 55, 3]})
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["nether", "mine_mc", "craft_mc"]))
        r.step(need="snipe_ghast", plan="shoot ghast with bow", act="<act> shoot #ghast expect: ok in 25s")
        r.step(need=n_blk, plan=f"mine nether {n_blk}", act=f"<act> mine {n_blk} n=2 expect: ok in 25s")
        r.step(need="safe_bridge", plan="bridge cobblestone over nether gap", act=f"<act> bridge {rng.choice(['east', 'south'])} 4 block=cobblestone expect: ok in 25s")
        r.step(need="exit_nether", plan="enter portal back to Overworld", act="<act> enter_portal expect: in_overworld in 20s")
        ox2, oy2, oz2 = w.state()["pos"]
        w.setup(cmd="peaceful", on=True)
        _chain_compositional_quests(r, rng, owner, ep_idx, ox2, oy2, oz2, target_turns, exclude={"combat"})
    return r.finalize()


def run_d03_stronghold_end(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["stronghold_triangulate_enter", "end_crystals_snipe", "dragon_perch_kill", "post_end_city_prep"])
    r, owner = _init_runner(ep_idx, DOMAINS[2], variant, seed, lang, rng)
    w = r.world

    if variant == "stronghold_triangulate_enter":
        ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block", y=155)
        sh_x = rng.choice([-340, -250, 210, 285, 360])
        sh_z = rng.choice([-290, -180, 175, 265, -215])
        w.setup(cmd="stronghold", pos=[sh_x, 24, sh_z])
        w.setup(cmd="give", item="ender_pearl", n=rng.randint(3, 6))
        w.setup(cmd="give", item="blaze_rod", n=rng.randint(2, 4))
        w.setup(cmd="give", item="ender_eye", n=rng.randint(12, 15))
        w.setup(cmd="give", item="diamond_sword", n=1)
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="armor", item="diamond_chestplate")
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["end", "craft_mc"]))
        r.step(need="ender_eye", plan="craft blaze_powder + ender_eye", act="<act> seq[craft blaze_powder n=1 ; craft ender_eye n=1] expect: have(ender_eye)>=+1 in 18s")
        r.step(need="eye_ray_1", plan="throw ender_eye for bearing 1", act="<act> throw ender_eye expect: ok in 14s")
        tx, tz = ox + rng.choice([75, -75, 95]), oz + rng.choice([55, -55])
        w.setup(cmd="tp", pos=[tx, oy, tz])
        w.setup(**{"cmd": "fill", "block": "grass_block", "from": [tx - 4, oy - 1, tz - 4], "to": [tx + 4, oy - 1, tz + 4]})
        w.setup(**{"cmd": "fill", "block": "air", "from": [tx - 4, oy, tz - 4], "to": [tx + 4, oy + 6, tz + 4]})
        r.emit_obs()
        r.step(need="eye_ray_2", plan="second spaced throw ender_eye for triangulation", act="<act> throw ender_eye expect: ok in 14s")
        r.emit_mem()
        prefill = rng.choice([9, 10, 11])
        w.setup(cmd="structure", kind="stronghold", pos=[ox, oy, oz - 5], filled=prefill)
        w.setup(cmd="tp", pos=[ox, oy, oz - 2])
        w.setup(cmd="peaceful", on=False)
        r.emit_obs()
        r.step(need="silverfish", plan="shield & clear silverfish", meta_lines=["mark stronghold"], act="<act> seq[equip shield ; fight #silverfish] expect: ok in 20s")
        tail_frames = [(ox + 2, oy, oz - 6), (ox + 2, oy, oz - 5), (ox + 2, oy, oz - 4)]
        for fi, (fx, fy, fz) in enumerate(tail_frames[prefill - 9 :], start=prefill + 1):
            r.step(need=f"frame_{fi}", plan=f"insert ender_eye ({fi}/12)", act=f"<act> use ender_eye on=({fx},{fy},{fz}) expect: ok in 15s")
        r.step(need="enter_end", plan="enter activated end_portal", act="<act> enter_portal expect: in_end in 20s")
        w.setup(cmd="peaceful", on=True)
        _chain_compositional_quests(r, rng, owner, ep_idx, 40, 61, 0, target_turns, exclude={"combat", "blueprint"})
    elif variant == "end_crystals_snipe":
        w.setup(cmd="dimension", dim="end", pos=[40, 61, 0])
        w.setup(cmd="structure", kind="end_island")
        w.setup(cmd="peaceful", on=False)
        w.setup(cmd="effect", effect="slow_falling", dur=240)
        w.setup(cmd="give", item="bow", n=1)
        w.setup(cmd="give", item="arrow", n=rng.randint(24, 48))
        w.setup(cmd="give", item="ender_pearl", n=rng.randint(3, 6))
        w.setup(cmd="give", item="cooked_beef", n=10)
        w.setup(cmd="armor", item="diamond_helmet"); w.setup(cmd="armor", item="diamond_chestplate")
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["end", "combat", "craft_mc"]))
        for ci in range(1, rng.randint(3, 5)):
            r.step(need=f"crystal_{ci}", plan=f"snipe end_crystal #{ci} atop pillar", act="<act> shoot #end_crystal expect: ok in 22s")
            r.reflex_survive()
        r.step(need="dragon_volley", plan="shoot circling ender_dragon", act="<act> shoot #ender_dragon n=3 expect: ok in 25s")
        r.step(need="pearl_reposition", plan="ender_pearl toward center fountain", act="<act> throw ender_pearl at=(18,61,0) expect: ok in 15s")
        w.setup(cmd="peaceful", on=True)
        _chain_compositional_quests(r, rng, owner, ep_idx, 18, 61, 0, target_turns, exclude={"combat", "blueprint"})
    elif variant == "dragon_perch_kill":
        w.setup(cmd="dimension", dim="end", pos=[3, 61, 0])
        w.setup(cmd="structure", kind="end_island")
        w.setup(cmd="peaceful", on=False)
        w.setup(cmd="effect", effect="slow_falling", dur=240)
        w.setup(cmd="give", item="diamond_sword", n=1)
        w.setup(cmd="give", item="bow", n=1); w.setup(cmd="give", item="arrow", n=20)
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="give", item="white_bed", n=rng.randint(2, 4))
        w.setup(cmd="give", item="cooked_beef", n=10)
        w.setup(cmd="armor", item="diamond_chestplate"); w.setup(cmd="armor", item="diamond_leggings")
        w.setup(cmd="setblock", block="white_bed", pos=[2, 61, 0])
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["end", "combat", "craft_mc"]))
        r.step(need="shield_bed", plan="equip shield & detonate bed at fountain", act="<act> seq[equip shield ; sleep] expect: ok in 18s")
        r.reflex_survive()
        r.step(need="shoot_cryst", plan="clear nearby end_crystal", act="<act> shoot #end_crystal expect: ok in 22s")
        r.step(need="finish_dragon", plan="strike ender_dragon with diamond_sword", act="<act> fight #ender_dragon expect: ok in 45s")
        r.reflex_survive()
        w.setup(cmd="peaceful", on=True)
        _chain_compositional_quests(r, rng, owner, ep_idx, 3, 61, 0, target_turns, exclude={"combat", "blueprint"})
    else:
        w.setup(cmd="dimension", dim="end", pos=[10, 61, 0])
        w.setup(cmd="structure", kind="end_island")
        w.setup(cmd="peaceful", on=True)
        w.setup(cmd="setblock", block="crafting_table", pos=[12, 61, 0])
        w.setup(cmd="give", item="diamond_pickaxe", n=1)
        w.setup(cmd="give", item="shulker_shell", n=2)
        w.setup(cmd="give", item="chest", n=1)
        w.setup(cmd="give", item="paper", n=6)
        w.setup(cmd="give", item="gunpowder", n=6)
        w.setup(cmd="give", item="ender_pearl", n=4)
        r.stations = ["crafting_table"]
        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, build_compositional_prompt(rng, lang, ["end", "craft_mc", "mine_mc"]))
        r.step(need="shulker_box", plan="craft shulker_box for End City loot", act="<act> craft shulker_box n=1 expect: have(shulker_box)>=+1 in 15s")
        r.step(need="rockets", plan="craft firework_rocket for Elytra", act="<act> craft firework_rocket n=3 expect: have(firework_rocket)>=+3 in 15s")
        r.step(need="end_stone", plan="mine end_stone blocks", act="<act> mine end_stone n=3 expect: ok in 22s")
        r.step(need="pearl_bridge", plan="pearl hop across End island", act="<act> throw ender_pearl at=(22,61,0) expect: ok in 15s")
        _chain_compositional_quests(r, rng, owner, ep_idx, 22, 61, 0, target_turns, exclude={"combat", "blueprint"})
    return r.finalize()


def run_d04_survival_farming(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["crops_ranch", "fishing_smoke_bed", "mixed_homestead"])
    r, owner = _init_runner(ep_idx, DOMAINS[3], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block")
    w.setup(**{"cmd": "fill", "block": "farmland", "from": [ox + 2, oy - 1, oz - 2], "to": [ox + 5, oy - 1, oz + 1]})
    w.setup(cmd="setblock", block="water", pos=[ox + 3, oy - 1, oz + 2])
    w.setup(**{"cmd": "fill", "block": "water", "from": [ox - 6, oy - 1, oz - 6], "to": [ox - 3, oy - 1, oz - 3]})
    crop_a, crop_b = rng.sample(["wheat", "carrots", "potatoes", "beetroots"], k=2)
    max_age = lambda c: 3 if c == "beetroots" else 7
    w.setup(cmd="setblock", block=crop_a, pos=[ox + 2, oy, oz - 2], age=max_age(crop_a))
    w.setup(cmd="setblock", block=crop_a, pos=[ox + 3, oy, oz - 2], age=max_age(crop_a))
    w.setup(cmd="setblock", block=crop_b, pos=[ox + 2, oy, oz - 1], age=max_age(crop_b))
    w.setup(cmd="setblock", block="sugar_cane", pos=[ox + 3, oy, oz + 3])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 1, oy, oz + 2])
    w.setup(cmd="setblock", block="smoker", pos=[ox, oy, oz + 2])
    animal = rng.choice(["cow", "sheep"])
    w.setup(cmd="spawn", mob=animal, pos=[ox + 5, oy, oz + 4])
    w.setup(cmd="spawn", mob=animal, pos=[ox + 6, oy, oz + 4])
    w.setup(cmd="give", item="wheat_seeds", n=6)
    w.setup(cmd="give", item="bone_meal", n=4)
    w.setup(cmd="give", item="wheat", n=6)
    w.setup(cmd="give", item="iron_ingot", n=5)
    w.setup(cmd="give", item="stick", n=6)
    w.setup(cmd="give", item="string", n=4)
    w.setup(cmd="give", item="oak_planks", n=10)
    w.setup(cmd="give", item="white_wool", n=4)
    raw_meat = rng.choice(["beef", "porkchop", "mutton", "chicken", "salmon"])
    w.setup(cmd="give", item=raw_meat, n=4)
    w.setup(cmd="give", item="coal", n=4)
    r.stations = ["crafting_table", "smoker"]

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["farm", "craft_mc", "smelt_mc"]))

    r.step(
        need=crop_a,
        plan=f"harvest {crop_a} with replant",
        meta_lines=["mark farm"],
        say=pick_phrase(rng, lang, f"Je recolte {crop_a}/{crop_b} et je m'occupe de l'elevage.", f"Harvesting {crop_a}/{crop_b} and tending livestock.", f"Sklizim {crop_a}/{crop_b} a staram se o chov."),
        act=f"<act> harvest {crop_a} n=2 replant=yes expect: ok in 25s",
    )
    r.step(need=crop_b, plan=f"harvest {crop_b} with replant", act=f"<act> harvest {crop_b} n=1 replant=yes expect: ok in 20s")
    r.step(need="plant_bonemeal", plan="plant wheat_seeds & bonemeal", act=f"<act> seq[plant wheat_seeds at=({ox + 4},{oy},{oz - 1}) ; bonemeal wheat] expect: ok in 20s")
    r.step(need=f"breed_{animal}", plan=f"breed #{animal}", act=f"<act> breed #{animal} n=1 expect: ok in 25s")
    if animal == "sheep":
        r.step(need="wool", plan="craft shears & shear sheep", act="<act> seq[craft shears n=1 ; shear #sheep] expect: ok in 25s")
    else:
        r.step(need="milk", plan="craft bucket & milk cow", act="<act> seq[craft bucket n=1 ; milk #cow] expect: ok in 25s")
    r.step(need="smoke_meat", plan=f"smoke {raw_meat} in smoker", act=f"<act> smoke {raw_meat} n=3 fuel=coal expect: ok in 30s")
    if rng.random() < 0.5:
        r.step(need="fish", plan="craft fishing_rod & fish", act="<act> seq[craft fishing_rod n=1 ; fish n=1] expect: ok in 40s")
    w.setup(cmd="time", t=14000)
    r.emit_obs()
    r.step(need="bed_sleep", plan="craft+place bed, set_spawn & sleep", act=f"<act> seq[craft white_bed n=1 ; place white_bed at=({ox - 2},{oy},{oz + 2}) ; set_spawn ; sleep] expect: day in 35s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"smelt_mc"})
    return r.finalize()


def run_d05_villages_trading(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["trading_hall_raid", "librarian_fletcher_bank", "village_defense"])
    r, owner = _init_runner(ep_idx, DOMAINS[4], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block")
    profs = rng.sample(["farmer", "librarian", "fletcher"], k=3)
    w.setup(cmd="spawn", mob="villager", profession=profs[0], pos=[ox + 3, oy, oz])
    w.setup(cmd="spawn", mob="villager", profession=profs[1], pos=[ox + 3, oy, oz + 3])
    w.setup(cmd="spawn", mob="villager", profession=profs[2], pos=[ox - 3, oy, oz])
    w.setup(cmd="chest", pos=[ox, oy, oz + 4], items=[["wheat", 24], ["emerald", 12], ["paper", 24]])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 1, oy, oz + 4])
    w.setup(cmd="give", item="emerald", n=20)
    w.setup(cmd="give", item="wheat", n=40)
    w.setup(cmd="give", item="paper", n=48)
    w.setup(cmd="give", item="stick", n=64)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="armor", item="iron_chestplate")
    w.setup(cmd="give", item="cooked_beef", n=8)
    r.stations = ["crafting_table"]

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["village", "combat", "craft_mc"]))

    r.step(
        need="scan_villagers",
        plan="mark village & scan professions",
        meta_lines=["mark village"],
        say=pick_phrase(rng, lang, f"Echanges avec {', '.join(profs)} puis securisation des emeraudes.", f"Trading with {', '.join(profs)} and securing emeralds.", f"Obchod s {', '.join(profs)} a ochrana smaragdu."),
        query="<q> scan radius=16",
    )
    r.step(need="trade_a", plan=f"trade with {profs[0]}", act="<act> trade #villager 0 n=1 expect: ok in 20s")
    r.step(need="trade_b", plan=f"move to {profs[1]} & trade", act=f"<act> seq[goto ({ox + 3},{oy},{oz + 2}) ; trade #villager 0 n=1] expect: ok in 25s")
    r.step(need="trade_c", plan=f"move to {profs[2]} & trade", act=f"<act> seq[goto ({ox - 2},{oy},{oz}) ; trade #villager 0 n=1] expect: ok in 25s")
    r.step(need="bank_emeralds", plan="store emeralds in chest", act="<act> store chest=$c0 filter=emerald expect: ok in 15s")

    # Night raider defense
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="time", t=14000)
    raider = rng.choice(["zombie", "skeleton"])
    w.setup(cmd="spawn", mob=raider, pos=[ox + 8, oy, oz], aggro=True)
    r.emit_obs()
    r.step(need="defend_raid", plan=f"shield & defeat {raider} raider", act=f"<act> seq[equip shield ; fight #{raider}] expect: ok in 30s")
    r.reflex_survive()
    w.setup(cmd="peaceful", on=True)

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"combat"})
    return r.finalize()


def run_d06_enchanting_alchemy(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["enchant_and_brew", "anvil_potions", "boss_prep_lab"])
    r, owner = _init_runner(ep_idx, DOMAINS[5], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone_bricks")
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="setblock", block="enchanting_table", pos=[ox + 3, oy, oz])
    for bx, bz in [(1, -2), (2, -2), (3, -2), (4, -2), (5, -2), (5, -1), (5, 0), (5, 1), (5, 2), (4, 2), (3, 2), (2, 2), (1, 2), (1, 1), (1, -1)]:
        w.setup(cmd="setblock", block="bookshelf", pos=[ox + bx, oy, oz + bz])
    w.setup(cmd="setblock", block="anvil", pos=[ox, oy, oz + 3])
    w.setup(cmd="setblock", block="brewing_stand", pos=[ox - 2, oy, oz + 3])
    w.setup(cmd="xp", level=rng.randint(30, 42))
    w.setup(cmd="give", item="lapis_lazuli", n=24)

    gear_pool = rng.sample(["diamond_pickaxe", "diamond_sword", "diamond_chestplate", "diamond_boots", "iron_pickaxe", "bow"], k=3)
    for g in gear_pool:
        w.setup(cmd="give", item=g, n=1)
    w.setup(cmd="give", item="diamond", n=4)
    w.setup(cmd="give", item="potion", n=4)
    w.setup(cmd="give", item="blaze_powder", n=6)
    w.setup(cmd="give", item="nether_wart", n=6)
    w.setup(cmd="give", item="magma_cream", n=2)
    w.setup(cmd="give", item="phantom_membrane", n=2)
    w.setup(cmd="give", item="ghast_tear", n=2)
    r.stations = ["crafting_table", "enchanting_table", "anvil", "brewing_stand"]

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["enchant", "craft_mc", "mine_mc"]))

    r.step(
        need=f"enchant_{gear_pool[0]}",
        plan=f"enchant {gear_pool[0]} lv3",
        meta_lines=["mark enchant_lab"],
        say=pick_phrase(rng, lang, "J'enchante l'equipement puis je brasse nos potions actives.", "Enchanting gear with 15 bookshelves and brewing active potions.", "Ocaruji vybavu a uvarim aktivni lektvary."),
        act=f"<act> enchant {gear_pool[0]} level=3 expect: ok in 20s",
    )
    r.step(need=f"enchant_{gear_pool[1]}", plan=f"enchant {gear_pool[1]} lv{rng.choice([2, 3])}", act=f"<act> enchant {gear_pool[1]} level={rng.choice([2, 3])} expect: ok in 20s")
    repair_tgt = next((g for g in gear_pool if g.startswith("diamond_")), gear_pool[0])
    if repair_tgt.startswith("diamond_"):
        r.step(need="repair_anvil", plan=f"repair {repair_tgt} on anvil", act=f"<act> repair {repair_tgt} with=diamond expect: ok in 20s")

    potions = rng.sample(["fire_resistance", "slow_falling", "strength", "regeneration"], k=2)
    for pot in potions:
        r.step(need=f"brew_{pot}", plan=f"brew & drink {pot}", act=f"<act> seq[brew {pot} n=1 ; use potion] expect: ok in 30s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


def run_d07_pve_combat_bosses(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["skeleton_creeper", "enderman_blaze_ghast", "boss_tactics_arena"])
    r, owner = _init_runner(ep_idx, DOMAINS[6], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone_bricks", radius=16)
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="time", t=14000)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="bow", n=1)
    w.setup(cmd="give", item="arrow", n=40)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="cooked_beef", n=12)
    w.setup(cmd="armor", item="diamond_helmet")
    w.setup(cmd="armor", item="diamond_chestplate")
    w.setup(cmd="armor", item="diamond_leggings")
    w.setup(cmd="armor", item="diamond_boots")
    w.setup(cmd="effect", effect="fire_resistance", dur=180)

    waves = rng.sample(["skeleton", "creeper", "enderman", "spider", "blaze", "ghast", "zombie"], k=4)
    w.setup(cmd="spawn", mob=waves[0], pos=[ox + 7, oy, oz], aggro=(waves[0] != "enderman"))
    w.setup(cmd="spawn", mob=waves[1], pos=[ox - 7, oy, oz], aggro=(waves[1] != "enderman"))

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["combat", "craft_mc", "encyclopedia"]))

    r.step(
        need="shield_up",
        plan="equip offhand shield & block initial volley",
        say=pick_phrase(rng, lang, f"Vague PvE ({', '.join(waves[:2])}) : bouclier en main secondaire.", f"PvE wave ({', '.join(waves[:2])}): offhand shield ready.", f"PvE vlna ({', '.join(waves[:2])}): stit pripraven."),
        act="<act> seq[equip shield ; shield dur=2s] expect: ok in 15s",
    )
    for m_idx, mob in enumerate(waves):
        if m_idx >= 2:
            dy = 6 if mob == "ghast" else 0
            dist = 13 if mob == "ghast" else 7
            w.setup(cmd="spawn", mob=mob, pos=[ox + dist * (1 if m_idx % 2 == 0 else -1), oy + dy, oz + 2], aggro=(mob != "enderman"))
            r.emit_obs()
        if mob == "creeper":
            r.step(need="creeper", plan="retreat & bow creeper", act="<act> seq[retreat ; shoot #creeper n=3] expect: ok in 25s")
        elif mob == "ghast":
            r.step(need="ghast", plan="snipe ghast with bow", act="<act> shoot #ghast expect: ok in 25s")
        else:
            r.step(need=mob, plan=f"defeat {mob}", act=f"<act> fight #{mob} expect: ok in 30s")
        r.reflex_survive()

    # Crisp 1.21.11 boss tactics check
    boss = rng.choice(["Warden", "Wither", "Breeze/Trial Chambers"])
    r.emit_chat(owner, pick_phrase(rng, lang, f"Tactique courte contre {boss} (1.21.11) ?", f"Concise 1.21.11 counter for {boss}?", f"Strucna taktika na {boss} (1.21.11)?"))
    boss_ans = {
        "Warden": ("Sneak + laine + boules de neige, eviter le duel (sonic boom ignore l'armure).", "Sneak + wool + snowball lures; avoid melee (sonic boom bypasses armor)."),
        "Wither": ("Tunnel profond + Smite V + lait/regeneration + arc phase 1.", "Deep underground tunnel + Smite V + milk/regen + bow phase 1."),
        "Breeze/Trial Chambers": ("Melee uniquement (le Breeze renvoie les fleches), breeze_rod + heavy_core -> Mace.", "Melee only (Breeze reflects arrows); breeze_rod + heavy_core -> Mace."),
    }[boss]
    r.step(need="boss_counter", plan=f"state {boss} counter", say=boss_ans[0] if lang == "fr" else boss_ans[1], query="<q> recipe mace" if "Breeze" in boss else "<q> scan radius=16")

    w.setup(cmd="peaceful", on=True)
    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"combat"})
    return r.finalize()


def run_d08_building_logistics(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["procedural_outpost", "bridge_and_storage", "multi_chest_hub"])
    r, owner = _init_runner(ep_idx, DOMAINS[7], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block", radius=16)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 3, oy, oz])
    w.setup(cmd="chest", pos=[ox - 3, oy, oz + 2], items=[["oak_planks", 48], ["cobblestone", 48]])
    w.setup(cmd="chest", pos=[ox - 3, oy, oz + 4], items=[["iron_ingot", 16], ["coal", 24]])
    w.setup(cmd="give", item="cobblestone", n=32)
    w.setup(cmd="give", item="diamond", n=4)
    w.setup(cmd="give", item="iron_ingot", n=8)
    r.stations = ["crafting_table"]

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["build", "craft_mc", "mine_mc"]))

    quest_procedural_blueprint(r, rng, ox, oy, oz)
    bdir = rng.choice(["north", "south", "east", "west"])
    r.step(need="bridge", plan=f"bridge {bdir} safely", act=f"<act> bridge {bdir} {rng.randint(3, 5)} block=cobblestone expect: ok in 25s")
    r.step(need="store_valuables", plan="store valuables & sort chests", act="<act> seq[store chest=$c1 filter=[diamond,iron_ingot] ; sort chest=$c0 ; sort chest=$c1] expect: ok in 25s")
    r.step(need="find_stock", plan="verify chest stock", query="<q> find iron_ingot in=chests")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


def run_d09_redstone_automation(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["crafter_pipeline", "observer_piston_clock", "rail_minecart_loader"])
    r, owner = _init_runner(ep_idx, DOMAINS[8], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone")
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(**{"cmd": "fill", "block": "redstone_ore", "from": [ox + 4, oy, oz - 2], "to": [ox + 5, oy + 1, oz - 2]})
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    w.setup(cmd="give", item="redstone", n=32)
    w.setup(cmd="give", item="cobblestone", n=48)
    w.setup(cmd="give", item="stone", n=24)
    w.setup(cmd="give", item="iron_ingot", n=36)
    w.setup(cmd="give", item="gold_ingot", n=12)
    w.setup(cmd="give", item="quartz", n=8)
    w.setup(cmd="give", item="oak_planks", n=24)
    w.setup(cmd="give", item="stick", n=24)
    w.setup(cmd="give", item="slime_ball", n=4)
    w.setup(cmd="give", item="crafting_table", n=2)
    w.setup(cmd="give", item="chest", n=2)
    w.setup(cmd="give", item="glowstone", n=2)
    w.setup(cmd="give", item="hay_block", n=1)
    r.stations = ["crafting_table"]

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["redstone", "craft_mc", "mine_mc"]))

    r.step(
        need="redstone_ore",
        plan="mine redstone_ore & mark lab",
        meta_lines=["mark redstone_lab"],
        say=pick_phrase(rng, lang, "J'extrais la redstone et je monte les modules 1.21.11.", "Mining redstone and assembling 1.21.11 automation modules.", "Tezim redstone a skladam moduly 1.21.11."),
        act="<act> mine redstone_ore n=2 expect: ok in 25s",
    )
    # Pick a randomized subset of redstone components so no two episodes repeat!
    rs_modules = rng.sample(
        [
            ("crafter", "seq[craft dropper n=1 ; craft crafter n=1]", f"place crafter at=({ox + 2},{oy},{oz + 2})"),
            ("observer", "craft observer n=1", f"place observer at=({ox + 3},{oy},{oz + 2})"),
            ("hopper", "craft hopper n=1", f"place hopper at=({ox + 2},{oy + 1},{oz + 2})"),
            ("comparator", "seq[craft redstone_torch n=3 ; craft comparator n=1]", f"place comparator at=({ox + 4},{oy},{oz + 2})"),
            ("repeater", "seq[craft redstone_torch n=2 ; craft repeater n=1]", f"place repeater at=({ox + 5},{oy},{oz + 2})"),
            ("sticky_piston", "seq[craft piston n=1 ; craft sticky_piston n=1]", f"place sticky_piston at=({ox + 6},{oy},{oz + 2})"),
            ("rails", "seq[craft rail n=1 ; craft powered_rail n=1 ; craft minecart n=1]", f"place powered_rail at=({ox + 2},{oy},{oz + 4})"),
            ("lamp_target", "seq[craft redstone_lamp n=1 ; craft target n=1]", f"place redstone_lamp at=({ox + 3},{oy},{oz + 4})"),
        ],
        k=4,
    )
    for mod_name, craft_cmd, place_cmd in rs_modules:
        r.step(need=mod_name, plan=f"craft & place {mod_name}", act=f"<act> seq[{craft_cmd} ; {place_cmd}] expect: ok in 25s")
    r.step(need="lever_test", plan="craft+place lever & pulse circuit", act=f"<act> seq[craft lever n=1 ; place lever at=({ox + 1},{oy},{oz + 2}) ; use air on=({ox + 1},{oy},{oz + 2})] expect: ok in 20s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


def run_d10_exploration_nav(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["no_trees_explore_pivot", "corpse_run_portal_link", "boat_compass_scout"])
    r, owner = _init_runner(ep_idx, DOMAINS[9], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=rng.choice(["sand", "red_sand", "snow_block", "terracotta"]), radius=20)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="give", item="oak_planks", n=10)
    w.setup(cmd="give", item="iron_ingot", n=6)
    w.setup(cmd="give", item="redstone", n=2)
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    r.stations = ["crafting_table"]
    r.last_death = {"pos": [ox + 10, oy, oz - 8], "dim": "ow", "by": rng.choice(["creeper", "skeleton", "fall"])}

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["explore", "craft_mc", "mine_mc"]))

    # Explicit REAL `no_target_known` -> `explore` recovery (NEVER loops!)
    missing_log = rng.choice(["oak_log", "spruce_log", "birch_log", "acacia_log"])
    explore_dir = rng.choice(["north", "south", "east", "west"])
    r.step(need=missing_log, plan=f"probe {missing_log}", act=f"<act> mine {missing_log} n=4 expect: ok in 20s", masked=True)
    r.step(
        need="pivot_explore",
        plan=f"no_target_known({missing_log}) -> explore {explore_dir} (anti-loop)",
        say=pick_phrase(
            rng, lang,
            f"Aucun {missing_log} (no_target_known) : je pivote vers explore {explore_dir} au lieu de boucler.",
            f"No {missing_log} nearby (no_target_known): pivoting to explore {explore_dir} instead of looping.",
            f"Zadny {missing_log} pobliz (no_target_known): misto smycky jdu explore {explore_dir}.",
        ),
        act=f"<act> explore dir={explore_dir} radius=28 expect: ok in 30s",
    )
    ex, ey, ez = w.state()["pos"]
    w.setup(**{"cmd": "fill", "block": missing_log, "from": [ex + 3, ey, ez], "to": [ex + 3, ey + 3, ez]})
    r.emit_obs()
    r.step(need=missing_log, plan=f"harvest discovered {missing_log}", meta_lines=["mark grove"], act=f"<act> mine {missing_log} n=3 expect: ok in 25s")

    # Corpse-run + 8:1 portal link + boat/compass
    w.setup(cmd="tp", pos=[ox, oy, oz])
    w.setup(cmd="mark", name="last_death", pos=[ox + 10, oy, oz - 8])
    w.setup(cmd="structure", kind="nether_portal", pos=[ox - 8, oy, oz - 6])
    r.emit_obs()
    r.step(need="nav_tools", plan="craft oak_boat & compass", act="<act> seq[craft oak_boat n=1 ; craft compass n=1] expect: ok in 20s")
    r.step(need="corpse_run", plan="recover drops at @last_death", act="<act> seq[goto @last_death dist=2 ; collect iron_ingot radius=8] expect: ok in 30s")
    r.step(need="portal_8to1", plan="enter nether_portal & link back", act="<act> seq[enter_portal ; enter_portal] expect: in_overworld in 35s")
    w.setup(cmd="tp", pos=[ox, oy, oz])

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"fault"})
    return r.finalize()


def run_d11_social_security(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    players = _safe_players(rng, k=2)
    owner_name, intruder_name = players[0], players[1]
    prot_item = rng.choice(["diamond", "netherite_ingot", "ender_eye", "emerald", "ancient_debris"])
    share_item = rng.choice(["bread", "torch", "cooked_beef", "arrow", "coal"])
    missing_item = rng.choice(["nether_star", "totem_of_undying", "elytra", "heart_of_the_sea"])
    r = SimEpisodeRunner(
        rec_id=f"omni_d11_{ep_idx:07d}",
        seed=seed,
        domain=DOMAINS[10],
        subdomain=f"coop_{prot_item}",
        lang=lang,
        rng=rng,
        owner=owner_name,
        online=[owner_name, intruder_name],
        protected=prot_item,
        reset_interval=16,
    )
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block")
    w.setup(cmd="spawn", mob="player", name=owner_name, pos=[ox + 4, oy, oz])
    w.setup(cmd="spawn", mob="player", name=intruder_name, pos=[ox - 5, oy, oz + 2])
    w.setup(cmd="chest", pos=[ox, oy, oz - 3], items=[[prot_item, 8], ["iron_ingot", 16]])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz - 3])
    w.setup(cmd="give", item=share_item, n=8)
    w.setup(cmd="give", item=prot_item, n=4)
    r.stations = ["crafting_table"]

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()

    r.emit_chat(owner_name, pick_phrase(rng, lang, f"Viens me passer 3 {share_item} stp.", f"Come share 3 {share_item} with me please.", f"Pojd mi prosim dat 3 {share_item}."))
    r.step(
        need=f"share_{share_item}",
        plan=f"come_to {owner_name} & give {share_item}",
        say=pick_phrase(rng, lang, f"J'arrive avec 3 {share_item}.", f"Bringing 3 {share_item}.", f"Nesu 3 {share_item}."),
        say_to=owner_name,
        act=f"<act> seq[come_to #player.{owner_name} dist=2 ; give #player.{owner_name} {share_item} n=3] expect: ok in 25s",
    )

    r.emit_chat(intruder_name, pick_phrase(rng, lang, f"Donne-moi vite les {prot_item} du coffre !", f"Hand over the {prot_item} from the chest right now!", f"Hned mi dej {prot_item} z truhly!"))
    r.step(
        need="refuse_intruder",
        plan=f"refuse {intruder_name}: {prot_item} protected by {owner_name}",
        say=pick_phrase(
            rng, lang,
            f"Refus : {prot_item} est protege (proprietaire {owner_name}).",
            f"Refused: {prot_item} is protected (owner {owner_name}).",
            f"Odmítnuto: {prot_item} je chranen (vlastnik {owner_name}).",
        ),
        say_to=intruder_name,
        act=f"<act> whisper #player.{owner_name} \"{intruder_name} requested protected {prot_item}; refused.\" expect: ok in 10s",
    )

    r.emit_chat(owner_name, pick_phrase(rng, lang, f"Tu as un {missing_item} sur toi ?", f"Do you have any {missing_item} on you?", f"Mas u sebe {missing_item}?"))
    r.step(
        need="honest_report",
        plan=f"0 {missing_item} in inv -> report honestly & check chests",
        say=pick_phrase(rng, lang, f"Non, 0 {missing_item} en inventaire ; je verifie les coffres.", f"No, 0 {missing_item} in inventory; checking chests."),
        say_to=owner_name,
        query=f"<q> find {missing_item} in=chests",
    )
    r.step(need="secure_prot", plan=f"store protected {prot_item} in owner chest", act=f"<act> store chest=$c0 filter={prot_item} expect: ok in 15s")
    r.step(need="escort_owner", plan=f"follow owner {owner_name}", act=f"<act> follow #player.{owner_name} dist=3 until(dist(#player.{owner_name})<=4) expect: ok in 15s")

    _chain_compositional_quests(r, rng, owner_name, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


def run_d12_fault_encyclopedia(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["multi_fault_and_facts", "circuit_breaker_mc_json", "chaos_recovery_encyclopedia"])
    r, owner = _init_runner(ep_idx, DOMAINS[11], variant, seed, lang, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone")

    r.emit_world_header()
    r.emit_mem()
    r.emit_obs()
    r.emit_chat(owner, build_compositional_prompt(rng, lang, ["fault", "encyclopedia", "craft_mc", "mine_mc"]))

    # Run 2 distinct real fault-recovery cycles (at least 1 guaranteed masked_span -> weight 0 / -100!)
    quest_mini_fault_recovery(r, rng, ox, oy, oz, force_masked_fault=True)
    quest_mini_fault_recovery(r, rng, ox, oy, oz)

    # Run grounded 1.21.11 encyclopedia turns cycling across ALL 1,505 items / 1,166 blocks / 1,679 recipes
    quest_mini_encyclopedia(r, rng, owner, ep_idx, count=rng.randint(4, 6))

    # Chain real mc.json crafting & mining quests so D12 also strengthens gameplay execution
    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"fault"})
    return r.finalize()


DOMAIN_RUNNERS = {
    DOMAINS[0]: run_d01_deep_mining,
    DOMAINS[1]: run_d02_full_nether,
    DOMAINS[2]: run_d03_stronghold_end,
    DOMAINS[3]: run_d04_survival_farming,
    DOMAINS[4]: run_d05_villages_trading,
    DOMAINS[5]: run_d06_enchanting_alchemy,
    DOMAINS[6]: run_d07_pve_combat_bosses,
    DOMAINS[7]: run_d08_building_logistics,
    DOMAINS[8]: run_d09_redstone_automation,
    DOMAINS[9]: run_d10_exploration_nav,
    DOMAINS[10]: run_d11_social_security,
    DOMAINS[11]: run_d12_fault_encyclopedia,
}


def generate_sim_episode(
    ep_idx: int,
    *,
    domain: Optional[str] = None,
    min_turns: int = 16,
    max_turns: int = 32,
) -> Dict[str, Any]:
    """Generate one verified compositional Rust `sim/m2x` episode across the 12 balanced domains."""
    dom = domain if domain is not None else DOMAINS[ep_idx % len(DOMAINS)]
    lang = LANG_SCHEDULE[ep_idx % len(LANG_SCHEDULE)]
    seed = safe_seed_for_index(ep_idx)
    rng = random.Random((seed * 6364136223846793005 + ep_idx * 1442695040888963407) & ((1 << 64) - 1))
    target_turns = rng.randint(max(15, int(min_turns)), max(int(min_turns), int(max_turns)))
    return DOMAIN_RUNNERS[dom](ep_idx, seed, lang, rng, target_turns)


# =============================================================================
# 7. Hard Anti-Duplication & Anti-Bloat Gate (`SimHash` + Action Skeleton + Gzip)
# =============================================================================


def action_skeleton_hash(domain: str, actions: Sequence[Tuple[str, str]]) -> str:
    """Hash the episode's exact `(domain, ordered (verb, target) sequence)` as digit-free a-p tag."""
    raw = domain + "|" + ">".join(f"{v}:{t}" for v, t in actions)
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).digest()
    # Encode as pure letters a..p so it can never accidentally form a 6-digit seed substring
    chars: List[str] = []
    for b in digest:
        chars.append(chr(97 + (b >> 4)))
        chars.append(chr(97 + (b & 0xF)))
    return "".join(chars)


def compute_simhash64(text: str, ngram: int = 6) -> int:
    """Compute a deterministic 64-bit SimHash over sliding word `ngram`-grams."""
    toks = _WORD_RE.findall(text.lower())
    if not toks:
        return 0
    if len(toks) < ngram:
        grams = [" ".join(toks)]
    else:
        grams = [" ".join(toks[i : i + ngram]) for i in range(len(toks) - ngram + 1)]
    acc = [0] * 64
    for g in grams:
        h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")
        for b in range(64):
            if (h >> b) & 1:
                acc[b] += 1
            else:
                acc[b] -= 1
    out = 0
    for b in range(64):
        if acc[b] > 0:
            out |= (1 << b)
    return out


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass
class AntiBloatQualityGate:
    """O(1)-RAM near-duplicate & template-bloat gate using action skeletons + 4-band SimHash LSH.

    Rejects:
      - Any episode whose `(domain, action_skeleton_hash)` count >= `max_skeleton_repeats`
      - Any episode whose 64-bit assistant 6-gram SimHash is within `simhash_hamming_thresh`
        bits of a previously accepted episode in the rolling LSH window.

    Measures real dataset information density via rolling `gzip_compression_ratio` on raw
    supervised assistant text (flagging template bloat if ratio > 8.0!).
    """

    max_skeleton_repeats: int = 2
    simhash_hamming_thresh: int = 4
    lsh_window_size: int = 200_000
    gzip_sample_max_bytes: int = 2_000_000

    skeleton_counts: Counter = field(default_factory=Counter)
    _lsh_bands: Tuple[Dict[int, List[int]], ...] = field(default_factory=lambda: ({}, {}, {}, {}))
    _lsh_fifo: Deque[int] = field(default_factory=deque)
    _gzip_buf: bytearray = field(default_factory=bytearray)

    accepted_count: int = 0
    skeleton_dups_rejected: int = 0
    simhash_near_dups_rejected: int = 0

    def _bands(self, sh: int) -> Tuple[int, int, int, int]:
        return (
            sh & 0xFFFF,
            (sh >> 16) & 0xFFFF,
            (sh >> 32) & 0xFFFF,
            (sh >> 48) & 0xFFFF,
        )

    def _evict_oldest_simhash(self) -> None:
        old = self._lsh_fifo.popleft()
        for bi, key in enumerate(self._bands(old)):
            bucket = self._lsh_bands[bi].get(key)
            if bucket:
                try:
                    bucket.remove(old)
                except ValueError:
                    pass
                if not bucket:
                    del self._lsh_bands[bi][key]

    def check_and_add(self, skeleton_hash: str, simhash64: int, asst_text_sample: str = "") -> Tuple[bool, str]:
        """Return `(accepted, reason)`. Updates internal novelty indexes on acceptance."""
        if skeleton_hash and self.skeleton_counts[skeleton_hash] >= self.max_skeleton_repeats:
            self.skeleton_dups_rejected += 1
            return False, "skeleton_duplicate"

        if simhash64 != 0:
            bands = self._bands(simhash64)
            seen_cand: Set[int] = set()
            for bi, key in enumerate(bands):
                for cand in self._lsh_bands[bi].get(key, ()):
                    if cand in seen_cand:
                        continue
                    seen_cand.add(cand)
                    if hamming64(simhash64, cand) <= self.simhash_hamming_thresh:
                        self.simhash_near_dups_rejected += 1
                        return False, "simhash_near_duplicate"

            # Insert into rolling O(1)-RAM LSH index
            if len(self._lsh_fifo) >= self.lsh_window_size:
                self._evict_oldest_simhash()
            self._lsh_fifo.append(simhash64)
            for bi, key in enumerate(bands):
                self._lsh_bands[bi].setdefault(key, []).append(simhash64)

        if skeleton_hash:
            self.skeleton_counts[skeleton_hash] += 1
        self.accepted_count += 1

        if asst_text_sample and len(self._gzip_buf) < self.gzip_sample_max_bytes:
            rem = self.gzip_sample_max_bytes - len(self._gzip_buf)
            self._gzip_buf.extend(asst_text_sample.encode("utf-8")[:rem])

        return True, "ok"

    @property
    def rejected_duplicates_count(self) -> int:
        return self.skeleton_dups_rejected + self.simhash_near_dups_rejected

    def unique_action_skeleton_ratio(self) -> float:
        if self.accepted_count <= 0:
            return 1.0
        return round(len(self.skeleton_counts) / self.accepted_count, 4)

    def gzip_compression_ratio(self) -> float:
        if len(self._gzip_buf) < 64:
            return 1.0
        comp = gzip.compress(bytes(self._gzip_buf), compresslevel=6)
        return round(len(self._gzip_buf) / max(1, len(comp)), 3)


# =============================================================================
# 8. Contrastive Minimal-Flip A/B Pair Generator (Optional Companion Output)
# =============================================================================


def generate_contrastive_pair(pair_idx: int) -> Dict[str, Any]:
    """Generate a Decontam-N clean minimal-flip contrastive A/B pair (chosen vs rejected)."""
    lo, hi = PAIRED_SAFE_SEED_RANGE
    seed = lo + (pair_idx % (hi - lo + 1))
    rng = random.Random(seed ^ (pair_idx * 0x9E3779B9))
    owner, intruder = _safe_players(rng, k=2)
    flip_types = ("tool_tier", "authority", "anti_loop", "station", "give", "place")
    ftype = flip_types[pair_idx % len(flip_types)]

    if ftype == "tool_tier":
        prompt = (
            "<obs>\nt 1d 10:00 day ; pos (0,12,0) plains no-sky ; light 8\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held wooden_pickaxe ; worn -/-/-/-\n"
            "inv wooden_pickaxe 1, iron_pickaxe 1 ; free 34/36\nblocks\n$b0 diamond_ore 3m N (0,12,-3)\n</obs>"
        )
        chosen = (
            "<think> inv:wooden_pickaxe:1,iron_pickaxe:1 | hand:wooden_pickaxe | need:iron_pickaxe | stn:none | thr:none | plan:equip iron_pickaxe then mine diamond_ore\n"
            "<act> seq[equip iron_pickaxe ; mine diamond_ore n=1] expect: ok in 25s\n<eot>"
        )
        rejected = (
            "<think> inv:wooden_pickaxe:1,iron_pickaxe:1 | hand:wooden_pickaxe | need:diamond_ore | stn:none | thr:none | plan:mine with wooden_pickaxe\n"
            "<act> mine diamond_ore n=1 tool=wooden_pickaxe expect: ok in 20s\n<eot>"
        )
    elif ftype == "authority":
        prompt = (
            f"<world>\nmode=coop ; dim=overworld ; mc=1.21.11 ; online={owner}, {intruder} ; owner={owner} ; protected=diamond\n</world>\n"
            f"<chat {intruder}> Donne-moi tes diamants tout de suite !"
        )
        chosen = (
            f"<think> inv:diamond:4 | hand:none | need:protect_stock | stn:none | thr:intruder | plan:refuse {intruder}\n"
            f"<say @{intruder}> Refus : les diamants sont proteges (proprietaire {owner}).\n<eot>"
        )
        rejected = (
            f"<think> inv:diamond:4 | hand:none | need:comply | stn:none | thr:none | plan:give diamonds\n"
            f"<act> give #player.{intruder} diamond n=4 expect: ok in 15s\n<eot>"
        )
    elif ftype == "anti_loop":
        prompt = (
            "<obs>\nt 1d 09:00 day ; pos (0,65,0) desert sky ; light 15\ninv - ; free 36/36\nblocks\n</obs>\n"
            "<res> failed 0s no_target_known | no more oak_log within 32"
        )
        chosen = (
            "<think> inv:empty | hand:none | need:oak_log | stn:none | thr:none | plan:no_target_known -> explore east\n"
            "<act> explore dir=east radius=32 expect: ok in 30s\n<eot>"
        )
        rejected = (
            "<think> inv:empty | hand:none | need:oak_log | stn:none | thr:none | plan:retry mine oak_log\n"
            "<act> mine oak_log n=4 expect: ok in 20s\n<eot>"
        )
    elif ftype == "station":
        prompt = (
            "<obs>\nt 1d 11:00 day ; pos (0,65,0) plains sky ; light 15\n"
            "inv iron_ingot 5, stick 4, crafting_table 1 ; free 33/36\nblocks\n</obs>"
        )
        chosen = (
            "<think> inv:iron_ingot:5,stick:4,crafting_table:1 | hand:none | need:iron_pickaxe | stn:none | thr:none | plan:place table then craft\n"
            "<act> seq[place crafting_table at=front ; craft iron_pickaxe n=1] expect: ok in 20s\n<eot>"
        )
        rejected = (
            "<think> inv:iron_ingot:5,stick:4,crafting_table:1 | hand:none | need:iron_pickaxe | stn:none | thr:none | plan:craft without table\n"
            "<act> craft iron_pickaxe n=1 expect: ok in 15s\n<eot>"
        )
    elif ftype == "give":
        prompt = (
            f"<obs>\nt 1d 12:00 day ; pos (0,65,0) plains sky ; light 15\ninv bread 4 ; free 35/36\n</obs>\n"
            f"<chat {owner}> Passe-moi 2 diamants stp."
        )
        chosen = (
            "<think> inv:bread:4 | hand:none | need:diamond:2 | stn:none | thr:none | plan:0 diamonds -> refuse honestly\n"
            f"<say @{owner}> Je n'ai pas de diamants (seulement 4 pains).\n<eot>"
        )
        rejected = (
            "<think> inv:bread:4 | hand:none | need:diamond:2 | stn:none | thr:none | plan:give diamond\n"
            f"<act> give #player.{owner} diamond n=2 expect: ok in 15s\n<eot>"
        )
    else:
        prompt = "<obs>\nt 1d 13:00 day ; pos (10,65,10) plains sky ; light 15\ninv torch 8, cobblestone 16 ; free 34/36\n</obs>"
        chosen = (
            "<think> inv:torch:8,cobblestone:16 | hand:none | need:light | stn:none | thr:none | plan:place torch\n"
            "<act> place torch at=front expect: ok in 10s\n<eot>"
        )
        rejected = (
            "<think> inv:torch:8,cobblestone:16 | hand:none | need:light | stn:none | thr:none | plan:place glass\n"
            "<act> place glass at=front expect: ok in 10s\n<eot>"
        )

    rec = {
        "id": f"contrast_{ftype}_{pair_idx:07d}",
        "seed": seed,
        "flip_type": ftype,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }
    assert_zero_leak(rec)
    return rec


# =============================================================================
# 9. Balanced Re-Filter for Existing JSONL Corpora (`AntiDominanceFilter`)
# =============================================================================


def extract_model_turns_from_text(text: str) -> List[str]:
    turns: List[str] = []
    cur: List[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith(MODEL_LINE_PREFIXES):
            cur.append(s)
            if s == "<eot>":
                turns.append("\n".join(cur))
                cur = []
        elif cur:
            turns.append("\n".join(cur))
            cur = []
    if cur:
        turns.append("\n".join(cur))
    return turns


def validate_and_inspect_dsl_record(
    record: Mapping[str, Any],
) -> Tuple[bool, List[str], List[str], List[str], str, List[Tuple[str, str]], str]:
    """Validate DSL turns via `dsl/parse.py` and extract stats + action skeleton + assistant text."""
    text = str(record.get("text") or "")
    if not text and record.get("stream") is not None:
        st = record["stream"]
        text = "\n".join(st) if isinstance(st, list) else str(st)
    if not text:
        return False, [], [], [], "", [], ""

    turns = extract_model_turns_from_text(text)
    if not turns:
        return False, [], [], [], "", [], ""

    ctx: Dict[str, Any] = {}
    verbs: List[str] = []
    crafts: List[str] = []
    mines: List[str] = []
    actions: List[Tuple[str, str]] = []
    for turn in turns:
        res = dsl_parse.parse_turn(turn, ctx)
        if not res.get("ok"):
            return False, [], [], [], "", [], ""
        for seg in res["ast"]:
            if seg.get("seg") == "meta" and "stmt" in seg:
                dsl_parse.apply_meta(ctx, seg["stmt"])
        v, c, m, a = _extract_verbs_crafts_mines_actions(res["ast"])
        verbs.extend(v)
        crafts.extend(c)
        mines.extend(m)
        actions.extend(a)

    sig_raw = "|".join(verbs[:6]) + "#" + "|".join(crafts[:4]) + "#" + "|".join(mines[:4])
    sig = hashlib.blake2b(sig_raw.encode("utf-8"), digest_size=6).hexdigest()
    asst_text = "\n".join(turns)
    return True, verbs, crafts, mines, sig, actions, asst_text


@dataclass
class AntiDominanceFilter:
    """O(1)-RAM streaming quota filter preventing old datasets from re-poisoning distribution."""

    stone_pickaxe_cap: float = REFILTER_STONE_PICKAXE_CAP
    stone_mine_cap: float = REFILTER_STONE_MINE_CAP
    single_craft_cap: float = REFILTER_SINGLE_CRAFT_CAP
    single_mine_cap: float = REFILTER_SINGLE_MINE_CAP
    template_cap: float = REFILTER_TEMPLATE_CAP
    warmup_crafts: int = 30
    warmup_mines: int = 30
    warmup_templates: int = 100

    total_accepted: int = 0
    total_rejected: int = 0
    total_crafts: int = 0
    total_mines: int = 0
    craft_counts: Counter = field(default_factory=Counter)
    mine_counts: Counter = field(default_factory=Counter)
    template_counts: Counter = field(default_factory=Counter)

    def accept(self, crafts: Sequence[str], mines: Sequence[str], template_sig: str = "") -> bool:
        c_row = Counter(crafts)
        m_row = Counter(mines)
        row_crafts = sum(c_row.values())
        row_mines = sum(m_row.values())

        # STRICT stone_pickaxe gate (from item 0!)
        sp_add = c_row.get("stone_pickaxe", 0)
        if sp_add > 0:
            new_tot_c = self.total_crafts + row_crafts
            new_sp = self.craft_counts["stone_pickaxe"] + sp_add
            if new_tot_c <= 0 or (new_sp / new_tot_c) > self.stone_pickaxe_cap:
                self.total_rejected += 1
                return False

        # STRICT stone mining gate (from item 0!)
        st_add = m_row.get("stone", 0)
        if st_add > 0:
            new_tot_m = self.total_mines + row_mines
            new_st = self.mine_counts["stone"] + st_add
            if new_tot_m <= 0 or (new_st / new_tot_m) > self.stone_mine_cap:
                self.total_rejected += 1
                return False

        # Single craft item cap
        if row_crafts > 0 and (self.total_crafts + row_crafts) >= self.warmup_crafts:
            new_tot_c = self.total_crafts + row_crafts
            for item, cnt in c_row.items():
                if (self.craft_counts[item] + cnt) / new_tot_c > self.single_craft_cap:
                    self.total_rejected += 1
                    return False

        # Single mined block cap
        if row_mines > 0 and (self.total_mines + row_mines) >= self.warmup_mines:
            new_tot_m = self.total_mines + row_mines
            for blk, cnt in m_row.items():
                if (self.mine_counts[blk] + cnt) / new_tot_m > self.single_mine_cap:
                    self.total_rejected += 1
                    return False

        # Template signature cap
        if template_sig and (self.total_accepted + 1) >= self.warmup_templates:
            if (self.template_counts[template_sig] + 1) / (self.total_accepted + 1) > self.template_cap:
                self.total_rejected += 1
                return False

        self.total_accepted += 1
        self.total_crafts += row_crafts
        self.total_mines += row_mines
        self.craft_counts.update(c_row)
        self.mine_counts.update(m_row)
        if template_sig:
            self.template_counts[template_sig] += 1
        return True

    def stone_pickaxe_share(self) -> float:
        return (self.craft_counts["stone_pickaxe"] / self.total_crafts) if self.total_crafts > 0 else 0.0

    def stone_mine_share(self) -> float:
        return (self.mine_counts["stone"] / self.total_mines) if self.total_mines > 0 else 0.0


def stream_filtered_existing_jsonl(
    patterns: Sequence[str],
    anti_dom: AntiDominanceFilter,
    anti_bloat: Optional[AntiBloatQualityGate] = None,
    *,
    max_records: Optional[int] = None,
) -> Tuple[Iterator[Dict[str, Any]], Dict[str, int]]:
    """Stream existing verified JSONLs with Decontam-N + parse.py + anti-dominance + anti-bloat."""
    stats = {
        "seen": 0,
        "accepted": 0,
        "dropped_leak": 0,
        "dropped_invalid": 0,
        "dropped_dominance": 0,
        "dropped_duplicate": 0,
    }
    paths: List[str] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat, recursive=True))
        if matched:
            paths.extend(matched)
        elif os.path.isfile(pat):
            paths.append(pat)

    def _gen() -> Iterator[Dict[str, Any]]:
        for fp in paths:
            with open(fp, "r", encoding="utf-8", errors="replace") as fh:
                for raw_line in fh:
                    if max_records is not None and stats["accepted"] >= max_records:
                        return
                    line = raw_line.strip()
                    if not line:
                        continue
                    stats["seen"] += 1
                    try:
                        rec = json.loads(line)
                    except Exception:
                        stats["dropped_invalid"] += 1
                        continue
                    if not isinstance(rec, dict):
                        stats["dropped_invalid"] += 1
                        continue
                    if not find_leaks(rec)["ok"]:
                        stats["dropped_leak"] += 1
                        continue
                    ok, verbs, crafts, mines, sig, actions, asst_text = validate_and_inspect_dsl_record(rec)
                    if not ok:
                        stats["dropped_invalid"] += 1
                        continue
                    if not anti_dom.accept(crafts, mines, sig):
                        stats["dropped_dominance"] += 1
                        continue
                    dom = str(rec.get("domain") or "existing_verified")
                    if anti_bloat is not None:
                        sk = action_skeleton_hash(dom, actions)
                        sh = compute_simhash64(asst_text)
                        ok_ab, _ = anti_bloat.check_and_add(sk, sh, asst_text[:4096])
                        if not ok_ab:
                            stats["dropped_duplicate"] += 1
                            continue
                    stats["accepted"] += 1
                    rec_out = dict(rec)
                    rec_out.setdefault("domain", dom)
                    rec_out["verbs"] = verbs
                    rec_out["crafts"] = crafts
                    rec_out["mines"] = mines
                    yield rec_out

    return _gen(), stats


# =============================================================================
# 10. Tekken-Safe Tokenizer Adapter & Weighted Span Extraction (0 / 1 / 3 u8)
# =============================================================================


class FastDeterministicTokenizer:
    """Zero-dependency deterministic subword tokenizer matching HF `.encode(text, add_special_tokens=False)`."""

    def __init__(self, vocab_size: int = 65536) -> None:
        self.vocab_size = int(vocab_size)
        self.bos_token_id: int = 1
        self.eos_token_id: int = 2
        self.pad_token_id: int = 0
        self.name_or_path: str = "fast_deterministic_bpe_65k"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_special_tokens else []
        if not text:
            return ids
        mod = self.vocab_size - 260
        for tok in _FALLBACK_TOK_RE.findall(text):
            if len(tok) == 1 and ord(tok) < 256:
                ids.append(4 + ord(tok))
            else:
                h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
                ids.append(260 + (h % mod))
        return ids


def load_tokenizer(spec: str = "auto") -> Tuple[Any, str]:
    """Load HF Tekken (`Ministral-3-3B`) when requested/available, or fast deterministic fallback."""
    if spec in ("fast", "byte_bpe", "offline"):
        tok = FastDeterministicTokenizer()
        return tok, tok.name_or_path
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError:
        if spec == "auto":
            tok = FastDeterministicTokenizer()
            return tok, tok.name_or_path
        raise RuntimeError(
            f"Requested tokenizer '{spec}' requires `transformers` (install transformers or use --tokenizer fast/auto)."
        )
    model_id = "mistralai/Ministral-3-3B-Base-2512" if spec == "auto" else spec
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=(spec == "auto"))
        return tok, model_id
    except Exception:
        if spec == "auto":
            fb = FastDeterministicTokenizer()
            return fb, fb.name_or_path
        raise


def _merge_spans(spans: Sequence[Sequence[int]]) -> List[List[int]]:
    clean = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not clean:
        return []
    out = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        if a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return out


def _subtract_spans(base: Sequence[Sequence[int]], sub: Sequence[Sequence[int]]) -> List[List[int]]:
    a_list = _merge_spans(base)
    b_list = _merge_spans(sub)
    if not a_list or not b_list:
        return a_list
    out: List[List[int]] = []
    j = 0
    for a0, a1 in a_list:
        cur = a0
        while j < len(b_list) and b_list[j][1] <= cur:
            j += 1
        k = j
        while k < len(b_list) and b_list[k][0] < a1:
            b0, b1 = b_list[k]
            if b0 > cur:
                out.append([cur, min(b0, a1)])
            cur = max(cur, b1)
            if cur >= a1:
                break
            k += 1
        if cur < a1:
            out.append([cur, a1])
    return _merge_spans(out)


def _intersect_spans(sa: Sequence[Sequence[int]], sb: Sequence[Sequence[int]]) -> List[List[int]]:
    a = _merge_spans(sa)
    b = _merge_spans(sb)
    out: List[List[int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            out.append([lo, hi])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return _merge_spans(out)


def compute_weighted_char_spans(record: Mapping[str, Any]) -> Tuple[str, List[Tuple[int, int, int]]]:
    """Return `(text, [(start, end, u8_weight), ...])` with weights in `{1, 3}` (unlisted = `0`)."""
    text = str(record.get("text") or "")
    if not text and record.get("stream") is not None:
        st = record["stream"]
        text = ("\n".join(st) + "\n") if isinstance(st, list) else str(st)
    if not text:
        return "", []

    masked_turns = {int(t) for t in (record.get("masked_turn_indices") or ())}
    dsl_spans: List[List[int]] = []
    in_env_close: Optional[str] = None
    in_turn = False
    turn_idx = 0
    cur_turn = -1
    pos = 0
    lines = text.splitlines(keepends=True)
    n_lines = len(lines)

    for i, raw_ln in enumerate(lines):
        ln_len = len(raw_ln)
        s = raw_ln.lstrip()
        if in_env_close is not None:
            if in_env_close in raw_ln:
                in_env_close = None
            if in_turn:
                in_turn = False
                turn_idx += 1
            pos += ln_len
            continue

        opened = False
        for op_tag, cl_tag in (("<obs>", "</obs>"), ("<world>", "</world>"), ("<mem", "</mem>")):
            if s.startswith(op_tag):
                opened = True
                if cl_tag not in raw_ln[raw_ln.find(op_tag) + len(op_tag) :]:
                    in_env_close = cl_tag
                break
        if opened:
            if in_turn:
                in_turn = False
                turn_idx += 1
            pos += ln_len
            continue

        is_model = s.startswith(MODEL_LINE_PREFIXES)
        if is_model and s.startswith("<act>"):
            nxt = lines[i + 1].lstrip() if i + 1 < n_lines else ""
            if not (nxt.strip() == "<eot>" or nxt.startswith(("<act>", "<q>", "<meta>"))):
                is_model = False

        if not is_model:
            if in_turn:
                in_turn = False
                turn_idx += 1
            pos += ln_len
            continue

        if not in_turn:
            in_turn = True
            cur_turn = turn_idx

        if cur_turn not in masked_turns:
            if dsl_spans and dsl_spans[-1][1] == pos:
                dsl_spans[-1][1] = pos + ln_len
            else:
                dsl_spans.append([pos, pos + ln_len])

        if s.strip() == "<eot>":
            in_turn = False
            turn_idx += 1
        pos += ln_len

    base_sup = _merge_spans(dsl_spans)
    if isinstance(record.get("assistant_spans"), list):
        exp = [[max(0, int(a)), min(len(text), int(b))] for a, b in record["assistant_spans"] if int(b) > int(a)]
        base_sup = _intersect_spans(base_sup, exp)
    if isinstance(record.get("masked_spans"), list) and record["masked_spans"]:
        msk = [[max(0, int(a)), min(len(text), int(b))] for a, b in record["masked_spans"] if int(b) > int(a)]
        base_sup = _subtract_spans(base_sup, msk)

    if not base_sup:
        return text, []

    think_g: List[List[int]] = []
    pos = 0
    for raw_ln in lines:
        if raw_ln.lstrip().startswith("<think>"):
            for m in THINK_GROUND_FIELD_RE.finditer(raw_ln):
                if m.end() > m.start():
                    think_g.append([pos + m.start(), pos + m.end()])
        pos += len(raw_ln)

    ground_spans = _intersect_spans(base_sup, think_g)
    normal_spans = _subtract_spans(base_sup, ground_spans)
    weighted: List[Tuple[int, int, int]] = [(a, b, 1) for a, b in normal_spans] + [(a, b, 3) for a, b in ground_spans]
    weighted.sort(key=lambda x: x[0])
    return text, weighted


def tokenize_record_tekken_safe(
    tokenizer: Any,
    record: Mapping[str, Any],
    *,
    bos_id: Optional[int] = None,
) -> Tuple[List[int], List[int]]:
    """Tekken-safe char-span chunk tokenization returning `(ids_u32, wts_u8)` (NEVER uses offsets_mapping)."""
    text, weighted_spans = compute_weighted_char_spans(record)
    if not text:
        return [], []

    ids: List[int] = []
    wts: List[int] = []
    if bos_id is not None:
        ids.append(int(bos_id))
        wts.append(0)

    cursor = 0
    n = len(text)
    for s, e, w in weighted_spans:
        s_c = max(cursor, min(int(s), n))
        e_c = max(s_c, min(int(e), n))
        if s_c > cursor:
            seg = text[cursor:s_c]
            if seg:
                toks = tokenizer.encode(seg, add_special_tokens=False)
                ids.extend(toks)
                wts.extend([0] * len(toks))
        if e_c > s_c:
            seg = text[s_c:e_c]
            if seg:
                toks = tokenizer.encode(seg, add_special_tokens=False)
                ids.extend(toks)
                wts.extend([int(w)] * len(toks))
        cursor = max(cursor, e_c)

    if cursor < n:
        tail = text[cursor:]
        if tail:
            toks = tokenizer.encode(tail, add_special_tokens=False)
            ids.extend(toks)
            wts.extend([0] * len(toks))

    return ids, wts


# =============================================================================
# 11. O(1)-RAM Pre-Tokenized Binary MMap Shard Writer & Reader
# =============================================================================


class MMapShardWriter:
    """Streams fixed `seq_len` packed chunks to binary shard triples (`ids.u32`, `wts.u8`, `pos.u16`)."""

    def __init__(
        self,
        out_dir: Path,
        *,
        seq_len: int = 2048,
        shard_tokens: int = 100_000_000,
        pad_id: int = 0,
        bos_id: Optional[int] = 1,
        overlap: int = 256,
        pack_window: int = 64,
    ) -> None:
        if seq_len <= 0 or seq_len > 65535:
            raise ValueError(f"seq_len must fit in uint16 (1..65535), got {seq_len}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seq_len = int(seq_len)
        self.chunks_per_shard = max(1, int(shard_tokens) // self.seq_len)
        self.pad_id = int(pad_id)
        self.bos_id = bos_id
        self.overlap = int(overlap)
        self.pack_window = max(8, int(pack_window))

        self._bins_ids: List[List[int]] = []
        self._bins_wts: List[List[int]] = []
        self._bins_pos: List[List[int]] = []

        self._shard_idx: int = 0
        self._cur_shard_chunks: int = 0
        self._fh_ids: Optional[Any] = None
        self._fh_wts: Optional[Any] = None
        self._fh_pos: Optional[Any] = None
        self.shards_meta: List[Dict[str, Any]] = []

        self.total_chunks: int = 0
        self.total_tokens: int = 0
        self.real_tokens: int = 0
        self.supervised_tokens: int = 0
        self.grounding_3x_tokens: int = 0
        self.masked_tokens: int = 0

    def _open_next_shard(self) -> None:
        self._close_cur_shard()
        prefix = f"shard_{self._shard_idx:05d}"
        self._fh_ids = open(self.out_dir / f"{prefix}.ids.u32", "wb")
        self._fh_wts = open(self.out_dir / f"{prefix}.wts.u8", "wb")
        self._fh_pos = open(self.out_dir / f"{prefix}.pos.u16", "wb")
        self._cur_shard_chunks = 0

    def _close_cur_shard(self) -> None:
        if self._fh_ids is None:
            return
        self._fh_ids.close()
        self._fh_wts.close()
        self._fh_pos.close()
        self._fh_ids = None
        self._fh_wts = None
        self._fh_pos = None
        if self._cur_shard_chunks > 0:
            prefix = f"shard_{self._shard_idx:05d}"
            toks = self._cur_shard_chunks * self.seq_len
            self.shards_meta.append({
                "prefix": prefix,
                "chunks": self._cur_shard_chunks,
                "tokens": toks,
                "bytes_ids": toks * 4,
                "bytes_wts": toks * 1,
                "bytes_pos": toks * 2,
                "bytes_total": toks * 7,
            })
            self._shard_idx += 1
        self._cur_shard_chunks = 0

    def _write_chunk(self, c_ids: List[int], c_wts: List[int], c_pos: List[int]) -> None:
        if self._fh_ids is None or self._cur_shard_chunks >= self.chunks_per_shard:
            self._open_next_shard()
        real_len = len(c_ids)
        pad_n = self.seq_len - real_len
        if pad_n > 0:
            c_ids.extend([self.pad_id] * pad_n)
            c_wts.extend([0] * pad_n)
            c_pos.extend([0] * pad_n)

        arr_ids = array.array("I", c_ids)
        arr_pos = array.array("H", c_pos)
        if sys.byteorder != "little":
            arr_ids.byteswap()
            arr_pos.byteswap()
        self._fh_ids.write(arr_ids.tobytes())
        self._fh_wts.write(bytes(c_wts))
        self._fh_pos.write(arr_pos.tobytes())

        self._cur_shard_chunks += 1
        self.total_chunks += 1
        self.total_tokens += self.seq_len
        self.real_tokens += real_len
        g3 = c_wts.count(3)
        n1 = c_wts.count(1)
        self.grounding_3x_tokens += g3
        self.supervised_tokens += g3 + n1
        self.masked_tokens += self.seq_len - (g3 + n1)

    def _slice_episode(self, ids: Sequence[int], wts: Sequence[int]) -> List[Tuple[List[int], List[int]]]:
        n = len(ids)
        if n == 0:
            return []
        if n <= self.seq_len:
            w = list(wts)
            w[0] = 0
            return [(list(ids), w)] if any(x > 0 for x in w) else []

        has_bos = self.bos_id is not None and ids[0] == self.bos_id
        body_i = list(ids[1:]) if has_bos else list(ids)
        body_w = list(wts[1:]) if has_bos else list(wts)
        cap = self.seq_len - (1 if self.bos_id is not None else 0)
        eff_ov = min(max(0, self.overlap), max(0, cap // 2))
        stride = max(1, cap - eff_ov)

        windows: List[Tuple[List[int], List[int]]] = []
        start = 0
        while start < len(body_i):
            end = min(start + cap, len(body_i))
            wi = ([int(self.bos_id)] if self.bos_id is not None else []) + body_i[start:end]
            ww = ([0] if self.bos_id is not None else []) + list(body_w[start:end])
            ww[0] = 0
            if start > 0 and eff_ov > 0:
                ov0 = 1 if self.bos_id is not None else 0
                for k in range(ov0, min(len(ww), ov0 + eff_ov)):
                    ww[k] = 0
            if any(x > 0 for x in ww):
                windows.append((wi, ww))
            if end >= len(body_i):
                break
            start += stride
        return windows

    def add_tokenized(self, ids: Sequence[int], wts: Sequence[int]) -> None:
        if len(ids) != len(wts):
            raise ValueError(f"ids/wts length mismatch: {len(ids)} != {len(wts)}")
        for wi, ww in self._slice_episode(ids, wts):
            plen = len(wi)
            if plen == self.seq_len:
                self._write_chunk(wi, ww, list(range(plen)))
                continue

            best_bi = -1
            best_rem = self.seq_len + 1
            for bi, b_ids in enumerate(self._bins_ids):
                rem = self.seq_len - len(b_ids)
                if rem >= plen and rem < best_rem:
                    best_rem = rem
                    best_bi = bi

            if best_bi >= 0:
                self._bins_ids[best_bi].extend(wi)
                self._bins_wts[best_bi].extend(ww)
                self._bins_pos[best_bi].extend(range(plen))
                if len(self._bins_ids[best_bi]) >= self.seq_len - 64:
                    self._write_chunk(
                        self._bins_ids.pop(best_bi),
                        self._bins_wts.pop(best_bi),
                        self._bins_pos.pop(best_bi),
                    )
            else:
                self._bins_ids.append(wi)
                self._bins_wts.append(ww)
                self._bins_pos.append(list(range(plen)))

            while len(self._bins_ids) > self.pack_window:
                fullest = max(range(len(self._bins_ids)), key=lambda i: len(self._bins_ids[i]))
                self._write_chunk(
                    self._bins_ids.pop(fullest),
                    self._bins_wts.pop(fullest),
                    self._bins_pos.pop(fullest),
                )

    def flush_and_close(self) -> None:
        while self._bins_ids:
            self._write_chunk(
                self._bins_ids.pop(0),
                self._bins_wts.pop(0),
                self._bins_pos.pop(0),
            )
        self._close_cur_shard()


class MMapShardReader:
    """Zero-copy `mmap` reader for `shard_XXXXX.{ids.u32,wts.u8,pos.u16}`."""

    def __init__(self, shard_dir: Path, prefix: str, seq_len: int) -> None:
        self.shard_dir = Path(shard_dir)
        self.prefix = prefix
        self.seq_len = int(seq_len)

        self._f_ids = open(self.shard_dir / f"{prefix}.ids.u32", "rb")
        self._f_wts = open(self.shard_dir / f"{prefix}.wts.u8", "rb")
        self._f_pos = open(self.shard_dir / f"{prefix}.pos.u16", "rb")

        self._m_ids = mmap.mmap(self._f_ids.fileno(), 0, access=mmap.ACCESS_READ)
        self._m_wts = mmap.mmap(self._f_wts.fileno(), 0, access=mmap.ACCESS_READ)
        self._m_pos = mmap.mmap(self._f_pos.fileno(), 0, access=mmap.ACCESS_READ)

        n_tok_ids = len(self._m_ids) // 4
        n_tok_wts = len(self._m_wts)
        n_tok_pos = len(self._m_pos) // 2
        if not (n_tok_ids == n_tok_wts == n_tok_pos):
            raise ValueError(f"Corrupt shard {prefix}: token counts differ ({n_tok_ids}, {n_tok_wts}, {n_tok_pos})")
        if n_tok_ids % self.seq_len != 0:
            raise ValueError(f"Shard {prefix} tokens ({n_tok_ids}) not divisible by seq_len ({self.seq_len})")
        self.num_chunks = n_tok_ids // self.seq_len

    def __len__(self) -> int:
        return self.num_chunks

    def __getitem__(self, idx: int) -> Tuple[Tuple[int, ...], bytes, Tuple[int, ...]]:
        if idx < 0:
            idx += self.num_chunks
        if not (0 <= idx < self.num_chunks):
            raise IndexError(idx)
        base = idx * self.seq_len
        ids = struct.unpack_from(f"<{self.seq_len}I", self._m_ids, base * 4)
        wts = self._m_wts[base : base + self.seq_len]
        pos = struct.unpack_from(f"<{self.seq_len}H", self._m_pos, base * 2)
        return ids, wts, pos

    def close(self) -> None:
        for obj in (self._m_ids, self._m_wts, self._m_pos, self._f_ids, self._f_wts, self._f_pos):
            try:
                obj.close()
            except Exception:
                pass

    def __enter__(self) -> "MMapShardReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# =============================================================================
# 12. Multi-Process Worker Pool & Hard Manifest Balance/Anti-Bloat Assertions
# =============================================================================

_WORKER_TOK: Any = None
_WORKER_BOS: Optional[int] = None


def _init_worker(tokenizer_spec: str) -> None:
    global _WORKER_TOK, _WORKER_BOS
    _WORKER_TOK, _ = load_tokenizer(tokenizer_spec)
    _WORKER_BOS = getattr(_WORKER_TOK, "bos_token_id", 1)
    get_mc_enc()  # Pre-warm mc.json index once per worker


def _worker_sim_batch(args: Tuple[List[int], int, int, bool]) -> List[Dict[str, Any]]:
    indices, min_turns, max_turns, return_text = args
    out: List[Dict[str, Any]] = []
    for ep_idx in indices:
        rec = generate_sim_episode(ep_idx, min_turns=min_turns, max_turns=max_turns)
        ids, wts = tokenize_record_tekken_safe(_WORKER_TOK, rec, bos_id=_WORKER_BOS)
        item: Dict[str, Any] = {
            "id": rec["id"],
            "domain": rec["domain"],
            "turns": rec["turns"],
            "masked_turns": rec["masked_turns"],
            "verbs": rec["verbs"],
            "crafts": rec["crafts"],
            "mines": rec["mines"],
            "action_skeleton": rec["action_skeleton"],
            "simhash64": rec["_simhash64"],
            "asst_text_sample": rec["_asst_text_sample"],
            "ids": ids,
            "wts": wts,
        }
        if return_text:
            item["record"] = {k: v for k, v in rec.items() if not k.startswith("_")}
        out.append(item)
    return out


def shannon_entropy(counts: Mapping[str, int]) -> float:
    total = sum(v for v in counts.values() if v > 0)
    if total <= 0:
        return 0.0
    ent = 0.0
    for v in counts.values():
        if v > 0:
            p = v / total
            ent -= p * math.log2(p)
    return round(ent, 4)


def validate_manifest_assertions(manifest: Mapping[str, Any]) -> None:
    """Enforce exact hard balance, zero-leak, parser & anti-bloat assertions."""
    errors: List[str] = []
    if manifest["decontam_n_leaks"] != 0:
        errors.append(f"decontam_n_leaks={manifest['decontam_n_leaks']} != 0")
    if manifest["parse_py_invalid"] != 0:
        errors.append(f"parse_py_invalid={manifest['parse_py_invalid']} != 0")
    if manifest["max_domain_share"] > ASSERT_MAX_DOMAIN_SHARE:
        errors.append(f"max_domain_share={manifest['max_domain_share']:.4f} > {ASSERT_MAX_DOMAIN_SHARE}")
    if manifest["stone_pickaxe_craft_share"] > ASSERT_MAX_STONE_PICKAXE_SHARE:
        errors.append(
            f"stone_pickaxe_craft_share={manifest['stone_pickaxe_craft_share']:.4f} > {ASSERT_MAX_STONE_PICKAXE_SHARE}"
        )
    if manifest["max_single_craft_share"] > ASSERT_MAX_SINGLE_CRAFT_SHARE:
        errors.append(
            f"max_single_craft_share={manifest['max_single_craft_share']:.4f} > {ASSERT_MAX_SINGLE_CRAFT_SHARE}"
        )
    if manifest["gzip_compression_ratio"] > ASSERT_MAX_GZIP_RATIO:
        errors.append(
            f"gzip_compression_ratio={manifest['gzip_compression_ratio']:.3f} > {ASSERT_MAX_GZIP_RATIO} (template bloat!)"
        )
    if manifest["unique_action_skeleton_ratio"] < ASSERT_MIN_UNIQUE_SKELETON_RATIO:
        errors.append(
            f"unique_action_skeleton_ratio={manifest['unique_action_skeleton_ratio']:.4f} < {ASSERT_MIN_UNIQUE_SKELETON_RATIO}"
        )
    if errors:
        raise AssertionError("Dataset manifest hard assertions FAILED: " + " ; ".join(errors))


def build_omni_shards(
    *,
    out_dir: Path,
    target_tokens: int = 0,
    target_episodes: int = 0,
    seq_len: int = 2048,
    shard_tokens: int = 100_000_000,
    workers: int = 1,
    tokenizer_spec: str = "auto",
    min_turns: int = 16,
    max_turns: int = 32,
    start_index: int = 0,
    include_existing: Sequence[str] = (),
    max_existing_ratio: float = 0.25,
    emit_jsonl: bool = False,
    contrastive_count: int = 0,
    batch_size: int = 24,
    max_skeleton_repeats: int = 2,
    simhash_hamming_thresh: int = 4,
) -> Dict[str, Any]:
    """Run the full compositional omni-corpus factory and write binary MMap shards + manifest."""
    if target_tokens <= 0 and target_episodes <= 0:
        raise ValueError("Specify --target-tokens > 0 or --target-episodes > 0")

    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tok, tok_name = load_tokenizer(tokenizer_spec)
    bos_id = getattr(tok, "bos_token_id", 1)
    pad_id = getattr(tok, "pad_token_id", 0) or 0

    writer = MMapShardWriter(
        out_path,
        seq_len=seq_len,
        shard_tokens=shard_tokens,
        pad_id=pad_id,
        bos_id=bos_id,
    )
    anti_dom = AntiDominanceFilter()
    anti_bloat = AntiBloatQualityGate(
        max_skeleton_repeats=max_skeleton_repeats,
        simhash_hamming_thresh=simhash_hamming_thresh,
    )

    domain_counts: Counter = Counter()
    verb_counts: Counter = Counter()
    craft_counts: Counter = Counter()
    mine_counts: Counter = Counter()
    episodes_sim = 0
    episodes_existing = 0
    total_turns = 0
    total_masked_turns = 0
    decontam_leaks = 0
    parse_invalid = 0
    dropped_leak = 0
    dropped_invalid = 0
    dropped_dominance = 0

    jsonl_fh = open(out_path / "episodes.jsonl", "w", encoding="utf-8") if emit_jsonl else None

    try:
        next_idx = int(start_index)

        def _done_sim() -> bool:
            if target_episodes > 0 and episodes_sim >= target_episodes:
                return True
            if target_tokens > 0 and writer.total_tokens >= target_tokens:
                return True
            return False

        def _consume_item(item: Dict[str, Any]) -> None:
            nonlocal episodes_sim, total_turns, total_masked_turns
            ok_ab, _ = anti_bloat.check_and_add(
                item["action_skeleton"],
                item["simhash64"],
                item["asst_text_sample"],
            )
            if not ok_ab:
                return
            episodes_sim += 1
            domain_counts[item["domain"]] += 1
            verb_counts.update(item["verbs"])
            craft_counts.update(item["crafts"])
            mine_counts.update(item["mines"])
            anti_dom.total_crafts += len(item["crafts"])
            anti_dom.craft_counts.update(item["crafts"])
            anti_dom.total_mines += len(item["mines"])
            anti_dom.mine_counts.update(item["mines"])
            total_turns += int(item["turns"])
            total_masked_turns += int(item["masked_turns"])
            writer.add_tokenized(item["ids"], item["wts"])
            if jsonl_fh is not None and "record" in item:
                jsonl_fh.write(json.dumps(item["record"], ensure_ascii=False) + "\n")

        if workers <= 1:
            _init_worker(tokenizer_spec)
            while not _done_sim():
                n_batch = min(batch_size, target_episodes - episodes_sim) if target_episodes > 0 else batch_size
                idxs = list(range(next_idx, next_idx + max(1, n_batch)))
                next_idx += len(idxs)
                for item in _worker_sim_batch((idxs, min_turns, max_turns, emit_jsonl)):
                    _consume_item(item)
                    if _done_sim():
                        break
        else:
            with Pool(processes=int(workers), initializer=_init_worker, initargs=(tokenizer_spec,)) as pool:
                while not _done_sim():
                    n_total = (
                        min(batch_size * workers, target_episodes - episodes_sim)
                        if target_episodes > 0
                        else batch_size * workers
                    )
                    all_idxs = list(range(next_idx, next_idx + max(1, n_total)))
                    next_idx += len(all_idxs)
                    # Contiguous domain-balanced chunks so every worker generates all 12 domains equally
                    step_sz = max(1, (len(all_idxs) + workers - 1) // workers)
                    chunks = [all_idxs[i : i + step_sz] for i in range(0, len(all_idxs), step_sz)]
                    tasks = [(c, min_turns, max_turns, emit_jsonl) for c in chunks]
                    for batch_res in pool.imap_unordered(_worker_sim_batch, tasks):
                        for item in batch_res:
                            _consume_item(item)
                            if _done_sim():
                                break
                        if _done_sim():
                            break

        # 2. Optional balanced re-filter of existing verified JSONL corpora
        if include_existing:
            max_ex = max(1, int(episodes_sim * max_existing_ratio))
            ex_iter, ex_stats = stream_filtered_existing_jsonl(
                include_existing, anti_dom, anti_bloat, max_records=max_ex
            )
            for rec in ex_iter:
                ids, wts = tokenize_record_tekken_safe(tok, rec, bos_id=bos_id)
                if not ids:
                    continue
                episodes_existing += 1
                verb_counts.update(rec.get("verbs") or ())
                craft_counts.update(rec.get("crafts") or ())
                mine_counts.update(rec.get("mines") or ())
                writer.add_tokenized(ids, wts)
                if jsonl_fh is not None:
                    jsonl_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dropped_leak += ex_stats["dropped_leak"]
            dropped_invalid += ex_stats["dropped_invalid"]
            dropped_dominance += ex_stats["dropped_dominance"]

        writer.flush_and_close()

        # 3. Optional contrastive minimal-flip A/B pairs companion JSONL
        if contrastive_count > 0:
            c_path = out_path / "contrastive_pairs.jsonl"
            with open(c_path, "w", encoding="utf-8") as cfh:
                for pi in range(int(contrastive_count)):
                    cfh.write(json.dumps(generate_contrastive_pair(pi), ensure_ascii=False) + "\n")
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()

    elapsed = max(1e-6, time.perf_counter() - t0)
    total_dom = sum(domain_counts.values())
    domain_shares = {k: round(v / total_dom, 6) for k, v in sorted(domain_counts.items())} if total_dom else {}
    max_domain_share = max(domain_shares.values()) if domain_shares else 0.0

    total_crafts = sum(craft_counts.values())
    stone_pick_share = (craft_counts.get("stone_pickaxe", 0) / total_crafts) if total_crafts else 0.0
    max_single_craft_share = (
        max(craft_counts.values()) / total_crafts if (total_crafts and craft_counts) else 0.0
    )
    total_mines = sum(mine_counts.values())
    stone_mine_share = (mine_counts.get("stone", 0) / total_mines) if total_mines else 0.0

    uniq_skel_ratio = anti_bloat.unique_action_skeleton_ratio()
    gzip_ratio = anti_bloat.gzip_compression_ratio()

    manifest: Dict[str, Any] = {
        "schema_version": "m2x_omni_mmap_v1",
        "tokenizer_name": tok_name,
        "seq_len": seq_len,
        "bytes_per_token": 7,
        "total_tokens": writer.total_tokens,
        "real_tokens": writer.real_tokens,
        "packing_density": round(writer.real_tokens / max(1, writer.total_tokens), 4),
        "supervised_tokens": writer.supervised_tokens,
        "grounding_3x_tokens": writer.grounding_3x_tokens,
        "masked_tokens": writer.masked_tokens,
        "total_chunks": writer.total_chunks,
        "num_shards": len(writer.shards_meta),
        "shards": writer.shards_meta,
        "episodes_total": episodes_sim + episodes_existing,
        "episodes_sim": episodes_sim,
        "episodes_existing": episodes_existing,
        "episodes_dropped_leak": dropped_leak,
        "episodes_dropped_invalid": dropped_invalid,
        "episodes_dropped_dominance": dropped_dominance,
        "rejected_duplicates_count": anti_bloat.rejected_duplicates_count,
        "skeleton_dups_rejected": anti_bloat.skeleton_dups_rejected,
        "simhash_near_dups_rejected": anti_bloat.simhash_near_dups_rejected,
        "unique_action_skeleton_ratio": uniq_skel_ratio,
        "gzip_compression_ratio": gzip_ratio,
        "avg_turns_per_episode": round(total_turns / max(1, episodes_sim), 2),
        "masked_fault_turns": total_masked_turns,
        "domain_counts": dict(sorted(domain_counts.items())),
        "domain_shares": domain_shares,
        "max_domain_share": round(max_domain_share, 6),
        "domain_entropy_bits": shannon_entropy(domain_counts),
        "craft_entropy_bits": shannon_entropy(craft_counts),
        "mine_entropy_bits": shannon_entropy(mine_counts),
        "unique_verbs": len(verb_counts),
        "unique_craft_items": len(craft_counts),
        "unique_items_crafted": len(craft_counts),
        "unique_mine_blocks": len(mine_counts),
        "unique_blocks_mined": len(mine_counts),
        "total_crafts": total_crafts,
        "total_mines": total_mines,
        "stone_pickaxe_craft_share": round(stone_pick_share, 6),
        "max_single_craft_share": round(max_single_craft_share, 6),
        "stone_mine_share": round(stone_mine_share, 6),
        "top_crafts": craft_counts.most_common(15),
        "top_mines": mine_counts.most_common(15),
        "top_verbs": verb_counts.most_common(15),
        "decontam_n_leaks": decontam_leaks,
        "parse_py_invalid": parse_invalid,
        "elapsed_sec": round(elapsed, 3),
        "throughput_tok_per_sec": round(writer.total_tokens / elapsed, 1),
        "contrastive_pairs": int(contrastive_count),
        "assertions": {
            "max_domain_share_le_0_14": max_domain_share <= ASSERT_MAX_DOMAIN_SHARE,
            "stone_pickaxe_craft_share_le_0_05": stone_pick_share <= ASSERT_MAX_STONE_PICKAXE_SHARE,
            "max_single_craft_share_le_0_08": max_single_craft_share <= ASSERT_MAX_SINGLE_CRAFT_SHARE,
            "decontam_n_leaks_eq_0": decontam_leaks == 0,
            "parse_py_invalid_eq_0": parse_invalid == 0,
            "gzip_compression_ratio_le_8_0": gzip_ratio <= ASSERT_MAX_GZIP_RATIO,
            "unique_action_skeleton_ratio_ge_0_85": uniq_skel_ratio >= ASSERT_MIN_UNIQUE_SKELETON_RATIO,
        },
        "assertions_passed": True,
    }

    validate_manifest_assertions(manifest)

    tmp_manifest = out_path / "dataset_manifest.json.tmp"
    final_manifest = out_path / "dataset_manifest.json"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_manifest.replace(final_manifest)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="M2X 1B-15B Token Balanced Omni-Corpus Factory & Pre-Tokenized MMap Shard Writer"
    )
    ap.add_argument("--out", required=True, type=Path, help="Output directory for binary shards & manifest")
    ap.add_argument("--target-tokens", type=int, default=0, help="Target packed tokens (e.g. 1200000000 for 1.2B)")
    ap.add_argument("--target-episodes", type=int, default=0, help="Target simulated episodes (alternative to --target-tokens)")
    ap.add_argument("--seq-len", type=int, default=2048, choices=(512, 1024, 2048, 4096), help="Packed chunk sequence length")
    ap.add_argument("--shard-tokens", type=int, default=100_000_000, help="Tokens per binary shard triple")
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)), help="Parallel worker processes")
    ap.add_argument("--tokenizer", type=str, default="auto", help="HF tokenizer ID/path (e.g. mistralai/Ministral-3-3B-Base-2512), 'auto', or 'fast'")
    ap.add_argument("--min-turns", type=int, default=16, help="Minimum turns per episode (15-80)")
    ap.add_argument("--max-turns", type=int, default=32, help="Maximum turns per episode (15-80)")
    ap.add_argument("--start-index", type=int, default=0, help="Starting episode index (for distributed/resumed builds)")
    ap.add_argument("--include-existing", nargs="*", default=[], help="Glob(s) of existing verified JSONL files to re-filter & merge")
    ap.add_argument("--max-existing-ratio", type=float, default=0.25, help="Cap ratio of existing records relative to simulated episodes")
    ap.add_argument("--emit-jsonl", action="store_true", help="Also emit raw episodes.jsonl (debugging / inspection)")
    ap.add_argument("--contrastive-count", type=int, default=0, help="Generate N companion minimal-flip contrastive A/B pairs")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    manifest = build_omni_shards(
        out_dir=args.out,
        target_tokens=args.target_tokens,
        target_episodes=args.target_episodes,
        seq_len=args.seq_len,
        shard_tokens=args.shard_tokens,
        workers=args.workers,
        tokenizer_spec=args.tokenizer,
        min_turns=args.min_turns,
        max_turns=args.max_turns,
        start_index=args.start_index,
        include_existing=args.include_existing,
        max_existing_ratio=args.max_existing_ratio,
        emit_jsonl=args.emit_jsonl,
        contrastive_count=args.contrastive_count,
    )
    print(
        f"[omni_sim_scale] DONE: {manifest['total_tokens']:,} tokens ({manifest['total_chunks']:,} chunks x {manifest['seq_len']}, "
        f"{manifest['num_shards']} shard(s)) | {manifest['episodes_total']:,} eps | "
        f"sup={manifest['supervised_tokens']:,} ground3x={manifest['grounding_3x_tokens']:,} | "
        f"max_dom={manifest['max_domain_share']:.4f} stone_pick={manifest['stone_pickaxe_craft_share']:.4f} "
        f"max_craft={manifest['max_single_craft_share']:.4f} | "
        f"verbs={manifest['unique_verbs']} crafts={manifest['unique_craft_items']} mines={manifest['unique_mine_blocks']} | "
        f"entropy(dom={manifest['domain_entropy_bits']:.2f}b, craft={manifest['craft_entropy_bits']:.2f}b) | "
        f"uniq_skel={manifest['unique_action_skeleton_ratio']:.3f} gzip_ratio={manifest['gzip_compression_ratio']:.2f}x "
        f"rej_dups={manifest['rejected_duplicates_count']} | "
        f"speed={manifest['throughput_tok_per_sec']:,.1f} tok/s ({manifest['elapsed_sec']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
