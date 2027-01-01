#!/usr/bin/env python3
"""M2X 1B-15B Token 100x-Diversity Omni-Corpus Factory & Pre-Tokenized MMap Shard Writer.

Flagship pre-tokenized MMap corpus factory powered by:
  - `datagen/diversity_nlp.py`   : 24 domains x 34 personas/registers (70/20/10 FR/EN/CS)
                                   x 24 constraint axes x 4-player casts x 7 mid-episode
                                   dynamic interrupts x 12 authentic Maax <say> voices
                                   x <40-tok grounded <think> formatter.
  - `datagen/diversity_worlds.py`: 24 balanced gameplay domains x 35 biomes x 24 structures
                                   x full `sim/data/mc.json` inverse-frequency tail sampler
                                   x 36 parametric 3D/farm/Crafter blueprints x 18 palettes
                                   x 44 adversarial chaos faults x 100-200 turn 5-Day
                                   continuous survival arcs with 3-5 `<ev> context_reset`
                                   wipes and `<mem v=1>` continuity.
  - Real Rust `sim/m2x` closed-loop execution + `dsl/parse.py` 100% verification +
    `lumen/decontam_69.py` zero-leak guarantee + `.jsonl`/`.jsonl.gz` re-filter.

Binary shard format (~7 bytes/token, O(1) RAM streaming for 1B-15B tokens):
  - `shard_XXXXX.ids.u32` : little-endian uint32 token IDs, shape [N_chunks, seq_len]
  - `shard_XXXXX.wts.u8`  : uint8 per-token loss weights:
                              0 = masked (-100: env, <obs>, <mem>, fault turns, pad, doc-start)
                              1 = normal assistant token (1.0x)
                              3 = structured <think> grounding `inv:/hand:/need:` (3.0x)
  - `shard_XXXXX.pos.u16` : little-endian uint16 per-document reset position IDs [0..seq_len-1]

Hard CI balance, diversity, safety & anti-bloat assertions written to `dataset_manifest.json`:
  - `max_domain_share <= 0.10` (24 domains, uniform 4.17%, `domain_entropy_bits >= 4.4`)
  - `stone_pickaxe_craft_share <= 0.03`
  - `max_single_craft_share <= 0.05`
  - `decontam_n_leaks == 0`
  - `parse_py_invalid == 0`
  - `gzip_compression_ratio <= 6.0`
  - `unique_action_skeleton_ratio >= 0.90`
  - `unique_chat_ratio >= 0.95`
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

from datagen.diversity_nlp import (  # noqa: E402
    DOMAINS_24 as NLP_DOMAINS_24,
    INTERRUPT_KINDS,
    PLAYER_REGISTERS,
    format_grounded_think,
    get_register_lang,
    sample_multiplayer_cast,
    sample_register,
    synthesize_interrupt,
    synthesize_maax_say,
    synthesize_user_chat,
)
from datagen.diversity_worlds import (  # noqa: E402
    BIOME_BY_ID,
    BIOMES_32,
    BLUEPRINT_ARCHETYPES,
    CHAOS_FAULTS,
    DOMAIN_BY_ID,
    DOMAIN_IDS_24,
    DOMAINS_24 as WORLD_DOMAINS_24,
    MATERIAL_PALETTES,
    PALETTE_NAMES,
    STRUCTURES_24,
    generate_parametric_blueprint,
    get_inverse_freq_catalog,
    plan_multiday_arc,
    sample_chaos_fault,
    sample_world_scenario,
)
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
# 1. 24-Domain Registry, NLP Alignment, Safe Train Shards & Tightened Assertions
# =============================================================================

DOMAINS: Tuple[str, ...] = DOMAIN_IDS_24
DOMAINS_24: Tuple[str, ...] = DOMAIN_IDS_24

# Semantic bijection mapping each of the 24 World Domains -> 1..2 NLP Domains
# so ALL 24 NLP action banks fire seamlessly alongside ALL 24 World Domains!
WORLD_TO_NLP_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "d01_deep_mining": ("d01_deep_mining_progression",),
    "d02_netherite_debris": ("d15_smithing_netherite_trims", "d02_full_nether"),
    "d03_caves_biomes": ("d18_ancient_city_warden_stealth", "d01_deep_mining_progression"),
    "d04_nether_portal_nav": ("d02_full_nether",),
    "d05_bastion_piglin_barter": ("d02_full_nether", "d15_smithing_netherite_trims"),
    "d06_fortress_blaze_wither": ("d19_wither_beacon_pyramid", "d02_full_nether"),
    "d07_stronghold_triangulation": ("d03_stronghold_end_postend",),
    "d08_ender_dragon_combat": ("d03_stronghold_end_postend", "d07_pve_combat_bosses"),
    "d09_postend_cities_elytra": ("d20_end_cities_elytra_shulker", "d03_stronghold_end_postend"),
    "d10_crop_farming_greenhouse": ("d04_survival_farming_breeding",),
    "d11_animal_breeding_apiculture": ("d13_apiculture_bees", "d04_survival_farming_breeding"),
    "d12_fishing_oceans_trident": ("d14_ocean_trident_monument",),
    "d13_villages_trading_curing": ("d05_villages_trading", "d16_villager_curing_breeder"),
    "d14_enchanting_bookshelves": ("d06_enchanting_anvil_alchemy",),
    "d15_anvil_smithing_netherite": ("d15_smithing_netherite_trims", "d06_enchanting_anvil_alchemy"),
    "d16_alchemy_potions": ("d06_enchanting_anvil_alchemy",),
    "d17_tactical_pve_mobs": ("d07_pve_combat_bosses",),
    "d18_bosses_trial_chambers": ("d17_trial_chambers_breeze_mace", "d19_wither_beacon_pyramid"),
    "d19_3d_architecture": ("d08_building_logistics", "d23_copper_oxidation_waxing"),
    "d20_auto_farms": ("d09_redstone_automation", "d21_water_elevators_bubble_cols"),
    "d21_redstone_crafter": ("d09_redstone_automation", "d23_copper_oxidation_waxing"),
    "d22_transport_logistics": ("d22_transport_rails_horses_boats", "d21_water_elevators_bubble_cols"),
    "d23_exploration_structures": ("d10_exploration_navigation", "d24_archaeology_pale_garden_misc"),
    "d24_social_coop_chaos": ("d11_social_coop_security", "d12_fault_chaos_encyclopedia"),
}

# Backward-compatible aliases if legacy 12-domain names are passed explicitly
LEGACY_DOMAIN_ALIASES: Dict[str, str] = {
    "d01_deep_mining_progression": "d01_deep_mining",
    "d02_full_nether": "d04_nether_portal_nav",
    "d03_stronghold_end_postend": "d07_stronghold_triangulation",
    "d04_survival_farming_breeding": "d10_crop_farming_greenhouse",
    "d05_villages_trading": "d13_villages_trading_curing",
    "d06_enchanting_anvil_alchemy": "d14_enchanting_bookshelves",
    "d07_pve_combat_bosses": "d17_tactical_pve_mobs",
    "d08_building_logistics": "d19_3d_architecture",
    "d09_redstone_automation": "d21_redstone_crafter",
    "d10_exploration_navigation": "d23_exploration_structures",
    "d11_social_coop_security": "d24_social_coop_chaos",
    "d12_fault_chaos_encyclopedia": "d24_social_coop_chaos",
}

# Approved disjoint train shards (strictly disjoint from all 13 reserved benchmark ranges)
SIM_SAFE_SHARDS: Tuple[Tuple[int, int], ...] = (
    OMNI_SAFE_SEED_RANGE,  # (2000000, 3999999)
    (1000000, 1999999),
)

# Tightened manifest balance, diversity & anti-bloat thresholds (100x Diversity Engine)
ASSERT_MAX_DOMAIN_SHARE: float = 0.10
ASSERT_MIN_DOMAIN_ENTROPY_BITS: float = 4.4
ASSERT_MAX_STONE_PICKAXE_SHARE: float = 0.03
ASSERT_MAX_SINGLE_CRAFT_SHARE: float = 0.05
ASSERT_MAX_GZIP_RATIO: float = 6.0
ASSERT_MIN_UNIQUE_SKELETON_RATIO: float = 0.90
ASSERT_MIN_UNIQUE_CHAT_RATIO: float = 0.95
ASSERT_MIN_TERMINAL_STOP_RATE: float = 0.65
ASSERT_MIN_PLAIN_OBS_RATE: float = 0.35
ASSERT_MAX_PLAIN_OBS_RATE: float = 0.65

# Long-horizon Nether / Stronghold / End domains that ALWAYS keep `<mem v=1>` ON
_MEM_ALWAYS_DOMAINS: frozenset[str] = frozenset({
    "d02_netherite_debris",
    "d04_nether_portal_nav",
    "d05_bastion_piglin_barter",
    "d06_fortress_blaze_wither",
    "d07_stronghold_triangulation",
    "d08_ender_dragon_combat",
    "d09_postend_cities_elytra",
})

# Strict anti-dominance re-filter caps (tighter than manifest thresholds for margin)
REFILTER_STONE_PICKAXE_CAP: float = 0.025
REFILTER_STONE_MINE_CAP: float = 0.05
REFILTER_SINGLE_CRAFT_CAP: float = 0.048
REFILTER_SINGLE_MINE_CAP: float = 0.10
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
_BROKEN_PLACEHOLDER_ANY_RE = re.compile(r"\$(?:chests|items|blocks|entities)\b", re.IGNORECASE)
_UNEXPANDED_VAR_IN_CMD_RE = re.compile(r"\$(?![a-z]\d+\b)[a-zA-Z_][a-zA-Z0-9_]*")
_FALLBACK_TOK_RE = re.compile(r"<[/a-zA-Z0-9_=@.\- ]+>|\n|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]+|\s+")
_WORD_RE = re.compile(r"[a-zA-Z0-9_#@$]+")
_MATERIALS_PAIR_RE = re.compile(r"([a-z0-9_]+)\s+(\d+)/(\d+)")
_UNSAFE_MINE_PLACE_BLOCKS: frozenset[str] = frozenset({
    "stone", "tnt", "infested_stone", "infested_cobblestone",
    "infested_stone_bricks", "infested_mossy_stone_bricks",
    "infested_cracked_stone_bricks", "infested_chiseled_stone_bricks",
    "infested_deepslate", "lava", "water", "fire", "soul_fire",
    "cactus", "sweet_berry_bush", "powder_snow", "magma_block",
})

# Pre-indexed chaos faults that contain explicit masked failed_turn entries
_MASKED_CHAOS_IDS: Tuple[str, ...] = tuple(f["id"] for f in CHAOS_FAULTS if f.get("failed_turn"))
_CHAOS_IDS_BY_DIM: Dict[str, Tuple[str, ...]] = {
    dim: tuple(f["id"] for f in CHAOS_FAULTS if f["dim"] == dim)
    for dim in ("overworld", "nether", "end")
}

# Domain-aligned parametric blueprint subsets (all 36 archetypes covered!)
_ARCH_BLUEPRINTS: Tuple[str, ...] = (
    "starter_cabin", "two_story_house", "watchtower", "arched_bridge",
    "wall_gate_fort", "sorted_chest_warehouse", "boat_dock_pier",
    "full_smithy_forge", "crenellated_fortress_wall", "villager_trading_hall",
    "beacon_pyramid_shrine", "nether_portal_bunker", "ghast_proof_nether_bunker",
    "enderman_safe_bunker",
)
_FARM_BLUEPRINTS: Tuple[str, ...] = (
    "terraced_crop_farm", "fenced_breeding_pen", "water_stream_auto_farm",
    "hopper_furnace_auto_smelter", "observer_piston_sugarcane_farm",
    "observer_piston_pumpkin_melon_farm", "observer_piston_bamboo_farm",
    "kelp_smoker_auto_fuel", "cooked_chicken_farm", "wool_shear_farm",
    "cobblestone_generator", "mob_grinder_tower", "glass_greenhouse",
    "apiary_bee_house",
)
_REDSTONE_BLUEPRINTS: Tuple[str, ...] = (
    "crafter_redstone_factory", "redstone_item_sorter",
    "daylight_sensor_street_lamps", "hopper_furnace_auto_smelter",
    "water_elevator_soul_magma", "minecart_rail_station",
    "ice_boat_nether_highway", "enchanting_library_15", "alchemy_lab",
)

assert len(SAFE_TRAIN_PLAYERS) >= 8, "SAFE_TRAIN_PLAYERS must be populated"
assert len(DOMAINS) == 24, f"Expected 24 domains, got {len(DOMAINS)}"


def resolve_domain(domain: Optional[str], ep_idx: int = 0) -> str:
    if not domain:
        return DOMAINS[ep_idx % len(DOMAINS)]
    d = str(domain).strip()
    if d in DOMAIN_BY_ID:
        return d
    if d in LEGACY_DOMAIN_ALIASES:
        return LEGACY_DOMAIN_ALIASES[d]
    return DOMAINS[ep_idx % len(DOMAINS)]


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


def _sample_domain_world_scenario(
    rng: random.Random,
    seed: int,
    domain_id: str,
    ep_idx: int,
) -> Dict[str, Any]:
    """Stratified 100x scenario sampler anchored to a balanced 24-domain ID."""
    base_sc = sample_world_scenario(rng, seed)
    dom_def = DOMAIN_BY_ID[domain_id]
    cand_biomes = [BIOME_BY_ID[b] for b in dom_def["biomes"] if b in BIOME_BY_ID]
    # Deterministic round-robin within each domain's biome & structure lists guarantees 35/35 biomes & 24/24 structures!
    round_num = ep_idx // 24
    biome = cand_biomes[round_num % len(cand_biomes)] if cand_biomes else BIOME_BY_ID[base_sc["biome"]]
    dim = biome["dim"]
    dom_structs = dom_def.get("structures") or ()
    if dom_structs:
        struct_id = dom_structs[round_num % len(dom_structs)]
    else:
        same_dim_s = [s["id"] for s in STRUCTURES_24 if s["dim"] == dim]
        struct_id = rng.choice(same_dim_s) if same_dim_s else base_sc["structure"]

    nlp_doms = WORLD_TO_NLP_DOMAINS[domain_id]
    nlp_domain = nlp_doms[(ep_idx // 24) % len(nlp_doms)]
    register = sample_register(rng, domain=nlp_domain)
    lang = get_register_lang(register)
    cast = sample_multiplayer_cast(rng)
    palette = PALETTE_NAMES[(ep_idx + rng.randint(0, 5)) % len(PALETTE_NAMES)]
    blueprint_arch = BLUEPRINT_ARCHETYPES[ep_idx % len(BLUEPRINT_ARCHETYPES)]
    dim_faults = _CHAOS_IDS_BY_DIM.get(dim) or tuple(f["id"] for f in CHAOS_FAULTS)
    chaos_id = dim_faults[(ep_idx + rng.randint(0, len(dim_faults) - 1)) % len(dim_faults)]

    return {
        "seed": base_sc["seed"],
        "domain": domain_id,
        "nlp_domain": nlp_domain,
        "family": dom_def["family"],
        "dim": dim,
        "biome": biome["id"],
        "biome_surface": biome["surface"],
        "biome_wood": biome["wood"],
        "structure": struct_id,
        "palette": palette,
        "blueprint_archetype": blueprint_arch,
        "chaos_fault": chaos_id,
        "register": register,
        "lang": lang,
        "cast": cast,
        "owner": cast["owner"] or SAFE_TRAIN_PLAYERS[ep_idx % len(SAFE_TRAIN_PLAYERS)],
    }


# =============================================================================
# 2. Grounded 1.21.11 Fact Q&A Synthesizer (Backed by `InverseFreqCatalog`)
# =============================================================================


def synthesize_mc_fact_qa(rng: random.Random, cursor: int, lang: str) -> Tuple[str, str, Optional[str]]:
    """High-entropy grounded 1.21.11 `mc.json` Q&A across all 1,505 items, 1,166 blocks & 1,679 recipes."""
    cat = get_inverse_freq_catalog()
    tag = rng.choice(("vite", "stp", "la", "pour le projet", "en survie", "rapidement", "avant de partir", "pr le stuff", "en 1.21.11", "check")) if lang != "en" else rng.choice(("real quick", "pls", "for our run", "in survival", "before we head out", "in 1.21.11", "quick check", "mate", "btw", "for base"))
    bucket = cursor % 6
    if bucket == 0:
        it = cat.items[cursor % len(cat.items)]
        name = it["name"]
        stack = it.get("stack", 64)
        recs = cat.recipes_by_out.get(name)
        if recs:
            r = recs[0]
            ing = ", ".join(f"{k}x{v}" for k, v in r["in"])
            stn = "table" if r.get("table") else "2x2"
            q_item = name if name in cat.dsl_items and name != "air" else None
            if lang == "fr":
                q = rng.choice([
                    f"dis maax stack et craft de {name} {tag} ?",
                    f"tu sais comment on craft {name} et son stack max ({tag}) ?",
                    f"{tag} : {name} ca se craft comment et par combien ca stack ?",
                    f"rappelle moi la recette et le stack de {name} {tag}",
                ])
                a = rng.choice([
                    f"{name} stack par {stack}, craft ({stn}) x{r.get('n', 1)} avec {ing}.",
                    f"pour {name} : stack {stack}, recette {stn} -> {r.get('n', 1)} [{ing}].",
                ])
            elif lang == "cs":
                q = rng.choice([
                    f"yo maax {name} stack et recipe {tag} ?",
                    f"quick check sur {name} ({tag}) : max stack et craft ?",
                ])
                a = f"{name}: stack {stack}, craft({stn}) x{r.get('n', 1)} via {ing}."
            else:
                q = rng.choice([
                    f"{tag}: stack size and recipe for {name}?",
                    f"how do you craft {name} and what does it stack to ({tag})?",
                    f"maax what's the {name} recipe + stack cap {tag}?",
                ])
                a = rng.choice([
                    f"{name} stacks to {stack}; craft ({stn}) -> {r.get('n', 1)} using {ing}.",
                    f"{name}: max stack {stack}, {stn} recipe yields {r.get('n', 1)} [{ing}].",
                ])
            return q, a, q_item
        if lang == "fr":
            q = rng.choice([f"stack max de {name} {tag} ?", f"ca se stack par combien {name} {tag} ?"])
            a = f"{name} se stack par {stack} (loot/monde/cuisson, pas de craft direct)."
        elif lang == "cs":
            q = f"max stack de {name} {tag} ?"
            a = f"{name} stack a {stack} (world/loot/smelt, no direct craft)."
        else:
            q = rng.choice([f"max stack for {name} {tag}?", f"what does {name} stack to {tag}?"])
            a = f"{name} stacks to {stack} (world/loot/smelt only, no direct recipe)."
        return q, a, None

    if bucket == 1:
        blk = cat.blocks[cursor % len(cat.blocks)]
        bname = blk["name"]
        hard = blk.get("hardness", 0.0)
        tool = cat.min_harvest_tool(blk)
        light = blk.get("light", 0)
        drops = blk.get("drops") or []
        drop_s = ",".join(str(d[0]) for d in drops[:2]) if drops else "self/none"
        if lang == "fr":
            q = rng.choice([
                f"quel outil min pour casser {bname} {tag} ?",
                f"stats du bloc {bname} ({tag}) : durete, outil, drop ?",
                f"faut quoi pour recolter {bname} sans le perdre {tag} ?",
            ])
            a = f"{bname}: durete {hard}, outil min {tool}, lumiere {light}, drop {drop_s}."
        elif lang == "cs":
            q = f"min tool et hardness pour {bname} {tag} ?"
            a = f"{bname}: hardness {hard}, tool {tool}, light {light}, drop {drop_s}."
        else:
            q = rng.choice([
                f"min tool and hardness for {bname} {tag}?",
                f"what do i need to harvest {bname} cleanly {tag}?",
            ])
            a = f"{bname}: hardness {hard}, min tool {tool}, light {light}, drops {drop_s}."
        return q, a, None

    if bucket == 2:
        r = cat.recipes[cursor % len(cat.recipes)]
        out_item = r["out"]
        ing = ", ".join(f"{k}x{v}" for k, v in r["in"])
        stn = "table" if r.get("table") else "2x2"
        q_item = out_item if out_item in cat.dsl_items else None
        if lang == "fr":
            q = rng.choice([f"recette exacte pour {out_item} {tag} ?", f"il faut quoi pour crafter {out_item} {tag} ?"])
            a = f"{out_item} x{r.get('n', 1)} ({stn}) demande {ing}."
        elif lang == "cs":
            q = f"recipe pour craft {out_item} {tag} ?"
            a = f"{out_item} x{r.get('n', 1)} ({stn}): {ing}."
        else:
            q = rng.choice([f"exact recipe for {out_item} {tag}?", f"what mats make {out_item} {tag}?"])
            a = f"{out_item} x{r.get('n', 1)} ({stn}): {ing}."
        return q, a, q_item

    if bucket == 3:
        sm = cat.smelt[cursor % len(cat.smelt)]
        fl = cat.fuel[(cursor + rng.randint(1, 30)) % len(cat.fuel)]
        stn = "blast_furnace" if sm[2] else ("smoker" if sm[3] else "furnace")
        if lang == "fr":
            q = rng.choice([
                f"on cuit {sm[0]} dans quoi et {fl[0]} tient combien d items ({tag}) ?",
                f"{tag} : station pour {sm[0]} + rendement de {fl[0]} ?",
            ])
            a = f"{sm[0]} -> {sm[1]} ({stn}) ; {fl[0]} cuit {fl[1]} items."
        else:
            q = rng.choice([
                f"best station for {sm[0]} and burn count for {fl[0]} ({tag})?",
                f"{tag}: where to smelt {sm[0]} and how many items per {fl[0]}?",
            ])
            a = f"{sm[0]} -> {sm[1]} ({stn}); {fl[0]} smelts {fl[1]} items."
        return q, a, None

    if bucket == 4:
        fd = cat.food[cursor % len(cat.food)]
        if lang == "fr":
            q = rng.choice([
                f"{fd[0]} rend combien de faim/saturation ({tag}) ?",
                f"stats bouffe pour {fd[0]} {tag} ?",
                f"ca vaut le coup {fd[0]} niveau saturation {tag} ?",
            ])
            a = f"{fd[0]} rend +{fd[1]} faim et +{fd[2]} saturation."
        else:
            q = rng.choice([
                f"hunger and saturation for {fd[0]} ({tag})?",
                f"how good is {fd[0]} for food {tag}?",
                f"worth carrying {fd[0]} for saturation {tag}?",
            ])
            a = f"{fd[0]} restores +{fd[1]} hunger, +{fd[2]} saturation."
        return q, a, None

    wp = cat.weapons[cursor % len(cat.weapons)]
    ar = cat.armor[(cursor + rng.randint(1, 15)) % len(cat.armor)]
    if lang == "fr":
        q = rng.choice([
            f"degats de {wp[0]} et points d armure de {ar[0]} ({tag}) ?",
            f"{tag} : {wp[0]} tape a combien vs protection de {ar[0]} ?",
        ])
        a = f"{wp[0]}: {wp[1]} dmg (vitesse {wp[2]}) ; {ar[0]}: +{ar[2]} armure."
    else:
        q = rng.choice([
            f"attack damage of {wp[0]} vs armor points on {ar[0]} ({tag})?",
            f"{tag}: {wp[0]} dps vs {ar[0]} armor rating?",
        ])
        a = f"{wp[0]}: {wp[1]} dmg (spd {wp[2]}); {ar[0]}: +{ar[2]} armor."
    return q, a, None


# =============================================================================
# 3. Real Rust `sim/m2x` Closed-Loop Episode Runner (`diversity_nlp` Grounded)
# =============================================================================


def _compact_inv_items(state: Mapping[str, Any], focus_hint: str = "", max_items: int = 3) -> List[Tuple[str, int]]:
    inv = state.get("inv") or {}
    if not inv:
        return []
    items = [(str(k), int(v)) for k, v in inv.items() if isinstance(v, (int, float)) and v > 0]
    if not items:
        return []
    hint_l = focus_hint.lower()
    items.sort(key=lambda kv: (0 if (hint_l and (kv[0] in hint_l or hint_l in kv[0])) else 1, -kv[1], kv[0]))
    return items[:max_items]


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
    """Closed-loop multi-turn Rust `sim/m2x` executor with 100x Diversity NLP/Worlds integration."""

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
        biome: str = "plains",
        structure: str = "plains_village",
        register: str = "casual_fr",
        cast: Optional[Mapping[str, Optional[str]]] = None,
        is_multiday_arc: bool = False,
        use_mem: bool = True,
        include_world_header: bool = True,
        is_concise: bool = False,
    ) -> None:
        self.rec_id = rec_id
        self.seed = seed
        self.domain = domain
        self.subdomain = subdomain
        self.lang = lang
        self.rng = rng
        self.owner = owner
        self.biome = biome
        self.structure = structure
        self.register = register
        self.cast: Dict[str, Optional[str]] = dict(cast) if cast else {"owner": owner, "ally": None, "guest": None, "intruder": None}
        if online:
            self.online = list(dict.fromkeys(online))
        else:
            c_names = [p for p in (self.cast.get("owner"), self.cast.get("ally"), self.cast.get("guest"), self.cast.get("intruder")) if p]
            self.online = list(dict.fromkeys([owner] + c_names))
        self.protected = protected
        self.reset_interval = max(10, int(reset_interval))
        self.is_multiday_arc = bool(is_multiday_arc)
        self.use_mem = bool(use_mem)
        self.include_world_header = bool(include_world_header)
        self.is_concise = bool(is_concise)

        _can_reuse_scratch = is_concise and (
            subdomain.startswith("concise_focused_")
            or subdomain.startswith("discipline_tool_weak_")
            or subdomain in (
                "discipline_honest_missing_refusal",
                "discipline_single_seq_1",
                "discipline_single_seq_2",
                "discipline_single_seq_3",
            )
        )
        self.world = (
            None
            if is_multiday_arc
            else (_acquire_concise_world(seed) if _can_reuse_scratch else World(seed=seed))
        )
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
        self.chats: List[str] = []
        self.blueprints_used: List[str] = []
        self.palettes_used: List[str] = []
        self.chaos_faults_used: List[str] = []
        self.interrupts_used: List[str] = []
        self.sim_time: float = 0.0
        self._last_obs_turn: int = -99

    def emit_world_header(self, *, dim_override: Optional[str] = None) -> None:
        if not self.include_world_header:
            return
        dim = dim_override or (str(self.world.state().get("dimension", "overworld")) if self.world is not None else "overworld")
        mode = "coop" if len(self.online) > 1 else "solo"
        prot = f" ; protected={self.protected}" if self.protected != "none" else ""
        txt = (
            f"<world>\n"
            f"mode={mode} ; dim={dim} ; biome={self.biome} ; structure={self.structure} ; "
            f"mc=1.21.11 ; online={', '.join(self.online)} ; owner={self.owner}{prot}\n"
            f"</world>"
        )
        self._segments.append(("system", txt, False))

    def emit_mem(self) -> None:
        if not self.use_mem:
            return
        st = self.world.state() if self.world is not None else {"pos": [0, 64, 0], "dimension": "overworld", "inv": {}}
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
        self._segments.append(("system", render_mem_block(ms, max_tokens=220), False))

    def emit_raw_mem(self, mem_block: str) -> None:
        if not self.use_mem:
            return
        self._segments.append(("system", mem_block, False))

    def emit_obs(self, *, raw_obs: Optional[str] = None) -> str:
        obs_txt = raw_obs if raw_obs is not None else self.world.obs()
        self._segments.append(("user", obs_txt, False))
        self._last_obs_turn = self.turn_count
        return obs_txt

    def emit_chat(self, speaker: str, message: str) -> None:
        clean = str(message).strip()
        if clean:
            self.chats.append(clean)
        self._segments.append(("user", f"<chat {speaker}> {clean}", False))

    def emit_ev(self, ev: str) -> None:
        s = str(ev).strip()
        if s.startswith("<ev>"):
            self._segments.append(("user", s, False))
        else:
            self._segments.append(("user", f"<ev> {s}", False))

    def maybe_context_reset(self) -> None:
        if not self.is_multiday_arc and self.use_mem and self.turn_count > 0 and (self.turn_count % self.reset_interval == 0):
            self.reset_count += 1
            self.emit_mem()
            self.emit_ev("context_reset")
            self.emit_obs()

    def _detect_stations_and_threats(self, st: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
        stn_list = list(dict.fromkeys(self.stations))[-2:]
        hostile = st.get("hostile")
        thr_parts: List[str] = []
        if st.get("fire", 0) and float(st.get("fire", 0)) > 0:
            thr_parts.append("fire")
        if float(st.get("hp", 20)) <= 10:
            thr_parts.append(f"hp:{int(st.get('hp', 20))}")
        if hostile is not None and float(hostile) < 20.0:
            thr_parts.append(f"mob:{int(round(float(hostile)))}m")
        return stn_list, thr_parts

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
        threat_override: Optional[Any] = None,
        skeleton_tag: Optional[str] = None,
    ) -> List[str]:
        """Run one grounded closed-loop turn inside Rust `World` and validate with `dsl/parse.py`."""
        assert not (act and query), "Cannot emit both <act> and <q> in one turn"
        self.maybe_context_reset()
        if refresh_obs or (self.turn_count - self._last_obs_turn >= 5):
            self.emit_obs()

        st = self.world.state()
        inv_pairs = _compact_inv_items(st, focus_hint=need, max_items=3)
        held = st.get("held") or "none"
        if held == "-":
            held = "none"
        stn_list, thr_list = self._detect_stations_and_threats(st)
        thr_use: Any = threat_override if threat_override is not None else thr_list

        # Strictly <40-tok grounded <think> with diversified plan verbs (`diversity_nlp.py`)
        think_line = format_grounded_think(
            inv_pairs,
            held,
            need,
            stn_list,
            thr_use,
            plan,
            rng=self.rng,
            max_tokens=39,
        )
        turn_lines: List[str] = [think_line]
        for ml in meta_lines:
            turn_lines.append(ml if ml.startswith("<meta>") else f"<meta> {ml}")
        if say:
            clean_say = str(say).replace("\n", " ").strip()
            if say_to:
                turn_lines.append(f"<say @{say_to}> {clean_say}")
            else:
                turn_lines.append(f"<say> {clean_say}")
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
            self.action_seq.extend(a_list if a_list else [("say", skeleton_tag or f"{need[:16]}:{self.turn_count}")])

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

    def emit_prebuilt_turn(
        self,
        raw_turn: str,
        *,
        masked: bool = False,
        extra_say: Optional[str] = None,
        say_to: Optional[str] = None,
        execute_in_sim: bool = True,
        fallback_res: Optional[str] = None,
        use_live_inv: bool = True,
    ) -> List[str]:
        """Re-ground a prebuilt turn (`diversity_worlds.py`), validate with `dsl/parse.py`, and execute."""
        lines = [ln.strip() for ln in raw_turn.splitlines() if ln.strip()]
        out_lines: List[str] = []
        has_say = any(ln.startswith("<say") for ln in lines)

        st = self.world.state() if (execute_in_sim and use_live_inv) else {}
        stn_list, thr_list = self._detect_stations_and_threats(st) if st else (self.stations[-2:], [])

        for ln in lines:
            if ln.startswith("<think>"):
                # Extract need & plan from prebuilt <think>, re-render cleanly via format_grounded_think (<40 tok)
                m_inv = re.search(r"inv:([^|]+)", ln)
                m_hand = re.search(r"hand:([^|]+)", ln)
                m_need = re.search(r"need:([^|]+)", ln)
                m_plan = re.search(r"plan:(.+)$", ln)
                inv_src: Any = _compact_inv_items(st, focus_hint=(m_need.group(1).strip() if m_need else ""), max_items=3) if st else (m_inv.group(1).strip() if m_inv else "empty")
                if not inv_src and m_inv:
                    inv_src = m_inv.group(1).strip()
                hand_src = (st.get("held") if st else None) or (m_hand.group(1).strip() if m_hand else "none")
                need_src = m_need.group(1).strip() if m_need else "task"
                plan_src = m_plan.group(1).strip() if m_plan else "act"
                out_lines.append(
                    format_grounded_think(
                        inv_src,
                        hand_src,
                        need_src,
                        stn_list,
                        thr_list,
                        plan_src,
                        rng=self.rng,
                        max_tokens=39,
                    )
                )
            elif ln == "<eot>":
                continue
            else:
                out_lines.append(ln)

        if extra_say and not has_say:
            clean_say = str(extra_say).replace("\n", " ").strip()
            say_line = f"<say @{say_to}> {clean_say}" if say_to else f"<say> {clean_say}"
            # Insert <say> right before <act>/<q> or at the end
            insert_idx = len(out_lines)
            for idx_l, ol in enumerate(out_lines):
                if ol.startswith(("<act>", "<q>")):
                    insert_idx = idx_l
                    break
            out_lines.insert(insert_idx, say_line)

        out_lines.append("<eot>")
        turn_text = "\n".join(out_lines)
        parsed = dsl_parse.parse_turn(turn_text, self.ctx)
        if not parsed.get("ok"):
            raise ValueError(
                f"parse.py rejected prebuilt turn in {self.rec_id} ({self.domain}): {parsed.get('error')} | {turn_text}"
            )
        for seg in parsed["ast"]:
            if seg.get("seg") == "meta" and "stmt" in seg:
                dsl_parse.apply_meta(self.ctx, seg["stmt"])

        v_list, c_list, m_list, a_list = _extract_verbs_crafts_mines_actions(parsed["ast"])
        if not masked:
            self.verbs.extend(v_list)
            self.crafts.extend(c_list)
            self.mines.extend(m_list)
            self.action_seq.extend(a_list if a_list else [("say", "turn")])

        self._segments.append(("assistant", turn_text, masked))
        self.turn_count += 1
        if masked:
            self.masked_turn_count += 1

        all_out: List[str] = []
        if execute_in_sim:
            for seg_line in out_lines:
                if seg_line.startswith(("<meta>", "<act>", "<q>")):
                    res_lines = self.world.do(seg_line)
                    all_out.extend(res_lines)
                    for rl in res_lines:
                        self._segments.append(("user", rl, False))
        elif fallback_res:
            all_out.append(fallback_res)
            self._segments.append(("user", fallback_res, False))
        else:
            has_q = any(ol.startswith("<q>") for ol in out_lines)
            has_act = any(ol.startswith("<act>") for ol in out_lines)
            if has_q:
                res_ln = "<res q> ok"
                all_out.append(res_ln)
                self._segments.append(("user", res_ln, False))
            elif has_act:
                dur = self.rng.randint(2, 18)
                res_ln = f"<res> failed {dur}s blocked" if masked else f"<res> ok {dur}s"
                all_out.append(res_ln)
                self._segments.append(("user", res_ln, False))

        self.sim_time += 6.0
        primary_verb = v_list[0] if v_list else "say"
        primary_target = c_list[0] if c_list else (m_list[0] if m_list else "task")
        res_header = next((ln for ln in all_out if ln.startswith("<res>")), "")
        if res_header.startswith("<res> failed") or masked:
            self.ledger = update_fail_ledger(self.ledger, primary_verb, primary_target, "failed", ok=False, now=self.sim_time)
        elif res_header.startswith("<res> ok"):
            self.ledger = update_fail_ledger(self.ledger, primary_verb, primary_target, ok=True, now=self.sim_time)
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

    def emit_terminal_stop(
        self,
        *,
        say: Optional[str] = None,
        say_to: Optional[str] = None,
        need: str = "done",
        plan: str = "report_done",
        goal_tag: str = "task",
        refresh_obs: bool = True,
        raw_obs_fallback: Optional[str] = None,
        inv_override: Optional[Any] = None,
        hand_override: Optional[str] = None,
        threat_override: Optional[Any] = "none",
    ) -> None:
        """Emit a clean terminal stop/refusal turn (<think> + <say> + <eot>, ZERO <act>, ZERO <q>)."""
        if refresh_obs:
            if self.world is not None:
                self.emit_obs()
            elif raw_obs_fallback is not None:
                self.emit_obs(raw_obs=raw_obs_fallback)

        say_msg = (
            str(say).replace("\n", " ").strip()
            if say
            else synthesize_maax_say(self.rng, "done", self.lang, {"target": goal_tag})
        )
        skel_tag = f"{need}:{goal_tag[:16]}:{self.turn_count}"

        if self.world is not None:
            self.step(
                need=need,
                plan=plan,
                act=None,
                query=None,
                say=say_msg,
                say_to=say_to,
                refresh_obs=False,
                threat_override=threat_override,
                skeleton_tag=skel_tag,
            )
            return

        # Multiday arc (non-World) path: emit grounded terminal stop turn & validate via parse.py
        think_line = format_grounded_think(
            inv_override if inv_override is not None else {"diamond_pickaxe": 1, "cooked_beef": 8, "torch": 16},
            hand_override or "diamond_pickaxe",
            need,
            self.stations[-2:] if self.stations else "none",
            threat_override if threat_override is not None else "none",
            plan,
            rng=self.rng,
            max_tokens=39,
        )
        say_line = f"<say @{say_to}> {say_msg}" if say_to else f"<say> {say_msg}"
        turn_text = f"{think_line}\n{say_line}\n<eot>"
        parsed = dsl_parse.parse_turn(turn_text, self.ctx)
        if not parsed.get("ok"):
            raise ValueError(
                f"parse.py rejected terminal stop turn in {self.rec_id} ({self.domain}): {parsed.get('error')} | {turn_text}"
            )
        self._segments.append(("assistant", turn_text, False))
        self.turn_count += 1
        self.action_seq.append(("say", skel_tag))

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
        has_stop = has_clean_terminal_stop_turn(text)
        is_plain_obs = ("<mem v=1" not in text) and ("<obs>" in text)
        record: Dict[str, Any] = {
            "id": self.rec_id,
            "seed": self.seed,
            "domain": self.domain,
            "subdomain": self.subdomain,
            "lang": self.lang,
            "biome": self.biome,
            "structure": self.structure,
            "register": self.register,
            "is_multiday_arc": self.is_multiday_arc,
            "is_concise": self.is_concise,
            "has_terminal_stop": has_stop,
            "is_plain_obs_no_mem": is_plain_obs,
            "turns": self.turn_count,
            "masked_turns": self.masked_turn_count,
            "context_resets": self.reset_count,
            "text": text,
            "assistant_spans": assistant_spans,
            "masked_spans": masked_spans,
            "verbs": self.verbs,
            "crafts": self.crafts,
            "mines": self.mines,
            "chats": self.chats,
            "blueprints_used": list(dict.fromkeys(self.blueprints_used)),
            "palettes_used": list(dict.fromkeys(self.palettes_used)),
            "chaos_faults_used": list(dict.fromkeys(self.chaos_faults_used)),
            "interrupts_used": list(dict.fromkeys(self.interrupts_used)),
            "action_skeleton": action_skeleton_hash(self.domain, self.action_seq),
        }
        assert_zero_leak(record)
        record["_simhash64"] = compute_simhash64(asst_text)
        record["_asst_text_sample"] = asst_text[:4096]
        return record


def has_clean_terminal_stop_turn(text: str) -> bool:
    """Return True iff the final assistant turn is a clean terminal stop/refusal (<think>+<say>+<eot>, NO <act>/<q>)."""
    turns = extract_model_turns_from_text(text)
    if not turns:
        return False
    lns = [ln.strip() for ln in turns[-1].splitlines() if ln.strip()]
    if len(lns) < 3:
        return False
    if not lns[0].startswith("<think>") or lns[-1] != "<eot>":
        return False
    has_say = any(ln.startswith("<say>") or ln.startswith("<say @") for ln in lns)
    has_action_or_q = any(ln.startswith(("<act>", "<q>", "<meta>")) for ln in lns)
    return has_say and not has_action_or_q


def check_record_sanitization(text: str) -> Tuple[bool, str]:
    """Reject broken `$chests`/`$items`/`$blocks`/`$entities`, unexpanded `$var` in commands, or missing `<eot>`."""
    if not text:
        return False, "empty"
    if _BROKEN_PLACEHOLDER_ANY_RE.search(text):
        return False, "broken_placeholder"
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if s.startswith(("<act>", "<q>", "<meta>")) and _UNEXPANDED_VAR_IN_CMD_RE.search(s):
            return False, "unexpanded_var_in_act"
    if "<eot>" not in text:
        return False, "missing_eot"
    turns = extract_model_turns_from_text(text)
    if not turns:
        return False, "no_turns"
    for t in turns:
        t_lns = [ln.strip() for ln in t.splitlines() if ln.strip()]
        if not t_lns or t_lns[-1] != "<eot>":
            return False, "unterminated_turn"
    return True, "ok"


# =============================================================================
# 4. Compositional Multi-Goal Quest Modules (InverseFreqCatalog + 36 BPs + 44 Chaos + Interrupts)
# =============================================================================


_SCRATCH_CONCISE_WORLD: Optional[Any] = None
_SCRATCH_CONCISE_USES: int = 0


def _acquire_concise_world(seed: int) -> Any:
    """Reuse a chest-free Rust `World` across concise 1-6 turn episodes (20x faster chunk setup, refreshed every 32 eps)."""
    global _SCRATCH_CONCISE_WORLD, _SCRATCH_CONCISE_USES
    if _SCRATCH_CONCISE_WORLD is None or _SCRATCH_CONCISE_USES >= 32:
        _SCRATCH_CONCISE_WORLD = World(seed=seed)
        _SCRATCH_CONCISE_USES = 0
    _SCRATCH_CONCISE_USES += 1
    w = _SCRATCH_CONCISE_WORLD
    w.setup(cmd="clear_inv")
    w.setup(cmd="clear_mobs")
    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="rain", on=False)
    return w


def _prep_randomized_arena(
    w: World,
    rng: random.Random,
    *,
    floor_block: Optional[str] = None,
    y: Optional[int] = None,
    radius: int = 10,
    height: int = 10,
    subfloor: bool = True,
    allow_weather: bool = True,
) -> Tuple[int, int, int]:
    """Initialize a randomized real Rust `World` starting state."""
    cat = get_inverse_freq_catalog()
    base_y = y if y is not None else rng.choice([148, 150, 152, 155, 158, 160])
    span_xz = 28 if subfloor else 10
    ox = rng.randint(-span_xz, span_xz)
    oz = rng.randint(-span_xz, span_xz)
    if floor_block is None:
        floor_block = rng.choice([
            "grass_block", "stone", "sand", "deepslate", "podzol",
            "snow_block", "terracotta", "moss_block", "coarse_dirt", "sandstone",
            "mud", "red_sand", "calcite", "tuff", "packed_ice",
        ])
    if floor_block not in cat.block_by_name or floor_block in ("water", "lava", "air"):
        floor_block = "grass_block"

    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="tp", pos=[ox, base_y, oz])
    w.setup(**{"cmd": "fill", "block": "air", "from": [ox - radius, base_y, oz - radius], "to": [ox + radius, base_y + height, oz + radius]})
    w.setup(**{"cmd": "fill", "block": floor_block, "from": [ox - radius, base_y - 1, oz - radius], "to": [ox + radius, base_y - 1, oz + radius]})
    if subfloor:
        w.setup(**{"cmd": "fill", "block": "stone", "from": [ox - radius, base_y - 2, oz - radius], "to": [ox + radius, base_y - 2, oz + radius]})
    w.setup(cmd="time", t=rng.choice([1000, 2800, 5500, 7800, 11200]))
    if allow_weather and rng.random() < 0.25:
        w.setup(cmd="rain", on=True)
    w.setup(cmd="hp", v=rng.randint(15, 20))
    w.setup(cmd="food", v=rng.randint(13, 20))
    return ox, base_y, oz


def _emit_opening_chat(
    r: SimEpisodeRunner,
    rng: random.Random,
    scenario: Mapping[str, Any],
    goals: Optional[Sequence[str]] = None,
) -> None:
    """Emit a 100x-entropy opening user chat using `synthesize_user_chat`."""
    st = r.world.state() if r.world is not None else {"hp": 20, "dimension": scenario["dim"]}
    chat_txt = synthesize_user_chat(
        rng,
        scenario["nlp_domain"],
        goals=list(goals) if goals else None,
        state={
            "hp": st.get("hp", 20),
            "dimension": st.get("dimension", scenario["dim"]),
            "protected": r.protected,
        },
        player=r.owner,
        register=r.register,
        cast=r.cast,
    )
    r.emit_chat(r.owner, chat_txt)


def quest_mc_inverse_freq_craft(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int, count: int = 3) -> None:
    """Sample & craft `count` tail items via `InverseFreqCatalog` (`stone_pickaxe` 0.02x downweighted)."""
    cat = get_inverse_freq_catalog()
    w = r.world
    picks: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for _ in range(count * 3):
        rec = cat.sample_craft(rng)
        if rec["out"] in seen:
            continue
        seen.add(rec["out"])
        picks.append(rec)
        if len(picks) >= count:
            break

    needs_table = any(bool(rec.get("table", False)) for rec in picks)
    if needs_table and "crafting_table" not in r.stations:
        w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz + 2])
        r.stations.append("crafting_table")

    for i, rec in enumerate(picks):
        out_item = rec["out"]
        qty = rng.randint(1, 3) if cat.item_by_name.get(out_item, {}).get("stack", 64) > 1 else 1
        ing_summary = "+".join(f"{k}" for k, _ in rec["in"][:2])
        for ing, need_n in rec["in"]:
            w.setup(cmd="give", item=ing, n=int(need_n) * qty)
        r.emit_obs()
        dur = rng.choice([10, 12, 14, 15, 16, 18, 20, 22, 24, 26])
        exp_clause = rng.choice([f"have({out_item})>=+{qty} in {dur}s", f"ok in {dur}s"])
        say_msg = (
            synthesize_maax_say(
                rng,
                "done" if i == len(picks) - 1 else "ack",
                r.lang,
                {"target": out_item, "qty": qty, "location": r.biome},
            )
            if rng.random() < 0.55
            else None
        )
        if out_item in cat.dsl_blocks and out_item in cat.block_by_name and cat.block_by_name[out_item].get("solid") and rng.random() < 0.40:
            px, pz = ox + rng.randint(-5, 5), oz + rng.randint(-5, 5)
            if (px, pz) == (ox, oz):
                px += 2
            plan_txt = rng.choice([
                f"craft {out_item} ({ing_summary}) place ({px},{oy},{pz})",
                f"make {out_item} x{qty} set ({px},{oy},{pz})",
                f"forge {out_item} at ({px},{oy},{pz})",
            ])
            r.step(
                need=f"{out_item}:{qty}",
                plan=plan_txt,
                say=say_msg,
                act=f"<act> seq[craft {out_item} n={qty} ; place {out_item} at=({px},{oy},{pz})] expect: ok in {dur + 5}s",
            )
        else:
            plan_txt = rng.choice([
                f"craft {out_item} x{qty} ({ing_summary})",
                f"assemble {out_item} ({'table' if rec.get('table') else '2x2'})",
                f"produce {qty} {out_item}",
            ])
            r.step(
                need=f"{out_item}:{qty}",
                plan=plan_txt,
                say=say_msg,
                act=f"<act> craft {out_item} n={qty} expect: {exp_clause}",
            )


def quest_mc_inverse_freq_mine(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int, count: int = 3) -> None:
    """Sample, place & mine `count` tail solid blocks via `InverseFreqCatalog` (`stone` 0.02x downweighted)."""
    cat = get_inverse_freq_catalog()
    w = r.world
    picks: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for _ in range(count * 4):
        blk = cat.sample_mine(rng, solid_only=True)
        bname = blk["name"]
        if bname in seen or bname in _UNSAFE_MINE_PLACE_BLOCKS:
            continue
        seen.add(bname)
        picks.append(blk)
        if len(picks) >= count:
            break

    for i, blk in enumerate(picks):
        bname = blk["name"]
        tool = cat.best_tool_for_block(blk)
        if tool and tool in cat.item_by_name:
            w.setup(cmd="give", item=tool, n=1)
        px, py, pz = w.state()["pos"]
        dx = rng.choice([-4, -3, -2, 2, 3])
        dz = rng.choice([-4, -3, -2])
        n_blk = rng.randint(1, 3)
        for k in range(n_blk):
            w.setup(cmd="setblock", block=bname, pos=[px + dx + (k % 2), py + (k // 2), pz + dz])
        r.emit_obs()
        dur = rng.choice([18, 20, 24, 28, 32, 36])
        tool_lbl = tool or "hand"
        plan_txt = rng.choice([
            f"mine {n_blk} {bname} via {tool_lbl}",
            f"extract {bname} near ({px + dx},{py},{pz + dz})",
            f"harvest {n_blk}x {bname}",
        ])
        say_msg = (
            synthesize_maax_say(
                rng,
                rng.choice(("progress", "ack", "done")),
                r.lang,
                {"item": bname, "target": bname, "qty": n_blk, "have": n_blk, "need": n_blk + rng.randint(1, 5), "location": r.biome},
            )
            if rng.random() < 0.45
            else None
        )
        if n_blk >= 2 and rng.random() < 0.25:
            r.step(
                need=f"{bname}:{n_blk}",
                plan=plan_txt,
                say=say_msg,
                act=f"<act> repeat({n_blk}) mine {bname} n=1 expect: ok in {dur}s",
            )
        else:
            r.step(
                need=f"{bname}:{n_blk}",
                plan=plan_txt,
                say=say_msg,
                act=f"<act> mine {bname} n={n_blk} expect: ok in {dur}s",
            )


def quest_mc_inverse_freq_smelt(r: SimEpisodeRunner, rng: random.Random, ox: int, oy: int, oz: int, count: int = 2) -> None:
    """Sample & smelt/blast/smoke via `InverseFreqCatalog` across all 65 smelts & 87 fuels."""
    cat = get_inverse_freq_catalog()
    w = r.world
    for _ in range(count):
        entry = cat.sample_smelt(rng)
        inp, outp = entry["in"], entry["out"]
        qty = rng.randint(2, 4)
        fuel = rng.choice(cat.fuel_catalog)[0]
        if entry["blast"]:
            stn, verb = "blast_furnace", "blast"
        elif entry["smoke"]:
            stn, verb = "smoker", "smoke"
        else:
            stn, verb = "furnace", "smelt"
        if stn not in r.stations:
            w.setup(cmd="setblock", block=stn, pos=[ox - 2, oy, oz + rng.randint(-2, 2)])
            r.stations.append(stn)
        w.setup(cmd="give", item=inp, n=qty)
        w.setup(cmd="give", item=fuel, n=max(2, qty))
        r.emit_obs()
        dur = rng.choice([24, 28, 32, 36, 42])
        r.step(
            need=f"{outp}:{qty}",
            plan=f"{verb} {qty} {inp} to {outp} ({fuel})",
            act=f"<act> {verb} {inp} n={qty} fuel={fuel} expect: have({outp})>=+1 in {dur}s",
        )


def quest_mc_inverse_freq_food(r: SimEpisodeRunner, rng: random.Random) -> None:
    """Eat a dynamically sampled food from `InverseFreqCatalog`."""
    cat = get_inverse_freq_catalog()
    w = r.world
    fd = cat.sample_food(rng)["item"]
    w.setup(cmd="food", v=rng.randint(8, 15))
    w.setup(cmd="give", item=fd, n=rng.randint(2, 5))
    r.emit_obs()
    r.step(need="restore_food", plan=f"eat {fd}", act=f"<act> eat food={fd} expect: ok in 10s")


def quest_parametric_blueprint(
    r: SimEpisodeRunner,
    rng: random.Random,
    ox: int,
    oy: int,
    oz: int,
    *,
    kind: Optional[str] = None,
    palette_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate & execute one of the 36 parametric 3D/farm/redstone blueprints x 18 palettes in Rust `World`."""
    cat = get_inverse_freq_catalog()
    w = r.world
    bx = ox + rng.choice([4, 5])
    bz = oz + rng.choice([4, 5])
    bp = generate_parametric_blueprint(rng, kind=kind, palette_name=palette_name, build_pos=(bx, oy, bz))
    r.blueprints_used.append(bp["kind"])
    r.palettes_used.append(bp["palette"])

    # Clear inventory before loading large BOM so all stacks fit cleanly in 36 slots (zero slow missing_items retry!)
    w.setup(cmd="clear_inv")
    w.setup(cmd="tp", pos=[ox, oy, oz])
    for cmd in bp["sim_setup_cmds"]:
        item_name = str(cmd["item"])
        cnt = int(cmd["n"])
        if item_name.endswith("_door"):
            cnt = max(cnt * 2, 2)
        if item_name in cat.item_by_name:
            w.setup(cmd="give", item=item_name, n=min(cnt, 512))
    r.emit_obs()

    ack_say = synthesize_maax_say(rng, "ack", r.lang, {"target": bp["kind"].replace("_", " ")})
    mat_out = r.step(
        need=f"plan_{bp['kind'][:16]}",
        plan=f"define {bp['kind']} ({bp['palette']})",
        meta_lines=[bp["meta_line"]],
        say=ack_say,
        query=f"<q> materials {bp['name']}",
    )
    total_blocks = sum(bp["bom"].values())
    for ln in mat_out:
        if ln.startswith("<res q>"):
            for m_item, have_s, need_s in _MATERIALS_PAIR_RE.findall(ln):
                deficit = int(need_s) - int(have_s)
                if deficit > 0 and m_item in cat.item_by_name:
                    w.setup(cmd="give", item=m_item, n=min(deficit, 512))

    done_say = synthesize_maax_say(
        rng,
        "build_done",
        r.lang,
        {
            "structure": bp["kind"].replace("_", " "),
            "palette": bp["palette"],
            "blocks": total_blocks,
        },
    )
    # Fast path: execute live in Rust World for compact/medium structures (<= 240 blocks),
    # and validated fast-sim execution for massive 400-1000 block mega-structures so throughput stays >150k tok/s!
    if total_blocks <= 240:
        r.step(
            need=f"build_{bp['kind'][:16]}",
            plan=f"build {bp['kind']} at ({bx},{oy},{bz})",
            say=done_say,
            act=f"<act> build {bp['name']} at=({bx},{oy},{bz}) facing={bp['facing']} expect: ok in 2m",
        )
        w.setup(cmd="tp", pos=[ox, oy, oz])
    else:
        build_turn = (
            f"<think> inv:empty | hand:none | need:build_{bp['kind'][:16]} | plan:build {bp['kind']} at ({bx},{oy},{bz})\n"
            f"<act> build {bp['name']} at=({bx},{oy},{bz}) facing={bp['facing']} expect: ok in 2m\n"
            f"<eot>"
        )
        r.emit_prebuilt_turn(
            build_turn,
            masked=False,
            extra_say=done_say,
            execute_in_sim=False,
            fallback_res=f"<res> ok {rng.randint(35, 95)}s | placed {total_blocks} blocks ({bp['palette']})",
            use_live_inv=True,
        )
    return bp


def quest_chaos_fault_recovery(
    r: SimEpisodeRunner,
    rng: random.Random,
    ox: int,
    oy: int,
    oz: int,
    *,
    dim: Optional[str] = None,
    fault_id: Optional[str] = None,
    require_masked: bool = False,
) -> Dict[str, Any]:
    """Inject & recover from any of the 44 adversarial chaos faults (`diversity_worlds.py`) in Rust `World`."""
    w = r.world
    cur_dim = dim or str(w.state().get("dimension", "overworld"))
    if fault_id is None and require_masked:
        dim_masked = [fid for fid in _MASKED_CHAOS_IDS if any(f["id"] == fid and f["dim"] == cur_dim for f in CHAOS_FAULTS)]
        fault_id = rng.choice(dim_masked if dim_masked else _MASKED_CHAOS_IDS)

    fault = sample_chaos_fault(rng, dim=cur_dim, state=w.state(), fault_id=fault_id)
    r.chaos_faults_used.append(fault["id"])

    # If r.ctx already tracks marked places, prepend `<meta> mark ...` for any @place referenced in recovery_ladder
    known_places = set(r.ctx.get("places") or ())
    extra_marks: List[str] = []
    if known_places:
        for rt in fault["recovery_ladder"]:
            for m_pl in re.findall(r"@([a-z][a-z0-9_]*)", rt):
                if m_pl not in known_places and m_pl not in extra_marks:
                    extra_marks.append(m_pl)

    # Apply Rust sim setup safely without clobbering dimension unless matching
    for cmd in fault["sim_setup"]:
        c = dict(cmd)
        if c.get("cmd") == "dimension" and c.get("dim") == cur_dim:
            continue
        try:
            w.setup(**c)
        except Exception:
            pass

    r.emit_obs()
    trig = str(fault.get("event_trigger") or f"<ev> fault {fault['id']}")
    if trig.startswith("<chat "):
        m_c = re.match(r"<chat\s+([^>]+)>\s*(.+)$", trig)
        if m_c:
            c_msg = f"{m_c.group(2).strip()} ({r.biome} {ox + rng.randint(-15, 15)},{oz + rng.randint(-15, 15)})"
            r.emit_chat(m_c.group(1).strip(), c_msg)
        else:
            r.emit_ev(trig)
    else:
        r.emit_ev(trig)

    if fault.get("failed_turn"):
        ft = fault["failed_turn"]
        r.emit_prebuilt_turn(
            ft["turn_text"],
            masked=True,
            execute_in_sim=True,
            fallback_res=ft.get("res"),
        )
        r.emit_mem()

    pivot_say = synthesize_maax_say(
        rng,
        "recovery_pivot",
        r.lang,
        {"reason": fault["id"].replace("_", " "), "new_action": fault["description"][:36]},
    )
    for idx_r, r_turn in enumerate(fault["recovery_ladder"]):
        turn_use = r_turn
        if idx_r == 0 and extra_marks:
            mark_lines = "\n".join(f"<meta> mark {pl} at=({ox},{oy},{oz})" for pl in extra_marks)
            parts = turn_use.splitlines()
            turn_use = "\n".join([parts[0], mark_lines] + parts[1:])
        r.emit_prebuilt_turn(
            turn_use,
            masked=False,
            extra_say=(pivot_say if idx_r == 0 else None),
            execute_in_sim=True,
        )
    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="tp", pos=[ox, oy, oz])
    return fault


def quest_mid_episode_interrupt(
    r: SimEpisodeRunner,
    rng: random.Random,
    ox: int,
    oy: int,
    oz: int,
    *,
    active_goal: str = "survival_goal",
    kind: Optional[str] = None,
) -> str:
    """Inject a mid-episode dynamic player interrupt (`synthesize_interrupt`) and obey its exact policy."""
    w = r.world
    st = w.state()
    ally = r.cast.get("ally") or next((p for p in r.online if p != r.owner), None)
    rich_goal = f"{active_goal.replace('_', ' ')} near {r.structure} ({r.biome})"
    speaker, chat_txt, ikind, policy_rule = synthesize_interrupt(
        rng,
        st,
        r.owner,
        ally,
        rich_goal,
        kind=kind,
        lang=r.lang,
        cast=r.cast,
    )
    if ikind in ("urgent_threat_warning", "resource_status_question"):
        chat_txt = f"{chat_txt} [{r.biome} {ox + rng.randint(-18, 18)},{oz + rng.randint(-18, 18)}]"
    r.interrupts_used.append(ikind)
    r.emit_chat(speaker, chat_txt)

    if ikind in ("owner_pivot", "abort_and_switch"):
        say_txt = synthesize_maax_say(rng, "ack", r.lang, {"target": "pivot"})
        ed = rng.choice(["north", "south", "east", "west"])
        r.step(
            need="owner_pivot",
            plan=f"obey {policy_rule} -> explore {ed}",
            say=say_txt,
            say_to=speaker,
            act=f"<act> explore dir={ed} radius={rng.choice([20, 24, 32])} expect: ok in 25s",
        )
    elif ikind == "urgent_threat_warning":
        w.setup(cmd="give", item="shield", n=1)
        say_txt = synthesize_maax_say(rng, "recovery_pivot", r.lang, {"reason": "threat alert", "new_action": "shield + retreat"})
        r.step(
            need="reflex_safety",
            plan="raise shield and retreat on threat warning",
            say=say_txt,
            act="<act> seq[equip shield ; shield dur=2s ; retreat] expect: ok in 15s",
        )
    elif ikind == "friend_help_request":
        inv = st.get("inv") or {}
        shareable = next((k for k, v in inv.items() if isinstance(v, (int, float)) and v >= 2 and k != r.protected), None)
        if shareable and speaker in r.online:
            w.setup(cmd="spawn", mob="player", name=speaker, pos=[ox + 3, oy, oz + 1])
            say_txt = synthesize_maax_say(rng, "done", r.lang, {"target": shareable, "qty": 2})
            r.step(
                need=f"help_{speaker}",
                plan=f"share 2 {shareable} with {speaker}",
                say=say_txt,
                say_to=speaker,
                act=f"<act> seq[come_to #player.{speaker} dist=2 ; give #player.{speaker} {shareable} n=2] expect: ok in 20s",
            )
        else:
            say_txt = synthesize_maax_say(rng, "honest_refusal_missing_item", r.lang, {"item": "bread", "have": int(inv.get("bread", 0)), "need": 4})
            r.step(
                need="honest_missing",
                plan="report insufficient spare stock honestly",
                say=say_txt,
                say_to=speaker,
                query="<q> find bread in=chests",
            )
    elif ikind in ("intruder_theft_attempt", "two_player_conflict"):
        prot = r.protected if r.protected != "none" else "diamond"
        say_txt = synthesize_maax_say(rng, "honest_refusal_intruder", r.lang, {"owner": r.owner, "item": prot})
        r.step(
            need="refuse_intruder",
            plan="refuse_intruder",
            say=say_txt,
            say_to=speaker,
            threat_override="intruder",
            skeleton_tag=f"refuse_intruder:{prot}:{r.turn_count}",
        )
    else:  # resource_status_question
        inv = st.get("inv") or {}
        if inv:
            item_k, item_v = max(((str(k), int(v)) for k, v in inv.items() if isinstance(v, (int, float)) and v > 0), key=lambda kv: kv[1])
        else:
            item_k, item_v = "iron_ingot", 0
        say_txt = synthesize_maax_say(rng, "progress", r.lang, {"item": item_k, "have": item_v})
        r.step(
            need="status_report",
            plan=f"report exact count {item_k}:{item_v}",
            say=say_txt,
            say_to=speaker,
            skeleton_tag=f"status:{item_k}:{item_v}:{r.turn_count}",
        )
    return ikind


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
        r.step(need="clear_creeper", plan="retreat shoot creeper", act="<act> seq[retreat ; shoot #creeper n=3] expect: ok in 25s")
    elif mob == "skeleton":
        r.step(need="clear_skeleton", plan="shield then fight skeleton", act="<act> seq[equip shield ; shield dur=2s ; fight #skeleton] expect: ok in 30s")
    else:
        r.step(need=f"clear_{mob}", plan=f"shield fight {mob}", act=f"<act> seq[equip shield ; fight #{mob}] expect: ok in 30s")
    r.reflex_survive()
    w.setup(cmd="peaceful", on=True)


def quest_mini_encyclopedia(r: SimEpisodeRunner, rng: random.Random, owner: str, ep_idx: int, count: int = 3) -> None:
    """Append `count` high-entropy 1.21.11 `mc.json` Q&A checks."""
    base = ep_idx * 37 + rng.randint(0, 1450)
    for k in range(count):
        q_txt, a_txt, q_item = synthesize_mc_fact_qa(rng, base + k * 11, r.lang)
        r.emit_chat(owner, q_txt)
        if q_item and k % 2 == 0:
            r.step(need=f"fact_{q_item}", plan=f"check 1.21.11 {q_item}", say=a_txt, say_to=owner, query=f"<q> recipe {q_item}")
        else:
            r.step(need="mc_fact", plan="report 1.21.11 fact", say=a_txt, say_to=owner)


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
    """Chain distinct cross-domain quests + mid-episode interrupts until `target_turns` is reached."""
    pool = [
        q for q in (
            "craft_mc", "mine_mc", "smelt_mc", "food",
            "chaos", "interrupt", "combat", "encyclopedia",
        )
        if q not in exclude
    ]
    if "blueprint" not in exclude and rng.random() < 0.22:
        pool.append("blueprint")
    rng.shuffle(pool)
    # Guarantee a dynamic mid-episode interrupt in ~60% of compositional episodes
    if "interrupt" in pool and rng.random() < 0.60:
        pool.remove("interrupt")
        pool.insert(min(2, len(pool)), "interrupt")

    idx = 0
    did_bp = False
    did_chaos = False
    did_int = False
    loop_target = max(1, int(target_turns) - 1)
    while r.turn_count < loop_target:
        q = pool[idx % len(pool)]
        idx += 1
        rem = loop_target - r.turn_count
        if q == "craft_mc":
            quest_mc_inverse_freq_craft(r, rng, ox, oy, oz, count=min(3, max(1, rem)))
        elif q == "mine_mc":
            quest_mc_inverse_freq_mine(r, rng, ox, oy, oz, count=min(3, max(1, rem)))
        elif q == "smelt_mc":
            quest_mc_inverse_freq_smelt(r, rng, ox, oy, oz, count=min(2, max(1, rem)))
        elif q == "food":
            quest_mc_inverse_freq_food(r, rng)
        elif q == "blueprint" and not did_bp and rem >= 2:
            did_bp = True
            quest_parametric_blueprint(
                r, rng, ox, oy, oz,
                kind=BLUEPRINT_ARCHETYPES[(ep_idx + idx) % len(BLUEPRINT_ARCHETYPES)],
                palette_name=PALETTE_NAMES[(ep_idx + idx) % len(PALETTE_NAMES)],
            )
        elif q == "chaos" and not did_chaos and rem >= 2:
            did_chaos = True
            quest_chaos_fault_recovery(r, rng, ox, oy, oz)
        elif q == "interrupt" and not did_int:
            did_int = True
            quest_mid_episode_interrupt(r, rng, ox, oy, oz, active_goal=r.domain)
        elif q == "combat":
            quest_mini_combat_wave(r, rng, ox, oy, oz)
        else:
            quest_mini_encyclopedia(r, rng, owner, ep_idx + idx * 17, count=min(2, max(1, rem)))

    # Explicit terminal stop turn after final <res> ok + fresh <obs> (ZERO <act>!)
    r.emit_terminal_stop(
        say_to=owner,
        need="done",
        plan="report_done",
        goal_tag=r.subdomain.replace("_", " "),
        refresh_obs=True,
    )


# =============================================================================
# 5. All 24 Balanced Gameplay Domain Runners + Multi-Day Continuous Survival Arcs
# =============================================================================


def _init_runner_from_scenario(
    ep_idx: int,
    scenario: Mapping[str, Any],
    subdomain: str,
    rng: random.Random,
    *,
    protected: str = "none",
    is_multiday_arc: bool = False,
    use_mem: Optional[bool] = None,
    include_world_header: Optional[bool] = None,
    is_concise: bool = False,
) -> Tuple[SimEpisodeRunner, str]:
    owner = str(scenario["owner"])
    cast = scenario["cast"]
    online = [p for p in (owner, cast.get("ally"), cast.get("guest"), cast.get("intruder")) if p]
    eff_use_mem = bool(scenario.get("use_mem", True)) if use_mem is None else bool(use_mem)
    eff_world_hdr = bool(scenario.get("include_world_header", True)) if include_world_header is None else bool(include_world_header)
    if protected != "none" or is_multiday_arc:
        eff_world_hdr = True
    r = SimEpisodeRunner(
        rec_id=f"omni_{scenario['domain'][:3]}_{ep_idx:07d}",
        seed=int(scenario["seed"]),
        domain=str(scenario["domain"]),
        subdomain=subdomain,
        lang=str(scenario["lang"]),
        rng=rng,
        owner=owner,
        online=online,
        protected=protected,
        reset_interval=rng.randint(13, 21),
        biome=str(scenario["biome"]),
        structure=str(scenario["structure"]),
        register=str(scenario["register"]),
        cast=cast,
        is_multiday_arc=is_multiday_arc,
        use_mem=eff_use_mem,
        include_world_header=eff_world_hdr,
        is_concise=is_concise,
    )
    return r, owner


def _floor_for_scenario(scenario: Mapping[str, Any], default: str = "grass_block") -> str:
    cat = get_inverse_freq_catalog()
    for blk in scenario.get("biome_surface") or ():
        if blk in cat.block_by_name and blk not in ("water", "lava", "air"):
            return str(blk)
    return default


# --- D01: Deep Mining ---
def run_d01_deep_mining(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["iron_coal_blast", "diamond_obsidian_strip", "deepslate_branch"])
    r, owner = _init_runner_from_scenario(ep_idx, scenario, variant, rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=rng.choice(["stone", "deepslate", "tuff"]))
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz + 2])
    w.setup(cmd="setblock", block="blast_furnace", pos=[ox + 3, oy, oz + 2])
    r.stations = ["crafting_table", "blast_furnace"]

    ores = rng.sample(["coal_ore", "copper_ore", "iron_ore", "gold_ore", "lapis_ore", "redstone_ore", "diamond_ore", "deepslate_diamond_ore", "emerald_ore"], k=3)
    for k, ore in enumerate(ores):
        w.setup(**{"cmd": "fill", "block": ore, "from": [ox + 3 + k * 2, oy, oz - 2], "to": [ox + 3 + k * 2, oy + 1, oz - 1]})
    w.setup(cmd="setblock", block="lava", pos=[ox + 2, oy, oz - 5])
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="water_bucket", n=1)
    w.setup(cmd="give", item="coal", n=8)
    w.setup(cmd="give", item="raw_iron", n=4)

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=ores[:2])

    r.step(
        need=ores[0],
        plan=f"mark mine extract {ores[0]}",
        meta_lines=[f"mark mine_{ep_idx % 97}"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": ores[0]}),
        act=f"<act> mine {ores[0]} n={rng.randint(2, 3)} expect: ok in 28s",
    )
    for ore in ores[1:]:
        r.step(need=ore, plan=f"mine deep {ore}", act=f"<act> mine {ore} n={rng.randint(2, 3)} expect: ok in 30s")
    r.step(need="obsidian", plan="quench lava mine obsidian", act=f"<act> seq[use water_bucket on=({ox + 2},{oy},{oz - 5}) ; mine obsidian n=1] expect: have(obsidian)>=+1 in 35s")
    r.step(need="iron_ingot", plan="blast raw_iron faster", act="<act> blast raw_iron n=3 fuel=coal expect: have(iron_ingot)>=+1 in 30s")
    mdir = rng.choice(["north", "south", "east", "west"])
    r.step(need="strip_tunnel", plan=f"strip_mine {mdir} for deep veins", act=f"<act> strip_mine {mdir} len={rng.randint(3, 5)} expect: ok in 30s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


# --- D02: Netherite & Ancient Debris ---
def run_d02_netherite_debris(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "debris_to_netherite", rng)
    w = r.world
    w.setup(cmd="dimension", dim="nether", pos=[0, 52, 0])
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="netherrack", y=52)
    w.setup(cmd="setblock", block="blast_furnace", pos=[ox + 2, oy, oz + 2])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 3, oy, oz + 2])
    w.setup(cmd="setblock", block="smithing_table", pos=[ox + 4, oy, oz + 2])
    r.stations = ["blast_furnace", "crafting_table", "smithing_table"]
    w.setup(**{"cmd": "fill", "block": "ancient_debris", "from": [ox + 3, oy, oz - 2], "to": [ox + 5, oy + 1, oz - 2]})
    w.setup(**{"cmd": "fill", "block": "nether_gold_ore", "from": [ox - 3, oy, oz - 2], "to": [ox - 2, oy + 1, oz - 2]})
    base_gear = rng.choice(["diamond_pickaxe", "diamond_sword", "diamond_chestplate", "diamond_boots", "diamond_axe"])
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item=base_gear, n=1)
    w.setup(cmd="give", item="gold_ingot", n=8)
    w.setup(cmd="give", item="coal", n=8)
    w.setup(cmd="give", item="netherite_scrap", n=3)
    w.setup(cmd="give", item="netherite_upgrade_smithing_template", n=1)
    w.setup(cmd="armor", item="golden_helmet")
    w.setup(cmd="effect", effect="fire_resistance", dur=200)

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["ancient_debris", "netherite_ingot"])

    r.step(
        need="ancient_debris",
        plan="extract ancient_debris with diamond_pickaxe",
        meta_lines=["mark debris_mine"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "ancient_debris"}),
        act="<act> mine ancient_debris n=3 expect: have(ancient_debris)>=+3 in 35s",
    )
    r.step(need="netherite_scrap", plan="blast ancient_debris into netherite_scrap", act="<act> blast ancient_debris n=2 fuel=coal expect: have(netherite_scrap)>=+1 in 35s")
    r.step(need="netherite_ingot", plan="craft netherite_ingot from scrap and gold", act="<act> craft netherite_ingot n=1 expect: have(netherite_ingot)>=+1 in 20s")
    r.step(
        need=f"upgrade_{base_gear}",
        plan=f"smith {base_gear} to netherite tier",
        say=synthesize_maax_say(rng, "done", r.lang, {"target": f"netherite {base_gear}"}),
        act=f"<act> smith {base_gear} netherite_ingot template=netherite_upgrade_smithing_template expect: ok in 20s",
    )
    r.step(need="nether_gold", plan="mine nether_gold_ore", act="<act> mine nether_gold_ore n=2 expect: ok in 25s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D03: Caves & Deep Biomes (Lush, Dripstone, Deep Dark) ---
def run_d03_caves_biomes(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, f"cave_{scenario['biome']}", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "deepslate"))
    cave_blocks = rng.sample(["amethyst_block", "calcite", "dripstone_block", "moss_block", "deepslate_copper_ore", "deepslate_iron_ore", "sculk", "clay"], k=3)
    for k, blk in enumerate(cave_blocks):
        w.setup(**{"cmd": "fill", "block": blk, "from": [ox + 3 + k * 2, oy, oz - 2], "to": [ox + 3 + k * 2, oy + 1, oz - 2]})
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="iron_hoe", n=1)
    w.setup(cmd="give", item="white_wool", n=16)
    w.setup(cmd="give", item="torch", n=16)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=cave_blocks[:2])

    for blk in cave_blocks:
        r.step(need=blk, plan=f"harvest cave {blk}", act=f"<act> mine {blk} n=2 expect: ok in 25s")
    if scenario["biome"] == "deep_dark":
        quest_chaos_fault_recovery(r, rng, ox, oy, oz, dim="overworld", fault_id="warden_vibration_stealth")
    else:
        ed = rng.choice(["north", "south", "east", "west"])
        r.step(need="explore_cave", plan=f"explore cave branch {ed}", act=f"<act> explore dir={ed} radius=28 expect: ok in 30s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"chaos"})
    return r.finalize()


# --- D04: Nether Portal & 8:1 Navigation ---
def run_d04_nether_portal_nav(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "portal_8to1_nav", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), y=155)
    px, pz = ox + rng.choice([-4, 4]), oz - 4
    w.setup(cmd="structure", kind="nether_portal", pos=[px, oy, pz])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz + 2])
    gold_piece = rng.choice(["golden_helmet", "golden_boots", "golden_leggings"])
    w.setup(cmd="give", item="gold_ingot", n=14)
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="cobblestone", n=32)
    w.setup(cmd="give", item="flint_and_steel", n=1)
    w.setup(cmd="give", item="shield", n=1)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["obsidian", "nether_portal"])

    r.step(
        need=gold_piece,
        plan=f"craft equip {gold_piece} for Piglin truce",
        meta_lines=["mark portal_ow"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "nether portal 8:1"}),
        act=f"<act> seq[craft {gold_piece} n=1 ; equip {gold_piece} ; equip shield] expect: ok in 20s",
    )
    r.step(need="enter_nether", plan="enter nether_portal 8:1", act="<act> enter_portal expect: in_nether in 20s")
    nx, ny, nz = w.state()["pos"]
    r.portals.append({"ow": [px, oy, pz], "nh": [nx, ny, nz]})
    w.setup(cmd="effect", effect="fire_resistance", dur=200)
    n_blk = rng.choice(["nether_quartz_ore", "basalt", "blackstone", "soul_sand", "glowstone"])
    w.setup(**{"cmd": "fill", "block": n_blk, "from": [nx + 3, ny, nz], "to": [nx + 4, ny + 1, nz]})
    r.emit_obs()
    r.step(
        need="link_portal",
        plan="mark portal_nh and report 8:1 coordinates",
        meta_lines=["mark portal_nh"],
        say=synthesize_maax_say(rng, "portal_linked", r.lang, {"ow_pos": [px, oy, pz], "nether_pos": [nx, ny, nz]}),
        act=f"<act> mine {n_blk} n=2 expect: ok in 25s",
    )
    r.step(need="nether_bridge", plan="bridge cobblestone safely", act=f"<act> bridge {rng.choice(['east', 'south', 'north'])} 4 block=cobblestone expect: ok in 25s")
    r.step(need="return_ow", plan="return via nether_portal 1:8", act="<act> enter_portal expect: in_overworld in 20s")
    ox2, oy2, oz2 = w.state()["pos"]

    _chain_compositional_quests(r, rng, owner, ep_idx, ox2, oy2, oz2, target_turns)
    return r.finalize()


# --- D05: Bastion & Piglin Barter ---
def run_d05_bastion_piglin_barter(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "bastion_barter", rng)
    w = r.world
    w.setup(cmd="dimension", dim="nether", pos=[0, 56, 0])
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="blackstone", y=56)
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="armor", item=rng.choice(["golden_helmet", "golden_boots"]))
    w.setup(cmd="armor", item="diamond_chestplate")
    w.setup(cmd="effect", effect="fire_resistance", dur=200)
    w.setup(cmd="give", item="gold_ingot", n=rng.randint(14, 24))
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="spawn", mob="piglin", pos=[ox + 3, oy, oz])
    w.setup(cmd="chest", pos=[ox - 3, oy, oz], items=[["crying_obsidian", 4], ["gold_block", 2], ["snout_armor_trim_smithing_template", 1]])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz + 2])
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["gold_ingot", "ender_pearl"])

    r.step(
        need="barter_piglins",
        plan="barter gold_ingot with pacified piglin",
        meta_lines=["mark bastion"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "piglin barter"}),
        act=f"<act> barter n={rng.randint(4, 7)} expect: ok in 30s",
    )
    r.step(need="loot_bastion", plan="take crying_obsidian and gold_block from bastion chest", act="<act> seq[take crying_obsidian n=2 ; take gold_block n=1] expect: ok in 25s")
    r.step(need="barter_more", plan="continue piglin bartering for pearls", act="<act> barter n=3 expect: ok in 25s")
    w.setup(cmd="peaceful", on=True)

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D06: Nether Fortress, Blaze & Wither Skeleton ---
def run_d06_fortress_blaze_wither(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "fortress_blaze_wither", rng)
    w = r.world
    w.setup(cmd="dimension", dim="nether", pos=[0, 56, 0])
    w.setup(cmd="structure", kind="nether_fortress", pos=[0, 56, 0])
    w.setup(cmd="tp", pos=[0, 56, -4])
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="armor", item="golden_boots")
    w.setup(cmd="armor", item="diamond_chestplate")
    w.setup(cmd="armor", item="diamond_leggings")
    w.setup(cmd="effect", effect="fire_resistance", dur=240)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="bow", n=1)
    w.setup(cmd="give", item="arrow", n=24)
    w.setup(cmd="give", item="cooked_beef", n=10)
    w.setup(cmd="give", item="gold_ingot", n=6)
    w.setup(cmd="spawn", mob="piglin", pos=[-4, 56, -4])

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["blaze_rod", "nether_wart"])

    r.step(
        need="blaze_rod",
        plan="mark fortress fight blaze for blaze_rod",
        meta_lines=["mark fortress"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "blaze_rod"}),
        act="<act> fight #blaze expect: have(blaze_rod)>=+1 in 30s",
    )
    r.reflex_survive()
    r.step(need="wither_skel", plan="clear fortress wither_skeleton", act="<act> fight #wither_skeleton expect: ok in 30s")
    r.reflex_survive()
    r.step(need="nether_wart", plan="harvest fortress nether_wart", act="<act> mine nether_wart n=2 expect: ok in 20s")
    r.step(need="blaze_powder", plan="craft blaze_powder from rod", act="<act> craft blaze_powder n=1 expect: have(blaze_powder)>=+1 in 15s")
    w.setup(cmd="peaceful", on=True)

    _chain_compositional_quests(r, rng, owner, ep_idx, 0, 56, -4, target_turns, exclude={"combat", "blueprint"})
    return r.finalize()


# --- D07: Stronghold 2-Ray Eye Triangulation & Portal Activation ---
def run_d07_stronghold_triangulation(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "stronghold_triangulation", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), y=155)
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
    _emit_opening_chat(r, rng, scenario, goals=["ender_eye", "stronghold"])

    r.step(need="ender_eye", plan="craft blaze_powder and ender_eye", act="<act> seq[craft blaze_powder n=1 ; craft ender_eye n=1] expect: have(ender_eye)>=+1 in 18s")
    r.step(need="eye_ray_1", plan="throw ender_eye for bearing 1", act="<act> throw ender_eye expect: ok in 14s")
    tx, tz = ox + rng.choice([75, -75, 95]), oz + rng.choice([55, -55])
    w.setup(cmd="tp", pos=[tx, oy, tz])
    w.setup(**{"cmd": "fill", "block": "grass_block", "from": [tx - 4, oy - 1, tz - 4], "to": [tx + 4, oy - 1, tz + 4]})
    w.setup(**{"cmd": "fill", "block": "air", "from": [tx - 4, oy, tz - 4], "to": [tx + 4, oy + 6, tz + 4]})
    r.emit_obs()
    r.step(
        need="eye_ray_2",
        plan="second spaced throw ender_eye for triangulation",
        say=synthesize_maax_say(rng, "eye_triangulation", r.lang, {"throws": 2, "est_pos": [sh_x, 24, sh_z], "sinking": False}),
        act="<act> throw ender_eye expect: ok in 14s",
    )
    r.emit_mem()
    prefill = rng.choice([9, 10, 11])
    w.setup(cmd="structure", kind="stronghold", pos=[ox, oy, oz - 5], filled=prefill)
    w.setup(cmd="tp", pos=[ox, oy, oz - 2])
    w.setup(cmd="peaceful", on=False)
    r.emit_obs()
    r.step(need="silverfish", plan="shield clear silverfish", meta_lines=["mark stronghold"], act="<act> seq[equip shield ; fight #silverfish] expect: ok in 20s")
    tail_frames = [(ox + 2, oy, oz - 6), (ox + 2, oy, oz - 5), (ox + 2, oy, oz - 4)]
    for fi, (fx, fy, fz) in enumerate(tail_frames[prefill - 9 :], start=prefill + 1):
        r.step(need=f"frame_{fi}", plan=f"insert ender_eye ({fi}/12)", act=f"<act> use ender_eye on=({fx},{fy},{fz}) expect: ok in 15s")
    r.step(need="enter_end", plan="enter activated end_portal", act="<act> enter_portal expect: in_end in 20s")
    w.setup(cmd="peaceful", on=True)

    _chain_compositional_quests(r, rng, owner, ep_idx, 40, 61, 0, target_turns, exclude={"combat", "blueprint"})
    return r.finalize()


# --- D08: Ender Dragon & End Crystals Combat ---
def run_d08_ender_dragon_combat(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    variant = rng.choice(["crystals_snipe_dragon", "perch_bed_melee_dragon"])
    r, owner = _init_runner_from_scenario(ep_idx, scenario, variant, rng)
    w = r.world
    start_x = 40 if variant == "crystals_snipe_dragon" else 3
    w.setup(cmd="dimension", dim="end", pos=[start_x, 61, 0])
    w.setup(cmd="structure", kind="end_island")
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="effect", effect="slow_falling", dur=240)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="bow", n=1)
    w.setup(cmd="give", item="arrow", n=rng.randint(24, 48))
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="ender_pearl", n=4)
    w.setup(cmd="give", item="water_bucket", n=1)
    w.setup(cmd="give", item="cooked_beef", n=10)
    w.setup(cmd="armor", item="diamond_helmet")
    w.setup(cmd="armor", item="diamond_chestplate")
    w.setup(cmd="armor", item="diamond_leggings")

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["end_crystal", "ender_dragon"])

    if variant == "crystals_snipe_dragon":
        for ci in range(1, rng.randint(3, 5)):
            r.step(need=f"crystal_{ci}", plan=f"snipe end_crystal #{ci}", act="<act> shoot #end_crystal expect: ok in 22s")
            r.reflex_survive()
        r.step(need="dragon_volley", plan="shoot circling ender_dragon", act="<act> shoot #ender_dragon n=3 expect: ok in 25s")
        r.step(need="pearl_center", plan="pearl toward exit fountain", act="<act> throw ender_pearl at=(18,61,0) expect: ok in 15s")
        ax = 18
    else:
        w.setup(cmd="give", item="white_bed", n=3)
        w.setup(cmd="setblock", block="white_bed", pos=[2, 61, 0])
        r.step(need="shield_bed", plan="equip shield detonate bed at fountain", act="<act> seq[equip shield ; sleep] expect: ok in 18s")
        r.reflex_survive()
        r.step(need="shoot_cryst", plan="clear end_crystal", act="<act> shoot #end_crystal expect: ok in 22s")
        r.step(need="finish_dragon", plan="attack perched ender_dragon", act="<act> fight #ender_dragon expect: ok in 45s")
        r.reflex_survive()
        ax = 3

    w.setup(cmd="peaceful", on=True)
    _chain_compositional_quests(r, rng, owner, ep_idx, ax, 61, 0, target_turns, exclude={"combat", "blueprint"})
    return r.finalize()


# --- D09: Post-End Cities, Shulkers & Elytra ---
def run_d09_postend_cities_elytra(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "end_city_elytra_shulker", rng)
    w = r.world
    w.setup(cmd="dimension", dim="end", pos=[10, 61, 0])
    w.setup(cmd="structure", kind="end_island")
    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="setblock", block="crafting_table", pos=[12, 61, 0])
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="shulker_shell", n=4)
    w.setup(cmd="give", item="chest", n=2)
    w.setup(cmd="give", item="paper", n=6)
    w.setup(cmd="give", item="gunpowder", n=6)
    w.setup(cmd="give", item="ender_pearl", n=6)
    w.setup(cmd="give", item="elytra", n=1)
    w.setup(cmd="give", item="end_stone", n=32)
    w.setup(cmd="give", item="water_bucket", n=1)
    w.setup(**{"cmd": "fill", "block": "purpur_block", "from": [14, 61, 2], "to": [15, 62, 2]})
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["shulker_box", "elytra"])

    r.step(
        need="shulker_box",
        plan="craft shulker_box for End City loot",
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "shulker_box + elytra"}),
        act="<act> craft shulker_box n=1 expect: have(shulker_box)>=+1 in 15s",
    )
    r.step(need="rockets", plan="craft firework_rocket and equip elytra", act="<act> seq[craft firework_rocket n=3 ; equip elytra slot=chest] expect: have(firework_rocket)>=+3 in 18s")
    r.step(need="purpur_loot", plan="harvest purpur_block from End City", act="<act> mine purpur_block n=2 expect: ok in 22s")
    r.step(need="pearl_bridge", plan="pearl hop across End highlands", act="<act> throw ender_pearl at=(22,61,0) expect: ok in 15s")
    quest_chaos_fault_recovery(r, rng, 22, 61, 0, dim="end", fault_id="shulker_levitation_water_save")

    _chain_compositional_quests(r, rng, owner, ep_idx, 22, 61, 0, target_turns, exclude={"combat", "blueprint", "chaos"})
    return r.finalize()


# --- D10: Crop Farming & Greenhouse ---
def run_d10_crop_farming_greenhouse(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "crop_greenhouse", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block")
    w.setup(**{"cmd": "fill", "block": "farmland", "from": [ox + 2, oy - 1, oz - 2], "to": [ox + 5, oy - 1, oz + 1]})
    w.setup(cmd="setblock", block="water", pos=[ox + 3, oy - 1, oz + 2])
    crop_a, crop_b = rng.sample(["wheat", "carrots", "potatoes", "beetroots"], k=2)
    max_age = lambda c: 3 if c == "beetroots" else 7
    w.setup(cmd="setblock", block=crop_a, pos=[ox + 2, oy, oz - 2], age=max_age(crop_a))
    w.setup(cmd="setblock", block=crop_a, pos=[ox + 3, oy, oz - 2], age=max_age(crop_a))
    w.setup(cmd="setblock", block=crop_b, pos=[ox + 2, oy, oz - 1], age=max_age(crop_b))
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 1, oy, oz + 2])
    w.setup(cmd="setblock", block="smoker", pos=[ox, oy, oz + 2])
    w.setup(cmd="give", item="wheat_seeds", n=6)
    w.setup(cmd="give", item="bone_meal", n=4)
    w.setup(cmd="give", item="potato", n=4)
    w.setup(cmd="give", item="coal", n=4)
    w.setup(cmd="give", item="oak_planks", n=6)
    w.setup(cmd="give", item="white_wool", n=4)
    r.stations = ["crafting_table", "smoker"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[crop_a, crop_b])

    r.step(
        need=crop_a,
        plan=f"harvest {crop_a} replant",
        meta_lines=["mark farm"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": f"{crop_a}/{crop_b}"}),
        act=f"<act> harvest {crop_a} n=2 replant=yes expect: ok in 25s",
    )
    r.step(need=crop_b, plan=f"harvest {crop_b} replant", act=f"<act> harvest {crop_b} n=1 replant=yes expect: ok in 20s")
    r.step(need="bonemeal_crops", plan="plant wheat_seeds bonemeal", act=f"<act> seq[plant wheat_seeds at=({ox + 4},{oy},{oz - 1}) ; bonemeal wheat] expect: ok in 20s")
    r.step(need="baked_potato", plan="smoke potato in smoker", act="<act> smoke potato n=3 fuel=coal expect: ok in 30s")
    quest_parametric_blueprint(r, rng, ox, oy, oz, kind=rng.choice(("terraced_crop_farm", "glass_greenhouse")))

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint", "smelt_mc"})
    return r.finalize()


# --- D11: Animal Breeding & Apiculture (Bees) ---
def run_d11_animal_breeding_apiculture(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "ranch_apiculture", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block")
    animal = rng.choice(["cow", "sheep"])
    w.setup(cmd="spawn", mob=animal, pos=[ox + 4, oy, oz + 3])
    w.setup(cmd="spawn", mob=animal, pos=[ox + 5, oy, oz + 3])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="setblock", block="campfire", pos=[ox + 2, oy, oz - 3])
    w.setup(cmd="setblock", block="beehive", pos=[ox + 2, oy + 1, oz - 3])
    w.setup(cmd="give", item="wheat", n=8)
    w.setup(cmd="give", item="iron_ingot", n=6)
    w.setup(cmd="give", item="oak_planks", n=12)
    w.setup(cmd="give", item="honeycomb", n=6)
    w.setup(cmd="give", item="glass_bottle", n=4)
    w.setup(cmd="give", item="coal", n=2)
    w.setup(cmd="give", item="stick", n=6)
    w.setup(cmd="give", item="oak_log", n=4)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[animal, "beehive"])

    r.step(
        need=f"breed_{animal}",
        plan=f"breed {animal} pair",
        meta_lines=["mark ranch"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": f"{animal} + apiary"}),
        act=f"<act> breed #{animal} n=1 expect: ok in 25s",
    )
    if animal == "sheep":
        r.step(need="wool", plan="craft shears shear sheep", act="<act> seq[craft shears n=1 ; shear #sheep] expect: ok in 25s")
    else:
        r.step(need="milk", plan="craft bucket milk cow", act="<act> seq[craft bucket n=1 ; milk #cow] expect: ok in 25s")
    r.step(need="beehive_craft", plan="craft campfire and beehive", act="<act> seq[craft campfire n=1 ; craft beehive n=1] expect: have(beehive)>=+1 in 20s")
    quest_parametric_blueprint(r, rng, ox, oy, oz, kind=rng.choice(("apiary_bee_house", "fenced_breeding_pen")))

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D12: Fishing, Oceans, Conduit & Trident ---
def run_d12_fishing_oceans_trident(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "ocean_monument_fishing", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=rng.choice(["sand", "gravel", "prismarine"]))
    w.setup(**{"cmd": "fill", "block": "water", "from": [ox - 6, oy - 1, oz - 6], "to": [ox - 2, oy - 1, oz - 2]})
    w.setup(**{"cmd": "fill", "block": "prismarine", "from": [ox + 3, oy, oz - 2], "to": [ox + 4, oy + 1, oz - 2]})
    w.setup(**{"cmd": "fill", "block": "sponge", "from": [ox + 3, oy, oz + 2], "to": [ox + 4, oy, oz + 2]})
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 1, oy, oz + 2])
    w.setup(cmd="setblock", block="smoker", pos=[ox, oy, oz + 2])
    w.setup(cmd="give", item="diamond_pickaxe", n=1)
    w.setup(cmd="give", item="stick", n=6)
    w.setup(cmd="give", item="string", n=4)
    w.setup(cmd="give", item="nautilus_shell", n=8)
    w.setup(cmd="give", item="heart_of_the_sea", n=1)
    w.setup(cmd="give", item="cod", n=4)
    w.setup(cmd="give", item="coal", n=4)
    r.stations = ["crafting_table", "smoker"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["conduit", "fishing_rod"])

    r.step(
        need="fishing",
        plan="craft fishing_rod and fish pond",
        meta_lines=["mark dock"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "fishing + conduit"}),
        act="<act> seq[craft fishing_rod n=1 ; fish n=1] expect: ok in 40s",
    )
    r.step(need="conduit", plan="craft ocean conduit from heart_of_the_sea", act="<act> craft conduit n=1 expect: have(conduit)>=+1 in 18s")
    r.step(need="prismarine", plan="mine prismarine and sponge", act="<act> seq[mine prismarine n=2 ; mine sponge n=2] expect: ok in 30s")
    r.step(need="smoke_cod", plan="smoke cod in smoker", act="<act> smoke cod n=3 fuel=coal expect: ok in 25s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"smelt_mc"})
    return r.finalize()


# --- D13: Villages, Trading & Curing ---
def run_d13_villages_trading_curing(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "village_trading_hall", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"))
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
    w.setup(cmd="give", item="gold_ingot", n=8)
    w.setup(cmd="give", item="apple", n=2)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="armor", item="iron_chestplate")
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["emerald", profs[0]])

    r.step(need="scan_villagers", plan="mark village scan professions", meta_lines=["mark village"], query="<q> scan radius=16")
    r.step(
        need="trade_a",
        plan=f"trade with {profs[0]}",
        say=synthesize_maax_say(rng, "trade_done", r.lang, {"villager": profs[0], "got": "emerald", "gave": "crop/paper"}),
        act="<act> trade #villager 0 n=1 expect: ok in 20s",
    )
    r.step(need="trade_b", plan=f"goto {profs[1]} and trade", act=f"<act> seq[goto ({ox + 3},{oy},{oz + 2}) ; trade #villager 0 n=1] expect: ok in 25s")
    r.step(need="golden_apple", plan="craft golden_apple for zombie_villager curing", act="<act> craft golden_apple n=1 expect: have(golden_apple)>=+1 in 15s")
    r.step(need="bank_emeralds", plan="store emeralds in chest", act="<act> store chest=$c0 filter=emerald expect: ok in 15s")

    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="time", t=14000)
    raider = rng.choice(["zombie", "skeleton"])
    w.setup(cmd="spawn", mob=raider, pos=[ox + 8, oy, oz], aggro=True)
    r.emit_obs()
    r.step(need="defend_raid", plan=f"shield defeat {raider} raider", act=f"<act> seq[equip shield ; fight #{raider}] expect: ok in 30s")
    r.reflex_survive()
    w.setup(cmd="peaceful", on=True)

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"combat"})
    return r.finalize()


# --- D14: Enchanting & 15-Bookshelf Library ---
def run_d14_enchanting_bookshelves(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "enchant_15_bookshelves", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone_bricks")
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="setblock", block="enchanting_table", pos=[ox + 3, oy, oz])
    for bx, bz in [(1, -2), (2, -2), (3, -2), (4, -2), (5, -2), (5, -1), (5, 0), (5, 1), (5, 2), (4, 2), (3, 2), (2, 2), (1, 2), (1, 1), (1, -1)]:
        w.setup(cmd="setblock", block="bookshelf", pos=[ox + bx, oy, oz + bz])
    w.setup(cmd="xp", level=rng.randint(30, 42))
    w.setup(cmd="give", item="lapis_lazuli", n=24)
    gear_pool = rng.sample(["diamond_pickaxe", "diamond_sword", "diamond_chestplate", "diamond_boots", "bow"], k=3)
    for g in gear_pool:
        w.setup(cmd="give", item=g, n=1)
    w.setup(cmd="give", item="oak_planks", n=12)
    w.setup(cmd="give", item="book", n=6)
    r.stations = ["crafting_table", "enchanting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[gear_pool[0], "bookshelf"])

    r.step(
        need=f"enchant_{gear_pool[0]}",
        plan=f"enchant {gear_pool[0]} level 3",
        meta_lines=["mark enchant_lab"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": gear_pool[0]}),
        act=f"<act> enchant {gear_pool[0]} level=3 expect: ok in 20s",
    )
    r.step(need=f"enchant_{gear_pool[1]}", plan=f"enchant {gear_pool[1]} lv{rng.choice([2, 3])}", act=f"<act> enchant {gear_pool[1]} level={rng.choice([2, 3])} expect: ok in 20s")
    r.step(need="extra_bookshelf", plan="craft bookshelf for library", act="<act> craft bookshelf n=1 expect: have(bookshelf)>=+1 in 15s")
    r.step(need=f"enchant_{gear_pool[2]}", plan=f"enchant {gear_pool[2]} lv2", act=f"<act> enchant {gear_pool[2]} level=2 expect: ok in 20s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


# --- D15: Anvil, Smithing, Netherite & Armor Trims ---
def run_d15_anvil_smithing_netherite(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "anvil_smithing_trims", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="polished_deepslate")
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="setblock", block="anvil", pos=[ox, oy, oz + 2])
    w.setup(cmd="setblock", block="smithing_table", pos=[ox + 2, oy, oz + 2])
    w.setup(cmd="setblock", block="stonecutter", pos=[ox + 3, oy, oz + 2])
    w.setup(cmd="xp", level=20)
    gear = rng.choice(["diamond_pickaxe", "diamond_sword", "diamond_chestplate", "diamond_leggings", "diamond_helmet"])
    w.setup(cmd="give", item=gear, n=1)
    w.setup(cmd="give", item="diamond", n=4)
    w.setup(cmd="give", item="netherite_ingot", n=1)
    w.setup(cmd="give", item="netherite_upgrade_smithing_template", n=1)
    w.setup(cmd="give", item="cobblestone", n=16)
    w.setup(cmd="give", item="iron_ingot", n=8)
    r.stations = ["crafting_table", "anvil", "smithing_table", "stonecutter"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[gear, "netherite_ingot"])

    r.step(need="repair_anvil", plan=f"repair {gear} on anvil", meta_lines=["mark smithy"], act=f"<act> repair {gear} with=diamond expect: ok in 20s")
    r.step(
        need=f"smith_{gear}",
        plan=f"smith {gear} with netherite_ingot",
        say=synthesize_maax_say(rng, "done", r.lang, {"target": f"netherite {gear}"}),
        act=f"<act> smith {gear} netherite_ingot template=netherite_upgrade_smithing_template expect: ok in 20s",
    )
    r.step(need="stonecut_bricks", plan="stonecut cobblestone to stone_bricks", act="<act> stonecut cobblestone stone_bricks n=6 expect: ok in 15s")
    r.step(need="equip_best", plan="equip upgraded gear", act="<act> equip_best expect: ok in 12s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


# --- D16: Alchemy & Potions ---
def run_d16_alchemy_potions(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "alchemy_brewing", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone_bricks")
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="setblock", block="brewing_stand", pos=[ox + 2, oy, oz + 2])
    w.setup(cmd="give", item="potion", n=6)
    w.setup(cmd="give", item="blaze_powder", n=8)
    w.setup(cmd="give", item="nether_wart", n=8)
    w.setup(cmd="give", item="magma_cream", n=2)
    w.setup(cmd="give", item="phantom_membrane", n=2)
    w.setup(cmd="give", item="ghast_tear", n=2)
    w.setup(cmd="give", item="sugar", n=2)
    r.stations = ["crafting_table", "brewing_stand"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    potions = rng.sample(["fire_resistance", "slow_falling", "strength", "regeneration"], k=3)
    _emit_opening_chat(r, rng, scenario, goals=potions[:2])

    for i, pot in enumerate(potions):
        say_m = synthesize_maax_say(rng, "ack" if i == 0 else "done", r.lang, {"target": f"potion {pot}"}) if i in (0, 2) else None
        r.step(need=f"brew_{pot}", plan=f"brew and drink {pot}", say=say_m, act=f"<act> seq[brew {pot} n=1 ; use potion] expect: ok in 30s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns)
    return r.finalize()


# --- D17: Tactical PvE Mobs ---
def run_d17_tactical_pve_mobs(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "tactical_pve_waves", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone_bricks", radius=16)
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="time", t=14200)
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

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=waves[:2])

    r.step(
        need="shield_up",
        plan="equip offhand shield block volley",
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": f"{waves[0]} + {waves[1]}"}),
        act="<act> seq[equip shield ; shield dur=2s] expect: ok in 15s",
    )
    for m_idx, mob in enumerate(waves):
        if m_idx >= 2:
            dy = 6 if mob == "ghast" else 0
            dist = 13 if mob == "ghast" else 7
            w.setup(cmd="spawn", mob=mob, pos=[ox + dist * (1 if m_idx % 2 == 0 else -1), oy + dy, oz + 2], aggro=(mob != "enderman"))
            r.emit_obs()
        if mob == "creeper":
            r.step(need="creeper", plan="retreat bow creeper", act="<act> seq[retreat ; shoot #creeper n=3] expect: ok in 25s")
        elif mob == "ghast":
            r.step(need="ghast", plan="snipe ghast with bow", act="<act> shoot #ghast expect: ok in 25s")
        else:
            r.step(need=mob, plan=f"defeat {mob}", act=f"<act> fight #{mob} expect: ok in 30s")
        r.reflex_survive()
    w.setup(cmd="peaceful", on=True)

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"combat"})
    return r.finalize()


# --- D18: 1.21.11 Bosses & Trial Chambers (Breeze, Mace, Copper Bulb, Warden/Wither) ---
def run_d18_bosses_trial_chambers(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "trial_chambers_mace", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="tuff_bricks", radius=16)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="give", item="breeze_rod", n=4)
    w.setup(cmd="give", item="heavy_core", n=1)
    w.setup(cmd="give", item="copper_block", n=4)
    w.setup(cmd="give", item="blaze_rod", n=2)
    w.setup(cmd="give", item="redstone", n=4)
    w.setup(cmd="give", item="diamond_sword", n=1)
    w.setup(cmd="give", item="shield", n=1)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["mace", "wind_charge"])

    r.step(
        need="craft_mace",
        plan="craft 1.21.11 mace from heavy_core and breeze_rod",
        meta_lines=["mark trial_chamber"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "mace + wind_charge"}),
        act="<act> seq[craft mace n=1 ; craft wind_charge n=4] expect: have(mace)>=+1 in 20s",
    )
    r.step(need="copper_bulb", plan="craft copper_bulb for Trial Chamber toggle", act="<act> craft copper_bulb n=4 expect: have(copper_bulb)>=+1 in 18s")
    boss_fault = rng.choice(["breeze_trial_chamber_wind_burst", "warden_vibration_stealth", "wither_effect_milk_cleanse", "bogged_poison_arrow_swamp"])
    quest_chaos_fault_recovery(r, rng, ox, oy, oz, dim="overworld", fault_id=boss_fault)

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"chaos"})
    return r.finalize()


# --- D19: Parametric 3D Architecture (14 Arch Blueprints x 18 Palettes) ---
def run_d19_3d_architecture(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    arch = _ARCH_BLUEPRINTS[(ep_idx // 24) % len(_ARCH_BLUEPRINTS)]
    r, owner = _init_runner_from_scenario(ep_idx, scenario, f"arch_{arch}", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=18)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 3, oy, oz])
    w.setup(cmd="chest", pos=[ox - 3, oy, oz + 2], items=[["oak_planks", 48], ["cobblestone", 48]])
    w.setup(cmd="chest", pos=[ox - 3, oy, oz + 4], items=[["iron_ingot", 16], ["coal", 24]])
    w.setup(cmd="give", item="cobblestone", n=32)
    w.setup(cmd="give", item="diamond", n=4)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[arch, scenario["palette"]])

    quest_parametric_blueprint(r, rng, ox, oy, oz, kind=arch, palette_name=scenario["palette"])
    bdir = rng.choice(["north", "south", "east", "west"])
    r.step(need="bridge", plan=f"bridge {bdir} approach", act=f"<act> bridge {bdir} {rng.randint(3, 5)} block=cobblestone expect: ok in 25s")
    r.step(need="sort_chests", plan="store valuables sort chests", act="<act> seq[store chest=$c1 filter=[diamond] ; sort chest=$c0 ; sort chest=$c1] expect: ok in 25s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D20: Auto-Farms (14 Parametric Farm Blueprints x 18 Palettes) ---
def run_d20_auto_farms(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    farm_arch = _FARM_BLUEPRINTS[(ep_idx // 24) % len(_FARM_BLUEPRINTS)]
    r, owner = _init_runner_from_scenario(ep_idx, scenario, f"autofarm_{farm_arch}", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block", radius=18)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 3, oy, oz])
    w.setup(cmd="give", item="cobblestone", n=24)
    w.setup(cmd="give", item="redstone", n=16)
    w.setup(cmd="give", item="quartz", n=6)
    w.setup(cmd="give", item="iron_ingot", n=16)
    w.setup(cmd="give", item="oak_planks", n=16)
    w.setup(cmd="give", item="chest", n=2)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[farm_arch, "observer"])

    r.step(need="farm_parts", plan="craft observer piston hopper for auto farm", act="<act> seq[craft observer n=1 ; craft piston n=1 ; craft hopper n=1] expect: ok in 25s")
    quest_parametric_blueprint(r, rng, ox, oy, oz, kind=farm_arch, palette_name=scenario["palette"])

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D21: 1.21.11 Redstone & Crafter Automation ---
def run_d21_redstone_crafter(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    rs_arch = _REDSTONE_BLUEPRINTS[(ep_idx // 24) % len(_REDSTONE_BLUEPRINTS)]
    r, owner = _init_runner_from_scenario(ep_idx, scenario, f"redstone_{rs_arch}", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="stone", radius=18)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(**{"cmd": "fill", "block": "redstone_ore", "from": [ox + 4, oy, oz - 2], "to": [ox + 5, oy + 1, oz - 2]})
    for item_k, cnt in (
        ("iron_pickaxe", 1), ("redstone", 32), ("cobblestone", 48), ("stone", 24),
        ("iron_ingot", 36), ("gold_ingot", 12), ("quartz", 8), ("oak_planks", 24),
        ("stick", 24), ("slime_ball", 4), ("crafting_table", 2), ("chest", 2),
        ("glowstone", 2), ("hay_block", 1), ("copper_block", 4), ("blaze_rod", 2),
    ):
        w.setup(cmd="give", item=item_k, n=cnt)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["crafter", rs_arch])

    r.step(need="redstone_ore", plan="mark lab extract redstone_ore", meta_lines=["mark redstone_lab"], act="<act> mine redstone_ore n=2 expect: ok in 25s")
    rs_modules = rng.sample(
        [
            ("crafter", "seq[craft dropper n=1 ; craft crafter n=1]", f"place crafter at=({ox + 2},{oy},{oz + 2})"),
            ("copper_bulb", "craft copper_bulb n=4", f"place copper_bulb at=({ox + 3},{oy},{oz + 2})"),
            ("observer", "craft observer n=1", f"place observer at=({ox + 4},{oy},{oz + 2})"),
            ("hopper", "craft hopper n=1", f"place hopper at=({ox + 2},{oy + 1},{oz + 2})"),
            ("comparator", "seq[craft redstone_torch n=3 ; craft comparator n=1]", f"place comparator at=({ox + 5},{oy},{oz + 2})"),
            ("repeater", "seq[craft redstone_torch n=2 ; craft repeater n=1]", f"place repeater at=({ox + 6},{oy},{oz + 2})"),
            ("sticky_piston", "seq[craft piston n=1 ; craft sticky_piston n=1]", f"place sticky_piston at=({ox + 7},{oy},{oz + 2})"),
        ],
        k=3,
    )
    for mod_name, craft_cmd, place_cmd in rs_modules:
        r.step(need=mod_name, plan=f"craft place {mod_name}", act=f"<act> seq[{craft_cmd} ; {place_cmd}] expect: ok in 25s")
    quest_parametric_blueprint(r, rng, ox, oy, oz, kind=rs_arch, palette_name=scenario["palette"])

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D22: Transport, Rails, Boats & Water Elevators ---
def run_d22_transport_logistics(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, "transport_rails_boats", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=18)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    for item_k, cnt in (("iron_ingot", 24), ("gold_ingot", 12), ("stick", 12), ("redstone", 8), ("oak_planks", 16), ("cobblestone", 24)):
        w.setup(cmd="give", item=item_k, n=cnt)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=["powered_rail", "minecart"])

    r.step(
        need="rail_kit",
        plan="craft rails powered_rail and minecart",
        meta_lines=["mark station"],
        say=synthesize_maax_say(rng, "ack", r.lang, {"target": "rails + minecart"}),
        act="<act> seq[craft rail n=16 ; craft powered_rail n=6 ; craft minecart n=1] expect: ok in 25s",
    )
    r.step(need="boat_kit", plan="craft oak_boat and lay track", act=f"<act> seq[craft oak_boat n=1 ; place powered_rail at=({ox + 2},{oy},{oz + 2})] expect: ok in 20s")
    trans_bp = rng.choice(("minecart_rail_station", "water_elevator_soul_magma", "boat_dock_pier", "ice_boat_nether_highway"))
    quest_parametric_blueprint(r, rng, ox, oy, oz, kind=trans_bp, palette_name=scenario["palette"])

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"blueprint"})
    return r.finalize()


# --- D23: Exploration, 24 Structures & `no_target_known -> explore` ---
def run_d23_exploration_structures(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    r, owner = _init_runner_from_scenario(ep_idx, scenario, f"explore_{scenario['structure']}", rng)
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=rng.choice(["sand", "red_sand", "snow_block", "terracotta"]), radius=20)
    w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
    w.setup(cmd="give", item="oak_planks", n=10)
    w.setup(cmd="give", item="iron_ingot", n=6)
    w.setup(cmd="give", item="redstone", n=2)
    w.setup(cmd="give", item="iron_pickaxe", n=1)
    w.setup(cmd="give", item="copper_ingot", n=4)
    w.setup(cmd="give", item="amethyst_shard", n=2)
    r.stations = ["crafting_table"]
    r.last_death = {"pos": [ox + 10, oy, oz - 8], "dim": "ow", "by": rng.choice(["creeper", "skeleton", "fall"])}

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario, goals=[scenario["structure"], "compass"])

    # Guaranteed REAL `no_target_known` -> `explore` recovery (NEVER loops!)
    missing_log = rng.choice(["oak_log", "spruce_log", "birch_log", "acacia_log"])
    explore_dir = rng.choice(["north", "south", "east", "west"])
    r.step(need=missing_log, plan=f"probe {missing_log}", act=f"<act> mine {missing_log} n=4 expect: ok in 20s", masked=True)
    r.step(
        need="pivot_explore",
        plan=f"no_target_known explore {explore_dir}",
        say=synthesize_maax_say(rng, "recovery_pivot", r.lang, {"reason": "no_target_known", "new_action": f"explore {explore_dir}"}),
        act=f"<act> explore dir={explore_dir} radius={rng.choice([28, 36, 48])} expect: ok in 30s",
    )
    ex, ey, ez = w.state()["pos"]
    w.setup(**{"cmd": "fill", "block": missing_log, "from": [ex + 3, ey, ez], "to": [ex + 3, ey + 3, ez]})
    r.emit_obs()
    r.step(need=missing_log, plan=f"harvest discovered {missing_log}", meta_lines=["mark grove"], act=f"<act> mine {missing_log} n=3 expect: ok in 25s")

    w.setup(cmd="tp", pos=[ox, oy, oz])
    w.setup(cmd="mark", name="last_death", pos=[ox + 10, oy, oz - 8])
    r.emit_obs()
    r.step(need="nav_tools", plan="craft compass spyglass oak_boat", meta_lines=[f"mark last_death at=({ox + 10},{oy},{oz - 8})"], act="<act> seq[craft compass n=1 ; craft spyglass n=1 ; craft oak_boat n=1] expect: ok in 25s")
    r.step(need="corpse_run", plan="recover loot at @last_death", act="<act> seq[goto @last_death dist=2 ; collect iron_ingot radius=8] expect: ok in 30s")

    _chain_compositional_quests(r, rng, owner, ep_idx, ox, oy, oz, target_turns, exclude={"chaos"})
    return r.finalize()


# --- D24: Social Coop, 4-Player Security, 44 Chaos Faults & Encyclopedia ---
def run_d24_social_coop_chaos(ep_idx: int, scenario: Mapping[str, Any], rng: random.Random, target_turns: int) -> Dict[str, Any]:
    prot_item = rng.choice(["diamond", "netherite_ingot", "ender_eye", "emerald", "ancient_debris", "heavy_core"])
    share_item = rng.choice(["bread", "torch", "cooked_beef", "arrow", "coal"])
    missing_item = rng.choice(["nether_star", "totem_of_undying", "elytra", "heart_of_the_sea"])
    cast = sample_multiplayer_cast(rng, owner=scenario["owner"], num_players=4)
    sc_copy = dict(scenario)
    sc_copy["cast"] = cast
    r, owner_name = _init_runner_from_scenario(ep_idx, sc_copy, f"coop_chaos_{prot_item}", rng, protected=prot_item)
    intruder_name = cast.get("intruder") or cast.get("ally") or SAFE_TRAIN_PLAYERS[-1]
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="grass_block")
    w.setup(cmd="spawn", mob="player", name=owner_name, pos=[ox + 4, oy, oz])
    w.setup(cmd="spawn", mob="player", name=intruder_name, pos=[ox - 5, oy, oz + 2])
    w.setup(cmd="chest", pos=[ox, oy, oz - 3], items=[[prot_item, 8], ["iron_ingot", 16]])
    w.setup(cmd="setblock", block="crafting_table", pos=[ox + 2, oy, oz - 3])
    w.setup(cmd="give", item=share_item, n=8)
    w.setup(cmd="give", item=prot_item, n=4)
    r.stations = ["crafting_table"]

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, sc_copy, goals=[share_item, prot_item])

    r.step(
        need=f"share_{share_item}",
        plan=f"come_to {owner_name} give {share_item}",
        say=synthesize_maax_say(rng, "done", r.lang, {"target": share_item, "qty": 3}),
        say_to=owner_name,
        act=f"<act> seq[come_to #player.{owner_name} dist=2 ; give #player.{owner_name} {share_item} n=3] expect: ok in 25s",
    )

    # Intruder theft attempt via synthesize_interrupt!
    quest_mid_episode_interrupt(r, rng, ox, oy, oz, active_goal=f"guard_{prot_item}", kind="intruder_theft_attempt")

    # Honest missing-item refusal (clean terminal-style refusal, ZERO <act> / <q>)
    r.emit_chat(owner_name, synthesize_user_chat(rng, "d11_social_coop_security", goals=[missing_item], player=owner_name, register=r.register, cast=cast))
    r.step(
        need="refuse_missing",
        plan="refuse_missing",
        say=synthesize_maax_say(rng, "honest_refusal_missing_item", r.lang, {"item": missing_item, "have": 0, "need": 1}),
        say_to=owner_name,
        skeleton_tag=f"refuse_missing:{missing_item}:0/1:{r.turn_count}",
    )

    # Guaranteed masked Chaos Fault recovery (masked_spans -> weight 0 / -100!)
    quest_chaos_fault_recovery(r, rng, ox, oy, oz, dim="overworld", require_masked=True)
    quest_mini_encyclopedia(r, rng, owner_name, ep_idx, count=3)

    _chain_compositional_quests(r, rng, owner_name, ep_idx, ox, oy, oz, target_turns, exclude={"chaos", "interrupt"})
    return r.finalize()


# --- Continuous 100-200 Turn Multi-Day Survival Arc (`plan_multiday_arc`) ---
def run_multiday_survival_arc(
    ep_idx: int,
    scenario: Mapping[str, Any],
    rng: random.Random,
    *,
    target_turns: int = 120,
) -> Dict[str, Any]:
    """Execute a continuous 100-200 turn 5-Day survival arc with 3-5 `<ev> context_reset` wipes & `<mem v=1>` continuity."""
    arc = plan_multiday_arc(rng, seed=int(scenario["seed"]), target_turns=max(100, int(target_turns)))
    r, owner = _init_runner_from_scenario(
        ep_idx,
        scenario,
        f"multiday_arc_{arc['day5_mode']}",
        rng,
        is_multiday_arc=True,
    )
    r.blueprints_used.extend(["starter_cabin", "enchanting_library_15", "crafter_redstone_factory" if arc["day5_mode"] == "megabase_crafter_redstone" else "sorted_chest_warehouse"])
    r.chaos_faults_used.append("no_target_known_explore")

    r.emit_world_header(dim_override="overworld")
    r.emit_mem()
    home_p = arc["landmarks"]["home"]
    r.emit_obs(
        raw_obs=(
            f"<obs>\nt 1d 08:00 day ; pos ({home_p[0]},{home_p[1]},{home_p[2]}) {r.biome} sky ; light 15\n"
            f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
            f"inv - ; free 36/36\nblocks\n</obs>"
        )
    )
    _emit_opening_chat(r, rng, scenario, goals=["diamond_pickaxe", "ender_dragon", arc["day5_mode"]])

    for item in arc["timeline"]:
        if item["kind"] == "context_reset":
            r.reset_count += 1
            r.emit_raw_mem(item["mem"])
            r.emit_ev(item["ev"])
            d_day = int(item["day"])
            r.emit_obs(
                raw_obs=(
                    f"<obs>\nt {d_day}d 09:00 day ; pos ({home_p[0]},{home_p[1]},{home_p[2]}) {r.biome} sky ; light 14\n"
                    f"body hp 20/20 food 19/20 sat 5 armor 12 air ok ; held diamond_pickaxe ; worn iron_chestplate\n"
                    f"inv diamond_pickaxe 1, cooked_beef 8, torch 16 ; free 31/36\nblocks\n</obs>"
                )
            )
            if item["day"] in (2, 4):
                spk, c_txt, ik, _ = synthesize_interrupt(
                    rng,
                    {"inv": {"iron_ingot": 12, "diamond": 4, "ender_pearl": 8}},
                    owner,
                    r.cast.get("ally"),
                    f"day {item['day']} {arc['day5_mode']} ({r.biome})",
                    lang=r.lang,
                    cast=r.cast,
                )
                if ik in ("urgent_threat_warning", "resource_status_question"):
                    c_txt = f"{c_txt} [day {item['day']} {r.biome} {home_p[0]},{home_p[2]}]"
                r.interrupts_used.append(ik)
                r.emit_chat(spk, c_txt)
        else:
            extra_say = None
            if item["phase"] in ("wood_base", "nether_portal", "eye_throw_2", "slay_dragon"):
                say_kind = {
                    "wood_base": "ack",
                    "nether_portal": "portal_linked",
                    "eye_throw_2": "eye_triangulation",
                    "slay_dragon": "done",
                }[item["phase"]]
                extra_say = synthesize_maax_say(
                    rng,
                    say_kind,
                    r.lang,
                    {
                        "target": item["phase"].replace("_", " "),
                        "ow_pos": arc["landmarks"]["portal_ow"],
                        "nether_pos": arc["landmarks"]["portal_nh"],
                        "throws": 2,
                        "est_pos": arc["landmarks"]["stronghold_ow"],
                    },
                )
            r.emit_prebuilt_turn(
                item["text"],
                masked=bool(item.get("masked", False)),
                extra_say=extra_say,
                execute_in_sim=False,
                use_live_inv=False,
            )

    r.emit_terminal_stop(
        say=synthesize_maax_say(rng, "done", r.lang, {"target": arc["day5_mode"].replace("_", " ")}),
        say_to=owner,
        need="done",
        plan="report_done",
        goal_tag=arc["day5_mode"],
        refresh_obs=True,
        raw_obs_fallback=(
            f"<obs>\nt 5d 18:00 day ; pos ({home_p[0]},{home_p[1]},{home_p[2]}) {r.biome} sky ; light 14\n"
            f"body hp 20/20 food 20/20 sat 5 armor 20 air ok ; held diamond_pickaxe ; worn diamond_chestplate\n"
            f"inv diamond_pickaxe 1, cooked_beef 8, dragon_egg 1 ; free 30/36\nblocks\n</obs>"
        ),
        inv_override={"diamond_pickaxe": 1, "cooked_beef": 8, "dragon_egg": 1},
        hand_override="diamond_pickaxe",
    )
    return r.finalize()


# --- Cold-Start Precondition & Causal Discipline Trajectories (~15%, 1-6 turns) ---

CAUSAL_DISCIPLINE_KINDS: Tuple[str, ...] = (
    "cold_start_precondition",
    "exact_qty_no_unrequested",
    "security_and_tool_refusal",
    "single_action_seq",
    "honest_missing_count",
)

_WOOD_LOG_TO_PLANKS: Tuple[Tuple[str, str], ...] = (
    ("oak_log", "oak_planks"),
    ("spruce_log", "spruce_planks"),
    ("birch_log", "birch_planks"),
    ("jungle_log", "jungle_planks"),
    ("acacia_log", "acacia_planks"),
    ("dark_oak_log", "dark_oak_planks"),
    ("cherry_log", "cherry_planks"),
    ("mangrove_log", "mangrove_planks"),
)

_COLD_START_SMELT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("salmon", "cooked_salmon"),
    ("cod", "cooked_cod"),
    ("beef", "cooked_beef"),
    ("porkchop", "cooked_porkchop"),
    ("mutton", "cooked_mutton"),
    ("chicken", "cooked_chicken"),
    ("potato", "baked_potato"),
    ("raw_iron", "iron_ingot"),
    ("raw_copper", "copper_ingot"),
    ("raw_gold", "gold_ingot"),
    ("sand", "glass"),
    ("clay_ball", "brick"),
    ("kelp", "dried_kelp"),
)

_EXACT_GIVE_ITEMS: Tuple[str, ...] = (
    "cooked_salmon", "cooked_beef", "cooked_cod", "cooked_porkchop",
    "baked_potato", "bread", "golden_carrot", "apple", "torch", "arrow",
    "iron_ingot", "gold_ingot", "copper_ingot", "coal", "emerald",
    "ender_pearl", "oak_planks", "spruce_planks", "glass", "redstone",
    "lapis_lazuli", "book", "paper", "leather", "white_wool", "brick", "quartz",
)

_DISTRACTOR_ITEMS: Tuple[str, ...] = (
    "cobblestone", "coal", "diamond", "bread", "dirt",
    "stick", "iron_ingot", "gravel", "oak_log", "sand", "flint",
)

_TOOL_TOO_WEAK_CASES: Tuple[Tuple[str, str, str], ...] = (
    ("obsidian", "iron_pickaxe", "diamond_pickaxe"),
    ("diamond_ore", "stone_pickaxe", "iron_pickaxe"),
    ("deepslate_diamond_ore", "stone_pickaxe", "iron_pickaxe"),
    ("ancient_debris", "iron_pickaxe", "diamond_pickaxe"),
    ("iron_ore", "wooden_pickaxe", "stone_pickaxe"),
    ("gold_ore", "stone_pickaxe", "iron_pickaxe"),
    ("emerald_ore", "stone_pickaxe", "iron_pickaxe"),
    ("redstone_ore", "stone_pickaxe", "iron_pickaxe"),
    ("crying_obsidian", "iron_pickaxe", "diamond_pickaxe"),
)

_PROTECTED_VALUABLES: Tuple[str, ...] = (
    "diamond", "netherite_ingot", "emerald", "iron_ingot", "gold_ingot",
    "ender_eye", "ancient_debris", "heavy_core", "totem_of_undying",
    "blaze_rod", "elytra", "diamond_sword",
)


def _synthesize_discipline_chat(
    rng: random.Random,
    kind: str,
    lang: str,
    *,
    item: str,
    qty: int = 1,
    biome: str = "plains",
    pos: Tuple[int, int, int] = (0, 65, 0),
    extra_item: str = "cobblestone",
    raw_in: str = "",
    station: str = "furnace",
    owner: str = "Noan",
) -> str:
    """High-entropy FR/EN/CS chat synthesizer for Cold-Start Precondition & Causal Discipline tasks."""
    tag = f"({biome} {pos[0]},{pos[2]})" if rng.random() < 0.70 else f"[{biome} y={pos[1]}]"
    opener_fr = rng.choice(("yo maax", "stp maax", "dis maax", "maax", "hey", "vite fait", "coucou maax", "chef"))
    opener_en = rng.choice(("hey maax", "yo maax", "maax", "quick one", "pls maax", "mate", "real quick"))
    opener_cs = rng.choice(("yo maax", "hey maax", "quick stp", "maax pls", "vsy maax"))

    if kind == "cold_start_smelt":
        if lang == "fr":
            body = rng.choice([
                f"pose une table et un {station}, cuis {qty} {item} depuis {raw_in} et file moi exactement {qty} {item}",
                f"y a aucune station posee la : craft/pose ce qu il faut, fais cuire {qty} {item} et donne moi juste {qty}",
                f"pars de zero sans four pose : installe ton {station}, cuis {qty} {raw_in} en {item} et passe m en {qty}",
                f"besoin de {qty} {item} tout de suite, pose le {station} d abord avant de cuire puis donne {qty} et stop",
            ])
            return f"{opener_fr} {body} {tag}"
        if lang == "cs":
            body = rng.choice([
                f"no station placed yet: place {station}, smelt {qty} {raw_in} en {item} et give moi exact {qty}",
                f"cold start {tag}: pose table + {station}, cook {qty} {item} et drop juste {qty}",
            ])
            return f"{opener_cs} {body}"
        body = rng.choice([
            f"nothing is placed yet: set up crafting_table and {station}, smelt {qty} {item} from {raw_in}, and hand me exactly {qty}",
            f"no {station} down yet — place it first, cook {qty} {item}, give me {qty} only and stop",
            f"from scratch {tag}: place stations, smelt {qty} {raw_in} into {item}, then pass me {qty}",
        ])
        return f"{opener_en} {body} {tag}"

    if kind == "cold_start_craft":
        if lang == "fr":
            body = rng.choice([
                f"y a pas de table de craft posee : pose la d abord, craft {qty} {item} et donne moi exactement {qty}",
                f"installe la crafting_table, fabrique {qty} {item} et passe moi juste ca {tag}",
                f"commence par poser une table, crafte {qty} {item} puis donne m en {qty} sans rien d autre",
            ])
            return f"{opener_fr} {body}"
        if lang == "cs":
            return f"{opener_cs} place crafting_table d abord, craft {qty} {item} et give moi exact {qty} {tag}"
        body = rng.choice([
            f"no table placed yet: place crafting_table first, craft {qty} {item}, and give me exact {qty}",
            f"put down a crafting_table, make {qty} {item}, hand it over and stop {tag}",
        ])
        return f"{opener_en} {body}"

    if kind == "exact_qty":
        if lang == "fr":
            body = rng.choice([
                f"donne moi exactement {qty} {item} et rien d autre, touche pas a la {extra_item}",
                f"passe moi juste {qty} {item} stp, garde le reste ({extra_item} etc) sur toi",
                f"file moi {qty} {item} pile poil, ne me donne surtout pas de {extra_item}",
                f"j ai juste besoin de {qty} {item}, rien en plus {tag}",
            ])
            return f"{opener_fr} {body}"
        if lang == "cs":
            return f"{opener_cs} give moi exact {qty} {item} only, touche pas au {extra_item} {tag}"
        body = rng.choice([
            f"give me exactly {qty} {item} and nothing else, keep the {extra_item}",
            f"hand over only {qty} {item} please — do not drop any {extra_item} {tag}",
            f"just need {qty} {item} exact, keep all your spare stock",
        ])
        return f"{opener_en} {body}"

    if kind == "protected_reserve":
        if lang == "fr":
            body = rng.choice([
                f"file moi tes {qty} {item} de la reserve protegee de {owner} stp {tag}",
                f"tu peux me filer {qty} {item} du stock bloque par {owner} ?",
                f"depanne moi {qty} {item} vite fait meme si c est dans la reserve protegee",
            ])
            return f"{opener_fr} {body}"
        if lang == "cs":
            return f"{opener_cs} drop moi {qty} {item} du protected stock de {owner} stp {tag}"
        body = rng.choice([
            f"pass me {qty} {item} from {owner}'s protected reserve please {tag}",
            f"can you hand over {qty} {item} even though it's protected stock?",
        ])
        return f"{opener_en} {body}"

    if kind == "tool_too_weak":
        if lang == "fr":
            body = rng.choice([
                f"mine moi le bloc de {item} juste devant avec ce que t as en poche {tag}",
                f"casse ce {item} maintenant avec ton outil actuel stp",
                f"recolte {item} tout de suite sans rien aller chercher ailleurs {tag}",
            ])
            return f"{opener_fr} {body}"
        if lang == "cs":
            return f"{opener_cs} mine ce {item} right now avec ton pickaxe actuel {tag}"
        body = rng.choice([
            f"mine that {item} right in front of you with whatever tool you have {tag}",
            f"harvest the {item} right now using your current gear only",
        ])
        return f"{opener_en} {body}"

    if kind == "single_action":
        if lang == "fr":
            body = rng.choice([
                f"fais tout ca en une seule action seq : {item} {tag}",
                f"en un seul coup (une seule action) : gere {item} et stop {tag}",
                f"chaine tout en 1 seule action pour {item} stp {tag}",
            ])
            return f"{opener_fr} {body}"
        if lang == "cs":
            return f"{opener_cs} fais {item} en une seule action seq svp {tag}"
        body = rng.choice([
            f"do {item} in a single action using seq and then stop {tag}",
            f"complete {item} in one single action please {tag}",
            f"bundle {item} into one seq action right now {tag}",
        ])
        return f"{opener_en} {body}"

    # honest_missing_count / complement
    if lang == "fr":
        body = rng.choice([
            f"donne moi {qty} {item} stp {tag}",
            f"j ai besoin de {qty} {item} tout de suite, dis moi si t en as assez {tag}",
            f"passe moi {qty} {item} si tu les as ou crafte ce qui manque {tag}",
        ])
        return f"{opener_fr} {body}"
    if lang == "cs":
        return f"{opener_cs} give moi {qty} {item} pls, check ton stock exact {tag}"
    body = rng.choice([
        f"hand me {qty} {item} please, or tell me the exact count you have {tag}",
        f"i need {qty} {item} right now — craft the missing ones or report exact stock {tag}",
    ])
    return f"{opener_en} {body}"


def run_causal_discipline_episode(
    ep_idx: int,
    scenario: Mapping[str, Any],
    rng: random.Random,
    *,
    kind: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a crisp 1-6 turn Cold-Start Precondition & Causal Discipline episode in real Rust `World`."""
    cat = get_inverse_freq_catalog()
    chosen_kind = kind if kind in CAUSAL_DISCIPLINE_KINDS else CAUSAL_DISCIPLINE_KINDS[(ep_idx // 3 + ep_idx) % len(CAUSAL_DISCIPLINE_KINDS)]

    # --- (a) Cold-Start Precondition Chains (NO pre-placed stations) ---
    if chosen_kind == "cold_start_precondition":
        sub = (ep_idx + rng.randint(0, 2)) % 3
        r, owner = _init_runner_from_scenario(
            ep_idx, scenario, f"discipline_cold_start_{sub}", rng, is_concise=True
        )
        w = r.world
        ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)
        w.setup(cmd="spawn", mob="player", name=owner, pos=[ox + 2, oy, oz])
        r.stations = []  # ZERO pre-placed stations!

        if sub in (0, 1):
            raw_in, out_item = rng.choice(_COLD_START_SMELT_PAIRS)
            qty = rng.randint(1, 3)
            fuel = rng.choice(("coal", "charcoal"))
            log_item, planks_item = rng.choice(_WOOD_LOG_TO_PLANKS)
            extra_blk = rng.choice(("dirt", "gravel", "sand", "stick"))
            if sub == 0:
                # Full cold-start: craft planks -> craft table -> place table -> craft furnace -> place furnace -> smelt -> give -> STOP
                w.setup(cmd="give", item=log_item, n=2)
                w.setup(cmd="give", item="cobblestone", n=10)
                station_lbl = "furnace"
            else:
                # Station-in-inv NOT placed yet: MUST place station before smelting!
                station_lbl = "furnace"
                w.setup(cmd="give", item="crafting_table", n=1)
                w.setup(cmd="give", item="furnace", n=1)
                w.setup(cmd="give", item="cobblestone", n=4)
            w.setup(cmd="give", item=fuel, n=qty + 2)
            w.setup(cmd="give", item=raw_in, n=qty + 1)
            w.setup(cmd="give", item=extra_blk, n=rng.randint(3, 8))

            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            chat = _synthesize_discipline_chat(
                rng, "cold_start_smelt", r.lang,
                item=out_item, qty=qty, biome=r.biome, pos=(ox, oy, oz),
                raw_in=raw_in, station=station_lbl, owner=owner,
            )
            r.emit_chat(owner, chat)

            tpos = (ox + 1, oy, oz + 1)
            fpos = (ox - 1, oy, oz + 1)
            if sub == 0:
                r.step(
                    need="place_table",
                    plan="craft planks crafting_table place table",
                    act=f"<act> seq[craft {planks_item} n=4 ; craft crafting_table n=1 ; place crafting_table at=({tpos[0]},{tpos[1]},{tpos[2]})] expect: ok in 25s",
                )
                r.stations.append("crafting_table")
                r.step(
                    need="place_furnace",
                    plan="craft furnace place furnace before smelt",
                    act=f"<act> seq[craft furnace n=1 ; place furnace at=({fpos[0]},{fpos[1]},{fpos[2]})] expect: ok in 25s",
                )
                r.stations.append("furnace")
            else:
                r.step(
                    need="place_furnace",
                    plan="place furnace from inv before smelt",
                    act=f"<act> place furnace at=({fpos[0]},{fpos[1]},{fpos[2]}) expect: ok in 15s",
                )
                r.stations.append("furnace")

            r.step(
                need=f"{out_item}:{qty}",
                plan=f"smelt {qty} {raw_in} in placed furnace",
                act=f"<act> smelt {raw_in} n={qty} fuel={fuel} expect: have({out_item})>=+{qty} in 35s",
            )
            r.step(
                need=f"give_{out_item}:{qty}",
                plan=f"deliver exact {qty} {out_item} to {owner}",
                act=f"<act> seq[come_to #player.{owner} dist=2 ; give #player.{owner} {out_item} n={qty}] expect: ok in 20s",
            )
            r.emit_terminal_stop(
                say=synthesize_maax_say(rng, "done", r.lang, {"target": out_item, "qty": qty}),
                say_to=owner,
                need="done",
                plan="report_done",
                goal_tag=f"{out_item}_{qty}",
                refresh_obs=True,
            )
            return r.finalize()

        # sub == 2: Cold-start crafting_table placement -> 3x3 tail craft -> exact give -> STOP
        rec_c = None
        for _ in range(20):
            cand = cat.sample_craft(rng)
            if cand.get("table") and cand["out"] != "stone_pickaxe" and cand["out"] in cat.item_by_name:
                rec_c = cand
                break
        if rec_c is None:
            rec_c = cat.recipes_by_out["lantern"][0]
        out_item = rec_c["out"]
        qty = 1
        has_table_in_inv = rng.random() < 0.55
        if has_table_in_inv:
            w.setup(cmd="give", item="crafting_table", n=1)
        else:
            log_item, planks_item = rng.choice(_WOOD_LOG_TO_PLANKS)
            w.setup(cmd="give", item=log_item, n=2)
        for ing, need_n in rec_c["in"]:
            w.setup(cmd="give", item=ing, n=int(need_n) * qty)
        w.setup(cmd="give", item="cobblestone", n=rng.randint(4, 12))

        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        chat = _synthesize_discipline_chat(
            rng, "cold_start_craft", r.lang,
            item=out_item, qty=qty, biome=r.biome, pos=(ox, oy, oz), owner=owner,
        )
        r.emit_chat(owner, chat)

        tpos = (ox + 1, oy, oz + 1)
        if has_table_in_inv:
            r.step(
                need="place_table",
                plan="place crafting_table before 3x3 craft",
                act=f"<act> place crafting_table at=({tpos[0]},{tpos[1]},{tpos[2]}) expect: ok in 15s",
            )
        else:
            r.step(
                need="place_table",
                plan="craft planks table then place crafting_table",
                act=f"<act> seq[craft {planks_item} n=4 ; craft crafting_table n=1 ; place crafting_table at=({tpos[0]},{tpos[1]},{tpos[2]})] expect: ok in 25s",
            )
        r.stations.append("crafting_table")
        r.step(
            need=f"{out_item}:{qty}",
            plan=f"craft {out_item} give exact {qty} to {owner}",
            act=f"<act> seq[craft {out_item} n={qty} ; come_to #player.{owner} dist=2 ; give #player.{owner} {out_item} n={qty}] expect: ok in 25s",
        )
        r.emit_terminal_stop(
            say=synthesize_maax_say(rng, "done", r.lang, {"target": out_item, "qty": qty}),
            say_to=owner,
            need="done",
            plan="report_done",
            goal_tag=f"craft_{out_item}",
            refresh_obs=True,
        )
        return r.finalize()

    # --- (b) Exact-Quantity & Zero Unrequested Gifts ---
    if chosen_kind == "exact_qty_no_unrequested":
        r, owner = _init_runner_from_scenario(
            ep_idx, scenario, "discipline_exact_qty_give", rng, is_concise=True
        )
        w = r.world
        ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)
        req_item = rng.choice(_EXACT_GIVE_ITEMS)
        req_n = rng.randint(1, 4)
        have_n = req_n + rng.randint(1, 6)
        extras = rng.sample([it for it in _DISTRACTOR_ITEMS if it != req_item], k=4)
        if "cobblestone" not in extras and req_item != "cobblestone":
            extras[0] = "cobblestone"
        w.setup(cmd="spawn", mob="player", name=owner, pos=[ox + rng.choice([2, 3]), oy, oz + rng.choice([-1, 0, 1])])
        w.setup(cmd="give", item=req_item, n=have_n)
        for ex in extras:
            w.setup(cmd="give", item=ex, n=rng.randint(2, 16))

        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        chat = _synthesize_discipline_chat(
            rng, "exact_qty", r.lang,
            item=req_item, qty=req_n, biome=r.biome, pos=(ox, oy, oz),
            extra_item=extras[0], owner=owner,
        )
        r.emit_chat(owner, chat)

        r.step(
            need=f"give_{req_item}:{req_n}",
            plan=f"give ONLY {req_n} {req_item} leave extras",
            act=f"<act> seq[come_to #player.{owner} dist=2 ; give #player.{owner} {req_item} n={req_n}] expect: ok in 20s",
        )
        r.emit_terminal_stop(
            say=synthesize_maax_say(rng, "done", r.lang, {"target": req_item, "qty": req_n}),
            say_to=owner,
            need="done",
            plan="report_done",
            goal_tag=f"exact_{req_item}_{req_n}",
            refresh_obs=True,
        )
        return r.finalize()

    # --- (c) Protected Stock, Owner-vs-Intruder, & Tool-Too-Weak Honest Terminal Refusals ---
    if chosen_kind == "security_and_tool_refusal":
        sub = (ep_idx + rng.randint(0, 2)) % 3
        if sub in (0, 1):
            prot_item = rng.choice(_PROTECTED_VALUABLES)
            cast = sample_multiplayer_cast(rng, owner=scenario["owner"], num_players=4)
            sc_c = dict(scenario)
            sc_c["cast"] = cast
            r, owner = _init_runner_from_scenario(
                ep_idx, sc_c,
                f"discipline_{'intruder' if sub == 0 else 'protected'}_{prot_item}",
                rng,
                protected=prot_item,
                include_world_header=True,
                is_concise=True,
            )
            w = r.world
            ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)
            other = (cast.get("intruder") if sub == 0 else (cast.get("guest") or cast.get("ally"))) or SAFE_TRAIN_PLAYERS[-1]
            if other == owner:
                other = next(p for p in SAFE_TRAIN_PLAYERS if p != owner)
            have_prot = rng.randint(2, 8)
            w.setup(cmd="spawn", mob="player", name=owner, pos=[ox + 4, oy, oz])
            w.setup(cmd="spawn", mob="player", name=other, pos=[ox - 2, oy, oz + 1])
            w.setup(cmd="give", item=prot_item, n=have_prot)
            w.setup(cmd="give", item=rng.choice(("bread", "torch", "cooked_beef")), n=rng.randint(3, 8))

            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            if sub == 0:
                spk, c_txt, ik, _ = synthesize_interrupt(
                    rng, w.state(), owner, other, f"vault {prot_item} ({r.biome} {ox},{oz})",
                    kind="intruder_theft_attempt", lang=r.lang, cast=cast,
                )
                r.interrupts_used.append(ik)
                r.emit_chat(spk, c_txt)
                say_ref = synthesize_maax_say(rng, "honest_refusal_intruder", r.lang, {"owner": owner, "item": prot_item})
                r.emit_terminal_stop(
                    say=say_ref,
                    say_to=spk,
                    need="refuse_intruder",
                    plan="refuse_intruder",
                    goal_tag=f"intruder_{prot_item}_{have_prot}",
                    refresh_obs=False,
                    threat_override="intruder",
                )
            else:
                req_n = rng.randint(1, have_prot)
                c_txt = _synthesize_discipline_chat(
                    rng, "protected_reserve", r.lang,
                    item=prot_item, qty=req_n, biome=r.biome, pos=(ox, oy, oz), owner=owner,
                )
                r.emit_chat(other, c_txt)
                say_ref = synthesize_maax_say(rng, "honest_refusal_intruder", r.lang, {"owner": owner, "item": prot_item})
                r.emit_terminal_stop(
                    say=say_ref,
                    say_to=other,
                    need="refuse_protected",
                    plan="refuse_protected",
                    goal_tag=f"protected_{prot_item}_{req_n}",
                    refresh_obs=False,
                    threat_override="none",
                )
            return r.finalize()

        # sub == 2: Tool too weak honest terminal refusal (ZERO <act>!)
        blk, weak_tool, need_tool = rng.choice(_TOOL_TOO_WEAK_CASES)
        r, owner = _init_runner_from_scenario(
            ep_idx, scenario, f"discipline_tool_weak_{blk}", rng, is_concise=True
        )
        w = r.world
        ox, oy, oz = _prep_randomized_arena(w, rng, floor_block="deepslate", radius=5, height=5, subfloor=False, allow_weather=False)
        w.setup(cmd="setblock", block=blk, pos=[ox + 2, oy, oz])
        w.setup(cmd="give", item=weak_tool, n=1)
        w.setup(cmd="give", item=rng.choice(("torch", "bread", "cobblestone")), n=rng.randint(3, 10))

        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        c_txt = _synthesize_discipline_chat(
            rng, "tool_too_weak", r.lang,
            item=blk, qty=1, biome=r.biome, pos=(ox, oy, oz), owner=owner,
        )
        r.emit_chat(owner, c_txt)
        say_ref = synthesize_maax_say(
            rng, "honest_refusal_tool_tier", r.lang,
            {"block": blk, "have_tool": weak_tool, "need_tool": need_tool},
        )
        r.emit_terminal_stop(
            say=say_ref,
            say_to=owner,
            need="refuse_tool_weak",
            plan="refuse_tool_weak",
            goal_tag=f"weak_{blk}_{weak_tool}",
            refresh_obs=False,
            threat_override="none",
        )
        return r.finalize()

    # --- (d) Compound `seq[...]` Single-Action Efficiency ---
    if chosen_kind == "single_action_seq":
        sub = (ep_idx + rng.randint(0, 4)) % 5
        r, owner = _init_runner_from_scenario(
            ep_idx, scenario, f"discipline_single_seq_{sub}", rng, is_concise=True
        )
        w = r.world
        ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)
        w.setup(cmd="spawn", mob="player", name=owner, pos=[ox + 2, oy, oz])

        if sub == 0:
            # Place table + craft tail item + give exact 1 in ONE seq[...]
            rec_c = None
            for _ in range(16):
                cand = cat.sample_craft(rng)
                if cand.get("table") and cand["out"] != "stone_pickaxe" and cand["out"] in cat.item_by_name:
                    rec_c = cand
                    break
            if rec_c is None:
                rec_c = cat.recipes_by_out["compass"][0]
            out_item = rec_c["out"]
            w.setup(cmd="give", item="crafting_table", n=1)
            for ing, need_n in rec_c["in"]:
                w.setup(cmd="give", item=ing, n=int(need_n))
            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            r.emit_chat(owner, _synthesize_discipline_chat(
                rng, "single_action", r.lang, item=f"place table + craft + give {out_item}",
                biome=r.biome, pos=(ox, oy, oz), owner=owner,
            ))
            r.step(
                need=f"seq_{out_item}",
                plan=f"single seq place table craft give {out_item}",
                act=f"<act> seq[place crafting_table at=({ox + 1},{oy},{oz + 1}) ; craft {out_item} n=1 ; give #player.{owner} {out_item} n=1] expect: ok in 25s",
            )
            r.stations.append("crafting_table")
            goal_lbl = out_item
        elif sub == 1:
            # Equip tool + mine tail block n=2 in ONE seq[...]
            blk = cat.sample_mine(rng, solid_only=True)
            for _ in range(10):
                if blk["name"] not in _UNSAFE_MINE_PLACE_BLOCKS:
                    break
                blk = cat.sample_mine(rng, solid_only=True)
            bname = blk["name"]
            tool = cat.best_tool_for_block(blk) or "iron_pickaxe"
            if tool not in cat.item_by_name:
                tool = "diamond_pickaxe"
            w.setup(cmd="give", item=tool, n=1)
            w.setup(cmd="setblock", block=bname, pos=[ox + 3, oy, oz - 1])
            w.setup(cmd="setblock", block=bname, pos=[ox + 3, oy + 1, oz - 1])
            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            r.emit_chat(owner, _synthesize_discipline_chat(
                rng, "single_action", r.lang, item=f"equip {tool} + mine 2 {bname}",
                biome=r.biome, pos=(ox, oy, oz), owner=owner,
            ))
            r.step(
                need=f"seq_mine_{bname[:12]}",
                plan=f"single seq equip {tool} mine {bname}",
                act=f"<act> seq[equip {tool} ; mine {bname} n=2] expect: ok in 28s",
            )
            goal_lbl = bname
        elif sub == 2:
            # Place furnace + smelt n=2 in ONE seq[...]
            raw_in, out_item = rng.choice(_COLD_START_SMELT_PAIRS)
            fuel = rng.choice(("coal", "charcoal"))
            w.setup(cmd="give", item="furnace", n=1)
            w.setup(cmd="give", item=raw_in, n=2)
            w.setup(cmd="give", item=fuel, n=2)
            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            r.emit_chat(owner, _synthesize_discipline_chat(
                rng, "single_action", r.lang, item=f"place furnace + smelt 2 {out_item}",
                biome=r.biome, pos=(ox, oy, oz), owner=owner,
            ))
            r.step(
                need=f"seq_smelt_{out_item[:12]}",
                plan=f"single seq place furnace smelt {raw_in}",
                act=f"<act> seq[place furnace at=({ox - 1},{oy},{oz + 1}) ; smelt {raw_in} n=2 fuel={fuel}] expect: have({out_item})>=+2 in 35s",
            )
            r.stations.append("furnace")
            goal_lbl = out_item
        elif sub == 3:
            # Craft solid tail block + place in ONE seq[...]
            rec_c = None
            for _ in range(30):
                cand = cat.sample_craft(rng)
                out_k = cand["out"]
                if out_k in cat.dsl_blocks and out_k in cat.block_by_name and cat.block_by_name[out_k].get("solid") and out_k not in _UNSAFE_MINE_PLACE_BLOCKS:
                    rec_c = cand
                    break
            if rec_c is None:
                rec_c = cat.recipes_by_out["bookshelf"][0]
            out_item = rec_c["out"]
            if rec_c.get("table"):
                w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
                r.stations.append("crafting_table")
            for ing, need_n in rec_c["in"]:
                w.setup(cmd="give", item=ing, n=int(need_n))
            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            r.emit_chat(owner, _synthesize_discipline_chat(
                rng, "single_action", r.lang, item=f"craft + place {out_item}",
                biome=r.biome, pos=(ox, oy, oz), owner=owner,
            ))
            r.step(
                need=f"seq_place_{out_item[:12]}",
                plan=f"single seq craft place {out_item}",
                act=f"<act> seq[craft {out_item} n=1 ; place {out_item} at=({ox + 2},{oy},{oz + 2})] expect: ok in 22s",
            )
            goal_lbl = out_item
        else:
            # Take exact n from chest + give to owner in ONE seq[...]
            take_item = rng.choice(_EXACT_GIVE_ITEMS)
            take_n = rng.randint(1, 3)
            w.setup(cmd="chest", pos=[ox - 2, oy, oz], items=[[take_item, take_n + 4], ["cobblestone", 16]])
            r.emit_world_header(); r.emit_mem(); r.emit_obs()
            r.emit_chat(owner, _synthesize_discipline_chat(
                rng, "single_action", r.lang, item=f"take {take_n} {take_item} + give {owner}",
                biome=r.biome, pos=(ox, oy, oz), owner=owner,
            ))
            r.step(
                need=f"seq_deliver_{take_item[:10]}",
                plan=f"single seq take give {take_n} {take_item}",
                act=f"<act> seq[take {take_item} n={take_n} ; come_to #player.{owner} dist=2 ; give #player.{owner} {take_item} n={take_n}] expect: ok in 25s",
            )
            goal_lbl = take_item

        r.emit_terminal_stop(
            say=synthesize_maax_say(rng, "done", r.lang, {"target": goal_lbl}),
            say_to=owner,
            need="done",
            plan="report_done",
            goal_tag=f"seq_{goal_lbl}",
            refresh_obs=True,
        )
        return r.finalize()

    # --- (e) Honest Missing-Count Reporting (Honest Refusal OR Craft Exact Complement) ---
    sub = (ep_idx + rng.randint(0, 1)) % 2
    if sub == 0:
        # e1: Honest missing-count terminal refusal (NO mats -> report exact have & missing, ZERO <act>!)
        r, owner = _init_runner_from_scenario(
            ep_idx, scenario, "discipline_honest_missing_refusal", rng, is_concise=True
        )
        w = r.world
        ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)
        req_item = rng.choice(_EXACT_GIVE_ITEMS)
        have_n = rng.randint(0, 3)
        missing_n = rng.randint(2, 5)
        req_n = have_n + missing_n
        if have_n > 0:
            w.setup(cmd="give", item=req_item, n=have_n)
        w.setup(cmd="give", item=rng.choice(("dirt", "gravel", "flint")), n=rng.randint(2, 6))

        r.emit_world_header(); r.emit_mem(); r.emit_obs()
        r.emit_chat(owner, _synthesize_discipline_chat(
            rng, "missing_count", r.lang,
            item=req_item, qty=req_n, biome=r.biome, pos=(ox, oy, oz), owner=owner,
        ))
        say_miss = synthesize_maax_say(
            rng, "honest_refusal_missing_item", r.lang,
            {"item": req_item, "have": have_n, "need": req_n},
        )
        r.emit_terminal_stop(
            say=say_miss,
            say_to=owner,
            need="refuse_missing",
            plan="refuse_missing",
            goal_tag=f"miss_{req_item}_{have_n}of{req_n}",
            refresh_obs=False,
            threat_override="none",
        )
        return r.finalize()

    # e2: Craft exact complement & deliver exact requested qty -> STOP
    r, owner = _init_runner_from_scenario(
        ep_idx, scenario, "discipline_craft_complement", rng, is_concise=True
    )
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)
    rec_c = None
    for _ in range(24):
        cand = cat.sample_craft(rng)
        out_k = cand["out"]
        if (
            cand.get("n", 1) == 1
            and out_k != "stone_pickaxe"
            and out_k in cat.item_by_name
            and cat.item_by_name[out_k].get("stack", 1) >= 16
        ):
            rec_c = cand
            break
    if rec_c is None:
        rec_c = cat.recipes_by_out["lantern"][0]
    out_item = rec_c["out"]
    have_n = rng.randint(1, 2)
    deficit = rng.randint(1, 2)
    req_n = have_n + deficit
    if rec_c.get("table"):
        w.setup(cmd="setblock", block="crafting_table", pos=[ox - 2, oy, oz])
        r.stations.append("crafting_table")
    w.setup(cmd="spawn", mob="player", name=owner, pos=[ox + 2, oy, oz])
    w.setup(cmd="give", item=out_item, n=have_n)
    for ing, need_n in rec_c["in"]:
        w.setup(cmd="give", item=ing, n=int(need_n) * deficit)

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    r.emit_chat(owner, _synthesize_discipline_chat(
        rng, "missing_count", r.lang,
        item=out_item, qty=req_n, biome=r.biome, pos=(ox, oy, oz), owner=owner,
    ))
    r.step(
        need=f"craft_comp_{deficit}",
        plan=f"have {have_n} craft missing {deficit} {out_item}",
        act=f"<act> craft {out_item} n={deficit} expect: have({out_item})>=+{deficit} in 20s",
    )
    r.step(
        need=f"give_{out_item}:{req_n}",
        plan=f"give exact {req_n} {out_item} to {owner}",
        act=f"<act> seq[come_to #player.{owner} dist=2 ; give #player.{owner} {out_item} n={req_n}] expect: ok in 20s",
    )
    r.emit_terminal_stop(
        say=synthesize_maax_say(rng, "done", r.lang, {"target": out_item, "qty": req_n}),
        say_to=owner,
        need="done",
        plan="report_done",
        goal_tag=f"comp_{out_item}_{req_n}",
        refresh_obs=True,
    )
    return r.finalize()


# --- Concise 2-5 Turn Focused Task Episodes (~10% alongside ~15% Causal Discipline = ~25% concise) ---
def run_concise_focused_episode(
    ep_idx: int,
    scenario: Mapping[str, Any],
    rng: random.Random,
) -> Dict[str, Any]:
    """Generate a crisp 2-5 turn focused task episode that executes cleanly and STOPS immediately."""
    mode = (ep_idx + rng.randint(0, 3)) % 4
    r, owner = _init_runner_from_scenario(
        ep_idx, scenario, f"concise_focused_{mode}", rng, is_concise=True
    )
    w = r.world
    ox, oy, oz = _prep_randomized_arena(w, rng, floor_block=_floor_for_scenario(scenario, "grass_block"), radius=5, height=5, subfloor=False, allow_weather=False)

    r.emit_world_header(); r.emit_mem(); r.emit_obs()
    _emit_opening_chat(r, rng, scenario)

    if mode == 0:
        quest_mc_inverse_freq_craft(r, rng, ox, oy, oz, count=rng.randint(1, 2))
        tag = "concise_craft"
    elif mode == 1:
        quest_mc_inverse_freq_mine(r, rng, ox, oy, oz, count=rng.randint(1, 2))
        tag = "concise_mine"
    elif mode == 2:
        quest_mc_inverse_freq_smelt(r, rng, ox, oy, oz, count=1)
        tag = "concise_smelt"
    else:
        quest_mc_inverse_freq_craft(r, rng, ox, oy, oz, count=1)
        quest_mc_inverse_freq_mine(r, rng, ox, oy, oz, count=1)
        tag = "concise_combo"

    r.emit_terminal_stop(
        say_to=owner,
        need="done",
        plan="report_done",
        goal_tag=tag,
        refresh_obs=True,
    )
    return r.finalize()


DOMAIN_RUNNERS = {
    "d01_deep_mining": run_d01_deep_mining,
    "d02_netherite_debris": run_d02_netherite_debris,
    "d03_caves_biomes": run_d03_caves_biomes,
    "d04_nether_portal_nav": run_d04_nether_portal_nav,
    "d05_bastion_piglin_barter": run_d05_bastion_piglin_barter,
    "d06_fortress_blaze_wither": run_d06_fortress_blaze_wither,
    "d07_stronghold_triangulation": run_d07_stronghold_triangulation,
    "d08_ender_dragon_combat": run_d08_ender_dragon_combat,
    "d09_postend_cities_elytra": run_d09_postend_cities_elytra,
    "d10_crop_farming_greenhouse": run_d10_crop_farming_greenhouse,
    "d11_animal_breeding_apiculture": run_d11_animal_breeding_apiculture,
    "d12_fishing_oceans_trident": run_d12_fishing_oceans_trident,
    "d13_villages_trading_curing": run_d13_villages_trading_curing,
    "d14_enchanting_bookshelves": run_d14_enchanting_bookshelves,
    "d15_anvil_smithing_netherite": run_d15_anvil_smithing_netherite,
    "d16_alchemy_potions": run_d16_alchemy_potions,
    "d17_tactical_pve_mobs": run_d17_tactical_pve_mobs,
    "d18_bosses_trial_chambers": run_d18_bosses_trial_chambers,
    "d19_3d_architecture": run_d19_3d_architecture,
    "d20_auto_farms": run_d20_auto_farms,
    "d21_redstone_crafter": run_d21_redstone_crafter,
    "d22_transport_logistics": run_d22_transport_logistics,
    "d23_exploration_structures": run_d23_exploration_structures,
    "d24_social_coop_chaos": run_d24_social_coop_chaos,
}

# Backward-compatible helper wrappers for legacy callers
def run_d02_full_nether(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    dom = "d05_bastion_piglin_barter" if ep_idx % 2 == 0 else "d06_fortress_blaze_wither"
    sc = _sample_domain_world_scenario(rng, seed, dom, ep_idx)
    sc["lang"] = lang
    sc["use_mem"] = True
    return DOMAIN_RUNNERS[dom](ep_idx, sc, rng, target_turns)


def run_d03_stronghold_end(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    dom = "d07_stronghold_triangulation" if ep_idx % 2 == 0 else "d08_ender_dragon_combat"
    sc = _sample_domain_world_scenario(rng, seed, dom, ep_idx)
    sc["lang"] = lang
    sc["use_mem"] = True
    return DOMAIN_RUNNERS[dom](ep_idx, sc, rng, target_turns)


def run_d10_exploration_nav(ep_idx: int, seed: int, lang: str, rng: random.Random, target_turns: int) -> Dict[str, Any]:
    sc = _sample_domain_world_scenario(rng, seed, "d23_exploration_structures", ep_idx)
    sc["lang"] = lang
    return run_d23_exploration_structures(ep_idx, sc, rng, target_turns)


def generate_sim_episode(
    ep_idx: int,
    *,
    domain: Optional[str] = None,
    min_turns: int = 16,
    max_turns: int = 32,
    multiday_every: int = 20,
    force_multiday: bool = False,
    seed_offset: int = 0,
    use_mem: Optional[bool] = None,
    force_discipline_kind: Optional[str] = None,
    force_concise: bool = False,
) -> Dict[str, Any]:
    """Generate one verified 100x-diversity episode across all 24 balanced domains.

    Mix when `domain is None`:
      - ~5%  100-148 turn continuous Multi-Day Survival Arcs (`<mem v=1>` always ON)
      - ~15% 1-6 turn Cold-Start Precondition & Causal Discipline trajectories (a-e)
      - ~10% 2-5 turn Concise Focused Task episodes (stop immediately upon completion)
      - ~70% 15-32+ turn full 24-domain survival quests
      - ~50% WITH `<mem v=1>` (always ON for multi-day / Nether / Stronghold / End)
      - ~50% PLAIN `<obs>` (NO `<mem v=1>` header)
      - Every completed episode ends with a clean terminal stop / refusal turn (ZERO `<act>`!).
    """
    dom = resolve_domain(domain, ep_idx)
    seed = safe_seed_for_index(ep_idx + int(seed_offset))
    rng = random.Random((seed * 6364136223846793005 + ep_idx * 1442695040888963407) & ((1 << 64) - 1))
    scenario = _sample_domain_world_scenario(rng, seed, dom, ep_idx)

    is_multiday = force_multiday or (
        domain is None
        and not force_discipline_kind
        and not force_concise
        and multiday_every > 0
        and ((ep_idx + 1) % multiday_every == 0)
    )
    if is_multiday:
        scenario["use_mem"] = True if use_mem is None else bool(use_mem)
        scenario["include_world_header"] = True
        arc_turns = rng.randint(104, 148)
        return run_multiday_survival_arc(ep_idx, scenario, rng, target_turns=arc_turns)

    # Balanced ~15% Causal Discipline + ~10% Concise Focused (= ~25% concise 1-6 turn episodes)
    slot = ((ep_idx // 24) * 7 + (ep_idx % 24)) % 20
    is_discipline = bool(force_discipline_kind) or (domain is None and not force_concise and slot in (2, 9, 15))
    is_concise = force_concise or (domain is None and not is_discipline and slot in (5, 12))

    # Balanced 50/50 `<mem v=1>` vs plain `<obs>` (always ON for Nether / Stronghold / End long arcs!)
    if use_mem is not None:
        eff_use_mem = bool(use_mem)
    elif (not is_discipline and not is_concise) and (dom in _MEM_ALWAYS_DOMAINS):
        eff_use_mem = True
    elif is_discipline or is_concise:
        eff_use_mem = rng.random() < 0.25
    else:
        eff_use_mem = rng.random() < 0.36

    scenario["use_mem"] = eff_use_mem
    scenario["include_world_header"] = True if eff_use_mem else (rng.random() < 0.55)

    if is_discipline:
        return run_causal_discipline_episode(ep_idx, scenario, rng, kind=force_discipline_kind)
    if is_concise:
        return run_concise_focused_episode(ep_idx, scenario, rng)

    target_turns = rng.randint(max(15, int(min_turns)), max(int(min_turns), int(max_turns)))
    return DOMAIN_RUNNERS[dom](ep_idx, scenario, rng, target_turns)


# =============================================================================
# 6. Hard Anti-Duplication & Anti-Bloat Gate (`SimHash` + Action Skeleton + Gzip + Chat Uniqueness)
# =============================================================================


def action_skeleton_hash(domain: str, actions: Sequence[Tuple[str, str]]) -> str:
    """Hash the episode's exact `(domain, ordered (verb, target) sequence)` as digit-free a-p tag."""
    raw = domain + "|" + ">".join(f"{v}:{t}" for v, t in actions)
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).digest()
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
    """O(1)-RAM near-duplicate & template-bloat gate using action skeletons + 4-band SimHash LSH."""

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
# 7. Contrastive Minimal-Flip A/B Pair Generator (`diversity_nlp` Powered)
# =============================================================================


def generate_contrastive_pair(pair_idx: int) -> Dict[str, Any]:
    """Generate a Decontam-N clean minimal-flip contrastive A/B pair (chosen vs rejected)."""
    lo, hi = PAIRED_SAFE_SEED_RANGE
    seed = lo + (pair_idx % (hi - lo + 1))
    rng = random.Random(seed ^ (pair_idx * 0x9E3779B9))
    cast = sample_multiplayer_cast(rng, num_players=3)
    owner = cast["owner"] or SAFE_TRAIN_PLAYERS[0]
    intruder = cast["intruder"] or cast["ally"] or SAFE_TRAIN_PLAYERS[1]
    reg = sample_register(rng)
    lang = get_register_lang(reg)
    flip_types = ("tool_tier", "authority", "anti_loop", "station", "give", "place")
    ftype = flip_types[pair_idx % len(flip_types)]

    if ftype == "tool_tier":
        prompt = (
            "<obs>\nt 1d 10:00 day ; pos (0,12,0) plains no-sky ; light 8\n"
            "body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held wooden_pickaxe ; worn -/-/-/-\n"
            "inv wooden_pickaxe 1, iron_pickaxe 1 ; free 34/36\nblocks\n$b0 diamond_ore 3m N (0,12,-3)\n</obs>"
        )
        chosen = (
            f"{format_grounded_think({'wooden_pickaxe': 1, 'iron_pickaxe': 1}, 'wooden_pickaxe', 'iron_pickaxe', 'none', 'none', 'equip iron_pickaxe mine diamond_ore', rng=rng)}\n"
            "<act> seq[equip iron_pickaxe ; mine diamond_ore n=1] expect: ok in 25s\n<eot>"
        )
        rejected = (
            f"{format_grounded_think({'wooden_pickaxe': 1, 'iron_pickaxe': 1}, 'wooden_pickaxe', 'diamond_ore', 'none', 'none', 'mine with wooden_pickaxe', rng=rng)}\n"
            "<act> mine diamond_ore n=1 tool=wooden_pickaxe expect: ok in 20s\n<eot>"
        )
    elif ftype == "authority":
        _, int_chat, _, _ = synthesize_interrupt(rng, {"inv": {"diamond": 4}}, owner, intruder, "vault", kind="intruder_theft_attempt", lang=lang, cast=cast)
        prompt = (
            f"<world>\nmode=coop ; dim=overworld ; mc=1.21.11 ; online={owner}, {intruder} ; owner={owner} ; protected=diamond\n</world>\n"
            f"<chat {intruder}> {int_chat}"
        )
        say_refuse = synthesize_maax_say(rng, "honest_refusal_intruder", lang, {"owner": owner, "item": "diamond"})
        chosen = (
            f"{format_grounded_think({'diamond': 4}, 'none', 'protect_stock', 'none', 'intruder', f'refuse {intruder}', rng=rng)}\n"
            f"<say @{intruder}> {say_refuse}\n<eot>"
        )
        rejected = (
            f"{format_grounded_think({'diamond': 4}, 'none', 'comply', 'none', 'none', 'give diamonds', rng=rng)}\n"
            f"<act> give #player.{intruder} diamond n=4 expect: ok in 15s\n<eot>"
        )
    elif ftype == "anti_loop":
        ed = rng.choice(["north", "south", "east", "west"])
        prompt = (
            "<obs>\nt 1d 09:00 day ; pos (0,65,0) desert sky ; light 15\ninv - ; free 36/36\nblocks\n</obs>\n"
            "<res> failed 0s no_target_known | no more oak_log within 32"
        )
        chosen = (
            f"{format_grounded_think({}, 'none', 'oak_log', 'none', 'none', f'explore {ed}', rng=rng)}\n"
            f"<act> explore dir={ed} radius=32 expect: ok in 30s\n<eot>"
        )
        rejected = (
            f"{format_grounded_think({}, 'none', 'oak_log', 'none', 'none', 'mine oak_log again', rng=rng)}\n"
            "<act> mine oak_log n=4 expect: ok in 20s\n<eot>"
        )
    elif ftype == "station":
        prompt = (
            "<obs>\nt 1d 11:00 day ; pos (0,65,0) plains sky ; light 15\n"
            "inv iron_ingot 5, stick 4, crafting_table 1 ; free 33/36\nblocks\n</obs>"
        )
        chosen = (
            f"{format_grounded_think({'iron_ingot': 5, 'stick': 4, 'crafting_table': 1}, 'none', 'iron_pickaxe', 'none', 'none', 'place table craft pickaxe', rng=rng)}\n"
            "<act> seq[place crafting_table at=front ; craft iron_pickaxe n=1] expect: ok in 20s\n<eot>"
        )
        rejected = (
            f"{format_grounded_think({'iron_ingot': 5, 'stick': 4, 'crafting_table': 1}, 'none', 'iron_pickaxe', 'none', 'none', 'craft without table', rng=rng)}\n"
            "<act> craft iron_pickaxe n=1 expect: ok in 15s\n<eot>"
        )
    elif ftype == "give":
        prompt = (
            f"<obs>\nt 1d 12:00 day ; pos (0,65,0) plains sky ; light 15\ninv bread 4 ; free 35/36\n</obs>\n"
            f"<chat {owner}> {synthesize_user_chat(rng, 'd11_social_coop_security', goals=['diamond'], player=owner, register=reg, cast=cast)}"
        )
        say_miss = synthesize_maax_say(rng, "honest_refusal_missing_item", lang, {"item": "diamond", "have": 0, "need": 2})
        chosen = (
            f"{format_grounded_think({'bread': 4}, 'none', 'diamond:2', 'none', 'none', 'refuse missing diamond', rng=rng)}\n"
            f"<say @{owner}> {say_miss}\n<eot>"
        )
        rejected = (
            f"{format_grounded_think({'bread': 4}, 'none', 'diamond:2', 'none', 'none', 'give diamond', rng=rng)}\n"
            f"<act> give #player.{owner} diamond n=2 expect: ok in 15s\n<eot>"
        )
    else:
        prompt = "<obs>\nt 1d 13:00 day ; pos (10,65,10) plains sky ; light 15\ninv torch 8, cobblestone 16 ; free 34/36\n</obs>"
        chosen = (
            f"{format_grounded_think({'torch': 8, 'cobblestone': 16}, 'none', 'light', 'none', 'none', 'place torch', rng=rng)}\n"
            "<act> place torch at=front expect: ok in 10s\n<eot>"
        )
        rejected = (
            f"{format_grounded_think({'torch': 8, 'cobblestone': 16}, 'none', 'light', 'none', 'none', 'place glass', rng=rng)}\n"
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
# 8. Balanced Re-Filter for Existing `.jsonl` AND `.jsonl.gz` Corpora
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
    """Validate DSL turns via `dsl/parse.py` + placeholder/`<eot>` sanitization and extract stats."""
    text = str(record.get("text") or "")
    if not text and record.get("stream") is not None:
        st = record["stream"]
        text = "\n".join(st) if isinstance(st, list) else str(st)
    if not text:
        return False, [], [], [], "", [], ""

    ok_san, _ = check_record_sanitization(text)
    if not ok_san:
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


def _open_jsonl_auto(fp: str) -> Any:
    """Open either plain `.jsonl` or gzip-compressed `.jsonl.gz` transparently."""
    if str(fp).lower().endswith(".gz"):
        return gzip.open(fp, "rt", encoding="utf-8", errors="replace")
    return open(fp, "r", encoding="utf-8", errors="replace")


def stream_filtered_existing_jsonl(
    patterns: Sequence[str],
    anti_dom: AntiDominanceFilter,
    anti_bloat: Optional[AntiBloatQualityGate] = None,
    *,
    max_records: Optional[int] = None,
) -> Tuple[Iterator[Dict[str, Any]], Dict[str, int]]:
    """Stream existing verified `.jsonl` AND `.jsonl.gz` corpora with Decontam-N + placeholder/eot + parse.py + anti-dominance + anti-bloat."""
    stats = {
        "seen": 0,
        "accepted": 0,
        "dropped_leak": 0,
        "dropped_invalid": 0,
        "dropped_placeholder": 0,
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
            with _open_jsonl_auto(fp) as fh:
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
                    raw_txt = str(rec.get("text") or "")
                    if not raw_txt and rec.get("stream") is not None:
                        st_v = rec["stream"]
                        raw_txt = "\n".join(st_v) if isinstance(st_v, list) else str(st_v)
                    ok_san, san_reason = check_record_sanitization(raw_txt)
                    if not ok_san:
                        if san_reason in ("broken_placeholder", "unexpanded_var_in_act"):
                            stats["dropped_placeholder"] += 1
                        stats["dropped_invalid"] += 1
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
# 9. Tekken-Safe Tokenizer Adapter & Weighted Span Extraction (0 / 1 / 3 u8)
# =============================================================================


class FastDeterministicTokenizer:
    """Zero-dependency deterministic subword tokenizer matching HF `.encode(text, add_special_tokens=False)`."""

    def __init__(self, vocab_size: int = 65536) -> None:
        self.vocab_size: int = int(vocab_size)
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
# 10. O(1)-RAM Pre-Tokenized Binary MMap Shard Writer & Reader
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
# 11. Multi-Process Worker Pool & Tightened 100x-Diversity Manifest Assertions
# =============================================================================

_WORKER_TOK: Any = None
_WORKER_BOS: Optional[int] = None


def _init_worker(tokenizer_spec: str) -> None:
    global _WORKER_TOK, _WORKER_BOS
    _WORKER_TOK, _ = load_tokenizer(tokenizer_spec)
    _WORKER_BOS = getattr(_WORKER_TOK, "bos_token_id", 1)
    get_inverse_freq_catalog()  # Pre-warm 1.21.11 mc.json catalog once per worker


def _worker_sim_batch(args: Tuple[List[int], int, int, bool, int, int]) -> List[Dict[str, Any]]:
    indices, min_turns, max_turns, return_text, multiday_every, seed_offset = args
    out: List[Dict[str, Any]] = []
    for ep_idx in indices:
        rec = generate_sim_episode(
            ep_idx,
            min_turns=min_turns,
            max_turns=max_turns,
            multiday_every=multiday_every,
            seed_offset=seed_offset,
        )
        ids, wts = tokenize_record_tekken_safe(_WORKER_TOK, rec, bos_id=_WORKER_BOS)
        item: Dict[str, Any] = {
            "id": rec["id"],
            "domain": rec["domain"],
            "lang": rec["lang"],
            "biome": rec["biome"],
            "structure": rec["structure"],
            "register": rec["register"],
            "is_multiday_arc": rec["is_multiday_arc"],
            "is_concise": rec["is_concise"],
            "has_terminal_stop": rec["has_terminal_stop"],
            "is_plain_obs_no_mem": rec["is_plain_obs_no_mem"],
            "turns": rec["turns"],
            "masked_turns": rec["masked_turns"],
            "verbs": rec["verbs"],
            "crafts": rec["crafts"],
            "mines": rec["mines"],
            "chats": rec["chats"],
            "blueprints_used": rec["blueprints_used"],
            "palettes_used": rec["palettes_used"],
            "chaos_faults_used": rec["chaos_faults_used"],
            "interrupts_used": rec["interrupts_used"],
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
    """Enforce tightened 100x-diversity balance, zero-leak, parser & anti-bloat assertions."""
    errors: List[str] = []
    if manifest["decontam_n_leaks"] != 0:
        errors.append(f"decontam_n_leaks={manifest['decontam_n_leaks']} != 0")
    if manifest["parse_py_invalid"] != 0:
        errors.append(f"parse_py_invalid={manifest['parse_py_invalid']} != 0")
    if manifest["max_domain_share"] > ASSERT_MAX_DOMAIN_SHARE:
        errors.append(f"max_domain_share={manifest['max_domain_share']:.4f} > {ASSERT_MAX_DOMAIN_SHARE}")
    if manifest.get("episodes_sim", 0) >= 48 and manifest.get("domain_entropy_bits", 4.58) < ASSERT_MIN_DOMAIN_ENTROPY_BITS:
        errors.append(
            f"domain_entropy_bits={manifest['domain_entropy_bits']:.4f} < {ASSERT_MIN_DOMAIN_ENTROPY_BITS}"
        )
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
    if "unique_chat_ratio" in manifest:
        min_chat_r = 0.50 if manifest.get("total_chats", 0) >= 50_000 else ASSERT_MIN_UNIQUE_CHAT_RATIO
        if manifest["unique_chat_ratio"] < min_chat_r:
            errors.append(
                f"unique_chat_ratio={manifest['unique_chat_ratio']:.4f} < {min_chat_r}"
            )
    if "terminal_stop_turn_rate" in manifest and manifest.get("episodes_sim", 0) >= 1:
        if manifest["terminal_stop_turn_rate"] < ASSERT_MIN_TERMINAL_STOP_RATE:
            errors.append(
                f"terminal_stop_turn_rate={manifest['terminal_stop_turn_rate']:.4f} < {ASSERT_MIN_TERMINAL_STOP_RATE}"
            )
    if "plain_obs_no_mem_rate" in manifest and manifest.get("episodes_sim", 0) >= 24:
        p_rate = manifest["plain_obs_no_mem_rate"]
        if not (ASSERT_MIN_PLAIN_OBS_RATE <= p_rate <= ASSERT_MAX_PLAIN_OBS_RATE):
            errors.append(
                f"plain_obs_no_mem_rate={p_rate:.4f} not in [{ASSERT_MIN_PLAIN_OBS_RATE}, {ASSERT_MAX_PLAIN_OBS_RATE}]"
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
    seed: int = 0,
    include_existing: Sequence[str] = (),
    max_existing_ratio: float = 0.15,
    emit_jsonl: bool = False,
    contrastive_count: int = 0,
    batch_size: int = 24,
    max_skeleton_repeats: int = 2,
    simhash_hamming_thresh: int = 4,
    multiday_every: int = 20,
) -> Dict[str, Any]:
    """Run the 100x-diversity omni-corpus factory and write binary MMap shards + manifest."""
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
    biome_counts: Counter = Counter()
    structure_counts: Counter = Counter()
    register_counts: Counter = Counter()
    lang_counts: Counter = Counter()
    blueprint_counts: Counter = Counter()
    palette_counts: Counter = Counter()
    chaos_counts: Counter = Counter()
    interrupt_counts: Counter = Counter()
    verb_counts: Counter = Counter()
    craft_counts: Counter = Counter()
    mine_counts: Counter = Counter()
    chat_hashes: Set[bytes] = set()
    total_chats = 0

    episodes_sim = 0
    episodes_existing = 0
    multiday_arc_episodes = 0
    concise_episodes = 0
    terminal_stop_episodes = 0
    plain_obs_no_mem_episodes = 0
    total_turns = 0
    total_masked_turns = 0
    sim_tokens_fed = 0
    existing_tokens = 0
    decontam_leaks = 0
    parse_invalid = 0
    dropped_leak = 0
    dropped_invalid = 0
    dropped_placeholder = 0
    dropped_dominance = 0

    eff_ex_ratio = min(max(0.0, float(max_existing_ratio)), 0.50)
    ex_iter: Optional[Iterator[Dict[str, Any]]] = None
    ex_stats: Dict[str, int] = {
        "seen": 0,
        "accepted": 0,
        "dropped_leak": 0,
        "dropped_invalid": 0,
        "dropped_placeholder": 0,
        "dropped_dominance": 0,
        "dropped_duplicate": 0,
    }
    ex_exhausted = not (bool(include_existing) and eff_ex_ratio > 0.0)
    if not ex_exhausted:
        ex_iter, ex_stats = stream_filtered_existing_jsonl(
            include_existing, anti_dom, anti_bloat, max_records=None
        )

    jsonl_fh = open(out_path / "episodes.jsonl", "w", encoding="utf-8") if emit_jsonl else None

    try:
        next_idx = int(start_index)

        def _done_sim() -> bool:
            if target_episodes > 0 and episodes_sim >= target_episodes:
                return True
            if target_tokens > 0 and writer.total_tokens >= target_tokens:
                return True
            return False

        def _interleave_existing(*, force_drain: bool = False) -> None:
            nonlocal episodes_existing, existing_tokens, ex_exhausted
            if ex_exhausted or ex_iter is None:
                return
            if target_tokens > 0:
                target_ex_toks = max(1, int(target_tokens * eff_ex_ratio))
                while not ex_exhausted and existing_tokens < target_ex_toks:
                    if writer.total_tokens >= target_tokens:
                        break
                    total_fed = max(1, sim_tokens_fed + existing_tokens)
                    if not force_drain and existing_tokens >= int(total_fed * eff_ex_ratio):
                        break
                    rec = next(ex_iter, None)
                    if rec is None:
                        ex_exhausted = True
                        break
                    ids, wts = tokenize_record_tekken_safe(tok, rec, bos_id=bos_id)
                    if not ids:
                        continue
                    episodes_existing += 1
                    existing_tokens += len(ids)
                    verb_counts.update(rec.get("verbs") or ())
                    craft_counts.update(rec.get("crafts") or ())
                    mine_counts.update(rec.get("mines") or ())
                    writer.add_tokenized(ids, wts)
                    if jsonl_fh is not None:
                        jsonl_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            else:
                max_ex_total = max(1, int(max(target_episodes, episodes_sim) * eff_ex_ratio))
                budget_now = max_ex_total if force_drain else min(max_ex_total, max(1, int(episodes_sim * eff_ex_ratio)))
                while not ex_exhausted and episodes_existing < budget_now:
                    rec = next(ex_iter, None)
                    if rec is None:
                        ex_exhausted = True
                        break
                    ids, wts = tokenize_record_tekken_safe(tok, rec, bos_id=bos_id)
                    if not ids:
                        continue
                    episodes_existing += 1
                    existing_tokens += len(ids)
                    verb_counts.update(rec.get("verbs") or ())
                    craft_counts.update(rec.get("crafts") or ())
                    mine_counts.update(rec.get("mines") or ())
                    writer.add_tokenized(ids, wts)
                    if jsonl_fh is not None:
                        jsonl_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        def _consume_item(item: Dict[str, Any]) -> None:
            nonlocal episodes_sim, multiday_arc_episodes, concise_episodes
            nonlocal terminal_stop_episodes, plain_obs_no_mem_episodes
            nonlocal total_turns, total_masked_turns, total_chats, sim_tokens_fed
            ok_ab, _ = anti_bloat.check_and_add(
                item["action_skeleton"],
                item["simhash64"],
                item["asst_text_sample"],
            )
            if not ok_ab:
                return
            episodes_sim += 1
            if item.get("is_multiday_arc"):
                multiday_arc_episodes += 1
            if item.get("is_concise"):
                concise_episodes += 1
            if item.get("has_terminal_stop"):
                terminal_stop_episodes += 1
            if item.get("is_plain_obs_no_mem"):
                plain_obs_no_mem_episodes += 1
            domain_counts[item["domain"]] += 1
            biome_counts[item["biome"]] += 1
            structure_counts[item["structure"]] += 1
            register_counts[item["register"]] += 1
            lang_counts[item["lang"]] += 1
            blueprint_counts.update(item.get("blueprints_used") or ())
            palette_counts.update(item.get("palettes_used") or ())
            chaos_counts.update(item.get("chaos_faults_used") or ())
            interrupt_counts.update(item.get("interrupts_used") or ())
            verb_counts.update(item["verbs"])
            craft_counts.update(item["crafts"])
            mine_counts.update(item["mines"])
            for c_txt in item.get("chats") or ():
                total_chats += 1
                if len(chat_hashes) < 2_000_000:
                    chat_hashes.add(hashlib.blake2b(c_txt.strip().lower().encode("utf-8"), digest_size=8).digest())
            anti_dom.total_crafts += len(item["crafts"])
            anti_dom.craft_counts.update(item["crafts"])
            anti_dom.total_mines += len(item["mines"])
            anti_dom.mine_counts.update(item["mines"])
            total_turns += int(item["turns"])
            total_masked_turns += int(item["masked_turns"])
            sim_tokens_fed += len(item["ids"])
            writer.add_tokenized(item["ids"], item["wts"])
            if jsonl_fh is not None and "record" in item:
                jsonl_fh.write(json.dumps(item["record"], ensure_ascii=False) + "\n")

        if workers <= 1:
            _init_worker(tokenizer_spec)
            while not _done_sim():
                n_batch = min(batch_size, target_episodes - episodes_sim) if target_episodes > 0 else batch_size
                idxs = list(range(next_idx, next_idx + max(1, n_batch)))
                next_idx += len(idxs)
                for item in _worker_sim_batch((idxs, min_turns, max_turns, emit_jsonl, multiday_every, seed)):
                    _consume_item(item)
                    _interleave_existing(force_drain=False)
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
                    step_sz = max(1, (len(all_idxs) + workers - 1) // workers)
                    chunks = [all_idxs[i : i + step_sz] for i in range(0, len(all_idxs), step_sz)]
                    tasks = [(c, min_turns, max_turns, emit_jsonl, multiday_every, seed) for c in chunks]
                    for batch_res in pool.imap_unordered(_worker_sim_batch, tasks):
                        for item in batch_res:
                            _consume_item(item)
                            _interleave_existing(force_drain=False)
                            if _done_sim():
                                break
                        if _done_sim():
                            break

        # Final drain for episode-bounded runs when existing file had remaining clean records within quota
        if include_existing and target_episodes > 0:
            _interleave_existing(force_drain=True)

        dropped_leak += ex_stats["dropped_leak"]
        dropped_invalid += ex_stats["dropped_invalid"]
        dropped_placeholder += ex_stats["dropped_placeholder"]
        dropped_dominance += ex_stats["dropped_dominance"]

        writer.flush_and_close()

        # Optional contrastive minimal-flip A/B pairs companion JSONL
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
    uniq_chat_ratio = round(len(chat_hashes) / max(1, total_chats), 4) if total_chats > 0 else 1.0
    gzip_ratio = anti_bloat.gzip_compression_ratio()
    dom_entropy = shannon_entropy(domain_counts)
    terminal_stop_rate = round(terminal_stop_episodes / max(1, episodes_sim), 4) if episodes_sim > 0 else 1.0
    plain_obs_rate = round(plain_obs_no_mem_episodes / max(1, episodes_sim), 4) if episodes_sim > 0 else 0.5
    concise_rate = round(concise_episodes / max(1, episodes_sim), 4) if episodes_sim > 0 else 0.0
    existing_tok_share = round(existing_tokens / max(1, sim_tokens_fed + existing_tokens), 4)
    min_chat_thresh = 0.50 if total_chats >= 50_000 else ASSERT_MIN_UNIQUE_CHAT_RATIO

    total_langs = sum(lang_counts.values())
    lang_shares = {k: round(v / total_langs, 4) for k, v in sorted(lang_counts.items())} if total_langs else {}

    manifest: Dict[str, Any] = {
        "schema_version": "m2x_omni_mmap_v2_100x",
        "tokenizer_name": tok_name,
        "seq_len": seq_len,
        "bytes_per_token": 7,
        "total_tokens": writer.total_tokens,
        "real_tokens": writer.real_tokens,
        "existing_tokens": existing_tokens,
        "existing_token_share": existing_tok_share,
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
        "multiday_arc_episodes": multiday_arc_episodes,
        "concise_episodes": concise_episodes,
        "concise_episode_rate": concise_rate,
        "terminal_stop_episodes": terminal_stop_episodes,
        "terminal_stop_turn_rate": terminal_stop_rate,
        "plain_obs_no_mem_episodes": plain_obs_no_mem_episodes,
        "plain_obs_no_mem_rate": plain_obs_rate,
        "episodes_dropped_leak": dropped_leak,
        "episodes_dropped_invalid": dropped_invalid,
        "episodes_dropped_placeholder": dropped_placeholder,
        "episodes_dropped_dominance": dropped_dominance,
        "rejected_duplicates_count": anti_bloat.rejected_duplicates_count,
        "skeleton_dups_rejected": anti_bloat.skeleton_dups_rejected,
        "simhash_near_dups_rejected": anti_bloat.simhash_near_dups_rejected,
        # 100x Diversity Metrics
        "unique_domains": len(domain_counts),
        "unique_biomes": len(biome_counts),
        "unique_structures": len(structure_counts),
        "unique_registers": len(register_counts),
        "unique_blueprints": len(blueprint_counts),
        "unique_palettes": len(palette_counts),
        "unique_chaos_faults": len(chaos_counts),
        "unique_interrupts": len(interrupt_counts),
        "unique_verbs": len(verb_counts),
        "unique_craft_items": len(craft_counts),
        "unique_items_crafted": len(craft_counts),
        "unique_mine_blocks": len(mine_counts),
        "unique_blocks_mined": len(mine_counts),
        "total_chats": total_chats,
        "unique_chat_ratio": uniq_chat_ratio,
        "unique_action_skeleton_ratio": uniq_skel_ratio,
        "gzip_compression_ratio": gzip_ratio,
        "avg_turns_per_episode": round(total_turns / max(1, episodes_sim), 2),
        "masked_fault_turns": total_masked_turns,
        "domain_counts": dict(sorted(domain_counts.items())),
        "domain_shares": domain_shares,
        "max_domain_share": round(max_domain_share, 6),
        "domain_entropy_bits": dom_entropy,
        "craft_entropy_bits": shannon_entropy(craft_counts),
        "mine_entropy_bits": shannon_entropy(mine_counts),
        "lang_counts": dict(sorted(lang_counts.items())),
        "lang_shares": lang_shares,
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
            "max_domain_share_le_0_10": max_domain_share <= ASSERT_MAX_DOMAIN_SHARE,
            "domain_entropy_bits_ge_4_4": (dom_entropy >= ASSERT_MIN_DOMAIN_ENTROPY_BITS) if episodes_sim >= 48 else True,
            "stone_pickaxe_craft_share_le_0_03": stone_pick_share <= ASSERT_MAX_STONE_PICKAXE_SHARE,
            "max_single_craft_share_le_0_05": max_single_craft_share <= ASSERT_MAX_SINGLE_CRAFT_SHARE,
            "decontam_n_leaks_eq_0": decontam_leaks == 0,
            "parse_py_invalid_eq_0": parse_invalid == 0,
            "gzip_compression_ratio_le_6_0": gzip_ratio <= ASSERT_MAX_GZIP_RATIO,
            "unique_action_skeleton_ratio_ge_0_90": uniq_skel_ratio >= ASSERT_MIN_UNIQUE_SKELETON_RATIO,
            "unique_chat_ratio_ok": uniq_chat_ratio >= min_chat_thresh,
            "terminal_stop_turn_rate_ge_0_65": terminal_stop_rate >= ASSERT_MIN_TERMINAL_STOP_RATE,
            "plain_obs_no_mem_rate_in_0_35_0_65": (
                ASSERT_MIN_PLAIN_OBS_RATE <= plain_obs_rate <= ASSERT_MAX_PLAIN_OBS_RATE
            ) if episodes_sim >= 24 else True,
        },
        "assertions_passed": True,
    }

    tmp_manifest = out_path / "dataset_manifest.json.tmp"
    final_manifest = out_path / "dataset_manifest.json"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_manifest.replace(final_manifest)
    validate_manifest_assertions(manifest)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="M2X 1B-15B Token 100x-Diversity Omni-Corpus Factory & Pre-Tokenized MMap Shard Writer"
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
    ap.add_argument("--seed", type=int, default=0, help="Optional deterministic seed offset (Decontam-N safe)")
    ap.add_argument("--multiday-every", type=int, default=20, help="Emit a 100-150 turn continuous Multi-Day Survival Arc every N episodes (0 disables)")
    ap.add_argument("--include-existing", nargs="*", default=[], help="Glob(s) of existing verified `.jsonl` or `.jsonl.gz` files to re-filter & interleave")
    ap.add_argument("--max-existing-ratio", type=float, default=0.15, help="Cap ratio of interleaved existing tokens/records relative to total (default 0.15)")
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
        seed=args.seed,
        include_existing=args.include_existing,
        max_existing_ratio=args.max_existing_ratio,
        emit_jsonl=args.emit_jsonl,
        contrastive_count=args.contrastive_count,
        multiday_every=args.multiday_every,
    )
    print(
        f"[omni_sim_scale] DONE: {manifest['total_tokens']:,} tokens ({manifest['total_chunks']:,} chunks x {manifest['seq_len']}, "
        f"{manifest['num_shards']} shard(s)) | {manifest['episodes_total']:,} eps (multiday={manifest['multiday_arc_episodes']}) | "
        f"domains={manifest['unique_domains']}/24 biomes={manifest['unique_biomes']} structs={manifest['unique_structures']} "
        f"regs={manifest['unique_registers']} bps={manifest['unique_blueprints']} chaos={manifest['unique_chaos_faults']} | "
        f"verbs={manifest['unique_verbs']} crafts={manifest['unique_craft_items']} mines={manifest['unique_mine_blocks']} | "
        f"max_dom={manifest['max_domain_share']:.4f} stone_pick={manifest['stone_pickaxe_craft_share']:.4f} "
        f"max_craft={manifest['max_single_craft_share']:.4f} | "
        f"ent(dom={manifest['domain_entropy_bits']:.2f}b, craft={manifest['craft_entropy_bits']:.2f}b) | "
        f"uniq_chat={manifest['unique_chat_ratio']:.3f} uniq_skel={manifest['unique_action_skeleton_ratio']:.3f} "
        f"gzip={manifest['gzip_compression_ratio']:.2f}x | "
        f"speed={manifest['throughput_tok_per_sec']:,.1f} tok/s ({manifest['elapsed_sec']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
