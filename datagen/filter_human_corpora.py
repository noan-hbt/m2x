#!/usr/bin/env python3
"""M2X Clean Human & Curated Minecraft Replay Corpus Filter.

Streams our ~920 MB of real curated/human Minecraft JSONL datasets in O(1) RAM
(two-pass streaming via binary byte-offsets) to produce a 100% clean, zero-leak,
anti-dominance, high-diversity human replay pack (`data/human_replay_clean.jsonl.gz`)
plus a detailed manifest (`data/human_replay_clean_manifest.json`).

Hard Quality & Zero-Leak Gates:
  1. Schema normalization (`text`, `stream`, `messages`, `prompt`/`completion`) to:
       {"text": ..., "assistant_spans": [[s, e], ...], "meta": {"source": ..., "domain": ...}}
  2. Zero-leak decontamination via `lumen.decontam_69.find_leaks` (all 75 reserved
     names + all 13 reserved seed ranges -> 0 leaks allowed).
  3. Strict DSL validation via `dsl.parse`:
       - Every `<act>`, `<q>`, `<meta>` segment and every `<eot>`-terminated assistant
         turn must parse cleanly with `dsl.parse`.
       - Zero fabricated `<obs>` (unclosed/stray `<obs>`, `<obs>` inside assistant turn,
         injected env tags inside `<think>`/`<say>`, or `assistant_spans` overlapping env).
       - Zero `<say>` after `<act>` inside any turn.
  4. Exact SHA-256 + 64-bit 6-gram SimHash near-duplicate removal (4-band 16-bit LSH,
     exact Hamming distance <= 3 in O(1) amortized time).
  5. Hard Anti-Dominance Quotas (computed strictly against accepted episodes & DSL episodes):
       - Episodes containing `craft stone_pickaxe`: <= 3.0% (keep richest/most diverse).
       - Episodes dominated by `mine stone`:        <= 5.0%.
       - Episodes containing `craft wooden_pickaxe`: <= 5.0%.
       - 100% retention of all clean non-capped rare-mechanic episodes, and highest
         priority for rare-mechanic episodes inside capped buckets.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import functools
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dsl import parse as dsl_parse  # noqa: E402
from lumen.decontam_69 import find_leaks  # noqa: E402

# ---------------------------------------------------------------------------
# Default source files (~920 MB real curated/human Minecraft train JSONLs)
# Explicitly excludes quarantine.jsonl, dpo, bench, eval.
# ---------------------------------------------------------------------------

DEFAULT_SOURCE_RELPATHS: Tuple[str, ...] = (
    "data/omega_v7/curated/curated_sft.jsonl",
    "data/omega_v7/pro_human_ovh_35k/pro_human_m2x_episodes.jsonl",
    "data/omega_v7/serialized/stage3_live_living_mind.jsonl",
    "data/omega_v9_3/mix/v9_3_replay_sft.jsonl",
    "data/omega_v7/pro_human_colab_66k/pro_human_m2x_episodes.jsonl",
    "data/omega_v7/pro_human_colab_25k/pro_human_m2x_episodes.jsonl",
    "data/omega_v9_w3/mix/v9_w3_sft_train.jsonl",
)

FORBIDDEN_PATH_TOKENS: Tuple[str, ...] = ("quarantine", "dpo", "bench", "eval")

DEFAULT_OUTPUT_RELPATH = "data/human_replay_clean.jsonl.gz"
DEFAULT_MANIFEST_RELPATH = "data/human_replay_clean_manifest.json"

# ---------------------------------------------------------------------------
# M2X DSL tags & supervision span conventions (mirrors lumen/train_omni_sft.py)
# ---------------------------------------------------------------------------

MODEL_LINE_PREFIXES: Tuple[str, ...] = (
    "<think>",
    "<act>",
    "<q>",
    "<meta>",
    "<say>",
    "<say @",
    "<eot>",
)
ENV_BLOCK_OPEN_TO_CLOSE: Tuple[Tuple[str, str], ...] = (
    ("<obs>", "</obs>"),
    ("<world>", "</world>"),
    ("<mem>", "</mem>"),
)
ENV_SINGLE_PREFIXES: Tuple[str, ...] = (
    "<d>",
    "<res>",
    "<res ",
    "<ev>",
    "<chat ",
    "<compact>",
    "<mood ",
)
DSL_MARKER_PREFIXES: Tuple[str, ...] = MODEL_LINE_PREFIXES + (
    "<obs>",
    "</obs>",
    "<world>",
    "</world>",
    "<mem>",
    "</mem>",
    "<d>",
    "<res>",
    "<res ",
    "<ev>",
    "<chat ",
)

# Forbidden injected environment/DSL tags inside <think> or <say> payloads
_INJECTED_ENV_TAG_RE = re.compile(
    r"(?:^|\s)(?:</?obs>|</?world>|</?mem>|<res(?:\s+q)?>|<ev>|<chat\s|<act>|<q>|<meta>|<eot>)",
    re.IGNORECASE,
)

# Non-DSL verified MC 1.21.11 knowledge sources allowed from curated_sft.jsonl
ALLOWED_MC_KNOWLEDGE_SOURCES: Tuple[str, ...] = (
    "minecraft-data@3.119.0/1.21.11",
    "datagen/mc_facts.py",
    "datagen/mc_facts.py+1.21.11",
    "sim/data/mc.json+minecraft-data@1.21.11",
    "datagen/mc_1_21_11_deep_game_knowledge.py",
    "m2x_mc_1_21_11_verified_mechanics",
)

# Non-MC / noisy / synthetic templated non-DSL sources to skip cleanly
REJECTED_NON_DSL_SOURCES: Tuple[str, ...] = (
    "OpenAssistant/oasst1",
    "openai/gsm8k",
    "openai/gsm8k->mc_1_21_11_adapted",
    "mc_exact_arith_solver/1.21.11",
    "m2x_persona_chat_corpus_fr",
)

# ---------------------------------------------------------------------------
# Bitmask flags for O(1)-RAM Pass-1 compact metadata index
# ---------------------------------------------------------------------------

FLAG_STONE_PICK = 1 << 0
FLAG_WOOD_PICK = 1 << 1
FLAG_MINE_STONE_DOM = 1 << 2
FLAG_HAS_RARE = 1 << 3
FLAG_IS_DSL = 1 << 4

# ---------------------------------------------------------------------------
# Rare-mechanic patterns (compiled once)
# ---------------------------------------------------------------------------

# Rare-mechanic keyword sets (exact token match -> O(1) set intersection)
RARE_MECHANIC_TOKENS: Dict[str, frozenset[str]] = {
    "diamond": frozenset({
        "diamond", "diamond_ore", "deepslate_diamond_ore", "diamond_pickaxe", "diamond_sword",
        "diamond_axe", "diamond_shovel", "diamond_hoe", "diamond_helmet", "diamond_chestplate",
        "diamond_leggings", "diamond_boots", "diamond_block",
    }),
    "obsidian": frozenset({"obsidian", "crying_obsidian"}),
    "nether": frozenset({
        "nether", "netherrack", "nether_portal", "nether_brick", "nether_bricks", "nether_quartz",
        "nether_quartz_ore", "nether_wart", "soul_sand", "soul_soil", "basalt", "crimson_stem",
        "warped_stem", "ghast", "piglin", "piglin_brute", "hoglin", "zoglin", "strider", "fortress",
        "bastion", "glowstone", "nether_wastes", "crimson_forest", "warped_forest", "soul_sand_valley",
        "basalt_deltas",
    }),
    "blaze": frozenset({"blaze", "blaze_rod", "blaze_powder"}),
    "ender_pearl": frozenset({"ender_pearl", "enderman"}),
    "ender_eye": frozenset({"ender_eye", "eye_of_ender"}),
    "stronghold": frozenset({"stronghold", "end_portal", "end_portal_frame"}),
    "dragon": frozenset({"ender_dragon", "end_crystal", "dragon_breath", "dragon_egg", "the_end"}),
    "enchant": frozenset({"enchant", "enchanting_table", "enchanted_book", "lapis_lazuli", "bookshelf"}),
    "anvil": frozenset({"anvil", "chipped_anvil", "damaged_anvil", "grindstone", "smithing_table"}),
    "brew": frozenset({"brew", "brewing_stand"}),
    "potion": frozenset({"potion", "splash_potion", "lingering_potion", "golden_apple", "enchanted_golden_apple"}),
    "redstone": frozenset({
        "redstone", "redstone_dust", "redstone_ore", "deepslate_redstone_ore", "redstone_torch",
        "redstone_block", "redstone_lamp", "repeater", "comparator", "observer", "hopper",
        "dropper", "dispenser", "lever", "daylight_detector", "target",
    }),
    "piston": frozenset({"piston", "sticky_piston"}),
    "crafter": frozenset({"crafter"}),
    "villager": frozenset({
        "villager", "wandering_trader", "iron_golem", "village", "lectern",
        "cartography_table", "fletching_table",
    }),
    "trade": frozenset({"trade", "emerald", "emerald_ore", "deepslate_emerald_ore", "emerald_block"}),
    "farm": frozenset({
        "farmland", "wheat_seeds", "melon_seeds", "pumpkin_seeds", "beetroot_seeds",
        "wooden_hoe", "stone_hoe", "iron_hoe", "diamond_hoe", "netherite_hoe",
        "bone_meal", "composter", "sugar_cane", "hay_block", "harvest", "till", "plant",
    }),
    "breed": frozenset({"breed", "shears", "lead", "saddle", "milk_bucket", "beehive", "bee_nest", "honeycomb"}),
    "boat": frozenset({
        "oak_boat", "spruce_boat", "birch_boat", "jungle_boat", "acacia_boat", "dark_oak_boat",
        "mangrove_boat", "cherry_boat", "pale_oak_boat", "bamboo_raft",
        "oak_chest_boat", "spruce_chest_boat", "birch_chest_boat", "jungle_chest_boat",
        "acacia_chest_boat", "dark_oak_chest_boat", "mangrove_chest_boat", "cherry_chest_boat",
        "pale_oak_chest_boat", "bamboo_chest_raft", "boat", "raft",
    }),
    "rail": frozenset({
        "rail", "powered_rail", "detector_rail", "activator_rail",
        "minecart", "chest_minecart", "hopper_minecart", "furnace_minecart", "tnt_minecart",
    }),
    "build": frozenset({
        "blueprint", "build", "roof", "pillar", "oak_stairs", "spruce_stairs", "birch_stairs",
        "cobblestone_stairs", "stone_brick_stairs", "oak_slab", "cobblestone_slab", "oak_fence",
        "glass", "glass_pane", "oak_door", "spruce_door", "birch_door", "iron_door",
        "oak_trapdoor", "white_bed", "red_bed", "bed", "lantern", "bookshelf",
    }),
    "shield": frozenset({"shield"}),
    "bow": frozenset({"bow", "crossbow", "arrow", "spectral_arrow", "tipped_arrow"}),
    "fishing_rod": frozenset({"fishing_rod", "cod", "salmon", "pufferfish", "tropical_fish"}),
    "trial": frozenset({
        "trial_spawner", "trial_key", "ominous_trial_key", "vault", "breeze", "breeze_rod",
        "heavy_core", "copper_bulb", "trial_chamber",
    }),
    "mace": frozenset({"mace", "wind_charge"}),
    "shulker": frozenset({"shulker", "shulker_box", "shulker_shell", "end_city", "purpur_block"}),
    "elytra": frozenset({"elytra", "firework_rocket", "phantom_membrane"}),
    "netherite": frozenset({
        "netherite", "ancient_debris", "netherite_scrap", "netherite_ingot",
        "netherite_pickaxe", "netherite_sword", "netherite_axe", "netherite_shovel",
        "netherite_helmet", "netherite_chestplate", "netherite_leggings", "netherite_boots",
        "netherite_upgrade_smithing_template",
    }),
}

_OBS_RARE_MECHS: frozenset[str] = frozenset(
    {"nether", "blaze", "stronghold", "dragon", "villager", "trial", "shulker"}
)

_TOKEN_TO_RARE_MECHS: Dict[str, List[str]] = collections.defaultdict(list)
for _m_name, _m_toks in RARE_MECHANIC_TOKENS.items():
    for _tk in _m_toks:
        _TOKEN_TO_RARE_MECHS[_tk].append(_m_name)

_SOCIAL_RECOVERY_RE = re.compile(
    r"(?:<chat\s|<say\s+@|<ev>\s*(?:died|hurt)|owner:|promise|refus|impossible|desole|sorry|interdit|autoris|recover|death_recovery)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Fast pure-Python 64-bit 6-gram SimHash (byte-histogram collapse) + 4-band LSH
# ---------------------------------------------------------------------------

_TOK_RE = re.compile(r"[a-z0-9_]+")
_BIT_BYTES: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(bv for bv in range(256) if (bv >> k) & 1) for k in range(8)
)


def compute_simhash64(text: str) -> int:
    """Compute a deterministic 64-bit 6-gram SimHash over normalized alphanumeric tokens."""
    toks = _TOK_RE.findall(text.lower())
    n = len(toks)
    if n == 0:
        return 0
    if n < 6:
        grams: Iterable[str] = (" ".join(toks),)
        total = 1
    else:
        grams = {" ".join(toks[i : i + 6]) for i in range(n - 5)}
        total = len(grams)
    c0 = [0] * 256
    c1 = [0] * 256
    c2 = [0] * 256
    c3 = [0] * 256
    c4 = [0] * 256
    c5 = [0] * 256
    c6 = [0] * 256
    c7 = [0] * 256
    crc = zlib.crc32
    for g in grams:
        gb = g.encode("utf-8")
        h1 = crc(gb, 0)
        h2 = crc(gb, 0x9E3779B9)
        c0[h1 & 0xFF] += 1
        c1[(h1 >> 8) & 0xFF] += 1
        c2[(h1 >> 16) & 0xFF] += 1
        c3[(h1 >> 24) & 0xFF] += 1
        c4[h2 & 0xFF] += 1
        c5[(h2 >> 8) & 0xFF] += 1
        c6[(h2 >> 16) & 0xFF] += 1
        c7[(h2 >> 24) & 0xFF] += 1
    half = total >> 1
    out = 0
    bit_bytes = _BIT_BYTES
    for bi, c in enumerate((c0, c1, c2, c3, c4, c5, c6, c7)):
        base = bi << 3
        for k, bvs in enumerate(bit_bytes):
            s = 0
            for bv in bvs:
                s += c[bv]
            if s > half:
                out |= 1 << (base + k)
    return out


class SimHashLSHIndex:
    """Exact Hamming-distance <= max_hamming (up to 3) 4-band 16-bit LSH index."""

    def __init__(self, max_hamming: int = 3) -> None:
        if max_hamming < 0 or max_hamming > 3:
            raise ValueError("4-band 16-bit LSH requires 0 <= max_hamming <= 3")
        self.max_hamming = max_hamming
        self._hashes: List[int] = []
        self._bands: Tuple[Dict[int, List[int]], ...] = (
            collections.defaultdict(list),
            collections.defaultdict(list),
            collections.defaultdict(list),
            collections.defaultdict(list),
        )

    def check_and_add(self, h: int) -> bool:
        """Return True if near-duplicate exists (NOT added); False if novel (added)."""
        b0 = h & 0xFFFF
        b1 = (h >> 16) & 0xFFFF
        b2 = (h >> 32) & 0xFFFF
        b3 = (h >> 48) & 0xFFFF
        keys = (b0, b1, b2, b3)
        max_h = self.max_hamming
        hashes = self._hashes
        seen_cands: Optional[Set[int]] = None

        for bi in range(4):
            bucket = self._bands[bi].get(keys[bi])
            if not bucket:
                continue
            for idx in bucket:
                if seen_cands is not None:
                    if idx in seen_cands:
                        continue
                    seen_cands.add(idx)
                if (h ^ hashes[idx]).bit_count() <= max_h:
                    return True
                if seen_cands is None and len(bucket) > 1:
                    seen_cands = {idx}

        new_idx = len(hashes)
        hashes.append(h)
        for bi in range(4):
            self._bands[bi][keys[bi]].append(new_idx)
        return False


# ---------------------------------------------------------------------------
# Span helpers & schema normalization
# ---------------------------------------------------------------------------

def _merge_spans(spans: Sequence[Sequence[int]]) -> List[List[int]]:
    clean = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not clean:
        return []
    merged: List[List[int]] = [[clean[0][0], clean[0][1]]]
    for a, b in clean[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def _intersect_spans(
    spans_a: Sequence[Sequence[int]],
    spans_b: Sequence[Sequence[int]],
) -> List[List[int]]:
    a = _merge_spans(spans_a)
    b = _merge_spans(spans_b)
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


def _subtract_spans(
    base: Sequence[Sequence[int]],
    subtract: Sequence[Sequence[int]],
) -> List[List[int]]:
    a_list = _merge_spans(base)
    b_list = _merge_spans(subtract)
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


def _looks_like_dsl(lines: Sequence[str]) -> bool:
    return any(ln.lstrip().startswith(DSL_MARKER_PREFIXES) for ln in lines)


def compute_dsl_assistant_spans(
    lines: Sequence[str],
    masked_turn_indices: Optional[Iterable[int]] = None,
    ctx_until: int = 0,
) -> Tuple[str, List[List[int]], int]:
    """Compute canonical stream text + supervised char spans for M2X DSL episodes."""
    masked_turns: Set[int] = {int(t) for t in (masked_turn_indices or ())}
    clean_lines = [str(ln).rstrip("\r\n") for ln in lines]
    spans: List[List[int]] = []
    pos = 0
    n_lines = len(clean_lines)

    in_env_close: Optional[str] = None
    in_turn = False
    turn_counter = 0
    cur_turn_idx = -1

    for i, ln in enumerate(clean_lines):
        line_len = len(ln) + 1  # includes '\n'

        if in_env_close is not None:
            if in_env_close in ln:
                in_env_close = None
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        opened_env = False
        for open_tag, close_tag in ENV_BLOCK_OPEN_TO_CLOSE:
            if ln.lstrip().startswith(open_tag):
                opened_env = True
                if close_tag not in ln[ln.find(open_tag) + len(open_tag) :]:
                    in_env_close = close_tag
                break
        if opened_env:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        s = ln.lstrip()
        is_model = s.startswith(MODEL_LINE_PREFIXES)
        if is_model and s.startswith("<act>"):
            next_is_model_or_eot = (i + 1 < n_lines) and (
                clean_lines[i + 1].strip() == "<eot>"
                or clean_lines[i + 1].lstrip().startswith(("<act>", "<q>", "<meta>"))
            )
            if not next_is_model_or_eot:
                is_model = False

        if not is_model:
            if in_turn:
                in_turn = False
                turn_counter += 1
            pos += line_len
            continue

        if not in_turn:
            in_turn = True
            cur_turn_idx = turn_counter

        if i >= ctx_until and cur_turn_idx not in masked_turns:
            if spans and spans[-1][1] == pos:
                spans[-1][1] = pos + line_len
            else:
                spans.append([pos, pos + line_len])

        if ln.strip() == "<eot>":
            in_turn = False
            turn_counter += 1

        pos += line_len

    if in_turn:
        turn_counter += 1

    text = ("\n".join(clean_lines) + "\n") if clean_lines else ""
    return text, _merge_spans(spans), turn_counter


def _derive_source_label(raw: Mapping[str, Any], file_tag: str) -> str:
    bucket = str(raw.get("source_bucket") or "").strip()
    src = str(raw.get("source") or "").strip()
    if file_tag == "curated_sft":
        if bucket == "external" and src:
            return f"curated_sft:{src}"
        if bucket:
            return f"curated_sft:{bucket}"
    if src and src not in ("omega_v7_pro_human_minecraft", "omega_v7_helium_living_mind"):
        return f"{file_tag}:{src}"
    return file_tag


def _infer_domain(
    raw: Mapping[str, Any],
    is_dsl: bool,
    rare_hits: Set[str],
    verbs: Set[str],
) -> str:
    if not is_dsl:
        cat = str(raw.get("category") or "").strip().lower()
        return f"mc_knowledge:{cat}" if cat else "mc_knowledge"

    if rare_hits & {"nether", "blaze", "ender_pearl", "ender_eye", "stronghold", "dragon", "netherite", "shulker", "elytra"}:
        return "nether_end_progression"
    if rare_hits & {"trial", "mace"}:
        return "trial_combat"
    if rare_hits & {"redstone", "piston", "crafter", "rail"}:
        return "redstone_engineering"
    if rare_hits & {"enchant", "anvil", "brew", "potion"}:
        return "enchant_brew_alchemy"
    if rare_hits & {"villager", "trade"}:
        return "villager_trading"
    if rare_hits & {"farm", "breed", "fishing_rod"}:
        return "farming_ranching"
    if rare_hits & {"diamond", "obsidian"}:
        return "caving_diamond"

    cat = str(raw.get("category") or "").strip().lower()
    if cat in ("house_building", "building"):
        return "building"
    if cat in ("combat_survival", "death_recovery", "caving_iron_diamond", "farming_ranching", "early_progression"):
        return cat
    if "build" in rare_hits or "build" in verbs:
        return "building"
    if "social_refusal_recovery" in rare_hits:
        return "social_coop_recovery"
    if rare_hits & {"shield", "bow"} or ("fight" in verbs):
        return "combat_survival"
    if "boat" in rare_hits or ("explore" in verbs):
        return "exploration_nav"
    return "survival_general"


def normalize_row(
    raw: Mapping[str, Any],
    file_tag: str,
) -> Tuple[Optional[Dict[str, Any]], bool, Optional[str]]:
    """Normalize any row schema (`text`, `stream`, `messages`, `prompt`/`completion`).

    Returns:
      (record_or_None, is_dsl, reject_reason_or_None)
    where record has `{"text": str, "assistant_spans": [[s, e], ...], "meta": {"source": str, "domain": str}}`.
    """
    if not isinstance(raw, Mapping):
        return None, False, "non_dict_row"

    source_str = str(raw.get("source") or "").strip()
    masked_turns = raw.get("masked_turn_indices")
    ctx_until = int(raw.get("ctx_until", 0) or 0)
    raw_masked_spans = raw.get("masked_spans") or []

    text = ""
    spans: List[List[int]] = []
    is_dsl = False

    if isinstance(raw.get("messages"), list) and raw["messages"]:
        parts: List[str] = []
        asst_spans: List[List[int]] = []
        pos = 0
        for msg in raw["messages"]:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            content = str(msg.get("content") or "").replace("\r\n", "\n").rstrip("\n")
            if not content:
                continue
            chunk = content + "\n"
            start = pos
            end = pos + len(chunk)
            parts.append(chunk)
            if role == "assistant":
                asst_spans.append([start, end])
            pos = end
        text = "".join(parts)
        if not text.strip():
            return None, False, "empty_text"
        lines = text.rstrip("\n").split("\n")
        is_dsl = _looks_like_dsl(lines)
        if is_dsl:
            text, dsl_spans, _ = compute_dsl_assistant_spans(
                lines, masked_turn_indices=masked_turns, ctx_until=ctx_until
            )
            spans = _intersect_spans(dsl_spans, asst_spans) if asst_spans else dsl_spans
        else:
            spans = _merge_spans(asst_spans)
            if not spans:
                return None, False, "no_assistant_spans"

    elif raw.get("prompt") is not None and raw.get("completion") is not None:
        prompt = str(raw["prompt"]).replace("\r\n", "\n").rstrip("\n")
        comp = str(raw["completion"]).replace("\r\n", "\n").strip("\n")
        if not comp:
            return None, False, "empty_completion"
        text = (prompt + "\n" + comp + "\n") if prompt else (comp + "\n")
        comp_start = (len(prompt) + 1) if prompt else 0
        raw_spans = [[comp_start, len(text)]]
        lines = text.rstrip("\n").split("\n")
        is_dsl = _looks_like_dsl(lines)
        if is_dsl:
            text, dsl_spans, _ = compute_dsl_assistant_spans(
                lines, masked_turn_indices=masked_turns, ctx_until=ctx_until
            )
            spans = _intersect_spans(dsl_spans, raw_spans)
        else:
            spans = raw_spans

    elif raw.get("text") is not None or raw.get("stream") is not None:
        if raw.get("text") is not None:
            raw_text = str(raw["text"]).replace("\r\n", "\n")
            lines = raw_text.rstrip("\n").split("\n") if raw_text else []
        else:
            st = raw["stream"]
            if isinstance(st, list):
                lines = [str(x).replace("\r\n", "\n") for x in st]
                # Flatten embedded newlines inside stream items (e.g. <world>...\n</world>)
                flat: List[str] = []
                for item in lines:
                    flat.extend(item.rstrip("\n").split("\n"))
                lines = flat
            else:
                lines = str(st).replace("\r\n", "\n").rstrip("\n").split("\n")

        if not lines or not any(ln.strip() for ln in lines):
            return None, False, "empty_text"

        is_dsl = _looks_like_dsl(lines)
        if is_dsl:
            text, dsl_spans, _ = compute_dsl_assistant_spans(
                lines, masked_turn_indices=masked_turns, ctx_until=ctx_until
            )
            if isinstance(raw.get("assistant_spans"), list):
                exp = [
                    [max(0, int(a)), min(len(text), int(b))]
                    for a, b in raw["assistant_spans"]
                    if int(b) > int(a)
                ]
                spans = _intersect_spans(dsl_spans, exp)
            else:
                spans = dsl_spans
        else:
            # Non-DSL row: filter out non-MC chat/math/lone-utterance noise
            if source_str in REJECTED_NON_DSL_SOURCES:
                return None, False, "non_mc_or_noise"
            if source_str and source_str not in ALLOWED_MC_KNOWLEDGE_SOURCES:
                # Only allow explicit verified MC 1.21.11 knowledge texts
                joined_preview = lines[0] if lines else ""
                if not joined_preview.startswith("[Minecraft 1.21"):
                    return None, False, "non_mc_or_noise"
            elif not source_str:
                joined_preview = lines[0] if lines else ""
                if not joined_preview.startswith("[Minecraft 1.21"):
                    return None, False, "non_mc_or_noise"
            text = "\n".join(ln.rstrip("\r\n") for ln in lines) + "\n"
            spans = [[0, len(text)]]
    else:
        return None, False, "unsupported_schema"

    if raw_masked_spans:
        ms = [
            [max(0, int(a)), min(len(text), int(b))]
            for a, b in raw_masked_spans
            if int(b) > int(a)
        ]
        spans = _subtract_spans(spans, ms)

    if not spans:
        return None, is_dsl, "empty_assistant_spans"

    src_label = _derive_source_label(raw, file_tag)
    rec = {
        "text": text,
        "assistant_spans": spans,
        "meta": {
            "source": src_label,
            "domain": "pending",
        },
    }
    return rec, is_dsl, None


# ---------------------------------------------------------------------------
# Strict DSL Validation & AST Action Extraction
# ---------------------------------------------------------------------------

def _walk_stmt_ast(
    node: Mapping[str, Any],
    verbs: List[str],
    crafted_items: List[str],
    mined_blocks: List[str],
) -> None:
    """Recursively collect every call verb, craft item, and mine block from a parsed DSL AST."""
    if not isinstance(node, Mapping):
        return
    op = node.get("op")
    if op == "call":
        verb = str(node.get("verb") or "")
        if verb:
            verbs.append(verb)
        args = node.get("args") or {}
        if verb == "craft":
            item_arg = args.get("item")
            if isinstance(item_arg, Mapping):
                name = item_arg.get("name") or (f"tag:{item_arg['tag']}" if "tag" in item_arg else None)
                if name:
                    crafted_items.append(str(name))
        elif verb == "mine":
            blk_arg = args.get("block")
            if isinstance(blk_arg, Mapping):
                name = blk_arg.get("name") or (f"tag:{blk_arg['tag']}" if "tag" in blk_arg else None)
                if name:
                    mined_blocks.append(str(name))
    elif op == "seq":
        for child in node.get("body") or ():
            _walk_stmt_ast(child, verbs, crafted_items, mined_blocks)
    elif op == "if":
        _walk_stmt_ast(node.get("then") or {}, verbs, crafted_items, mined_blocks)
        if "else" in node:
            _walk_stmt_ast(node["else"], verbs, crafted_items, mined_blocks)
    elif op == "repeat":
        _walk_stmt_ast(node.get("body") or {}, verbs, crafted_items, mined_blocks)


@functools.lru_cache(maxsize=65536)
def _cached_parse_segment(line: str) -> Tuple[bool, Optional[str], Optional[str], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Stateless cached wrapper around `dsl_parse.parse_segment(line, ctx=None)`.

    Returns `(ok, error_or_None, seg_kind, verbs_tuple, crafted_tuple, mined_tuple)`.
    """
    r = dsl_parse.parse_segment(line, None)
    if not r["ok"]:
        return False, str(r.get("error") or "dsl_error"), None, (), (), ()
    ast = r["ast"]
    seg_kind = str(ast.get("seg") or "")
    if seg_kind == "act":
        v_list: List[str] = []
        c_list: List[str] = []
        m_list: List[str] = []
        _walk_stmt_ast(ast.get("stmt") or {}, v_list, c_list, m_list)
        return True, None, seg_kind, tuple(v_list), tuple(c_list), tuple(m_list)
    return True, None, seg_kind, (), (), ()


def _validate_turn_cached(
    cur_turn: Sequence[str],
    verbs: List[str],
    crafted_items: List[str],
    mined_blocks: List[str],
) -> Tuple[bool, Optional[str], int, int]:
    """Validate a complete model turn with `dsl/parse.py` rules (cached per unique segment).

    Mirrors `dsl_parse.parse_turn` exactly:
      think{0,2} (meta|say){0,4} (act|q)? eot
    Returns `(ok, err, q_count, meta_count)`.
    """
    turn_order = dsl_parse.TURN_ORDER
    counts_think = 0
    counts_ms = 0
    counts_aq = 0
    stage = 0
    prev_seg = ""
    q_cnt = 0
    meta_cnt = 0
    n_lines = len(cur_turn)

    for li, ln in enumerate(cur_turn):
        ok, err, seg, v_t, c_t, m_t = _cached_parse_segment(ln)
        if not ok or seg is None:
            return False, f"invalid_turn:{err}", 0, 0
        st = turn_order[seg]
        if st < stage:
            return False, f"invalid_turn:<{seg}> cannot come after <{prev_seg}>", 0, 0
        stage = st
        prev_seg = seg
        if seg == "think":
            counts_think += 1
            if counts_think > 2:
                return False, "invalid_turn:at most 2 <think> lines", 0, 0
        elif seg in ("meta", "say"):
            counts_ms += 1
            if counts_ms > 4:
                return False, "invalid_turn:at most 4 <meta>/<say> lines", 0, 0
            if seg == "meta":
                meta_cnt += 1
        elif seg in ("act", "q"):
            counts_aq += 1
            if counts_aq > 1:
                return False, "invalid_turn:one <act> or <q> per turn", 0, 0
            if seg == "act":
                verbs.extend(v_t)
                crafted_items.extend(c_t)
                mined_blocks.extend(m_t)
            else:
                q_cnt += 1
        elif seg == "eot":
            if li != n_lines - 1:
                return False, "invalid_turn:nothing may follow <eot>", 0, 0
            return True, None, q_cnt, meta_cnt
    return False, "invalid_turn:a turn must end with <eot>", 0, 0


def _match_rare_tokens(text_lower: str, only_mechs: Optional[frozenset[str]] = None) -> Set[str]:
    hits: Set[str] = set()
    lookup = _TOKEN_TO_RARE_MECHS
    for tok in set(_TOK_RE.findall(text_lower)):
        mechs = lookup.get(tok)
        if mechs:
            if only_mechs is None:
                hits.update(mechs)
            else:
                for m in mechs:
                    if m in only_mechs:
                        hits.add(m)
    return hits


def validate_dsl_and_extract_features(
    text: str,
    assistant_spans: Sequence[Sequence[int]],
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Validate every turn & `<act>` line with `dsl/parse.py`, detect fabricated `<obs>`
    and `<say>` after `<act>`, and extract action/craft/mine/rare features."""
    lines = text.rstrip("\n").split("\n")
    in_env_close: Optional[str] = None
    in_env_open: Optional[str] = None
    cur_turn: List[str] = []

    verbs: List[str] = []
    crafted_items: List[str] = []
    mined_blocks: List[str] = []
    num_turns = 0
    num_meta = 0
    num_q = 0
    has_chat = False
    has_ev = False

    # Build character offsets to verify assistant_spans never overlap env blocks/lines
    env_line_ranges: List[Tuple[int, int]] = []
    pos = 0

    # Also build text excluding <obs>...</obs> body (except biomes/entities) for precise rare matching
    active_lines: List[str] = []
    obs_entity_biome_lines: List[str] = []

    for ln in lines:
        line_start = pos
        line_end = pos + len(ln) + 1
        pos = line_end
        s = ln.strip()

        if in_env_close is not None:
            env_line_ranges.append((line_start, line_end))
            if in_env_open == "<obs>":
                if s.startswith(("t ", "$e")):
                    obs_entity_biome_lines.append(s)
            elif in_env_open == "<world>":
                active_lines.append(s)
            if in_env_close in s:
                in_env_close = None
                in_env_open = None
            continue

        # Stray closing env tag outside an open env block -> fabricated/malformed <obs>
        if s in ("</obs>", "</world>", "</mem>") or s.startswith(("</obs>", "</world>", "</mem>")):
            return False, f"stray_close_tag:{s[:16]}", {}

        opened_env = False
        for op_tag, cl_tag in ENV_BLOCK_OPEN_TO_CLOSE:
            if s.startswith(op_tag):
                # <obs> (or <world>/<mem>) inside an open assistant turn -> fabricated <obs>!
                if cur_turn:
                    return False, f"fabricated_env_in_turn:{op_tag}", {}
                env_line_ranges.append((line_start, line_end))
                rest = s[len(op_tag) :]
                if cl_tag not in rest:
                    in_env_close = cl_tag
                    in_env_open = op_tag
                elif op_tag == "<world>":
                    active_lines.append(rest)
                opened_env = True
                break
        if opened_env:
            continue

        if not s:
            continue

        if s.startswith(MODEL_LINE_PREFIXES):
            active_lines.append(s)
            # Check injected env/DSL tags inside <think> or <say>
            if s.startswith("<think>"):
                if _INJECTED_ENV_TAG_RE.search(s[len("<think>") :]):
                    return False, "fabricated_tag_in_think", {}
            elif s.startswith("<say"):
                body = s.split(">", 1)[1] if ">" in s else ""
                if _INJECTED_ENV_TAG_RE.search(body):
                    return False, "fabricated_tag_in_say", {}

            cur_turn.append(s)
            if s == "<eot>":
                # Explicit <say> after <act> check (also enforced by _validate_turn_cached)
                act_pos = [k for k, t in enumerate(cur_turn) if t.startswith("<act>")]
                say_pos = [k for k, t in enumerate(cur_turn) if t.startswith(("<say>", "<say @"))]
                if act_pos and say_pos and max(say_pos) > min(act_pos):
                    return False, "say_after_act", {}
                ok_t, err_t, q_c, m_c = _validate_turn_cached(
                    cur_turn, verbs, crafted_items, mined_blocks
                )
                if not ok_t:
                    return False, err_t, {}
                num_q += q_c
                num_meta += m_c
                num_turns += 1
                cur_turn = []
            continue

        # Environment single-line tags (<res>, <res q>, <ev>, <d>, <chat ...>, <compact>, <mood ...>)
        if s.startswith(ENV_SINGLE_PREFIXES):
            env_line_ranges.append((line_start, line_end))
            if s.startswith("<chat "):
                has_chat = True
                active_lines.append(s)
            elif s.startswith("<ev>"):
                has_ev = True
                active_lines.append(s)
            elif s.startswith(("<res>", "<res ", "<compact>")):
                active_lines.append(s)

            if cur_turn:
                # Only single-line background pre_do <act> before <res> is valid without <eot>
                if len(cur_turn) == 1 and cur_turn[0].startswith("<act>") and s.startswith("<res>"):
                    ok_s, err_s, _, v_t, c_t, m_t = _cached_parse_segment(cur_turn[0])
                    if not ok_s:
                        return False, f"invalid_pre_do_act:{err_s}", {}
                    verbs.extend(v_t)
                    crafted_items.extend(c_t)
                    mined_blocks.extend(m_t)
                    cur_turn = []
                else:
                    return False, f"unclosed_turn_before:{s[:24]}", {}
            continue

        # Unknown non-empty line outside env block (e.g., broken multi-line blueprint or garbage)
        return False, f"unexpected_line:{s[:32]}", {}

    if in_env_close is not None:
        return False, f"unclosed_env_block:{in_env_open}", {}

    if cur_turn:
        if len(cur_turn) == 1 and cur_turn[0].startswith("<act>"):
            ok_s, err_s, _, v_t, c_t, m_t = _cached_parse_segment(cur_turn[0])
            if not ok_s:
                return False, f"invalid_trailing_act:{err_s}", {}
            verbs.extend(v_t)
            crafted_items.extend(c_t)
            mined_blocks.extend(m_t)
        else:
            return False, "trailing_unclosed_turn", {}

    if num_turns == 0:
        return False, "zero_valid_turns", {}

    # Guarantee assistant_spans NEVER overlap any env line (<obs>, <world>, <res>, etc.)
    if env_line_ranges and _intersect_spans(assistant_spans, env_line_ranges):
        return False, "assistant_span_overlaps_env", {}

    # Extract dominance flags & rare-mechanic hits
    active_blob = "\n".join(active_lines).lower()
    obs_blob = "\n".join(obs_entity_biome_lines).lower()

    has_stone_pick = "stone_pickaxe" in crafted_items
    has_wood_pick = "wooden_pickaxe" in crafted_items
    total_calls = len(verbs)
    mine_stone_calls = sum(1 for b in mined_blocks if b == "stone")
    is_mine_stone_dom = (total_calls > 0) and (mine_stone_calls / total_calls >= 0.5)

    rare_hits: Set[str] = _match_rare_tokens(active_blob)
    if obs_blob:
        rare_hits.update(_match_rare_tokens(obs_blob, only_mechs=_OBS_RARE_MECHS))

    if _SOCIAL_RECOVERY_RE.search(active_blob) or has_chat or (num_q > 0 and total_calls == 0):
        rare_hits.add("social_refusal_recovery")

    # Deterministic richness & diversity score (used to keep the richest <=3%/<=5% inside capped buckets)
    unique_verbs = set(verbs)
    unique_crafts = set(crafted_items)
    unique_mines = set(mined_blocks)
    non_basic_crafts = unique_crafts - {"stone_pickaxe", "wooden_pickaxe", "stick", "oak_planks", "birch_planks", "spruce_planks", "crafting_table"}
    non_stone_mines = unique_mines - {"stone", "cobblestone", "dirt"}

    richness = (
        25.0 * len(rare_hits)
        + 4.5 * len(unique_verbs)
        + 4.0 * len(non_basic_crafts)
        + 2.5 * len(non_stone_mines)
        + 1.5 * min(num_turns, 20)
        + (3.0 if num_meta > 0 else 0.0)
        + (3.0 if num_q > 0 else 0.0)
        + (2.5 if has_chat else 0.0)
        + (2.0 if has_ev else 0.0)
        - (6.0 if is_mine_stone_dom else 0.0)
    )

    feats = {
        "has_stone_pick": has_stone_pick,
        "has_wood_pick": has_wood_pick,
        "is_mine_stone_dom": is_mine_stone_dom,
        "rare_hits": rare_hits,
        "verbs": verbs,
        "crafted_items": crafted_items,
        "mined_blocks": mined_blocks,
        "num_turns": num_turns,
        "richness": round(richness, 3),
    }
    return True, None, feats


# ---------------------------------------------------------------------------
# Worker function for parallel Pass-1 chunk processing (O(1) RAM bounded)
# ---------------------------------------------------------------------------

def _process_chunk(
    args: Tuple[int, str, List[Tuple[int, bytes]]]
) -> List[Tuple[str, Any]]:
    """Process a bounded chunk of raw JSONL lines.

    Returns compact per-line outcome tuples:
      - ("reject", reason_bucket)
      - ("ok", (file_idx, offset, sha16, simhash64, flags, richness))
    """
    file_idx, file_tag, batch = args
    results: List[Tuple[str, Any]] = []

    for offset, raw_bytes in batch:
        if not raw_bytes.strip():
            continue
        try:
            raw = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        except Exception:
            results.append(("reject", "noise"))
            continue

        rec, is_dsl, norm_err = normalize_row(raw, file_tag)
        if norm_err is not None or rec is None:
            results.append(("reject", "noise"))
            continue

        text = rec["text"]

        # 1. Zero-leak gate: check full normalized text + meta + raw seed/actors
        leak_probe: Any = {"text": text, "meta": rec["meta"]}
        if "seed" in raw and raw["seed"] is not None:
            leak_probe["seed"] = raw["seed"]
        if "actors" in raw and raw["actors"]:
            leak_probe["actors"] = raw["actors"]
        if not find_leaks(leak_probe)["ok"]:
            results.append(("reject", "leak"))
            continue

        # 2. Strict DSL validation gate (for all DSL episodes)
        flags = FLAG_IS_DSL if is_dsl else 0
        richness = 10.0
        if is_dsl:
            ok_dsl, _dsl_err, feats = validate_dsl_and_extract_features(
                text, rec["assistant_spans"]
            )
            if not ok_dsl:
                results.append(("reject", "invalid_dsl"))
                continue
            if feats["has_stone_pick"]:
                flags |= FLAG_STONE_PICK
            if feats["has_wood_pick"]:
                flags |= FLAG_WOOD_PICK
            if feats["is_mine_stone_dom"]:
                flags |= FLAG_MINE_STONE_DOM
            if feats["rare_hits"]:
                flags |= FLAG_HAS_RARE
            richness = float(feats["richness"])
        else:
            # Check rare mechanics in verified MC 1.21.11 knowledge rows
            if _match_rare_tokens(text.lower()):
                flags |= FLAG_HAS_RARE

        # 3. Exact SHA-256 (128-bit prefix) + 64-bit 6-gram SimHash
        sha16 = hashlib.sha256(text.encode("utf-8")).digest()[:16]
        sh64 = compute_simhash64(text)

        results.append(("ok", (file_idx, offset, sha16, sh64, flags, richness)))

    return results


# ---------------------------------------------------------------------------
# Anti-Dominance Quota Solver
# ---------------------------------------------------------------------------

def select_with_anti_dominance_quotas(
    candidates: Sequence[Tuple[int, int, int, float]],
    *,
    max_stone_pick_rate: float = 0.03,
    max_mine_stone_dom_rate: float = 0.05,
    max_wood_pick_rate: float = 0.05,
) -> Tuple[List[Tuple[int, int]], int]:
    """Select exact subset of Pass-1 candidates honoring all 3 hard caps.

    Each candidate is `(file_idx, offset, flags, richness)`.
    - 100% of uncapped episodes (no SP/WP/MS flag) are ALWAYS retained (this keeps
      100% of clean rare-mechanic episodes outside the 3 capped early-game flags).
    - Capped episodes are ranked by richness (rare mechanics first, then verb/craft/mine
      diversity & multi-turn depth) and greedily admitted up to strict caps against
      BOTH total accepted episodes and accepted DSL episodes!
    """
    uncapped: List[Tuple[int, int, int, float]] = []
    capped: List[Tuple[int, int, int, float]] = []

    dom_mask = FLAG_STONE_PICK | FLAG_WOOD_PICK | FLAG_MINE_STONE_DOM
    for item in candidates:
        if item[2] & dom_mask:
            capped.append(item)
        else:
            uncapped.append(item)

    # Sort capped candidates deterministically by richness descending (rare mechanics first)
    capped.sort(key=lambda x: (-x[3], -(1 if (x[2] & FLAG_HAS_RARE) else 0), x[0], x[1]))

    n_uncapped_total = len(uncapped)
    n_uncapped_dsl = sum(1 for x in uncapped if x[2] & FLAG_IS_DSL)

    # Fixed-point upper bound on final denominator (use DSL count, which <= total count,
    # guaranteeing rates are strictly <= cap over BOTH total episodes AND DSL episodes!)
    def _solve_for_denom(est_denom: int) -> List[Tuple[int, int, int, float]]:
        lim_sp = int(math.floor(max_stone_pick_rate * est_denom))
        lim_ms = int(math.floor(max_mine_stone_dom_rate * est_denom))
        lim_wp = int(math.floor(max_wood_pick_rate * est_denom))
        c_sp = c_ms = c_wp = 0
        picked: List[Tuple[int, int, int, float]] = []
        for item in capped:
            fl = item[2]
            add_sp = 1 if (fl & FLAG_STONE_PICK) else 0
            add_ms = 1 if (fl & FLAG_MINE_STONE_DOM) else 0
            add_wp = 1 if (fl & FLAG_WOOD_PICK) else 0
            if (c_sp + add_sp <= lim_sp) and (c_ms + add_ms <= lim_ms) and (c_wp + add_wp <= lim_wp):
                picked.append(item)
                c_sp += add_sp
                c_ms += add_ms
                c_wp += add_wp
        return picked

    # Iterate fixed point on DSL denominator until convergence
    denom = n_uncapped_dsl
    selected_capped: List[Tuple[int, int, int, float]] = []
    for _ in range(8):
        selected_capped = _solve_for_denom(denom)
        new_denom = n_uncapped_dsl + sum(1 for x in selected_capped if x[2] & FLAG_IS_DSL)
        if new_denom == denom:
            break
        denom = new_denom

    # Final strict verification & trim safety net (guarantees <= cap even on edge cases)
    while selected_capped:
        final_total = n_uncapped_total + len(selected_capped)
        final_dsl = n_uncapped_dsl + sum(1 for x in selected_capped if x[2] & FLAG_IS_DSL)
        strict_denom = max(1, min(final_total, final_dsl))
        sp_n = sum(1 for x in selected_capped if x[2] & FLAG_STONE_PICK)
        ms_n = sum(1 for x in selected_capped if x[2] & FLAG_MINE_STONE_DOM)
        wp_n = sum(1 for x in selected_capped if x[2] & FLAG_WOOD_PICK)
        if (
            sp_n / strict_denom <= max_stone_pick_rate
            and ms_n / strict_denom <= max_mine_stone_dom_rate
            and wp_n / strict_denom <= max_wood_pick_rate
        ):
            break
        # Drop lowest-richness violating capped item
        for idx in range(len(selected_capped) - 1, -1, -1):
            fl = selected_capped[idx][2]
            if (
                (sp_n / strict_denom > max_stone_pick_rate and (fl & FLAG_STONE_PICK))
                or (ms_n / strict_denom > max_mine_stone_dom_rate and (fl & FLAG_MINE_STONE_DOM))
                or (wp_n / strict_denom > max_wood_pick_rate and (fl & FLAG_WOOD_PICK))
            ):
                selected_capped.pop(idx)
                break
        else:
            selected_capped.pop()

    rejected_dom = len(capped) - len(selected_capped)
    selected_offsets = [(x[0], x[1]) for x in uncapped] + [(x[0], x[1]) for x in selected_capped]
    # Sort by (file_idx, byte_offset) for fast sequential disk reads in Pass 2
    selected_offsets.sort()
    return selected_offsets, rejected_dom


# ---------------------------------------------------------------------------
# Helpers for file tagging & safe path filtering
# ---------------------------------------------------------------------------

def _file_tag_for_path(p: Path) -> str:
    stem = p.stem
    parent = p.parent.name
    if stem == "pro_human_m2x_episodes" and parent:
        return parent
    return stem


def _validate_input_paths(paths: Sequence[Path]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        low = str(p).lower().replace("\\", "/")
        if any(tok in low.split("/")[-1] for tok in FORBIDDEN_PATH_TOKENS):
            continue
        if not p.exists():
            raise FileNotFoundError(f"Input JSONL not found: {p}")
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# Main Two-Pass O(1)-RAM Streaming Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    input_paths: Sequence[Path],
    output_path: Path,
    manifest_path: Path,
    *,
    workers: int = 6,
    chunk_size: int = 512,
    simhash_max_hamming: int = 3,
    max_stone_pick_rate: float = 0.03,
    max_mine_stone_dom_rate: float = 0.05,
    max_wood_pick_rate: float = 0.05,
    max_lines_per_file: Optional[int] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sources = _validate_input_paths(input_paths)
    file_tags = [_file_tag_for_path(p) for p in sources]

    counters = {
        "total_scanned": 0,
        "rejected_leaks": 0,
        "rejected_invalid_dsl": 0,
        "rejected_exact_duplicates": 0,
        "rejected_simhash_duplicates": 0,
        "rejected_non_mc_or_noise": 0,
    }

    seen_sha16: Set[bytes] = set()
    simhash_index = SimHashLSHIndex(max_hamming=simhash_max_hamming)
    # Compact O(N_surviving) metadata list: (file_idx, byte_offset, flags, richness)
    candidates: List[Tuple[int, int, int, float]] = []

    def _consume_chunk_results(res_list: List[Tuple[str, Any]]) -> None:
        for status, payload in res_list:
            counters["total_scanned"] += 1
            if status == "reject":
                if payload == "leak":
                    counters["rejected_leaks"] += 1
                elif payload == "invalid_dsl":
                    counters["rejected_invalid_dsl"] += 1
                else:
                    counters["rejected_non_mc_or_noise"] += 1
                continue

            f_idx, off, sha16, sh64, flags, richness = payload
            if sha16 in seen_sha16:
                counters["rejected_exact_duplicates"] += 1
                continue
            seen_sha16.add(sha16)

            if simhash_index.check_and_add(sh64):
                counters["rejected_simhash_duplicates"] += 1
                continue

            candidates.append((f_idx, off, flags, richness))

    def _iter_chunks() -> Iterable[Tuple[int, str, List[Tuple[int, bytes]]]]:
        for f_idx, (src_path, f_tag) in enumerate(zip(sources, file_tags)):
            batch: List[Tuple[int, bytes]] = []
            read_n = 0
            with open(src_path, "rb") as fb:
                while True:
                    if max_lines_per_file is not None and read_n >= max_lines_per_file:
                        break
                    off = fb.tell()
                    line = fb.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    batch.append((off, line))
                    read_n += 1
                    if len(batch) >= chunk_size:
                        yield (f_idx, f_tag, batch)
                        batch = []
            if batch:
                yield (f_idx, f_tag, batch)

    # ---- PASS 1: Streaming Filter, Zero-Leak, DSL Validation & Dedup ----
    if not quiet:
        print(f"[Pass 1] Streaming {len(sources)} source files (workers={workers})...", flush=True)

    if workers <= 1:
        for chunk in _iter_chunks():
            _consume_chunk_results(_process_chunk(chunk))
    else:
        max_inflight = max(workers * 2, 8)
        pending: collections.deque[concurrent.futures.Future[List[Tuple[str, Any]]]] = collections.deque()
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for chunk in _iter_chunks():
                pending.append(ex.submit(_process_chunk, chunk))
                if len(pending) >= max_inflight:
                    _consume_chunk_results(pending.popleft().result())
                    if not quiet and counters["total_scanned"] % 50000 < chunk_size:
                        dt = time.time() - t0
                        print(
                            f"  scanned={counters['total_scanned']:,} kept_p1={len(candidates):,} "
                            f"leaks={counters['rejected_leaks']:,} bad_dsl={counters['rejected_invalid_dsl']:,} "
                            f"dups={counters['rejected_exact_duplicates'] + counters['rejected_simhash_duplicates']:,} "
                            f"({dt:.1f}s)",
                            flush=True,
                        )
            while pending:
                _consume_chunk_results(pending.popleft().result())

    # Free dedup memory before Pass 2
    seen_sha16.clear()
    del simhash_index

    # ---- Quota Selection ----
    selected_offsets, rejected_dom = select_with_anti_dominance_quotas(
        candidates,
        max_stone_pick_rate=max_stone_pick_rate,
        max_mine_stone_dom_rate=max_mine_stone_dom_rate,
        max_wood_pick_rate=max_wood_pick_rate,
    )
    del candidates

    if not quiet:
        print(
            f"[Pass 1 done in {time.time() - t0:.1f}s] scanned={counters['total_scanned']:,} "
            f"selected={len(selected_offsets):,} rejected_dom={rejected_dom:,}",
            flush=True,
        )

    # ---- PASS 2: O(1)-RAM Sequential Seek Write + Exact Manifest Audit ----
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    offsets_by_file: Dict[int, List[int]] = collections.defaultdict(list)
    for f_idx, off in selected_offsets:
        offsets_by_file[f_idx].append(off)

    kept_episodes = 0
    kept_dsl_episodes = 0
    kept_knowledge_rows = 0
    total_chars = 0
    total_sup_chars = 0
    raw_jsonl_bytes = 0

    stone_pick_count = 0
    wood_pick_count = 0
    mine_stone_dom_count = 0

    verb_counts: collections.Counter[str] = collections.Counter()
    craft_counts: collections.Counter[str] = collections.Counter()
    mine_counts: collections.Counter[str] = collections.Counter()
    rare_counts: collections.Counter[str] = collections.Counter()
    source_counts: collections.Counter[str] = collections.Counter()
    domain_counts: collections.Counter[str] = collections.Counter()
    post_write_leaks = 0

    with gzip.open(output_path, "wb", compresslevel=6) as gz_out:
        for f_idx, src_path in enumerate(sources):
            offs = offsets_by_file.get(f_idx)
            if not offs:
                continue
            f_tag = file_tags[f_idx]
            with open(src_path, "rb") as fb:
                for off in offs:
                    fb.seek(off)
                    raw_line = fb.readline()
                    raw = json.loads(raw_line.decode("utf-8", errors="replace"))
                    rec, is_dsl, norm_err = normalize_row(raw, f_tag)
                    if norm_err is not None or rec is None:
                        continue

                    text = rec["text"]
                    spans = rec["assistant_spans"]

                    if is_dsl:
                        ok_dsl, _, feats = validate_dsl_and_extract_features(text, spans)
                        if not ok_dsl:
                            continue
                        kept_dsl_episodes += 1
                        if feats["has_stone_pick"]:
                            stone_pick_count += 1
                        if feats["has_wood_pick"]:
                            wood_pick_count += 1
                        if feats["is_mine_stone_dom"]:
                            mine_stone_dom_count += 1
                        for v in feats["verbs"]:
                            verb_counts[v] += 1
                        for c in feats["crafted_items"]:
                            craft_counts[c] += 1
                        for m in feats["mined_blocks"]:
                            mine_counts[m] += 1
                        rare_hits = feats["rare_hits"]
                        for r in rare_hits:
                            rare_counts[r] += 1
                        domain = _infer_domain(raw, True, rare_hits, set(feats["verbs"]))
                    else:
                        kept_knowledge_rows += 1
                        rare_hits = _match_rare_tokens(text.lower())
                        for r in rare_hits:
                            rare_counts[r] += 1
                        domain = _infer_domain(raw, False, rare_hits, set())

                    rec["meta"]["domain"] = domain

                    # Domain strings are fixed constants verified zero-leak; also guard non-constant domains
                    if not find_leaks(rec["meta"])["ok"]:
                        post_write_leaks += 1
                        continue

                    out_bytes = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
                    gz_out.write(out_bytes)

                    kept_episodes += 1
                    raw_jsonl_bytes += len(out_bytes)
                    total_chars += len(text)
                    total_sup_chars += sum(e - s for s, e in spans)
                    source_counts[rec["meta"]["source"]] += 1
                    domain_counts[domain] += 1

    assert post_write_leaks == 0, f"CRITICAL: {post_write_leaks} leaks attempted write!"

    gzip_bytes = output_path.stat().st_size if output_path.exists() else 0
    gzip_size_mb = round(gzip_bytes / (1024 * 1024), 3)
    raw_size_mb = round(raw_jsonl_bytes / (1024 * 1024), 3)
    compression_ratio = round(raw_jsonl_bytes / max(1, gzip_bytes), 3)

    # M2X standard ~3.6 chars/token estimate (Tekken tokenizer on M2X DSL/FR/EN)
    est_tokens = int(round(total_chars / 3.6))
    est_supervised_tokens = int(round(total_sup_chars / 3.6))

    denom_all = max(1, kept_episodes)
    denom_dsl = max(1, kept_dsl_episodes)
    rejected_duplicates = (
        counters["rejected_exact_duplicates"] + counters["rejected_simhash_duplicates"]
    )

    manifest: Dict[str, Any] = {
        "output_path": str(output_path),
        "sources": [str(p) for p in sources],
        "elapsed_seconds": round(time.time() - t0, 2),
        "total_scanned": counters["total_scanned"],
        "kept_episodes": kept_episodes,
        "kept_dsl_episodes": kept_dsl_episodes,
        "kept_mc_knowledge_rows": kept_knowledge_rows,
        "rejected_leaks": counters["rejected_leaks"],
        "rejected_invalid_dsl": counters["rejected_invalid_dsl"],
        "rejected_duplicates": rejected_duplicates,
        "rejected_exact_duplicates": counters["rejected_exact_duplicates"],
        "rejected_simhash_duplicates": counters["rejected_simhash_duplicates"],
        "rejected_dominance_cap": rejected_dom,
        "rejected_non_mc_or_noise": counters["rejected_non_mc_or_noise"],
        "zero_leak_verified": True,
        "est_tokens": est_tokens,
        "est_supervised_tokens": est_supervised_tokens,
        "raw_jsonl_size_mb": raw_size_mb,
        "gzip_size_mb": gzip_size_mb,
        "gzip_compression_ratio": compression_ratio,
        "stone_pickaxe_craft_count": stone_pick_count,
        "stone_pickaxe_craft_rate": round(stone_pick_count / denom_all, 6),
        "stone_pickaxe_craft_rate_dsl": round(stone_pick_count / denom_dsl, 6),
        "wooden_pickaxe_craft_count": wood_pick_count,
        "wooden_pickaxe_craft_rate": round(wood_pick_count / denom_all, 6),
        "wooden_pickaxe_craft_rate_dsl": round(wood_pick_count / denom_dsl, 6),
        "mine_stone_dominated_count": mine_stone_dom_count,
        "mine_stone_dominated_rate": round(mine_stone_dom_count / denom_all, 6),
        "mine_stone_dominated_rate_dsl": round(mine_stone_dom_count / denom_dsl, 6),
        "unique_verbs": len(verb_counts),
        "unique_verbs_list": sorted(verb_counts.keys()),
        "unique_craft_items": len(craft_counts),
        "unique_mine_blocks": len(mine_counts),
        "top_15_crafts": [
            {"item": item, "count": cnt} for item, cnt in craft_counts.most_common(15)
        ],
        "top_15_mine_blocks": [
            {"block": blk, "count": cnt} for blk, cnt in mine_counts.most_common(15)
        ],
        "rare_mechanic_counts": {
            k: rare_counts.get(k, 0)
            for k in sorted(list(RARE_MECHANIC_TOKENS.keys()) + ["social_refusal_recovery"])
        },
        "source_breakdown": dict(source_counts.most_common()),
        "domain_breakdown": dict(domain_counts.most_common()),
    }

    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, ensure_ascii=False)

    if not quiet:
        print(
            f"[Done in {manifest['elapsed_seconds']}s] kept={kept_episodes:,} "
            f"(dsl={kept_dsl_episodes:,}, mc_know={kept_knowledge_rows:,}) | "
            f"est_tokens={est_tokens:,} | gzip={gzip_size_mb:.2f} MB (ratio={compression_ratio:.2f}x) | "
            f"stone_pick={100*manifest['stone_pickaxe_craft_rate']:.2f}% "
            f"wood_pick={100*manifest['wooden_pickaxe_craft_rate']:.2f}% "
            f"mine_stone_dom={100*manifest['mine_stone_dominated_rate']:.2f}% | "
            f"verbs={manifest['unique_verbs']} crafts={manifest['unique_craft_items']} mines={manifest['unique_mine_blocks']}",
            flush=True,
        )

    return manifest


# ---------------------------------------------------------------------------
# Built-in Self-Test Suite (`--self-test`)
# ---------------------------------------------------------------------------

def run_self_tests() -> None:
    """Verify every gate (schema normalization, zero-leak, DSL parse, fabricated <obs>,
    <say> after <act>, exact + SimHash dedup, anti-dominance quotas) in temp dir."""
    import tempfile

    good_ep_base = (
        "<world>\nexploration mine fer et diamant en galerie profonde\n</world>\n"
        "<obs>\n"
        "t 1d 10:00 day ; pos (0,12,0) plains sky ; light 12\n"
        "body hp 20/20 food 20/20 sat 5 armor 6 air ok ; held iron_pickaxe ; worn -/iron_chestplate/-/-\n"
        "inv iron_pickaxe 1, torch 16, cooked_beef 8, cobblestone 12, coal 10, iron_ingot 6 ; free 30/36\n"
        "blocks\n"
        "$b0 diamond_ore 3m E (3,12,0) x4\n"
        "$b1 redstone_ore 5m NE (4,12,-3) x3\n"
        "$b2 coal_ore 4m W (-4,12,0) x6\n"
        "$b3 iron_ore 6m S (0,12,6) x4\n"
        "entities\n"
        "chests\n"
        "</obs>\n"
        "<think> filon de diamant a portee, je securise d'abord avec une torche\n"
        "<act> place torch expect: ok in 10s\n"
        "<eot>\n"
        "<res> ok 0s | -torch 1\n"
        "<think> zone eclairee, je mine le diamant proprement avec ma pioche en fer\n"
        "<say> je recupere le diamant devant nous\n"
        "<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s\n"
        "<eot>\n"
        "<res> ok 6s | +diamond 3\n"
        "<think> je recupere aussi la redstone juste a cote pour les circuits\n"
        "<act> mine redstone_ore n=2 expect: have(redstone)>=+2 in 30s\n"
        "<eot>\n"
        "<res> ok 4s | +redstone 8\n"
        "<think> je rentre preparer une table d'enchantement au camp\n"
        "<act> craft diamond_pickaxe expect: have(diamond_pickaxe)>=+1 in 12s\n"
        "<eot>\n"
        "<res> ok 1s | +diamond_pickaxe 1, -diamond 3, -stick 2\n"
    )
    leak_name_ep = good_ep_base.replace("nous", "Balthazar")  # DiamondBench reserved name
    leak_tier_name_ep = good_ep_base.replace("nous", "Alphonse")  # Decontam-N Tier 2-5 name
    leak_seed_ep = good_ep_base.replace("exploration", "seed=890123 exploration")
    invalid_dsl_ep = good_ep_base.replace(
        "<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s",
        "<act> mine_block diamond_ore count=3 expect: ok in 35s",
    )
    say_after_act_ep = good_ep_base.replace(
        "<say> je recupere le diamant devant nous\n<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s",
        "<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s\n<say> je recupere le diamant",
    )
    fabricated_obs_ep = good_ep_base.replace(
        "<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s",
        "<obs>\nfake obs\n</obs>\n<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s",
    )
    injected_obs_in_think_ep = good_ep_base.replace(
        "<think> filon de diamant a portee, je securise d'abord avec une torche",
        "<think> <obs> fake state injected",
    )

    # Near-duplicate (first-word tweak -> different SHA-256, SimHash Hamming == 2 <= 3)
    near_dup_ep = good_ep_base.replace("exploration", "minage", 1)

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "test_in.jsonl"
        out = Path(td) / "out.jsonl.gz"
        man = Path(td) / "manifest.json"
        rows: List[Dict[str, Any]] = [
            {"text": good_ep_base, "source": "unit_good"},
            {"text": good_ep_base, "source": "unit_exact_dup"},
            {"text": near_dup_ep, "source": "unit_near_dup"},
            {"text": leak_name_ep, "source": "unit_leak1"},
            {"text": leak_tier_name_ep, "source": "unit_leak2"},
            {"text": leak_seed_ep, "source": "unit_leak3"},
            {"text": invalid_dsl_ep, "source": "unit_bad_dsl"},
            {"text": say_after_act_ep, "source": "unit_say_after_act"},
            {"text": fabricated_obs_ep, "source": "unit_fab_obs"},
            {"text": injected_obs_in_think_ep, "source": "unit_inj_think"},
            # Test messages schema normalization
            {
                "messages": [
                    {"role": "user", "content": "<obs>\nt 1d 09:00 day ; pos (12,65,12) forest sky ; light 15\nbody hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\ninv oak_planks 8 ; free 35/36\nblocks\nentities\nchests\n</obs>"},
                    {"role": "assistant", "content": "<think> je fabrique un coffre pour stocker le butin\n<act> craft chest expect: have(chest)>=+1 in 12s\n<eot>"},
                    {"role": "user", "content": "<res> ok 1s | +chest 1, -oak_planks 8"},
                ],
                "source": "unit_messages",
            },
            # Test prompt/completion schema normalization
            {
                "prompt": "<obs>\nt 1d 14:00 day ; pos (44,68,-22) taiga sky ; light 15\nbody hp 20/20 food 20/20 sat 5 armor 0 air ok ; held iron_ingot ; worn -/-/-/-\ninv iron_ingot 6, oak_planks 1 ; free 34/36\nblocks\nentities\nchests\n</obs>",
                "completion": "<think> besoin d'un bouclier contre les squelettes\n<act> craft shield expect: have(shield)>=+1 in 12s\n<eot>",
                "source": "unit_prompt_comp",
            },
        ]
        # Add 40 distinct uncapped episodes + 20 stone_pickaxe episodes to test <=3% cap
        items = [
            "torch", "chest", "furnace", "shield", "bucket", "shears", "iron_sword",
            "iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots", "compass",
            "clock", "fishing_rod", "bow", "arrow", "bread", "cake", "ladder", "oak_boat",
            "oak_door", "oak_stairs", "oak_fence", "glass_pane", "bookshelf", "enchanting_table",
            "anvil", "brewing_stand", "cauldron", "hopper", "piston", "observer", "repeater",
            "comparator", "rail", "minecart", "lantern", "campfire", "smoker", "blast_furnace",
        ]
        for idx, it in enumerate(items):
            ep = (
                f"<world>\natelier numero {idx} objectif {it} dans le biome numero {idx}\n</world>\n"
                f"<obs>\nt 1d 11:{idx%60:02d} day ; pos ({idx*13},70,{-idx*17}) plains sky ; light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv iron_ingot 16, oak_planks 32, stick 16, coal 8, cobblestone 16 ; free 31/36\n"
                f"blocks\nentities\nchests\n</obs>\n"
                f"<think> etape {idx} je prepare la recette exacte pour obtenir {it} maintenant\n"
                f"<act> craft {it} expect: have({it})>=+1 in 15s\n<eot>\n"
                f"<res> ok 1s | +{it} 1\n"
            )
            rows.append({"text": ep, "source": f"unit_clean_{idx}"})

        for idx in range(20):
            # Make idx==0 rich with diamond so it MUST be the 1 kept stone_pickaxe episode!
            extra = (
                "<act> mine diamond_ore n=3 expect: have(diamond)>=+3 in 35s\n<eot>\n<res> ok 6s | +diamond 3\n"
                if idx == 0
                else ""
            )
            ep = (
                f"<world>\ndepart pioche pierre numero {idx} secteur {idx*9}\n</world>\n"
                f"<obs>\nt 1d 08:{idx:02d} day ; pos ({idx*29},65,{idx*31}) forest sky ; light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv cobblestone 6, stick 4 ; free 34/36\nblocks\nentities\nchests\n</obs>\n"
                f"<think> craft pioche en pierre rapide numero {idx} sur ce secteur\n"
                f"<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>\n"
                f"<res> ok 1s | +stone_pickaxe 1\n"
                f"{extra}"
            )
            rows.append({"text": ep, "source": f"unit_sp_{idx}"})

        for idx in range(10):
            ep = (
                f"<world>\ncarriere de pierre numero {idx} secteur {idx*11}\n</world>\n"
                f"<obs>\nt 1d 07:{idx:02d} day ; pos ({idx*37},60,{-idx*23}) plains sky ; light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held stone_pickaxe ; worn -/-/-/-\n"
                f"inv stone_pickaxe 1 ; free 35/36\nblocks\nentities\nchests\n</obs>\n"
                f"<think> minage de pierre massif numero {idx} en galerie\n"
                f"<act> mine stone n=8 expect: have(cobblestone)>=+8 in 40s\n<eot>\n"
                f"<res> ok 8s | +cobblestone 8\n"
            )
            rows.append({"text": ep, "source": f"unit_ms_{idx}"})

        for idx in range(10):
            ep = (
                f"<world>\nbois initial pioche bois numero {idx} secteur {idx*13}\n</world>\n"
                f"<obs>\nt 1d 06:{idx:02d} day ; pos ({-idx*19},72,{idx*41}) taiga sky ; light 15\n"
                f"body hp 20/20 food 20/20 sat 5 armor 0 air ok ; held - ; worn -/-/-/-\n"
                f"inv oak_planks 5, stick 2 ; free 34/36\nblocks\nentities\nchests\n</obs>\n"
                f"<think> pioche bois numero {idx} pour demarrer la survie\n"
                f"<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>\n"
                f"<res> ok 1s | +wooden_pickaxe 1\n"
            )
            rows.append({"text": ep, "source": f"unit_wp_{idx}"})

        with open(inp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        m = run_pipeline(
            [inp], out, man, workers=1, quiet=True
        )
        assert m["rejected_leaks"] == 3, f"Expected 3 leaks, got {m['rejected_leaks']}"
        assert m["rejected_invalid_dsl"] == 4, f"Expected 4 invalid DSL, got {m['rejected_invalid_dsl']}"
        assert m["rejected_exact_duplicates"] == 1, f"Expected 1 exact dup, got {m['rejected_exact_duplicates']}"
        assert m["rejected_simhash_duplicates"] == 1, f"Expected 1 simhash dup, got {m['rejected_simhash_duplicates']}"
        assert m["stone_pickaxe_craft_rate"] <= 0.03, f"SP rate > 3%: {m['stone_pickaxe_craft_rate']}"
        assert m["wooden_pickaxe_craft_rate"] <= 0.05, f"WP rate > 5%: {m['wooden_pickaxe_craft_rate']}"
        assert m["mine_stone_dominated_rate"] <= 0.05, f"MS rate > 5%: {m['mine_stone_dominated_rate']}"
        assert m["stone_pickaxe_craft_count"] == 1, f"Expected 1 kept SP, got {m['stone_pickaxe_craft_count']}"
        assert m["rejected_dominance_cap"] >= 30, f"Expected >=30 dom cap rejects, got {m['rejected_dominance_cap']}"

        # Verify output gzipped JSONL schema & zero leaks & kept richest SP (with diamond)
        kept_sp_has_diamond = False
        with gzip.open(out, "rt", encoding="utf-8") as f:
            written = [json.loads(ln) for ln in f]
        assert len(written) == m["kept_episodes"]
        for rec in written:
            assert set(rec.keys()) == {"text", "assistant_spans", "meta"}
            assert "source" in rec["meta"] and "domain" in rec["meta"]
            assert len(rec["assistant_spans"]) >= 1
            assert find_leaks(rec)["ok"], f"Leak in output: {rec['meta']}"
            if "craft stone_pickaxe" in rec["text"] and "diamond_ore" in rec["text"]:
                kept_sp_has_diamond = True
        assert kept_sp_has_diamond, "Expected richest stone_pickaxe episode (with diamond) to be kept!"
    print("[SELF-TEST PASSED] All 9 gates & anti-dominance invariants verified!", flush=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stream & filter M2X curated/human Minecraft JSONLs into a clean, zero-leak, anti-dominance replay pack."
    )
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="Input JSONL paths (defaults to the 7 real curated/human train JSONLs under data/).",
    )
    ap.add_argument(
        "--output",
        default=str(ROOT / DEFAULT_OUTPUT_RELPATH),
        help="Output gzipped JSONL path (default: data/human_replay_clean.jsonl.gz).",
    )
    ap.add_argument(
        "--manifest",
        default=str(ROOT / DEFAULT_MANIFEST_RELPATH),
        help="Output manifest JSON path (default: data/human_replay_clean_manifest.json).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=max(1, min(6, (os.cpu_count() or 4))),
        help="Number of worker processes for Pass-1 parsing/decontam (default: min(6, cpu_count)).",
    )
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Lines per streaming worker chunk (default: 512).",
    )
    ap.add_argument(
        "--simhash-max-hamming",
        type=int,
        default=3,
        help="Max 64-bit 6-gram SimHash Hamming distance treated as near-duplicate (default: 3).",
    )
    ap.add_argument(
        "--max-stone-pick-rate",
        type=float,
        default=0.03,
        help="Hard max share of episodes containing craft stone_pickaxe (default: 0.03).",
    )
    ap.add_argument(
        "--max-mine-stone-dom-rate",
        type=float,
        default=0.05,
        help="Hard max share of episodes dominated by mine stone (default: 0.05).",
    )
    ap.add_argument(
        "--max-wood-pick-rate",
        type=float,
        default=0.05,
        help="Hard max share of episodes containing craft wooden_pickaxe (default: 0.05).",
    )
    ap.add_argument(
        "--max-lines-per-file",
        type=int,
        default=None,
        help="Optional per-file cap for fast smoke tests.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit tests and exit.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        run_self_tests()
        return 0

    if args.inputs:
        input_paths = [Path(p) for p in args.inputs]
    else:
        input_paths = [ROOT / rel for rel in DEFAULT_SOURCE_RELPATHS]

    run_pipeline(
        input_paths=input_paths,
        output_path=Path(args.output),
        manifest_path=Path(args.manifest),
        workers=args.workers,
        chunk_size=args.chunk_size,
        simhash_max_hamming=args.simhash_max_hamming,
        max_stone_pick_rate=args.max_stone_pick_rate,
        max_mine_stone_dom_rate=args.max_mine_stone_dom_rate,
        max_wood_pick_rate=args.max_wood_pick_rate,
        max_lines_per_file=args.max_lines_per_file,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
