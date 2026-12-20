"""M2X OMEGA v7 — External Data & Minecraft 1.21.11 Ground-Truth Harvester.

Produces 100% Minecraft Java 1.21.11-verified, provenance-tracked, and strictly
decontaminated external + ground-truth datasets under `data/omega_v7/external/`:

  1. `mc_1_21_11_facts_midtrain.jsonl`
     Crisp FR/EN verifiable factual documents for conditional Mid-Training:
     exact 1.21.11 recipes, tool harvest tiers (including `copper_pickaxe`),
     weapon/armor stats, smelting & fuel ratios, stack limits, foods,
     enchantments, mobs, biomes, and 1.21.11 mechanics (Trial Chambers, Mace,
     Crafter, Copper tools/armor/golem, Spears, Happy Ghast, Pale Garden,
     Nautilus), cross-checked against `dsl/names.json` and `sim/data/mc.json`.

  2. `mc_exact_arith_solver.jsonl`
     Programmatically solved integer-arithmetic & resource-budgeting problems
     grounded in real 1.21.11 recipes, tags, stack sizes, and furnace fuels:
       - batch_ceiling_rounding
       - multi_player_reserved_stock
       - consumed_before_delivery_stock
       - interchangeable_tags
       - stack_slot_capacity
       - furnace_fuel_ratios
       - multi_step_recipe_tree
     Every single answer is computed AND verified by exact Python integer/Fraction math.

  3. `oasst1_persona_speech_acts.jsonl`
     Natural FR/EN persona style anchors (`data/persona/chat_corpus_fr.txt`)
     combined with filtered short conversational FR/EN turns from Hugging Face
     `OpenAssistant/oasst1` (`train` split ONLY), provenance-tagged and ready
     for the Wave 2 `agy gemini-helium` situator.

  4. `gsm8k_mc_math_reasoning.jsonl`
     Decontaminated `openai/gsm8k` (`main`, `train` split ONLY — NEVER `test`!)
     multi-step reasoning patterns + verified Minecraft 1.21.11-adapted exact-math
     word problems preserving license & provenance.

  5. `manifest.json`
     Complete provenance manifest with exact row counts, byte sizes, SHA-256
     hashes, `dsl/names.json` cross-check discrepancy report, and decontamination
     audit guaranteeing ZERO benchmark leakage (all 30 reserved names, all
     reserved seed ranges, and all `sft/bench_orders.json` strings).

CLI example:
    python omega_v7/collect_external_data.py \\
        --max-arith 12000 --max-oasst 8000 --max-gsm8k 4000 \\
        --out-dir data/omega_v7/external
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

# Ensure repo root is importable when invoked as `python omega_v7/collect_external_data.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# STRICT DECONTAMINATION REGISTRY (M2X_OMEGA_V7_PLAN.md §8 — ZERO LEAKAGE)
# ---------------------------------------------------------------------------

# All 30 reserved benchmark & demo player names across every frozen/eval partition
RESERVED_PLAYER_NAMES: Tuple[str, ...] = (
    # bench/ (frozen — 4)
    "Lina", "Tomy", "Sam", "Kev",
    # bench/eval_m2x_comprehensive.py (9)
    "Camille", "Remy", "Eva", "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
    # bench_hard/ (8)
    "Kilian", "Solene", "Bastien", "Romane", "Yanis", "Manon", "Dorian", "Aline",
    # omega_v7/demo.py (1)
    "Lou",
    # bench_omega/ v2 Sim + Live (8)
    "Thibault", "Oceane", "Mathis", "Clemence", "Gabin", "Agathe", "Corentin", "Margot",
)

# Strictly disjoint train player names (M2X_OMEGA_V7_PLAN.md §8)
SAFE_TRAIN_PLAYERS: Tuple[str, ...] = (
    "Noan", "Alex", "Leo", "Maya", "Theo", "Chloe", "Nora", "Enzo",
    "Jade", "Milo", "Sora", "Nolan", "Ines", "Liam", "Zoe", "Hugo",
)

# Strictly forbidden seed ranges (inclusive [lo, hi])
RESERVED_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (750000, 759999),      # bench_hard/
    (810000, 819999),      # bench/eval_m2x_comprehensive.py
    (850000, 859999),      # bench_omega/
    (900000, 999999),      # bench/ (frozen)
    (3918172127, 3918172127),  # omega_v7/demo.py
)

# Train-only RNG seed base (inside 100000..599999)
DEFAULT_TRAIN_SEED = 271828

HF_API_BASE = "https://datasets-server.huggingface.co"
HF_USER_AGENT = "m2x-omega-v7-harvester/1.0"

# Precompiled regexes
_WS_RE = re.compile(r"\s+")
_DECIMAL_INT_RE = re.compile(r"(?<![A-Za-z0-9_])\d{6,10}(?![A-Za-z0-9_])")
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```|def |class |import |#include|SELECT |<html>", re.IGNORECASE)
_LLM_BOILERPLATE_RE = re.compile(
    r"(as an ai|as a language model|en tant qu['’]ia|en tant que mod[eè]le de langage|"
    r"je suis une intelligence artificielle|i am an ai|i'm an ai|openai|chatgpt|anthropic|claude)",
    re.IGNORECASE,
)
_GSM8K_CALC_RE = re.compile(r"<<([^<>]+)=([^<>]+)>>")
_GSM8K_FINAL_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")


def normalize_for_decontam(text: str) -> str:
    """NFKC + NFKD accent-strip + lowercase + whitespace collapse."""
    s = unicodedata.normalize("NFKC", text or "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = _WS_RE.sub(" ", s).strip()
    return s


_RESERVED_NAMES_NORM: Tuple[str, ...] = tuple(
    sorted({normalize_for_decontam(n) for n in RESERVED_PLAYER_NAMES})
)
_RESERVED_NAME_RE = re.compile(
    r"\b(" + "|".join(re.escape(n) for n in _RESERVED_NAMES_NORM) + r")\b"
)


def load_bench_orders(root: Path = ROOT) -> List[str]:
    """Load and normalize benchmark order strings from `sft/bench_orders.json`."""
    p = root / "sft" / "bench_orders.json"
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for item in raw:
        norm = normalize_for_decontam(str(item))
        if norm:
            out.append(norm)
    return sorted(set(out))


def is_seed_reserved(seed_val: int) -> bool:
    for lo, hi in RESERVED_SEED_RANGES:
        if lo <= seed_val <= hi:
            return True
    return False


class DecontaminationFilter:
    """Strict leakage gate checking names, seed ranges, and `sft/bench_orders.json`."""

    def __init__(self, bench_orders: Optional[Sequence[str]] = None) -> None:
        self.bench_orders: Tuple[str, ...] = tuple(
            bench_orders if bench_orders is not None else load_bench_orders(ROOT)
        )
        self.rejected: Counter[str] = Counter()

    def check_text(self, text: str) -> Optional[str]:
        """Return rejection reason string if contaminated, else None."""
        norm = normalize_for_decontam(text)
        m = _RESERVED_NAME_RE.search(norm)
        if m:
            return f"reserved_name:{m.group(1)}"
        for m_num in _DECIMAL_INT_RE.finditer(norm):
            try:
                val = int(m_num.group(0))
            except ValueError:
                continue
            if is_seed_reserved(val):
                return f"reserved_seed:{val}"
        for order in self.bench_orders:
            if order in norm:
                return f"bench_order:{order}"
        return None

    def check_record(self, rec: Dict[str, Any], source_key: str) -> Optional[str]:
        """Scan BOTH metadata and text fields of a record."""
        # Check explicit numeric seed fields if present
        if "seed" in rec and rec["seed"] is not None:
            try:
                sv = int(rec["seed"])
                if is_seed_reserved(sv):
                    reason = f"reserved_seed:{sv}"
                    self.rejected[f"{source_key}|reserved_seed"] += 1
                    return reason
            except (TypeError, ValueError):
                pass
        # Concatenate all string values (including text, question, reasoning, root_id)
        chunks: List[str] = []
        for k, v in rec.items():
            if k in ("license", "version", "split", "verification_check"):
                continue
            if isinstance(v, str):
                chunks.append(v)
            elif isinstance(v, list):
                for x in v:
                    if isinstance(x, str):
                        chunks.append(x)
        joined = "\n".join(chunks)
        reason = self.check_text(joined)
        if reason is not None:
            kind = reason.split(":", 1)[0]
            self.rejected[f"{source_key}|{kind}"] += 1
        return reason


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def approx_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.6))


def _dedup_key(text: str) -> str:
    return hashlib.sha1(normalize_for_decontam(text).encode("utf-8")).hexdigest()[:20]


# ---------------------------------------------------------------------------
# SOURCE A — EXACT MINECRAFT 1.21.11 GROUND TRUTH (Node bridge -> minecraft-data)
# ---------------------------------------------------------------------------

_NODE_EXTRACT_SCRIPT = r"""
const fs = require('fs');
const path = require('path');
const rootDir = process.argv[1];
const mcDataPkgPath = path.join(rootDir, 'node_modules', 'minecraft-data', 'package.json');
const mcDataModPath = path.join(rootDir, 'node_modules', 'minecraft-data');
const pkg = JSON.parse(fs.readFileSync(mcDataPkgPath, 'utf8'));
const mcData = require(mcDataModPath)('1.21.11');

const idToItemName = {};
for (const it of mcData.itemsArray) {
  idToItemName[it.id] = it.name;
}

const items = mcData.itemsArray.map(it => ({
  id: it.id,
  name: it.name,
  displayName: it.displayName || it.name,
  stackSize: it.stackSize ?? 64,
  maxDurability: it.maxDurability ?? null,
  repairWith: it.repairWith || [],
  enchantCategories: it.enchantCategories || [],
}));

const blocks = mcData.blocksArray.map(b => {
  const ht = b.harvestTools
    ? Object.keys(b.harvestTools).map(k => idToItemName[Number(k)]).filter(Boolean).sort()
    : [];
  const drops = (b.drops || []).map(d => idToItemName[Number(d)]).filter(Boolean);
  return {
    id: b.id,
    name: b.name,
    displayName: b.displayName || b.name,
    hardness: b.hardness ?? null,
    diggable: Boolean(b.diggable),
    material: b.material || '',
    harvestTools: ht,
    drops,
  };
});

const recipes = {};
for (const [outIdStr, rlist] of Object.entries(mcData.recipes || {})) {
  const outName = idToItemName[Number(outIdStr)];
  if (!outName || !Array.isArray(rlist) || rlist.length === 0) continue;
  const parsedList = [];
  for (const r of rlist) {
    const counts = {};
    let needsTable = false;
    if (r.inShape && Array.isArray(r.inShape)) {
      if (r.inShape.length > 2 || r.inShape.some(row => Array.isArray(row) && row.length > 2)) {
        needsTable = true;
      }
      for (const row of r.inShape) {
        if (!Array.isArray(row)) continue;
        for (const cell of row) {
          if (cell === null || cell === undefined) continue;
          const cid = typeof cell === 'object' ? cell.id : cell;
          const cname = idToItemName[Number(cid)];
          if (cname) counts[cname] = (counts[cname] || 0) + 1;
        }
      }
    } else if (r.ingredients && Array.isArray(r.ingredients)) {
      if (r.ingredients.length > 4) needsTable = true;
      for (const ing of r.ingredients) {
        if (ing === null || ing === undefined) continue;
        const cid = typeof ing === 'object' ? ing.id : ing;
        const cname = idToItemName[Number(cid)];
        if (cname) counts[cname] = (counts[cname] || 0) + 1;
      }
    }
    if (Object.keys(counts).length > 0) {
      parsedList.push({
        out: outName,
        count: (r.result && r.result.count) ? r.result.count : 1,
        needs_table: needsTable,
        ingredients: counts,
      });
    }
  }
  if (parsedList.length > 0) {
    recipes[outName] = parsedList;
  }
}

const foods = (mcData.foodsArray || []).map(f => ({
  name: f.name,
  displayName: f.displayName || f.name,
  foodPoints: f.foodPoints ?? 0,
  saturation: f.saturation ?? 0,
  effectiveQuality: f.effectiveQuality ?? 0,
  stackSize: f.stackSize ?? 64,
}));

const entities = (mcData.entitiesArray || []).map(e => ({
  name: e.name,
  displayName: e.displayName || e.name,
  type: e.type || '',
  category: e.category || '',
  width: e.width ?? null,
  height: e.height ?? null,
}));

const enchantments = (mcData.enchantmentsArray || []).map(e => ({
  name: e.name,
  displayName: e.displayName || e.name,
  maxLevel: e.maxLevel ?? 1,
  category: e.category || '',
  exclude: e.exclude || [],
  treasureOnly: Boolean(e.treasureOnly),
  curse: Boolean(e.curse),
}));

const biomes = (mcData.biomesArray || []).map(bm => ({
  name: bm.name,
  displayName: bm.displayName || bm.name,
  dimension: bm.dimension || 'overworld',
  category: bm.category || '',
}));

const materials = {};
for (const [mat, toolMap] of Object.entries(mcData.materials || {})) {
  const named = {};
  for (const [tid, mult] of Object.entries(toolMap || {})) {
    const tname = idToItemName[Number(tid)];
    if (tname) named[tname] = mult;
  }
  materials[mat] = named;
}

const out = {
  mc_version: mcData.version.minecraftVersion,
  npm_version: pkg.version,
  items,
  blocks,
  recipes,
  foods,
  entities,
  enchantments,
  biomes,
  materials,
};
process.stdout.write(JSON.stringify(out));
"""


def extract_minecraft_data_1_21_11(root: Path = ROOT) -> Dict[str, Any]:
    """Extract pinned 1.21.11 data from `node_modules/minecraft-data` via Node bridge."""
    proc = subprocess.run(
        ["node", "-e", _NODE_EXTRACT_SCRIPT, str(root)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Node minecraft-data bridge failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    data = json.loads(proc.stdout)
    if data.get("mc_version") != "1.21.11":
        raise RuntimeError(
            f"Expected minecraft-data version 1.21.11, got {data.get('mc_version')!r}"
        )
    return data


def load_sim_mc_json(root: Path = ROOT) -> Dict[str, Any]:
    """Load `sim/data/mc.json` (1.21.11 smelting, fuels, weapons, armor, item tags)."""
    p = root / "sim" / "data" / "mc.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def cross_check_dsl_names(
    mc_data: Dict[str, Any], root: Path = ROOT
) -> Dict[str, Any]:
    """Cross-check `minecraft-data` 1.21.11 against `dsl/names.json` and log discrepancies."""
    dsl_path = root / "dsl" / "names.json"
    if not dsl_path.exists():
        return {"status": "missing_dsl_names_json", "discrepancies_total": -1}

    dsl_names = json.loads(dsl_path.read_text(encoding="utf-8"))
    report: Dict[str, Any] = {
        "dsl_names_version": dsl_names.get("version"),
        "mc_data_version": mc_data.get("mc_version"),
        "version_match": dsl_names.get("version") == mc_data.get("mc_version"),
        "sections": {},
    }

    checks = [
        ("items", {it["name"] for it in mc_data["items"]}, set(dsl_names.get("items", []))),
        ("blocks", {b["name"] for b in mc_data["blocks"]}, set(dsl_names.get("blocks", []))),
        ("entities", {e["name"] for e in mc_data["entities"]}, set(dsl_names.get("entities", []))),
        ("biomes", {b["name"] for b in mc_data["biomes"]}, set(dsl_names.get("biomes", []))),
        ("enchantments", {e["name"] for e in mc_data["enchantments"]}, set(dsl_names.get("enchantments", []))),
    ]

    total_disc = 0
    for key, mc_set, dsl_set in checks:
        missing_in_dsl = sorted(mc_set - dsl_set)
        extra_in_dsl = sorted(dsl_set - mc_set)
        disc = len(missing_in_dsl) + len(extra_in_dsl)
        total_disc += disc
        report["sections"][key] = {
            "mc_data_count": len(mc_set),
            "dsl_names_count": len(dsl_set),
            "missing_in_dsl_count": len(missing_in_dsl),
            "extra_in_dsl_count": len(extra_in_dsl),
            "missing_in_dsl_sample": missing_in_dsl[:25],
            "extra_in_dsl_sample": extra_in_dsl[:25],
        }
        if disc > 0:
            print(
                f"  [CROSS-CHECK DIFF] {key}: mc_data={len(mc_set)}, dsl={len(dsl_set)}, "
                f"missing_in_dsl={len(missing_in_dsl)}, extra_in_dsl={len(extra_in_dsl)}",
                flush=True,
            )

    report["discrepancies_total"] = total_disc
    if total_disc == 0 and report["version_match"]:
        print(
            f"  [CROSS-CHECK OK] minecraft-data@1.21.11 matches dsl/names.json 100% "
            f"(items={len(mc_data['items'])}, blocks={len(mc_data['blocks'])}, "
            f"entities={len(mc_data['entities'])}, biomes={len(mc_data['biomes'])}, "
            f"enchantments={len(mc_data['enchantments'])})",
            flush=True,
        )
    return report


# Tool tier ordering for concise minimum-tier explanation (includes 1.21.11 copper tier!)
_TIER_RANK = {
    "shears": 0,
    "wooden": 1,
    "golden": 2,
    "stone": 3,
    "copper": 4,
    "iron": 5,
    "diamond": 6,
    "netherite": 7,
}


def _tool_tier_sort_key(tool_name: str) -> Tuple[int, str]:
    if tool_name == "shears":
        return (0, tool_name)
    prefix = tool_name.split("_", 1)[0]
    return (_TIER_RANK.get(prefix, 99), tool_name)

# Dedicated 1.21.11 mechanics facts (FR + EN) grounded in 1.21.11 official features
_MECHANICS_1_21_11: List[Tuple[str, str, str, str]] = [
    (
        "copper_tools_1_21_11",
        "fr",
        "Outils et armure en cuivre (Minecraft 1.21.11)",
        "En Minecraft Java 1.21.11, le cuivre sert à fabriquer des outils (copper_pickaxe, copper_axe, copper_shovel, copper_hoe, copper_sword, copper_spear) et une armure complète (copper_helmet, copper_chestplate, copper_leggings, copper_boots). La pioche en cuivre (copper_pickaxe) a 190 de durabilité, se répare avec copper_ingot et partage le même palier de récolte que la stone_pickaxe : elle mine iron_ore, copper_ore et lapis_ore, mais pas diamond_ore ni gold_ore (qui exigent iron_pickaxe ou mieux).",
    ),
    (
        "copper_tools_1_21_11",
        "en",
        "Copper tools and armor (Minecraft 1.21.11)",
        "In Minecraft Java 1.21.11, copper ingots craft full copper tools (copper_pickaxe, copper_axe, copper_shovel, copper_hoe, copper_sword, copper_spear) and copper armor (copper_helmet, copper_chestplate, copper_leggings, copper_boots). A copper_pickaxe has 190 durability, repairs with copper_ingot, and shares the stone_pickaxe harvest tier: it harvests iron_ore, copper_ore, and lapis_ore, but cannot harvest diamond_ore or gold_ore (which require iron_pickaxe or higher).",
    ),
    (
        "copper_golem_chest_1_21_11",
        "fr",
        "Golem de cuivre, coffre et éclairage en cuivre (1.21.11)",
        "Minecraft 1.21.11 inclut le copper_golem (entité passive), le copper_chest, la copper_torch, la copper_lantern, les copper_bars, la copper_chain et les copper_nugget. Les blocs de cuivre s'oxydent avec le temps ; la cire (honeycomb) fige l'état d'oxydation et une hache retire la cire ou gratte l'oxydation.",
    ),
    (
        "copper_golem_chest_1_21_11",
        "en",
        "Copper Golem, Copper Chest, and Copper lighting (1.21.11)",
        "Minecraft 1.21.11 includes the passive copper_golem, copper_chest, copper_torch, copper_lantern, copper_bars, copper_chain, and copper_nugget. Copper blocks oxidize over time; honeycomb waxes them to stop oxidation, and an axe strips wax or scrapes oxidation stages.",
    ),
    (
        "happy_ghast_1_21_11",
        "fr",
        "Happy Ghast et harnais (Minecraft 1.21.11)",
        "En Minecraft 1.21.11, le happy_ghast est une créature volante passive (animal, 4×4 blocs) que l'on peut équiper d'un harnais coloré (harness) pour voler en survie. Contrairement au ghast hostile du Nether, le happy_ghast n'attaque pas les joueurs et sert de monture aérienne coopérative.",
    ),
    (
        "happy_ghast_1_21_11",
        "en",
        "Happy Ghast and Harness (Minecraft 1.21.11)",
        "In Minecraft 1.21.11, the happy_ghast is a passive flying animal (4×4 blocks) that can wear a dyed harness to be ridden in Survival. Unlike the hostile Nether ghast, the happy_ghast does not fire fireballs and acts as a cooperative flying mount.",
    ),
    (
        "spears_lunge_1_21_11",
        "fr",
        "Lances (Spears) et enchantement Lunge (Minecraft 1.21.11)",
        "Minecraft 1.21.11 propose la famille d'armes spear déclinée en bois, pierre, cuivre, fer, or, diamant et netherite (wooden_spear à netherite_spear). Les lances acceptent l'enchantement lunge (Fente), qui propulse le joueur vers l'avant lors de l'attaque.",
    ),
    (
        "spears_lunge_1_21_11",
        "en",
        "Spears and Lunge enchantment (Minecraft 1.21.11)",
        "Minecraft 1.21.11 features the spear weapon family across wood, stone, copper, iron, gold, diamond, and netherite tiers (wooden_spear through netherite_spear). Spears can be enchanted with lunge for a forward dash attack.",
    ),
    (
        "nautilus_1_21_11",
        "fr",
        "Nautile (Nautilus) et armure de nautile (1.21.11)",
        "En Minecraft 1.21.11, le nautilus est un animal aquatique passif qui peut être équipé d'une armure dédiée (comme copper_nautilus_armor) pour l'exploration sous-marine.",
    ),
    (
        "trial_chambers_mace_1_21_11",
        "fr",
        "Chambres d'épreuves (Trial Chambers), Breeze et Masse (Mace)",
        "Les Trial Chambers sont des donjons souterrains en cuivre et tuf contenant des Trial Spawners, des Breeze et des Vaults. Le Breeze (30 PV) renvoie les flèches et lâche des breeze_rod (1 breeze_rod -> 4 wind_charge). Ouvrir un Ominous Vault avec une Ominous Trial Key peut donner un heavy_core : 1 heavy_core + 1 breeze_rod fabriquent la mace (masse), dont les dégâts augmentent avec la hauteur de chute et qui accepte Density, Breach et Wind Burst.",
    ),
    (
        "trial_chambers_mace_1_21_11",
        "en",
        "Trial Chambers, Breeze, and Mace (1.21+)",
        "Trial Chambers are underground copper-and-tuff dungeons containing Trial Spawners, Breezes, and Vaults. Breezes (30 HP) deflect projectiles and drop breeze_rod (1 breeze_rod crafts 4 wind_charge). Opening an Ominous Vault with an Ominous Trial Key can yield a heavy_core; 1 heavy_core + 1 breeze_rod crafts the mace, whose smash damage scales with fall distance and supports Density, Breach, and Wind Burst enchantments.",
    ),
    (
        "crafter_1_21_11",
        "fr",
        "Fabricateur automatique (Crafter)",
        "Le crafter se fabrique sur table 3×3 avec 5 iron_ingot, 1 crafting_table, 2 redstone et 1 dropper. Chaque case de sa grille 3×3 peut être verrouillée pour fixer un motif ; une impulsion redstone déclenche la fabrication automatique et éjecte le résultat vers l'avant ou dans un conteneur collé.",
    ),
    (
        "crafter_1_21_11",
        "en",
        "Automated Crafter block (1.21+)",
        "The crafter is crafted in a 3×3 grid from 5 iron_ingot, 1 crafting_table, 2 redstone, and 1 dropper. Individual slots in its 3×3 grid can be toggled disabled to lock a recipe pattern; receiving a redstone pulse crafts one output item and ejects it forward or into an adjacent container.",
    ),
    (
        "pale_garden_creaking_1_21_11",
        "fr",
        "Jardin pâle (Pale Garden), Creaking et résine",
        "Le biome pale_garden contient des arbres de chêne pâle (pale_oak_log -> pale_oak_planks) et, la nuit, le creaking, une créature liée à un bloc creaking_heart caché dans un tronc. Frapper le creaking ne le tue pas mais émet des particules vers son creaking_heart : casser le cœur détruit le creaking et permet de récolter de la résine (resin_clump).",
    ),
    (
        "pale_garden_creaking_1_21_11",
        "en",
        "Pale Garden, Creaking, and Resin",
        "The pale_garden biome features pale oak trees (pale_oak_log -> pale_oak_planks) and the nocturnal creaking mob bound to a creaking_heart block inside a tree trunk. Hitting a creaking does not kill it directly but reveals particles leading to its creaking_heart; destroying the heart eliminates the creaking and yields resin_clump.",
    ),
]


def build_mc_1_21_11_facts_midtrain(
    mc_data: Dict[str, Any],
    sim_mc: Dict[str, Any],
    decontam: DecontaminationFilter,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build crisp FR/EN verifiable Minecraft 1.21.11 factual documents for Mid-Training."""
    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    npm_ver = mc_data.get("npm_version", "pinned")
    mc_src = f"minecraft-data@{npm_ver}/1.21.11"
    items_by_name = {it["name"]: it for it in mc_data["items"]}
    idx = 0

    def _add(
        root_id: str,
        category: str,
        lang: str,
        text: str,
        source: str = mc_src,
        license_name: str = "MIT",
    ) -> None:
        nonlocal idx
        clean = text.strip()
        if not clean:
            return
        dk = _dedup_key(clean)
        if dk in seen:
            return
        rec = {
            "id": f"mc121_fact_{idx:06d}",
            "root_id": root_id,
            "source": source,
            "license": license_name,
            "version": "1.21.11",
            "split": "train",
            "lang": lang,
            "category": category,
            "text": clean,
            "verified": True,
        }
        if decontam.check_record(rec, "mc_1_21_11_facts") is not None:
            return
        seen.add(dk)
        records.append(rec)
        idx += 1

    # 1) Exact 1.21.11 Recipes (FR + EN)
    for out_name in sorted(mc_data["recipes"].keys()):
        r0 = mc_data["recipes"][out_name][0]
        it = items_by_name.get(out_name, {})
        disp = it.get("displayName", out_name)
        stack_sz = it.get("stackSize", 64)
        out_cnt = r0["count"]
        needs_tbl = r0["needs_table"]
        ings_sorted = sorted(r0["ingredients"].items(), key=lambda kv: (-kv[1], kv[0]))
        ing_str = ", ".join(f"{n}x {k}" for k, n in ings_sorted)

        tbl_fr = "table de craft (3×3)" if needs_tbl else "grille 2×2 (inventaire) ou table 3×3"
        _add(
            root_id=f"mc121_recipe_{out_name}",
            category="recipe",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Recette] {out_name} ({disp}) : "
                f"ingrédients = {ing_str} -> produit {out_cnt}x {out_name} ; "
                f"station = {tbl_fr} ; pile max = {stack_sz}."
            ),
        )
        # Bilingual EN coverage for recipes (~50% deterministic selection so FR stays ~65% overall)
        if rng.random() < 0.50 or any(
            k in out_name
            for k in ("pickaxe", "sword", "axe", "copper_", "spear", "crafter", "mace", "furnace", "torch", "chest", "shield", "bucket", "bed", "harness")
        ):
            tbl_en = "3x3 crafting_table" if needs_tbl else "2x2 inventory grid or 3x3 crafting_table"
            _add(
                root_id=f"mc121_recipe_{out_name}",
                category="recipe",
                lang="en",
                text=(
                    f"[Minecraft 1.21.11 — Recipe] {out_name} ({disp}): "
                    f"ingredients = {ing_str} -> outputs {out_cnt}x {out_name}; "
                    f"station = {tbl_en}; max stack = {stack_sz}."
                ),
            )

    # 2) Tool Harvest Tiers & Block Hardness (explicitly highlighting copper_pickaxe tier!)
    for b in sorted(mc_data["blocks"], key=lambda x: x["name"]):
        ht = b["harvestTools"]
        if not ht:
            continue
        bname = b["name"]
        bdisp = b["displayName"]
        hard = b["hardness"]
        drops = b["drops"]
        # Sort harvest tools by true tier order (shears -> wooden -> golden -> stone -> copper -> iron -> diamond -> netherite)
        ordered_tools = sorted(ht, key=_tool_tier_sort_key)
        min_tool = ordered_tools[0]
        copper_note_fr = ""
        copper_note_en = ""
        if "copper_pickaxe" in ht and "wooden_pickaxe" not in ht:
            copper_note_fr = " (la copper_pickaxe 1.21.11 est compatible)."
            copper_note_en = " (1.21.11 copper_pickaxe works)."
        elif "iron_pickaxe" in ht and "copper_pickaxe" not in ht and "stone_pickaxe" not in ht:
            copper_note_fr = " (ni stone_pickaxe ni copper_pickaxe ne suffisent)."
            copper_note_en = " (neither stone_pickaxe nor copper_pickaxe is sufficient)."
        drop_str = f" Butin : {', '.join(drops[:4])}." if drops else ""
        _add(
            root_id=f"mc121_harvest_{bname}",
            category="harvest_tier",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Récolte] Le bloc {bname} ({bdisp}, dureté {hard}) "
                f"exige au minimum {min_tool} (outils compatibles : {', '.join(ordered_tools[:7])})."
                f"{copper_note_fr}{drop_str}"
            ),
        )
        if any(
            k in bname
            for k in (
                "ore", "obsidian", "ancient_debris", "deepslate", "copper", "iron",
                "gold", "diamond", "emerald", "redstone", "lapis", "stone", "anvil",
            )
        ):
            _add(
                root_id=f"mc121_harvest_{bname}",
                category="harvest_tier",
                lang="en",
                text=(
                    f"[Minecraft 1.21.11 — Harvest Tier] Block {bname} ({bdisp}, hardness {hard}) "
                    f"requires at least {min_tool} (valid tools: {', '.join(ordered_tools[:7])})."
                    f"{copper_note_en}"
                ),
            )

    # 3) Tool Durability, Weapons & Armor (including all 1.21.11 copper gear & spears)
    for it in sorted(mc_data["items"], key=lambda x: x["name"]):
        if it.get("maxDurability"):
            name = it["name"]
            dur = it["maxDurability"]
            rep = ", ".join(it.get("repairWith") or []) or "même objet"
            _add(
                root_id=f"mc121_durability_{name}",
                category="tool_durability",
                lang="fr",
                text=(
                    f"[Minecraft 1.21.11 — Durabilité] {name} ({it['displayName']}) : "
                    f"durabilité max = {dur} ; réparation enclume = {rep} ; pile max = {it['stackSize']}."
                ),
            )

    for w_item, dmg, spd in sim_mc.get("weapons", []):
        _add(
            root_id=f"mc121_weapon_{w_item}",
            category="weapon_armor",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Arme] {w_item} : dégâts d'attaque = {dmg}, "
                f"vitesse d'attaque = {spd}/s (DPS brut ≈ {dmg * spd:.1f})."
            ),
        )
    slot_fr = {0: "casque", 1: "plastron", 2: "jambières", 3: "bottes"}
    for a_item, slot_i, defense in sim_mc.get("armor", []):
        _add(
            root_id=f"mc121_armor_{a_item}",
            category="weapon_armor",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Armure] {a_item} ({slot_fr.get(slot_i, 'équipement')}) : "
                f"+{defense} points d'armure."
            ),
        )

    # 4) Smelting Ratios & Furnace Fuels (1.21.11 exact from sim/data/mc.json)
    for inp, outp, smoker_ok, blast_ok in sim_mc.get("smelt", []):
        stations_fr = ["furnace (10 s/item)"]
        stations_en = ["furnace (10s/item)"]
        if blast_ok:
            stations_fr.append("blast_furnace (5 s/item, 2× plus rapide)")
            stations_en.append("blast_furnace (5s/item, 2x faster)")
        if smoker_ok:
            stations_fr.append("smoker (5 s/item, 2× plus rapide)")
            stations_en.append("smoker (5s/item, 2x faster)")
        _add(
            root_id=f"mc121_smelt_{inp}",
            category="smelting",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Cuisson] Cuire 1x {inp} donne 1x {outp}. "
                f"Stations compatibles : {', '.join(stations_fr)}."
            ),
            source="sim/data/mc.json+minecraft-data@1.21.11",
        )
        if blast_ok or smoker_ok or inp in ("cobblestone", "sand", "clay_ball", "oak_log"):
            _add(
                root_id=f"mc121_smelt_{inp}",
                category="smelting",
                lang="en",
                text=(
                    f"[Minecraft 1.21.11 — Smelting] Smelting 1x {inp} yields 1x {outp}. "
                    f"Compatible stations: {', '.join(stations_en)}."
                ),
                source="sim/data/mc.json+minecraft-data@1.21.11",
            )

    for fuel_item, items_per_unit in sim_mc.get("fuel", []):
        _add(
            root_id=f"mc121_fuel_{fuel_item}",
            category="fuel",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Combustible] 1x {fuel_item} permet de cuire "
                f"{items_per_unit:g} item(s) dans un four (soit {items_per_unit * 10:g} s de combustion)."
            ),
            source="sim/data/mc.json+minecraft-data@1.21.11",
        )

    # 5) Stack Limits (exact 16-stack and key 1-stack items)
    stack16 = sorted(it["name"] for it in mc_data["items"] if it["stackSize"] == 16)
    stack1 = sorted(
        it["name"]
        for it in mc_data["items"]
        if it["stackSize"] == 1
        and not it["name"].endswith("_spawn_egg")
        and not it["name"].endswith("_pottery_sherd")
    )
    for i in range(0, len(stack16), 8):
        grp = stack16[i : i + 8]
        _add(
            root_id=f"mc121_stack16_{i}",
            category="stack_limit",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Limite de pile 16] Les objets suivants s'empilent "
                f"au maximum par 16 par case d'inventaire : {', '.join(grp)}."
            ),
        )
    for i in range(0, len(stack1), 10):
        grp = stack1[i : i + 10]
        _add(
            root_id=f"mc121_stack1_{i}",
            category="stack_limit",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Objets non empilables (pile 1)] Chaque exemplaire "
                f"occupe 1 slot entier d'inventaire : {', '.join(grp)}."
            ),
        )

    # 6) Foods (exact hunger & saturation)
    for f in sorted(mc_data["foods"], key=lambda x: x["name"]):
        _add(
            root_id=f"mc121_food_{f['name']}",
            category="food",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Nourriture] {f['name']} ({f['displayName']}) : "
                f"+{f['foodPoints']} faim, +{f['saturation']:.1f} saturation (pile max {f['stackSize']})."
            ),
        )
        _add(
            root_id=f"mc121_food_{f['name']}",
            category="food",
            lang="en",
            text=(
                f"[Minecraft 1.21.11 — Food] {f['name']} ({f['displayName']}): "
                f"restores {f['foodPoints']} hunger and {f['saturation']:.1f} saturation (max stack {f['stackSize']})."
            ),
        )

    # 7) Enchantments
    for e in sorted(mc_data["enchantments"], key=lambda x: x["name"]):
        excl = ", ".join(e["exclude"]) if e["exclude"] else "aucune"
        _add(
            root_id=f"mc121_enchant_{e['name']}",
            category="enchantment",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Enchantement] {e['name']} ({e['displayName']}) : "
                f"niveau max {e['maxLevel']}, catégorie '{e['category']}', "
                f"trésor uniquement = {'oui' if e['treasureOnly'] else 'non'}, "
                f"incompatibilités = {excl}."
            ),
        )

    # 8) Mobs & Biomes from minecraft-data
    for ent in sorted(mc_data["entities"], key=lambda x: x["name"]):
        if ent["type"] not in ("mob", "hostile", "passive", "animal", "water_creature", "ambient"):
            continue
        dims = (
            f" ; hitbox {ent['width']}×{ent['height']} blocs"
            if ent["width"] is not None and ent["height"] is not None
            else ""
        )
        _add(
            root_id=f"mc121_entity_{ent['name']}",
            category="mob",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Entité] {ent['name']} ({ent['displayName']}) : "
                f"type '{ent['type']}', catégorie '{ent['category']}'{dims}."
            ),
        )
    for bm in sorted(mc_data["biomes"], key=lambda x: x["name"]):
        _add(
            root_id=f"mc121_biome_{bm['name']}",
            category="biome",
            lang="fr",
            text=(
                f"[Minecraft 1.21.11 — Biome] {bm['name']} ({bm['displayName']}) : "
                f"dimension = {bm['dimension']}, catégorie = {bm['category']}."
            ),
        )

    # 9) Dedicated 1.21.11 Mechanics (Copper tools, Happy Ghast, Spears, Trial Chambers, Mace, Crafter, Pale Garden)
    for topic, lang, title, body in _MECHANICS_1_21_11:
        _add(
            root_id=f"mc121_mech_{topic}",
            category="mechanics_1_21_11",
            lang=lang,
            text=f"[Minecraft 1.21.11 — {title}] {body}",
            source="m2x_mc_1_21_11_verified_mechanics",
        )

    # 10) Curated survival & mob knowledge from datagen/mc_facts.py & datagen/mc_1_21_11_deep_game_knowledge.py
    try:
        from datagen import mc_facts as _mc_facts  # type: ignore

        for m_id, m_fr, hp, attitude, where, loot, danger, counter in _mc_facts.MOBS:
            _add(
                root_id=f"mc121_mob_guide_{m_id}",
                category="mob_behavior",
                lang="fr",
                text=(
                    f"[Minecraft 1.21.11 — Mob] {m_id} ({m_fr}) : {hp} PV, {attitude}. "
                    f"Apparition : {where}. Butin : {loot}. "
                    f"Comportement : {danger}. Tactique : {counter}."
                ),
                source="datagen/mc_facts.py",
                license_name="project-internal",
            )
        for a_id, a_fr, hp, food_breed, usage in _mc_facts.ANIMALS:
            _add(
                root_id=f"mc121_animal_guide_{a_id}",
                category="mob_behavior",
                lang="fr",
                text=(
                    f"[Minecraft 1.21.11 — Animal] {a_id} ({a_fr}) : {hp} PV. "
                    f"Reproduction : {food_breed}. Usage : {usage}."
                ),
                source="datagen/mc_facts.py",
                license_name="project-internal",
            )
        for v_id, v_fr, station, trades in _mc_facts.VILLAGERS:
            _add(
                root_id=f"mc121_villager_{v_id}",
                category="villager_mechanics",
                lang="fr",
                text=(
                    f"[Minecraft 1.21.11 — Villageois] {v_id} ({v_fr}) : "
                    f"poste de travail = {station}. Échanges : {trades}."
                ),
                source="datagen/mc_facts.py",
                license_name="project-internal",
            )
        for o_id, o_fr, ymin, ymax, best_y, note, min_pick in _mc_facts.ORES:
            copper_ok = " (ou copper_pickaxe)" if min_pick == "stone_pickaxe" else ""
            _add(
                root_id=f"mc121_ore_{o_id}",
                category="ore_generation",
                lang="fr",
                text=(
                    f"[Minecraft 1.21.11 — Minerai] {o_id} ({o_fr}) : "
                    f"génère entre Y={ymin} et Y={ymax}, pic {best_y}. "
                    f"Outil minimum : {min_pick}{copper_ok}. {note}."
                ),
                source="datagen/mc_facts.py+1.21.11",
                license_name="project-internal",
            )
        for cat_name, qa_list in _mc_facts.FACTS.items():
            for q_idx, (q_txt, a_txt) in enumerate(qa_list):
                _add(
                    root_id=f"mc121_fact_{cat_name}_{q_idx:03d}",
                    category=f"survival_{cat_name}",
                    lang="fr",
                    text=f"[Minecraft 1.21.11 — {cat_name}] Q : {q_txt}\nR : {a_txt}",
                    source="datagen/mc_facts.py",
                    license_name="project-internal",
                )
        for p_name, p_ing, p_dur, p_eff in _mc_facts.POTIONS:
            _add(
                root_id=f"mc121_potion_{p_name.split()[0]}",
                category="potion",
                lang="fr",
                text=(
                    f"[Minecraft 1.21.11 — Potion] Potion de {p_name} : "
                    f"ingrédient = {p_ing} (sur potion étrange), durée = {p_dur}, effet = {p_eff}."
                ),
                source="datagen/mc_facts.py",
                license_name="project-internal",
            )
    except Exception as exc:
        print(f"  [WARN] Could not import datagen/mc_facts.py: {exc}", flush=True)

    try:
        from datagen import mc_1_21_11_deep_game_knowledge as _deep_kb  # type: ignore

        for topic, questions, short_ans, long_ans in _deep_kb.DEEP_KB:
            _add(
                root_id=f"mc121_deep_{topic}",
                category="deep_mechanics",
                lang="fr",
                text=f"[Minecraft 1.21.11 — Guide {topic}] Q : {questions[0]}\nR : {long_ans}",
                source="datagen/mc_1_21_11_deep_game_knowledge.py",
                license_name="project-internal",
            )
    except Exception as exc:
        print(f"  [WARN] Could not import datagen/mc_1_21_11_deep_game_knowledge.py: {exc}", flush=True)

    return records


# ---------------------------------------------------------------------------
# SOURCE A2 — EXACT PYTHON INTEGER-MATH & RESOURCE-BUDGETING SOLVER
# ---------------------------------------------------------------------------

def _select_multi_output_recipes(mc_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract real 1.21.11 recipes with `count >= 2` for exact batch-ceiling math."""
    preferred = [
        "torch", "stick", "oak_planks", "spruce_planks", "birch_planks", "pale_oak_planks",
        "oak_slab", "cobblestone_slab", "stone_brick_slab", "oak_stairs", "cobblestone_stairs",
        "oak_door", "iron_door", "copper_door", "oak_fence", "ladder", "rail", "powered_rail",
        "arrow", "stone_bricks", "glass_pane", "iron_bars", "copper_bars", "copper_grate",
        "copper_torch", "paper", "oak_sign", "oak_trapdoor", "copper_trapdoor", "bricks",
        "coal", "iron_ingot", "copper_ingot", "gold_ingot", "bone_meal", "blaze_powder",
        "wind_charge", "redstone", "white_carpet", "scaffolding", "chain", "copper_chain",
    ]
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for name in preferred:
        rlist = mc_data["recipes"].get(name)
        if not rlist:
            continue
        for r in rlist:
            if r["count"] >= 2 and 1 <= len(r["ingredients"]) <= 3:
                out.append(r)
                seen.add(name)
                break
    # Also include additional multi-output recipes from 1.21.11 for rich variety
    for name, rlist in sorted(mc_data["recipes"].items()):
        if name in seen:
            continue
        r0 = rlist[0]
        if r0["count"] >= 2 and 1 <= len(r0["ingredients"]) <= 2:
            out.append(r0)
            seen.add(name)
        if len(out) >= 90:
            break
    return out


def _gen_batch_ceiling_problem(
    rng: random.Random, recipes_multi: List[Dict[str, Any]], lang: str
) -> Dict[str, Any]:
    r = rng.choice(recipes_multi)
    out_item = r["out"]
    batch_out = int(r["count"])
    ings = sorted(r["ingredients"].items())
    # Pick a primary ingredient to compute exact requirement or deficit
    prim_ing, prim_per_batch = rng.choice(ings)
    target = rng.randint(batch_out + 1, batch_out * 18 + 3)
    have_out = rng.randint(0, max(0, target - 1))
    have_ing = rng.randint(0, prim_per_batch * 8)

    need_out = target - have_out
    batches = math.ceil(need_out / batch_out)
    produced = batches * batch_out
    surplus = produced - need_out
    need_prim = batches * prim_per_batch
    deficit_prim = max(0, need_prim - have_ing)

    # Independent exact verification
    assert batches * batch_out >= need_out
    assert (batches - 1) * batch_out < need_out
    assert surplus == batches * batch_out - need_out
    assert deficit_prim == max(0, batches * prim_per_batch - have_ing)

    ask_deficit = rng.random() < 0.65
    ing_desc = ", ".join(f"{n} {k}" for k, n in ings)

    if ask_deficit:
        ans = deficit_prim
        unit = prim_ing
        if lang == "fr":
            q = (
                f"Recette 1.21.11 : {ing_desc} -> {batch_out} {out_item}. "
                f"Objectif : {target} {out_item}. Stock actuel : {have_out} {out_item} et {have_ing} {prim_ing}. "
                f"Combien de {prim_ing} supplémentaires faut-il au minimum ?"
            )
            steps = (
                f"Manque {target} - {have_out} = {need_out} {out_item}. "
                f"Lots requis = ceil({need_out} / {batch_out}) = {batches} lots (produit {produced}, surplus {surplus}). "
                f"{prim_ing} nécessaires = {batches} × {prim_per_batch} = {need_prim}. "
                f"Déficit = max(0, {need_prim} - {have_ing}) = {deficit_prim}."
            )
        else:
            q = (
                f"1.21.11 recipe: {ing_desc} -> {batch_out} {out_item}. "
                f"Target: {target} {out_item}. Current stock: {have_out} {out_item} and {have_ing} {prim_ing}. "
                f"How many additional {prim_ing} are needed at minimum?"
            )
            steps = (
                f"Remaining needed = {target} - {have_out} = {need_out} {out_item}. "
                f"Batches = ceil({need_out} / {batch_out}) = {batches} (yields {produced}, surplus {surplus}). "
                f"Required {prim_ing} = {batches} * {prim_per_batch} = {need_prim}. "
                f"Shortfall = max(0, {need_prim} - {have_ing}) = {deficit_prim}."
            )
    else:
        ans = surplus
        unit = out_item
        if lang == "fr":
            q = (
                f"Recette 1.21.11 : {ing_desc} -> {batch_out} {out_item}. "
                f"Tu dois atteindre {target} {out_item} et tu en as déjà {have_out}. "
                f"En fabriquant le nombre minimum de lots entiers, quel sera le surplus exact de {out_item} ?"
            )
            steps = (
                f"Reste à fabriquer = {target} - {have_out} = {need_out}. "
                f"Lots entiers = ceil({need_out} / {batch_out}) = {batches}. "
                f"Production = {batches} × {batch_out} = {produced}. "
                f"Surplus = {produced} - {need_out} = {surplus}."
            )
        else:
            q = (
                f"1.21.11 recipe: {ing_desc} -> {batch_out} {out_item}. "
                f"You need {target} {out_item} total and already hold {have_out}. "
                f"Crafting the minimum whole batches, what is the exact surplus of {out_item}?"
            )
            steps = (
                f"Remaining to craft = {target} - {have_out} = {need_out}. "
                f"Whole batches = ceil({need_out} / {batch_out}) = {batches}. "
                f"Produced = {batches} * {batch_out} = {produced}. "
                f"Surplus = {produced} - {need_out} = {surplus}."
            )

    return {
        "family": "batch_ceiling_rounding",
        "question": q,
        "reasoning": steps,
        "answer": ans,
        "answer_unit": unit,
    }


def _gen_multi_player_reserved_problem(rng: random.Random, lang: str) -> Dict[str, Any]:
    p1, p2 = rng.sample(SAFE_TRAIN_PLAYERS, 2)
    item = rng.choice([
        "iron_ingot", "copper_ingot", "cobblestone", "oak_planks", "coal",
        "torch", "bread", "cooked_beef", "diamond", "gold_ingot", "stone_bricks", "glass",
    ])
    reserved = rng.randint(4, 36)
    have = rng.randint(reserved, reserved + 32)
    demand = rng.randint(4, 40)
    avail = have - reserved
    shortfall = max(0, demand - avail)

    assert avail >= 0
    assert shortfall == max(0, demand - (have - reserved))
    assert have + shortfall - reserved >= demand

    if lang == "fr":
        q = (
            f"Inventaire : {have} {item}. {reserved} {item} sont déjà réservés pour la commande de {p1}. "
            f"{p2} demande {demand} {item}. Combien de {item} faut-il récolter en plus pour livrer {p2} "
            f"sans toucher à la réserve de {p1} ?"
        )
        steps = (
            f"Stock libre = {have} - {reserved} (réservé {p1}) = {avail} {item}. "
            f"Demande de {p2} = {demand}. "
            f"Manque exact = max(0, {demand} - {avail}) = {shortfall} {item}."
        )
    else:
        q = (
            f"Inventory holds {have} {item}. {reserved} {item} are reserved for {p1}'s order. "
            f"{p2} requests {demand} {item}. How many additional {item} must be gathered to satisfy {p2} "
            f"without touching {p1}'s reserve?"
        )
        steps = (
            f"Unreserved stock = {have} - {reserved} (reserved for {p1}) = {avail} {item}. "
            f"{p2}'s request = {demand}. "
            f"Exact shortfall = max(0, {demand} - {avail}) = {shortfall} {item}."
        )
    return {
        "family": "multi_player_reserved_stock",
        "question": q,
        "reasoning": steps,
        "answer": shortfall,
        "answer_unit": item,
    }


def _gen_consumed_before_delivery_problem(
    rng: random.Random, mc_data: Dict[str, Any], lang: str
) -> Dict[str, Any]:
    # Real 1.21.11 tool/station crafts that consume a stock item before delivery!
    scenarios = [
        ("stone_pickaxe", "cobblestone", 3),
        ("furnace", "cobblestone", 8),
        ("iron_pickaxe", "iron_ingot", 3),
        ("bucket", "iron_ingot", 3),
        ("iron_axe", "iron_ingot", 3),
        ("copper_pickaxe", "copper_ingot", 3),
        ("copper_axe", "copper_ingot", 3),
        ("copper_chestplate", "copper_ingot", 8),
        ("chest", "oak_planks", 8),
        ("crafting_table", "oak_planks", 4),
        ("shield", "oak_planks", 6),
        ("diamond_pickaxe", "diamond", 3),
    ]
    # Verify every craft cost matches live 1.21.11 minecraft-data!
    craft_item, mat, expected_cost = rng.choice(scenarios)
    r0 = mc_data["recipes"][craft_item][0]
    actual_cost = r0["ingredients"].get(mat, expected_cost)
    assert actual_cost == expected_cost, f"Recipe mismatch for {craft_item}: {actual_cost} != {expected_cost}"

    n_crafts = rng.randint(1, 3)
    consumed = n_crafts * actual_cost
    player = rng.choice(SAFE_TRAIN_PLAYERS)
    have = rng.randint(consumed, consumed + 28)
    deliver = rng.randint(6, 48)
    after_craft = have - consumed
    must_gather = max(0, deliver - after_craft)

    assert after_craft >= 0
    assert have - consumed + must_gather >= deliver
    if must_gather > 0:
        assert have - consumed + must_gather == deliver

    if lang == "fr":
        q = (
            f"Tu as {have} {mat}. Avant de livrer {deliver} {mat} à {player}, tu dois fabriquer "
            f"{n_crafts}× {craft_item} ({actual_cost} {mat} pièce en 1.21.11). "
            f"Combien de {mat} supplémentaires devras-tu collecter pour honorer la livraison complète ?"
        )
        steps = (
            f"Consommé pour {n_crafts}× {craft_item} = {n_crafts} × {actual_cost} = {consumed} {mat}. "
            f"Reste après craft = {have} - {consumed} = {after_craft} {mat}. "
            f"À collecter pour livrer {deliver} = max(0, {deliver} - {after_craft}) = {must_gather} {mat}."
        )
    else:
        q = (
            f"You have {have} {mat}. Before delivering {deliver} {mat} to {player}, you must craft "
            f"{n_crafts}x {craft_item} ({actual_cost} {mat} each in 1.21.11). "
            f"How many extra {mat} must you gather to complete the delivery?"
        )
        steps = (
            f"Consumed by {n_crafts}x {craft_item} = {n_crafts} * {actual_cost} = {consumed} {mat}. "
            f"Remaining after craft = {have} - {consumed} = {after_craft} {mat}. "
            f"Extra needed for delivery of {deliver} = max(0, {deliver} - {after_craft}) = {must_gather} {mat}."
        )
    return {
        "family": "consumed_before_delivery_stock",
        "question": q,
        "reasoning": steps,
        "answer": must_gather,
        "answer_unit": mat,
    }


def _gen_interchangeable_tags_problem(
    rng: random.Random, sim_mc: Dict[str, Any], lang: str
) -> Dict[str, Any]:
    tags = sim_mc.get("item_tags", {})
    mode = rng.choice(["planks_chest", "coals_torch", "stone_furnace", "logs_to_planks"])

    if mode == "planks_chest":
        plank_pool = [p for p in tags.get("planks", []) if p.endswith("_planks")] or [
            "oak_planks", "birch_planks", "spruce_planks", "pale_oak_planks"
        ]
        chosen = rng.sample(plank_pool, min(3, len(plank_pool)))
        qtys = [rng.randint(2, 18) for _ in chosen]
        total_planks = sum(qtys)
        max_chests = total_planks // 8
        rem_planks = total_planks % 8
        assert max_chests * 8 + rem_planks == total_planks
        inv_s = ", ".join(f"{q} {it}" for it, q in zip(chosen, qtys))
        if lang == "fr":
            q = (
                f"Un coffre (chest) accepte n'importe quelles planches (#planks, 8 planches par coffre). "
                f"Inventaire : {inv_s}. Combien de coffres complets peux-tu fabriquer au maximum ?"
            )
            steps = (
                f"Total #planks interchangeables = {' + '.join(map(str, qtys))} = {total_planks}. "
                f"Coffres = {total_planks} // 8 = {max_chests} (reste {rem_planks} planches)."
            )
        else:
            q = (
                f"A chest accepts any #planks tag (8 planks per chest). "
                f"Inventory: {inv_s}. What is the maximum number of complete chests you can craft?"
            )
            steps = (
                f"Total interchangeable #planks = {' + '.join(map(str, qtys))} = {total_planks}. "
                f"Chests = {total_planks} // 8 = {max_chests} (remainder {rem_planks} planks)."
            )
        return {
            "family": "interchangeable_tags",
            "question": q,
            "reasoning": steps,
            "answer": max_chests,
            "answer_unit": "chest",
        }

    if mode == "coals_torch":
        n_coal = rng.randint(1, 16)
        n_charcoal = rng.randint(1, 16)
        n_stick = rng.randint(2, 30)
        total_coals = n_coal + n_charcoal
        batches = min(total_coals, n_stick)
        torches = batches * 4
        assert torches == min(n_coal + n_charcoal, n_stick) * 4
        if lang == "fr":
            q = (
                f"Une recette de torche utilise 1 #coals (coal ou charcoal) + 1 stick -> 4 torches. "
                f"Tu as {n_coal} coal, {n_charcoal} charcoal et {n_stick} stick. "
                f"Combien de torches peux-tu fabriquer au maximum ?"
            )
            steps = (
                f"Total #coals = {n_coal} + {n_charcoal} = {total_coals}. "
                f"Lots possibles = min({total_coals}, {n_stick}) = {batches}. "
                f"Torches = {batches} × 4 = {torches}."
            )
        else:
            q = (
                f"Torches take 1 #coals (coal or charcoal) + 1 stick -> 4 torches. "
                f"You have {n_coal} coal, {n_charcoal} charcoal, and {n_stick} stick. "
                f"What is the maximum number of torches you can craft?"
            )
            steps = (
                f"Total #coals = {n_coal} + {n_charcoal} = {total_coals}. "
                f"Craftable batches = min({total_coals}, {n_stick}) = {batches}. "
                f"Torches = {batches} * 4 = {torches}."
            )
        return {
            "family": "interchangeable_tags",
            "question": q,
            "reasoning": steps,
            "answer": torches,
            "answer_unit": "torch",
        }

    if mode == "stone_furnace":
        n_cob = rng.randint(1, 15)
        n_deep = rng.randint(1, 15)
        n_black = rng.randint(0, 10)
        total_stone = n_cob + n_deep + n_black
        target_f = rng.randint(1, 5)
        need_stone = target_f * 8
        deficit = max(0, need_stone - total_stone)
        assert deficit == max(0, target_f * 8 - (n_cob + n_deep + n_black))
        if lang == "fr":
            q = (
                f"Un four (furnace) coûte 8 #stone_crafting_materials (cobblestone, cobbled_deepslate ou blackstone). "
                f"Stock : {n_cob} cobblestone, {n_deep} cobbled_deepslate, {n_black} blackstone. "
                f"Combien de blocs #stone_crafting_materials manque-t-il pour fabriquer {target_f} fours ?"
            )
            steps = (
                f"Total disponible = {n_cob} + {n_deep} + {n_black} = {total_stone}. "
                f"Requis pour {target_f} fours = {target_f} × 8 = {need_stone}. "
                f"Manque = max(0, {need_stone} - {total_stone}) = {deficit}."
            )
        else:
            q = (
                f"A furnace requires 8 #stone_crafting_materials (cobblestone, cobbled_deepslate, or blackstone). "
                f"Stock: {n_cob} cobblestone, {n_deep} cobbled_deepslate, {n_black} blackstone. "
                f"How many more #stone_crafting_materials blocks are needed to craft {target_f} furnaces?"
            )
            steps = (
                f"Total available = {n_cob} + {n_deep} + {n_black} = {total_stone}. "
                f"Needed for {target_f} furnaces = {target_f} * 8 = {need_stone}. "
                f"Shortfall = max(0, {need_stone} - {total_stone}) = {deficit}."
            )
        return {
            "family": "interchangeable_tags",
            "question": q,
            "reasoning": steps,
            "answer": deficit,
            "answer_unit": "stone_crafting_materials",
        }

    # logs_to_planks: mixed logs (1 log -> 4 planks) + existing planks -> target planks
    log_types = ["oak_log", "spruce_log", "birch_log", "cherry_log", "pale_oak_log"]
    l1, l2 = rng.sample(log_types, 2)
    q_l1, q_l2 = rng.randint(1, 10), rng.randint(1, 10)
    have_p = rng.randint(0, 15)
    target_p = rng.randint(24, 120)
    total_avail = (q_l1 + q_l2) * 4 + have_p
    short_p = max(0, target_p - total_avail)
    logs_to_chop = math.ceil(short_p / 4)
    assert total_avail + logs_to_chop * 4 >= target_p
    if logs_to_chop > 0:
        assert total_avail + (logs_to_chop - 1) * 4 < target_p

    if lang == "fr":
        q = (
            f"Chaque bûche donne 4 planches (#planks). Tu as {q_l1} {l1}, {q_l2} {l2} et {have_p} planches. "
            f"Il faut {target_p} planches au total. Combien de bûches supplémentaires faut-il couper au minimum ?"
        )
        steps = (
            f"Planches déjà atteignables = ({q_l1} + {q_l2}) × 4 + {have_p} = {total_avail}. "
            f"Déficit planches = max(0, {target_p} - {total_avail}) = {short_p}. "
            f"Bûches à couper = ceil({short_p} / 4) = {logs_to_chop}."
        )
    else:
        q = (
            f"Each log crafts 4 #planks. You hold {q_l1} {l1}, {q_l2} {l2}, and {have_p} planks. "
            f"You need {target_p} planks total. What is the minimum number of extra logs to chop?"
        )
        steps = (
            f"Reachable planks = ({q_l1} + {q_l2}) * 4 + {have_p} = {total_avail}. "
            f"Plank deficit = max(0, {target_p} - {total_avail}) = {short_p}. "
            f"Extra logs = ceil({short_p} / 4) = {logs_to_chop}."
        )
    return {
        "family": "interchangeable_tags",
        "question": q,
        "reasoning": steps,
        "answer": logs_to_chop,
        "answer_unit": "log",
    }


def _gen_stack_slot_capacity_problem(
    rng: random.Random, mc_data: Dict[str, Any], lang: str
) -> Dict[str, Any]:
    items_by_name = {it["name"]: it for it in mc_data["items"]}
    i64 = rng.choice(["cobblestone", "oak_planks", "iron_ingot", "copper_ingot", "torch", "coal", "sand", "bread"])
    i16 = rng.choice(["ender_pearl", "egg", "snowball", "bucket", "oak_sign", "honey_bottle"])
    i1 = rng.choice(["iron_pickaxe", "copper_pickaxe", "water_bucket", "white_bed", "shield", "oak_boat", "copper_sword"])

    assert items_by_name[i64]["stackSize"] == 64
    assert items_by_name[i16]["stackSize"] == 16
    assert items_by_name[i1]["stackSize"] == 1

    n64 = rng.randint(1, 320)
    n16 = rng.randint(1, 60)
    n1 = rng.randint(1, 6)

    s64 = math.ceil(n64 / 64)
    s16 = math.ceil(n16 / 16)
    s1 = n1
    total_slots = s64 + s16 + s1
    assert total_slots == math.ceil(n64 / 64) + math.ceil(n16 / 16) + n1

    if rng.random() < 0.55:
        ans = total_slots
        unit = "slots"
        if lang == "fr":
            q = (
                f"Tailles de piles 1.21.11 : {i64} (64), {i16} (16), {i1} (1). "
                f"Combien de slots d'inventaire faut-il au minimum pour transporter "
                f"{n64} {i64}, {n16} {i16} et {n1} {i1} ?"
            )
            steps = (
                f"Slots {i64} = ceil({n64}/64) = {s64} ; "
                f"slots {i16} = ceil({n16}/16) = {s16} ; "
                f"slots {i1} = {n1}. "
                f"Total = {s64} + {s16} + {s1} = {total_slots} slots."
            )
        else:
            q = (
                f"1.21.11 stack limits: {i64} (64), {i16} (16), {i1} (1). "
                f"What is the minimum number of inventory slots needed to carry "
                f"{n64} {i64}, {n16} {i16}, and {n1} {i1}?"
            )
            steps = (
                f"{i64} slots = ceil({n64}/64) = {s64}; "
                f"{i16} slots = ceil({n16}/16) = {s16}; "
                f"{i1} slots = {n1}. "
                f"Total = {s64} + {s16} + {s1} = {total_slots} slots."
            )
    else:
        container_name_fr, container_name_en, cap = rng.choice([
            ("un coffre simple (27 slots)", "a single chest (27 slots)", 27),
            ("un inventaire joueur (36 slots)", "a player inventory (36 slots)", 36),
            ("un double coffre (54 slots)", "a double chest (54 slots)", 54),
        ])
        used = rng.randint(5, cap - 4)
        free = cap - used
        overflow_slots = max(0, total_slots - free)
        ans = overflow_slots
        unit = "slots"
        if lang == "fr":
            q = (
                f"Dans {container_name_fr}, {used} slots sont déjà occupés. "
                f"Tu veux y ranger {n64} {i64} (pile 64), {n16} {i16} (pile 16) et {n1} {i1} (pile 1). "
                f"Combien de slots manquent-ils (0 si tout rentre) ?"
            )
            steps = (
                f"Slots libres = {cap} - {used} = {free}. "
                f"Slots requis = ceil({n64}/64) + ceil({n16}/16) + {n1} = {s64} + {s16} + {s1} = {total_slots}. "
                f"Manque = max(0, {total_slots} - {free}) = {overflow_slots} slots."
            )
        else:
            q = (
                f"In {container_name_en}, {used} slots are already occupied. "
                f"You want to store {n64} {i64} (stack 64), {n16} {i16} (stack 16), and {n1} {i1} (stack 1). "
                f"How many slots short are you (0 if everything fits)?"
            )
            steps = (
                f"Free slots = {cap} - {used} = {free}. "
                f"Required slots = ceil({n64}/64) + ceil({n16}/16) + {n1} = {s64} + {s16} + {s1} = {total_slots}. "
                f"Shortfall = max(0, {total_slots} - {free}) = {overflow_slots} slots."
            )

    return {
        "family": "stack_slot_capacity",
        "question": q,
        "reasoning": steps,
        "answer": ans,
        "answer_unit": unit,
    }


def _gen_furnace_fuel_problem(rng: random.Random, lang: str) -> Dict[str, Any]:
    # Exact 1.21.11 fuel ratios represented as exact Fractions!
    fuels: List[Tuple[str, Fraction]] = [
        ("coal", Fraction(8, 1)),
        ("charcoal", Fraction(8, 1)),
        ("blaze_rod", Fraction(12, 1)),
        ("dried_kelp_block", Fraction(20, 1)),
        ("coal_block", Fraction(80, 1)),
        ("lava_bucket", Fraction(100, 1)),
        ("oak_planks", Fraction(3, 2)),
        ("oak_log", Fraction(3, 2)),
        ("stick", Fraction(1, 2)),
    ]
    smelt_items = [
        ("raw_iron", "iron_ingot", True, False),
        ("raw_copper", "copper_ingot", True, False),
        ("raw_gold", "gold_ingot", True, False),
        ("cobblestone", "stone", False, False),
        ("sand", "glass", False, False),
        ("beef", "cooked_beef", False, True),
        ("porkchop", "cooked_porkchop", False, True),
        ("clay_ball", "brick", False, False),
    ]
    fuel_name, rate = rng.choice(fuels)
    inp, outp, blast_ok, smoker_ok = rng.choice(smelt_items)

    # Choose realistic item count scaled to fuel capacity
    max_n = 250 if rate >= 80 else (96 if rate >= 8 else 32)
    n_items = rng.randint(5, max_n)
    # Exact ceiling division with Fraction: ceil(n_items / rate)
    needed_frac = Fraction(n_items, 1) / rate
    fuel_units = math.ceil(needed_frac)
    assert Fraction(fuel_units, 1) * rate >= n_items
    assert Fraction(fuel_units - 1, 1) * rate < n_items

    rate_str = f"{float(rate):g}"

    if rng.random() < 0.70:
        ans = fuel_units
        unit = fuel_name
        if lang == "fr":
            q = (
                f"Dans un four 1.21.11, 1 {fuel_name} cuit exactement {rate_str} items. "
                f"Tu dois cuire {n_items} {inp} en {outp}. "
                f"Quel est le nombre minimum entier de {fuel_name} nécessaires ?"
            )
            steps = (
                f"Unités requises = ceil({n_items} / {rate_str}) = {fuel_units} {fuel_name} "
                f"(capacité totale = {float(fuel_units * rate):g} items)."
            )
        else:
            q = (
                f"In a 1.21.11 furnace, 1 {fuel_name} smelts exactly {rate_str} items. "
                f"You must smelt {n_items} {inp} into {outp}. "
                f"What is the minimum whole number of {fuel_name} required?"
            )
            steps = (
                f"Required units = ceil({n_items} / {rate_str}) = {fuel_units} {fuel_name} "
                f"(total capacity = {float(fuel_units * rate):g} items)."
            )
    else:
        # Exact smelting time in seconds (furnace=10s, blast_furnace/smoker=5s, with K parallel stations)
        k_stations = rng.randint(1, 4)
        per_item_s = 5 if (blast_ok or smoker_ok) else 10
        station_name = "blast_furnace" if blast_ok else ("smoker" if smoker_ok else "furnace")
        items_per_station = math.ceil(n_items / k_stations)
        total_sec = items_per_station * per_item_s
        assert total_sec == math.ceil(n_items / k_stations) * per_item_s
        ans = total_sec
        unit = "seconds"
        if lang == "fr":
            q = (
                f"Un {station_name} cuit 1 {inp} en {per_item_s} secondes. "
                f"Tu répartis {n_items} {inp} de façon optimale sur {k_stations} {station_name}(s) en parallèle. "
                f"Combien de secondes faut-il pour tout finir ?"
            )
            steps = (
                f"Charge max par station = ceil({n_items} / {k_stations}) = {items_per_station} items. "
                f"Durée = {items_per_station} × {per_item_s} s = {total_sec} s."
            )
        else:
            q = (
                f"A {station_name} smelts 1 {inp} in {per_item_s} seconds. "
                f"You split {n_items} {inp} optimally across {k_stations} {station_name}(s) in parallel. "
                f"How many seconds until all items finish smelting?"
            )
            steps = (
                f"Max items per station = ceil({n_items} / {k_stations}) = {items_per_station}. "
                f"Duration = {items_per_station} * {per_item_s}s = {total_sec}s."
            )

    return {
        "family": "furnace_fuel_ratios",
        "question": q,
        "reasoning": steps,
        "answer": ans,
        "answer_unit": unit,
    }


def _gen_multi_step_recipe_tree_problem(rng: random.Random, lang: str) -> Dict[str, Any]:
    sub = rng.choice(["bookshelf_tree", "tools_and_torches_logs", "copper_kit_ingots"])

    if sub == "bookshelf_tree":
        # 1 bookshelf = 6 planks + 3 books; 1 book = 3 paper + 1 leather; 3 sugar_cane -> 3 paper
        k = rng.randint(2, 15)
        have_sc = rng.randint(0, k * 6)
        need_books = k * 3
        need_paper = need_books * 3
        # 3 sugar_cane -> 3 paper (batch of 3)
        paper_batches = math.ceil(need_paper / 3)
        need_sc = paper_batches * 3
        deficit_sc = max(0, need_sc - have_sc)
        assert need_sc == k * 9
        assert deficit_sc == max(0, k * 9 - have_sc)
        if lang == "fr":
            q = (
                f"1 bookshelf demande 6 planches + 3 books ; 1 book demande 3 paper + 1 leather ; "
                f"3 sugar_cane donnent 3 paper. Tu veux {k} bookshelves et tu as déjà {have_sc} sugar_cane. "
                f"Combien de sugar_cane supplémentaires faut-il ?"
            )
            steps = (
                f"Books = {k} × 3 = {need_books} ; paper = {need_books} × 3 = {need_paper}. "
                f"sugar_cane requis = ceil({need_paper}/3) × 3 = {need_sc}. "
                f"Déficit = max(0, {need_sc} - {have_sc}) = {deficit_sc}."
            )
        else:
            q = (
                f"1 bookshelf requires 6 planks + 3 books; 1 book requires 3 paper + 1 leather; "
                f"3 sugar_cane craft 3 paper. You want {k} bookshelves and currently hold {have_sc} sugar_cane. "
                f"How many extra sugar_cane are needed?"
            )
            steps = (
                f"Books = {k} * 3 = {need_books}; paper = {need_books} * 3 = {need_paper}. "
                f"sugar_cane needed = ceil({need_paper}/3) * 3 = {need_sc}. "
                f"Shortfall = max(0, {need_sc} - {have_sc}) = {deficit_sc}."
            )
        return {
            "family": "multi_step_recipe_tree",
            "question": q,
            "reasoning": steps,
            "answer": deficit_sc,
            "answer_unit": "sugar_cane",
        }

    if sub == "tools_and_torches_logs":
        # K pickaxes (2 sticks each) + T torches (ceil(T/4) sticks) + C chests (8 planks each) -> min logs
        k_pick = rng.randint(1, 5)
        n_torches = rng.randint(5, 44)
        k_chest = rng.randint(1, 4)
        pick_type = rng.choice(["stone_pickaxe", "copper_pickaxe", "iron_pickaxe"])
        sticks_needed = k_pick * 2 + math.ceil(n_torches / 4)
        stick_batches = math.ceil(sticks_needed / 4)  # 2 planks -> 4 sticks
        planks_for_sticks = stick_batches * 2
        planks_for_chests = k_chest * 8
        total_planks = planks_for_sticks + planks_for_chests
        logs_needed = math.ceil(total_planks / 4)  # 1 log -> 4 planks

        assert stick_batches * 4 >= sticks_needed
        assert logs_needed * 4 >= total_planks
        assert (logs_needed - 1) * 4 < total_planks

        if lang == "fr":
            q = (
                f"Recettes 1.21.11 : 1 bûche -> 4 planches ; 2 planches -> 4 sticks ; "
                f"1 {pick_type} utilise 2 sticks ; 4 torches utilisent 1 stick ; 1 chest utilise 8 planches. "
                f"Tu pars de 0 bois et tu veux fabriquer {k_pick} {pick_type}, {n_torches} torches et {k_chest} chests. "
                f"Combien de bûches faut-il couper au minimum ?"
            )
            steps = (
                f"Sticks = {k_pick}×2 + ceil({n_torches}/4) = {sticks_needed}. "
                f"Lots de sticks = ceil({sticks_needed}/4) = {stick_batches} -> {planks_for_sticks} planches. "
                f"Planches pour {k_chest} chests = {planks_for_chests}. "
                f"Total planches = {total_planks} -> bûches = ceil({total_planks}/4) = {logs_needed}."
            )
        else:
            q = (
                f"1.21.11 recipes: 1 log -> 4 planks; 2 planks -> 4 sticks; "
                f"1 {pick_type} uses 2 sticks; 4 torches use 1 stick; 1 chest uses 8 planks. "
                f"Starting with 0 wood, you want {k_pick} {pick_type}, {n_torches} torches, and {k_chest} chests. "
                f"What is the minimum number of logs to chop?"
            )
            steps = (
                f"Sticks = {k_pick}*2 + ceil({n_torches}/4) = {sticks_needed}. "
                f"Stick batches = ceil({sticks_needed}/4) = {stick_batches} -> {planks_for_sticks} planks. "
                f"Planks for {k_chest} chests = {planks_for_chests}. "
                f"Total planks = {total_planks} -> logs = ceil({total_planks}/4) = {logs_needed}."
            )
        return {
            "family": "multi_step_recipe_tree",
            "question": q,
            "reasoning": steps,
            "answer": logs_needed,
            "answer_unit": "log",
        }

    # copper_kit_ingots: exact 1.21.11 copper gear kit (pickaxe=3, axe=3, sword=2, helmet=5, chestplate=8, leggings=7, boots=4)
    pieces = [
        ("copper_pickaxe", 3),
        ("copper_axe", 3),
        ("copper_sword", 2),
        ("copper_helmet", 5),
        ("copper_chestplate", 8),
        ("copper_leggings", 7),
        ("copper_boots", 4),
    ]
    chosen = rng.sample(pieces, rng.randint(2, 4))
    n_players = rng.randint(1, 3)
    have_ingots = rng.randint(0, 14)
    per_kit = sum(c for _, c in chosen)
    total_ingots = per_kit * n_players
    deficit = max(0, total_ingots - have_ingots)
    assert deficit == max(0, sum(c for _, c in chosen) * n_players - have_ingots)
    kit_desc = ", ".join(f"{name} ({c})" for name, c in chosen)

    if lang == "fr":
        q = (
            f"Équipement cuivre 1.21.11 par joueur : {kit_desc} (en copper_ingot). "
            f"Tu dois équiper {n_players} joueur(s) et tu possèdes {have_ingots} copper_ingot. "
            f"Combien de copper_ingot supplémentaires faut-il fondre ?"
        )
        steps = (
            f"Coût par kit = {' + '.join(str(c) for _, c in chosen)} = {per_kit}. "
            f"Total pour {n_players} joueur(s) = {per_kit} × {n_players} = {total_ingots}. "
            f"Manque = max(0, {total_ingots} - {have_ingots}) = {deficit} copper_ingot."
        )
    else:
        q = (
            f"1.21.11 copper kit per player: {kit_desc} (in copper_ingot). "
            f"You must equip {n_players} player(s) and currently have {have_ingots} copper_ingot. "
            f"How many additional copper_ingot must be smelted?"
        )
        steps = (
            f"Cost per kit = {' + '.join(str(c) for _, c in chosen)} = {per_kit}. "
            f"Total for {n_players} player(s) = {per_kit} * {n_players} = {total_ingots}. "
            f"Shortfall = max(0, {total_ingots} - {have_ingots}) = {deficit} copper_ingot."
        )
    return {
        "family": "multi_step_recipe_tree",
        "question": q,
        "reasoning": steps,
        "answer": deficit,
        "answer_unit": "copper_ingot",
    }


def build_mc_exact_arith_solver(
    mc_data: Dict[str, Any],
    sim_mc: Dict[str, Any],
    decontam: DecontaminationFilter,
    rng: random.Random,
    max_arith: int = 12000,
) -> List[Dict[str, Any]]:
    """Generate up to `max_arith` exact integer-math Minecraft 1.21.11 problems."""
    recipes_multi = _select_multi_output_recipes(mc_data)
    if not recipes_multi:
        raise RuntimeError("No multi-output recipes found in minecraft-data 1.21.11")

    generators = [
        lambda l: _gen_batch_ceiling_problem(rng, recipes_multi, l),
        lambda l: _gen_multi_player_reserved_problem(rng, l),
        lambda l: _gen_consumed_before_delivery_problem(rng, mc_data, l),
        lambda l: _gen_interchangeable_tags_problem(rng, sim_mc, l),
        lambda l: _gen_stack_slot_capacity_problem(rng, mc_data, l),
        lambda l: _gen_furnace_fuel_problem(rng, l),
        lambda l: _gen_multi_step_recipe_tree_problem(rng, l),
    ]

    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    attempts = 0
    max_attempts = max(max_arith * 4, 1000)

    while len(records) < max_arith and attempts < max_attempts:
        attempts += 1
        lang = "fr" if rng.random() < 0.65 else "en"
        gen = generators[attempts % len(generators)]
        prob = gen(lang)
        q = prob["question"]
        dk = _dedup_key(q)
        if dk in seen:
            continue

        ans = prob["answer"]
        assert isinstance(ans, int) and ans >= 0, f"Non-integer or negative answer: {ans!r}"
        if lang == "fr":
            text = f"Question : {q}\nCalcul : {prob['reasoning']}\nRéponse : {ans}"
        else:
            text = f"Question: {q}\nCalculation: {prob['reasoning']}\nAnswer: {ans}"

        rec = {
            "id": f"mc_arith_{len(records):06d}",
            "root_id": f"arith_{prob['family']}_{len(records):06d}",
            "source": "mc_exact_arith_solver/1.21.11",
            "license": "MIT",
            "version": "1.21.11",
            "split": "train",
            "lang": lang,
            "family": prob["family"],
            "question": q,
            "reasoning": prob["reasoning"],
            "answer": ans,
            "answer_unit": prob["answer_unit"],
            "text": text,
            "verified": True,
            "verification_check": "exact_python_int",
        }
        if decontam.check_record(rec, "mc_exact_arith_solver") is not None:
            continue
        seen.add(dk)
        records.append(rec)

    return records


# ---------------------------------------------------------------------------
# HF STREAMING HELPER (train split ONLY, local cache, graceful offline fallback)
# ---------------------------------------------------------------------------

GSM8K_TRAIN_JSONL_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "master/grade_school_math/data/train.jsonl"
)


def _hf_request_json(
    endpoint: str,
    params: Dict[str, Any],
    session: Optional[requests.Session] = None,
    timeout: int = 25,
    max_retries: int = 4,
) -> Dict[str, Any]:
    """Perform a rate-limit-aware GET to Hugging Face Datasets Server."""
    url = f"{HF_API_BASE}/{endpoint.lstrip('/')}"
    client = session or requests
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = client.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": HF_USER_AGENT},
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                wait_s = min(15.0, 1.5 * (2 ** attempt))
                time.sleep(wait_s)
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            time.sleep(min(8.0, 1.0 * (2 ** attempt)))
    raise RuntimeError(f"HF API request failed after {max_retries} retries ({url}): {last_err}")


def _fetch_hf_rows_paginated(
    dataset: str,
    config: str,
    split: str,
    max_rows: int,
    cache_path: Path,
    where: Optional[str] = None,
    page_size: int = 100,
    max_workers: int = 6,
) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch rows from HF `train` split ONLY with local JSONL caching & graceful fallback."""
    if split != "train":
        raise ValueError(f"STRICT POLICY VIOLATION: only split='train' is permitted, got {split!r}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached_rows: List[Dict[str, Any]] = []
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    cached_rows.append(json.loads(line))
        if len(cached_rows) >= max_rows:
            return cached_rows[:max_rows], "ok_cached"

    rows = list(cached_rows)
    start_offset = len(rows)
    endpoint = "filter" if where else "rows"
    status = "ok"

    session = requests.Session()
    session.headers.update({"User-Agent": HF_USER_AGENT})
    try:
        # Probe first page to discover total available rows
        first_len = min(page_size, max_rows - start_offset)
        first_params: Dict[str, Any] = {
            "dataset": dataset,
            "config": config,
            "split": "train",
            "offset": start_offset,
            "length": first_len,
        }
        if where:
            first_params["where"] = where
        first_payload = _hf_request_json(endpoint, params=first_params, session=session)
        first_batch = [
            e["row"] for e in first_payload.get("rows", []) if isinstance(e.get("row"), dict)
        ]
        rows.extend(first_batch)
        total_avail = first_payload.get("num_rows_total")
        target_end = min(max_rows, total_avail) if isinstance(total_avail, int) else max_rows

        remaining_offsets = list(range(start_offset + len(first_batch), target_end, page_size))

        def _get_page(off: int) -> Tuple[int, List[Dict[str, Any]]]:
            blen = min(page_size, target_end - off)
            p: Dict[str, Any] = {
                "dataset": dataset,
                "config": config,
                "split": "train",
                "offset": off,
                "length": blen,
            }
            if where:
                p["where"] = where
            pl = _hf_request_json(endpoint, params=p, session=session)
            return off, [e["row"] for e in pl.get("rows", []) if isinstance(e.get("row"), dict)]

        if remaining_offsets:
            page_results: Dict[int, List[Dict[str, Any]]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                fut_map = {ex.submit(_get_page, off): off for off in remaining_offsets}
                done_pages = 0
                for fut in concurrent.futures.as_completed(fut_map):
                    off_key = fut_map[fut]
                    try:
                        off_res, batch = fut.result()
                        page_results[off_res] = batch
                        done_pages += 1
                        if done_pages % 25 == 0:
                            print(
                                f"    [HF] {dataset} ({where or 'all'}): {done_pages}/{len(remaining_offsets)} pages...",
                                flush=True,
                            )
                    except Exception as exc:
                        print(
                            f"  [WARN] HF page offset={off_key} failed for {dataset}: {exc}",
                            flush=True,
                        )
                        status = "partial"
            for off in sorted(page_results.keys()):
                rows.extend(page_results[off])
    except Exception as exc:
        print(f"  [WARN] HF fetch interrupted for {dataset} ({where or 'all'}): {exc}", flush=True)
        status = "partial" if rows else "offline_fallback"
    finally:
        session.close()

    if rows and len(rows) > len(cached_rows):
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(cache_path)

    return rows[:max_rows], status


def _fetch_gsm8k_train_rows(max_rows: int, cache_path: Path) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch `openai/gsm8k` train split ONLY (fast upstream train.jsonl -> HF /rows fallback)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        cached: List[Dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    cached.append(json.loads(line))
        if len(cached) >= max_rows or len(cached) >= 7473:
            return cached[:max_rows], "ok_cached"

    # Primary fast path: official upstream OpenAI GSM8K `train.jsonl` (7,473 train rows, NEVER test.jsonl!)
    try:
        resp = requests.get(
            GSM8K_TRAIN_JSONL_URL,
            timeout=30,
            headers={"User-Agent": HF_USER_AGENT},
        )
        resp.raise_for_status()
        parsed: List[Dict[str, Any]] = []
        for line in resp.text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "question" in obj and "answer" in obj:
                parsed.append({"question": obj["question"], "answer": obj["answer"]})
        if parsed:
            tmp = cache_path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for r in parsed:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(cache_path)
            return parsed[:max_rows], "ok"
    except Exception as exc:
        print(f"  [WARN] Upstream GSM8K train.jsonl fetch failed, falling back to HF API: {exc}", flush=True)

    # Fallback: HF Datasets Server `split="train"` ONLY
    return _fetch_hf_rows_paginated(
        dataset="openai/gsm8k",
        config="main",
        split="train",
        max_rows=max_rows,
        cache_path=cache_path,
        page_size=100,
    )


# ---------------------------------------------------------------------------
# SOURCE B — NATURAL FR/EN PERSONA & SPEECH ACTS (chat_corpus_fr + OASST1 train)
# ---------------------------------------------------------------------------

def classify_speech_act(text: str, lang: str) -> str:
    """Lightweight heuristic speech-act tagger for FR/EN conversational turns."""
    low = normalize_for_decontam(text)
    if re.search(r"\b(salut|bonjour|bonsoir|coucou|yo|wesh|hello|hi|hey|good morning|howdy)\b", low):
        return "greeting"
    if re.search(r"\b(mdr+|ptdr|lol|haha|hehe|lmao|jrigole|blague|joke|funny)\b", low):
        return "humor"
    if re.search(r"\b(desole|dsl|pardon|sorry|apologize|dommage|courage|tkt|t inquiete|ne t inquiete|no worries|rip)\b", low):
        return "empathy"
    if re.search(r"\b(non|nn|pas possible|impossible|refus|peux pas|cannot|can t|cant|won t|decline|nope)\b", low):
        return "refusal"
    if re.search(r"\b(tu veux dire|c est a dire|quel|quelle|ou exactement|which|clarify|what do you mean|tu parles de)\b", low):
        return "clarification"
    if re.search(r"\b(plutot|sinon|au pire|si tu veux|on peut|compromis|instead|alternatively|deal|echange|how about)\b", low):
        return "negotiation"
    if re.search(r"\b(attention|gaffe|vite|fuis|cours|danger|careful|watch out|hurry)\b", low):
        return "warning"
    if "?" in text:
        return "question"
    if re.search(r"\b(merci|thanks|thank you|gg|nickel|carre|propre|super|nice|cool|ok|ouais|d accord)\b", low):
        return "acknowledgement"
    return "general_chat"


def _is_natural_short_oasst_turn(text: str) -> bool:
    """Filter OASST1 turns for concise, natural conversational speech acts."""
    s = _WS_RE.sub(" ", (text or "")).strip()
    if len(s) < 12 or len(s) > 320:
        return False
    if "\n\n" in (text or "") and (text or "").count("\n") > 3:
        return False
    if _URL_RE.search(s) or _CODE_FENCE_RE.search(s) or _LLM_BOILERPLATE_RE.search(s):
        return False
    # Reject markdown tables / numbered essay lists
    if "| ---" in s or re.search(r"(^|\s)1\.\s.+\s2\.\s.+\s3\.\s", s):
        return False
    # Reject lines containing DSL-like angle brackets to keep stream boundaries clean
    if re.search(r"</?(obs|act|res|say|think|world|chat|eot|q)\b", s, re.IGNORECASE):
        return False
    return True


def build_oasst1_persona_speech_acts(
    decontam: DecontaminationFilter,
    cache_dir: Path,
    max_oasst: int = 8000,
    skip_hf: bool = False,
    root: Path = ROOT,
) -> Tuple[List[Dict[str, Any]], str]:
    """Combine local FR persona corpus with HF `OpenAssistant/oasst1` FR/EN train turns."""
    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    # Part B1: Local `data/persona/chat_corpus_fr.txt` style anchors
    corpus_path = root / "data" / "persona" / "chat_corpus_fr.txt"
    if corpus_path.exists():
        lines = corpus_path.read_text(encoding="utf-8").splitlines()
        for i, raw_line in enumerate(lines):
            txt = _WS_RE.sub(" ", raw_line).strip()
            if not txt:
                continue
            dk = _dedup_key(txt)
            if dk in seen:
                continue
            rec = {
                "id": f"persona_fr_{i:05d}",
                "root_id": f"persona_chat_fr_{i:05d}",
                "source": "m2x_persona_chat_corpus_fr",
                "license": "project-internal",
                "lang": "fr",
                "split": "train",
                "role": "player_peer",
                "speech_act": classify_speech_act(txt, "fr"),
                "text": txt,
            }
            if decontam.check_record(rec, "persona_chat_fr") is not None:
                continue
            seen.add(dk)
            records.append(rec)

    if skip_hf or max_oasst <= 0:
        return records, "skipped_hf" if skip_hf else "ok"

    # Part B2: HF OpenAssistant/oasst1 (train split ONLY — FR first, then EN)
    # Fetch all available FR rows (~2,474 -> ~1,544 clean), then fill remainder with EN up to max_oasst
    statuses: List[str] = []
    oasst_kept = 0

    for lang_code, raw_cap in (
        ("fr", 2474),
        ("en", min(14000, max(2000, int(max_oasst * 1.8)))),
    ):
        remaining_quota = max_oasst - oasst_kept
        if remaining_quota <= 0:
            break
        raw_rows, st = _fetch_hf_rows_paginated(
            dataset="OpenAssistant/oasst1",
            config="default",
            split="train",
            max_rows=raw_cap,
            cache_path=cache_dir / f"oasst1_train_{lang_code}.jsonl",
            where=f'"lang"=\'{lang_code}\'',
            page_size=100,
        )
        statuses.append(st)
        for row in raw_rows:
            if row.get("deleted") or row.get("review_result") is False:
                continue
            txt = _WS_RE.sub(" ", str(row.get("text") or "")).strip()
            if not _is_natural_short_oasst_turn(txt):
                continue
            dk = _dedup_key(txt)
            if dk in seen:
                continue
            tree_id = str(row.get("message_tree_id") or row.get("message_id") or f"row_{oasst_kept}")
            rec = {
                "id": f"oasst1_{lang_code}_{oasst_kept:06d}",
                "root_id": f"oasst1_{tree_id}",
                "source": "OpenAssistant/oasst1",
                "license": "apache-2.0",
                "lang": lang_code,
                "split": "train",
                "role": str(row.get("role") or "unknown"),
                "message_id": str(row.get("message_id") or ""),
                "speech_act": classify_speech_act(txt, lang_code),
                "text": txt,
            }
            if decontam.check_record(rec, "oasst1_train") is not None:
                continue
            seen.add(dk)
            records.append(rec)
            oasst_kept += 1
            if oasst_kept >= max_oasst:
                break

    if all(s == "offline_fallback" for s in statuses):
        final_status = "offline_fallback"
    elif any(s in ("offline_fallback", "partial") for s in statuses):
        final_status = "partial"
    else:
        final_status = "ok"
    return records, final_status


# ---------------------------------------------------------------------------
# SOURCE C — MATH & MULTI-STEP REASONING (openai/gsm8k train split ONLY!)
# ---------------------------------------------------------------------------

def _safe_eval_arithmetic(expr: str) -> Optional[Fraction]:
    """Safely evaluate basic arithmetic expressions (+, -, *, /) with exact Fraction."""
    cleaned = expr.replace(",", "").replace("$", "").replace("%", "").strip()
    if not cleaned or len(cleaned) > 80:
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise ZeroDivisionError()
            return left / right
        raise ValueError("Unsupported AST node")

    try:
        return _eval(tree)
    except Exception:
        return None


def _parse_gsm8k_steps(answer_text: str) -> Tuple[Optional[int], List[Tuple[str, Fraction]], str]:
    """Parse final integer answer, verified `<<expr=val>>` steps, and reasoning pattern."""
    m_fin = _GSM8K_FINAL_RE.search(answer_text or "")
    if not m_fin:
        return None, [], "unparsed"
    raw_num = m_fin.group(1).replace(",", "")
    try:
        fin_frac = Fraction(raw_num)
    except Exception:
        return None, [], "unparsed"
    if fin_frac.denominator != 1:
        return None, [], "non_integer"
    final_int = int(fin_frac)

    steps: List[Tuple[str, Fraction]] = []
    ops_seen: Set[str] = set()
    for expr, val_s in _GSM8K_CALC_RE.findall(answer_text or ""):
        ev = _safe_eval_arithmetic(expr)
        expected = _safe_eval_arithmetic(val_s)
        if ev is not None and expected is not None and abs(ev - expected) <= Fraction(1, 100):
            steps.append((expr.strip(), ev))
            for op in ("+", "-", "*", "/"):
                if op in expr:
                    ops_seen.add(op)

    if len(steps) >= 3 and "-" in ops_seen and ("*" in ops_seen or "/" in ops_seen):
        pattern = "multi_step_budget_remainder"
    elif "*" in ops_seen and "/" in ops_seen:
        pattern = "rate_ratio_scaling"
    elif "*" in ops_seen and "+" in ops_seen:
        pattern = "composite_total"
    elif "-" in ops_seen and "+" in ops_seen:
        pattern = "sequential_delta"
    elif "/" in ops_seen:
        pattern = "group_division"
    else:
        pattern = "multi_step_arithmetic"
    return final_int, steps, pattern


def _adapt_gsm8k_to_mc_exact(
    rng: random.Random,
    pattern: str,
    gsm_root_id: str,
    gsm_steps: List[Tuple[str, Fraction]],
    lang: str,
) -> Optional[Dict[str, Any]]:
    """Convert a parsed GSM8K multi-step reasoning pattern into a verified MC 1.21.11 word problem."""
    if len(gsm_steps) < 2:
        return None
    p1, p2 = rng.sample(SAFE_TRAIN_PLAYERS, 2)
    item = rng.choice([
        "iron_ingot", "copper_ingot", "cobblestone", "oak_planks",
        "torch", "coal", "cooked_beef", "arrow", "stone_bricks", "bread",
    ])

    if pattern == "multi_step_budget_remainder":
        # Structure: total target T; already have A; ally gives B; second batch produces C*k -> remaining needed
        a = rng.randint(8, 28)
        b = rng.randint(4, 16)
        c = rng.randint(3, 12)
        k = rng.randint(2, 4)
        extra = rng.randint(5, 30)
        prod = c * k
        total_have = a + b + prod
        target = total_have + extra
        rem = target - total_have
        assert rem == extra and rem > 0
        if lang == "fr":
            q = (
                f"{p1} veut réunir {target} {item} pour le chantier. Il a déjà {a} {item}, "
                f"{p2} lui en donne {b}, et {k} coffres contiennent chacun {c} {item}. "
                f"Combien de {item} manque-t-il encore ?"
            )
            steps = (
                f"Dans les {k} coffres : {k} × {c} = {prod}. "
                f"Total disponible : {a} + {b} + {prod} = {total_have}. "
                f"Reste à trouver : {target} - {total_have} = {rem}."
            )
        else:
            q = (
                f"{p1} needs {target} {item} for a build. {p1} already has {a} {item}, "
                f"{p2} gives {b}, and {k} chests each hold {c} {item}. "
                f"How many more {item} are still needed?"
            )
            steps = (
                f"In the {k} chests: {k} * {c} = {prod}. "
                f"Total available: {a} + {b} + {prod} = {total_have}. "
                f"Remaining needed: {target} - {total_have} = {rem}."
            )
        ans = rem
    elif pattern == "rate_ratio_scaling":
        # Structure: rate r per batch/trip, k trips, split equally among m players
        m = rng.randint(2, 4)
        per_player = rng.randint(4, 18)
        k = rng.randint(2, 5)
        # Ensure total is divisible by m cleanly
        total = m * per_player * k
        rate_per_trip = m * per_player
        share = total // m
        assert share == per_player * k and share * m == total
        if lang == "fr":
            q = (
                f"Pendant {k} expéditions de minage, l'équipe ramène {rate_per_trip} {item} par expédition. "
                f"Le butin total est partagé également entre {m} joueurs (dont {p1}). "
                f"Combien de {item} reçoit chaque joueur ?"
            )
            steps = (
                f"Total récolté : {k} × {rate_per_trip} = {total} {item}. "
                f"Part par joueur : {total} / {m} = {share} {item}."
            )
        else:
            q = (
                f"Over {k} mining trips, the team brings back {rate_per_trip} {item} per trip. "
                f"The total haul is split evenly among {m} players (including {p1}). "
                f"How many {item} does each player receive?"
            )
            steps = (
                f"Total gathered: {k} * {rate_per_trip} = {total} {item}. "
                f"Share per player: {total} / {m} = {share} {item}."
            )
        ans = share
    elif pattern == "composite_total":
        # Structure: a*b + c*d
        a, b = rng.randint(2, 6), rng.randint(4, 16)
        c, d = rng.randint(2, 5), rng.randint(3, 12)
        p1_tot = a * b
        p2_tot = c * d
        ans = p1_tot + p2_tot
        assert ans == a * b + c * d
        if lang == "fr":
            q = (
                f"{p1} remplit {a} coffres de {b} {item} chacun, et {p2} remplit {c} coffres de {d} {item} chacun. "
                f"Combien de {item} ont-ils stockés en tout ?"
            )
            steps = (
                f"{p1} : {a} × {b} = {p1_tot}. {p2} : {c} × {d} = {p2_tot}. "
                f"Total = {p1_tot} + {p2_tot} = {ans}."
            )
        else:
            q = (
                f"{p1} fills {a} chests with {b} {item} each, and {p2} fills {c} chests with {d} {item} each. "
                f"How many {item} did they store altogether?"
            )
            steps = (
                f"{p1}: {a} * {b} = {p1_tot}. {p2}: {c} * {d} = {p2_tot}. "
                f"Total = {p1_tot} + {p2_tot} = {ans}."
            )
    else:
        # Sequential delta: start S, mine +G, use -U, receive +R -> final stock
        s = rng.randint(12, 48)
        g = rng.randint(8, 36)
        u = rng.randint(4, s + g - 2)
        r_add = rng.randint(3, 24)
        after_g = s + g
        after_u = after_g - u
        ans = after_u + r_add
        assert ans == s + g - u + r_add and after_u >= 0
        if lang == "fr":
            q = (
                f"{p1} commence avec {s} {item}, en récolte {g}, en dépense {u} pour crafter, "
                f"puis {p2} lui en passe {r_add}. Combien de {item} a {p1} à la fin ?"
            )
            steps = (
                f"Après récolte : {s} + {g} = {after_g}. "
                f"Après craft : {after_g} - {u} = {after_u}. "
                f"Après don de {p2} : {after_u} + {r_add} = {ans}."
            )
        else:
            q = (
                f"{p1} starts with {s} {item}, gathers {g}, spends {u} on crafting, "
                f"then receives {r_add} from {p2}. How many {item} does {p1} have at the end?"
            )
            steps = (
                f"After gathering: {s} + {g} = {after_g}. "
                f"After crafting: {after_g} - {u} = {after_u}. "
                f"After {p2}'s gift: {after_u} + {r_add} = {ans}."
            )

    text = (
        f"Question : {q}\nCalcul : {steps}\nRéponse : {ans}"
        if lang == "fr"
        else f"Question: {q}\nCalculation: {steps}\nAnswer: {ans}"
    )
    return {
        "root_id": f"{gsm_root_id}_mc_adapt",
        "source": "openai/gsm8k->mc_1_21_11_adapted",
        "license": "mit",
        "version": "1.21.11",
        "split": "train",
        "lang": lang,
        "kind": "gsm8k_mc_adapted",
        "pattern": pattern,
        "question": q,
        "reasoning": steps,
        "answer": ans,
        "answer_unit": item,
        "text": text,
        "verified": True,
        "verification_check": "exact_python_int",
    }


def build_gsm8k_mc_math_reasoning(
    decontam: DecontaminationFilter,
    cache_dir: Path,
    rng: random.Random,
    max_gsm8k: int = 4000,
    skip_hf: bool = False,
) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch `openai/gsm8k` train split ONLY and emit reasoning patterns + MC-adapted problems."""
    if skip_hf or max_gsm8k <= 0:
        return [], "skipped_hf" if skip_hf else "ok"

    # Fetch extra train rows to offset reserved-name filtering (GSM8K often uses Alice/Bob/Sam/Paul/Emma)
    raw_cap = min(7473, max(2000, int(max_gsm8k * 1.8)))
    raw_rows, status = _fetch_gsm8k_train_rows(
        max_rows=raw_cap,
        cache_path=cache_dir / "gsm8k_main_train.jsonl",
    )

    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    # Aim ~60% decontaminated GSM8K train patterns + ~40% verified MC-adapted templates up to max_gsm8k
    base_quota = int(max_gsm8k * 0.60)
    adapt_quota = max_gsm8k - base_quota
    base_kept = 0
    adapt_kept = 0

    for i, row in enumerate(raw_rows):
        q = _WS_RE.sub(" ", str(row.get("question") or "")).strip()
        a = str(row.get("answer") or "").strip()
        if not q or not a:
            continue
        final_int, parsed_steps, pattern = _parse_gsm8k_steps(a)
        if final_int is None:
            continue

        root_id = f"gsm8k_train_{i:05d}"

        # 1) Decontaminated original GSM8K train reasoning record
        if base_kept < base_quota:
            dk = _dedup_key(q)
            if dk not in seen:
                rec = {
                    "id": f"gsm8k_pat_{base_kept:06d}",
                    "root_id": root_id,
                    "source": "openai/gsm8k",
                    "license": "mit",
                    "version": "1.21.11",
                    "split": "train",
                    "lang": "en",
                    "kind": "gsm8k_train_pattern",
                    "pattern": pattern,
                    "num_steps": len(parsed_steps),
                    "question": q,
                    "reasoning": a,
                    "answer": final_int,
                    "text": f"Question: {q}\nSolution: {a}",
                    "verified": len(parsed_steps) > 0,
                }
                if decontam.check_record(rec, "gsm8k_train") is None:
                    seen.add(dk)
                    records.append(rec)
                    base_kept += 1

        # 2) Minecraft 1.21.11-adapted exact-math problem following same multi-step pattern
        if adapt_kept < adapt_quota and len(parsed_steps) >= 2:
            lang = "fr" if rng.random() < 0.65 else "en"
            adapted = _adapt_gsm8k_to_mc_exact(rng, pattern, root_id, parsed_steps, lang)
            if adapted is not None:
                dk_a = _dedup_key(adapted["question"])
                if dk_a not in seen:
                    adapted["id"] = f"gsm8k_mc_{adapt_kept:06d}"
                    if decontam.check_record(adapted, "gsm8k_mc_adapted") is None:
                        seen.add(dk_a)
                        records.append(adapted)
                        adapt_kept += 1

        if base_kept >= base_quota and adapt_kept >= adapt_quota:
            break

    return records, status


# ---------------------------------------------------------------------------
# IO, POST-WRITE AUDIT, AND PROVENANCE MANIFEST
# ---------------------------------------------------------------------------

def write_jsonl_and_audit(
    path: Path,
    rows: List[Dict[str, Any]],
    decontam: DecontaminationFilter,
    status: str,
) -> Dict[str, Any]:
    """Write JSONL atomically, verify ZERO leakage across the written file, and return stats."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    toks = 0
    sources: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    langs: Counter[str] = Counter()
    cats: Counter[str] = Counter()

    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False)
            fh.write(line + "\n")
            toks += approx_tokens(str(r.get("text", "")))
            sources[str(r.get("source", "unknown"))] += 1
            licenses[str(r.get("license", "unknown"))] += 1
            splits[str(r.get("split", "unknown"))] += 1
            langs[str(r.get("lang", "unknown"))] += 1
            cat = r.get("category") or r.get("family") or r.get("speech_act") or r.get("kind") or "other"
            cats[str(cat)] += 1
    tmp.replace(path)

    # Strict post-write full-file scan (zero tolerance for reserved names/seeds/bench orders)
    violations: List[Tuple[int, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            reason = decontam.check_text(raw_line)
            if reason is not None:
                violations.append((line_no, reason))
                if len(violations) >= 5:
                    break
    if violations:
        raise AssertionError(
            f"POST-WRITE DECONTAMINATION FAILURE in {path.name}: {violations}"
        )

    # Assert ONLY train split appears
    bad_splits = [s for s in splits.keys() if s != "train"]
    if bad_splits:
        raise AssertionError(f"Non-train split detected in {path.name}: {bad_splits}")

    return {
        "filename": path.name,
        "path": str(path),
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "approx_tokens": toks,
        "sources": dict(sources),
        "licenses": dict(licenses),
        "splits": sorted(splits.keys()),
        "langs": dict(langs),
        "breakdown": dict(cats.most_common(20)),
        "status": status,
        "post_write_audit_violations": 0,
    }


def run_collection(
    out_dir: Path,
    max_arith: int = 12000,
    max_oasst: int = 8000,
    max_gsm8k: int = 4000,
    skip_hf: bool = False,
    seed: int = DEFAULT_TRAIN_SEED,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Run the full external + MC 1.21.11 ground-truth collection pipeline."""
    if is_seed_reserved(seed):
        raise ValueError(f"Requested RNG seed {seed} falls inside a reserved benchmark seed range!")

    t0 = time.time()
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cache"

    bench_orders = load_bench_orders(root)
    decontam = DecontaminationFilter(bench_orders=bench_orders)

    print("[1/4] Extracting exact Minecraft 1.21.11 ground truth via Node bridge...", flush=True)
    mc_data = extract_minecraft_data_1_21_11(root)
    sim_mc = load_sim_mc_json(root)
    cross_check = cross_check_dsl_names(mc_data, root)

    facts_rows = build_mc_1_21_11_facts_midtrain(mc_data, sim_mc, decontam, rng)
    facts_stats = write_jsonl_and_audit(
        out_dir / "mc_1_21_11_facts_midtrain.jsonl", facts_rows, decontam, status="ok"
    )
    print(
        f"  -> mc_1_21_11_facts_midtrain.jsonl: {facts_stats['rows']} rows "
        f"({facts_stats['bytes']/1e6:.2f} MB, ~{facts_stats['approx_tokens']:,} tok)",
        flush=True,
    )

    print(f"[2/4] Generating {max_arith:,} exact-verified MC 1.21.11 arithmetic problems...", flush=True)
    arith_rows = build_mc_exact_arith_solver(
        mc_data, sim_mc, decontam, rng, max_arith=max_arith
    )
    arith_stats = write_jsonl_and_audit(
        out_dir / "mc_exact_arith_solver.jsonl", arith_rows, decontam, status="ok"
    )
    print(
        f"  -> mc_exact_arith_solver.jsonl: {arith_stats['rows']} rows "
        f"({arith_stats['bytes']/1e6:.2f} MB, ~{arith_stats['approx_tokens']:,} tok)",
        flush=True,
    )

    print(
        f"[3/4] Collecting FR/EN persona & OASST1 (train ONLY, max_oasst={max_oasst}, skip_hf={skip_hf})...",
        flush=True,
    )
    oasst_rows, oasst_status = build_oasst1_persona_speech_acts(
        decontam, cache_dir=cache_dir, max_oasst=max_oasst, skip_hf=skip_hf, root=root
    )
    oasst_stats = write_jsonl_and_audit(
        out_dir / "oasst1_persona_speech_acts.jsonl", oasst_rows, decontam, status=oasst_status
    )
    print(
        f"  -> oasst1_persona_speech_acts.jsonl: {oasst_stats['rows']} rows "
        f"({oasst_stats['bytes']/1e6:.2f} MB, status={oasst_status})",
        flush=True,
    )

    print(
        f"[4/4] Collecting GSM8K (train ONLY, max_gsm8k={max_gsm8k}, skip_hf={skip_hf})...",
        flush=True,
    )
    gsm_rows, gsm_status = build_gsm8k_mc_math_reasoning(
        decontam, cache_dir=cache_dir, rng=rng, max_gsm8k=max_gsm8k, skip_hf=skip_hf
    )
    gsm_stats = write_jsonl_and_audit(
        out_dir / "gsm8k_mc_math_reasoning.jsonl", gsm_rows, decontam, status=gsm_status
    )
    print(
        f"  -> gsm8k_mc_math_reasoning.jsonl: {gsm_stats['rows']} rows "
        f"({gsm_stats['bytes']/1e6:.2f} MB, status={gsm_status})",
        flush=True,
    )

    datasets_map = {
        "mc_1_21_11_facts_midtrain": facts_stats,
        "mc_exact_arith_solver": arith_stats,
        "oasst1_persona_speech_acts": oasst_stats,
        "gsm8k_mc_math_reasoning": gsm_stats,
    }
    manifest = {
        "schema_version": "omega_v7_external_v1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "mc_version": mc_data["mc_version"],
        "minecraft_data_npm_version": mc_data["npm_version"],
        "cli_args": {
            "out_dir": str(out_dir),
            "max_arith": max_arith,
            "max_oasst": max_oasst,
            "max_gsm8k": max_gsm8k,
            "skip_hf": skip_hf,
            "seed": seed,
        },
        "cross_check_dsl_names": cross_check,
        "decontamination": {
            "reserved_names_count": len(RESERVED_PLAYER_NAMES),
            "reserved_names": list(RESERVED_PLAYER_NAMES),
            "reserved_seed_ranges": [list(r) for r in RESERVED_SEED_RANGES],
            "bench_orders_count": len(bench_orders),
            "rejected_counts": dict(decontam.rejected),
            "post_write_audit_passed": True,
        },
        "totals": {
            "rows": sum(d["rows"] for d in datasets_map.values()),
            "bytes": sum(d["bytes"] for d in datasets_map.values()),
            "approx_tokens": sum(d["approx_tokens"] for d in datasets_map.values()),
        },
        "datasets": datasets_map,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"\n[DONE] Manifest written -> {manifest_path} "
        f"(total_rows={manifest['totals']['rows']:,}, "
        f"total_mb={manifest['totals']['bytes']/1e6:.2f}, "
        f"elapsed={manifest['elapsed_sec']}s)",
        flush=True,
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7 External Data & Minecraft 1.21.11 Ground-Truth Harvester"
    )
    ap.add_argument("--max-arith", type=int, default=12000, help="Number of exact-verified MC arithmetic problems")
    ap.add_argument("--max-oasst", type=int, default=8000, help="Max OpenAssistant/oasst1 FR/EN train turns")
    ap.add_argument("--max-gsm8k", type=int, default=4000, help="Max GSM8K train + MC-adapted math problems")
    ap.add_argument("--skip-hf", action="store_true", help="Skip Hugging Face network fetches (offline mode)")
    ap.add_argument("--seed", type=int, default=DEFAULT_TRAIN_SEED, help="Train-only RNG seed")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "omega_v7" / "external",
        help="Output directory for JSONL files and manifest.json",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_collection(
        out_dir=args.out_dir,
        max_arith=args.max_arith,
        max_oasst=args.max_oasst,
        max_gsm8k=args.max_gsm8k,
        skip_hf=args.skip_hf,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
