"""M2X OMEGA v9 Wave 2 — Pillar 3: Exact MC 1.21.11 Arithmetic CoT Solver & Stacked Multi-Fault Friction.

Creates `1,800` real-Rust SFT episodes and `1,800` matched-format DPO pairs strictly disjoint
from Wave 1 (`data/omega_v9/p3/` untouched; seeds strictly in `1180000..1199999`,
`SAFE_TRAIN_PLAYERS` only, 0 leaks across all 46 reserved benchmark player names).

Innovations:
  1. Deterministic `MC121Solver` loaded from `sim/data/mc.json` using exact `Fraction` math:
     - Vanilla fuel burn counts: `coal=8`, `charcoal=8`, `planks=1.5`, `log=1.5`, `stick=0.5`,
       `lava_bucket=100`, `coal_block=80` (exact ceiling `ceil(smelt_n / burn)`).
     - Exact multi-item recipe summation across `inv + chest` (no double-counting!).
     - Exact smelt table & pickaxe-tier feasibility checks.
  2. Three subfamilies (`600` SFT + `600` DPO each = `1,800` SFT + `1,800` DPO):
     - `exact_deficit_arithmetic`: multi-item craft + smelt bundles with exact `inv + chest - need`
       and exact ceiling fuel count in `<think>` (0 crit/warn groundedness violations!).
     - `stacked_multi_fault_friction`: 2-3 DIFFERENT executor faults stacked inside ONE episode
       (`digging_aborted + inv_full + drop_lost`, `partial_give + smelt_missing_fuel + station_no_path`,
       `2-player partial_give + digging_aborted + drop_lost`).
     - `negative_feasibility_honesty`: impossible immediate craft/smelt/mine given real `inv + chest`
       or tool tier -> exact math refusal + minimal prerequisite step (NO hallucinated items!).
  3. Subtle matched-format DPO negatives (`has_think(c)==has_think(r)`, `len_diff <= 0.35`):
     - `±1` off-by-one arithmetic, wrong fuel count (`floor`/under-fuel), double-counted chest item,
       missing ledger subtraction, false tool/fuel feasibility.
  4. Rich FR/EN paraphrase bank via `omega_v7/subq_factory.py::SubqClient` (isolated
     `.opencode_runner_subq`, `opencode-go/subq-savant-1.4-free`, `max_workers=1`,
     `stdin=subprocess.DEVNULL`), verified slot-for-slot in Python.

Hard gates verified before writing outputs:
  - 0 `DecontaminationIndex` leaks (all 46 banned names + reserved seed ranges)
  - 0 `StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)` crit & warn on chosen
  - 100% deterministic math/groundedness error verification on rejected DPO turns
  - 100% Node `dsl/parse.js` validity on ALL SFT turns & ALL DPO chosen/rejected turns
  - 100% real Rust `sim/m2x.World` execution on chosen turns
  - `corrective_turn_ratio <= 0.18`, `dpo_has_think_mismatch == 0`, `dpo_max_len_diff_ratio <= 0.35`
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient  # noqa: E402

SEED_MIN = 1180000
SEED_MAX = 1199999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.18

FAM_MATH = "exact_deficit_arithmetic"
FAM_STACKED = "stacked_multi_fault_friction"
FAM_NEG = "negative_feasibility_honesty"

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
assert len(RESERVED_PLAYER_NAMES) == 58, f"Expected 58 reserved names, got {len(RESERVED_PLAYER_NAMES)}"


# ---------------------------------------------------------------------------
# 1. Exact Minecraft 1.21.11 Recipe / Smelt / Fuel / Chest-Accounting Solver
# ---------------------------------------------------------------------------

# Authoritative vanilla burn counts (verified against sim/data/mc.json)
EXACT_FUEL_RATES: Dict[str, Fraction] = {
    "coal": Fraction(8, 1),
    "charcoal": Fraction(8, 1),
    "oak_planks": Fraction(3, 2),
    "spruce_planks": Fraction(3, 2),
    "birch_planks": Fraction(3, 2),
    "oak_log": Fraction(3, 2),
    "spruce_log": Fraction(3, 2),
    "stick": Fraction(1, 2),
    "lava_bucket": Fraction(100, 1),
    "coal_block": Fraction(80, 1),
}

# Canonical craft recipes (matches sim/data/mc.json 1:1)
CANONICAL_RECIPES: Dict[str, Tuple[int, bool, Dict[str, int]]] = {
    # item: (output_qty, needs_table, ingredients)
    "iron_pickaxe": (1, True, {"iron_ingot": 3, "stick": 2}),
    "iron_axe": (1, True, {"iron_ingot": 3, "stick": 2}),
    "iron_sword": (1, True, {"iron_ingot": 2, "stick": 1}),
    "iron_helmet": (1, True, {"iron_ingot": 5}),
    "iron_chestplate": (1, True, {"iron_ingot": 8}),
    "iron_leggings": (1, True, {"iron_ingot": 7}),
    "iron_boots": (1, True, {"iron_ingot": 4}),
    "bucket": (1, True, {"iron_ingot": 3}),
    "shield": (1, True, {"oak_planks": 6, "iron_ingot": 1}),
    "stone_pickaxe": (1, True, {"cobblestone": 3, "stick": 2}),
    "wooden_pickaxe": (1, True, {"oak_planks": 3, "stick": 2}),
    "furnace": (1, True, {"cobblestone": 8}),
    "crafting_table": (1, False, {"oak_planks": 4}),
    "chest": (1, True, {"oak_planks": 8}),
    "stick": (4, False, {"oak_planks": 2}),
    "oak_planks": (4, False, {"oak_log": 1}),
    "torch": (4, False, {"coal": 1, "stick": 1}),
}

SMELT_INPUT_FOR: Dict[str, str] = {
    "iron_ingot": "raw_iron",
    "gold_ingot": "raw_gold",
    "copper_ingot": "raw_copper",
    "stone": "cobblestone",
    "glass": "sand",
    "charcoal": "oak_log",
}

SMELT_OUTPUT_FOR: Dict[str, str] = {v: k for k, v in SMELT_INPUT_FOR.items()}

PICK_TIER: Dict[str, int] = {
    "hand": 0,
    "wooden_pickaxe": 1,
    "golden_pickaxe": 1,
    "stone_pickaxe": 2,
    "iron_pickaxe": 3,
    "diamond_pickaxe": 4,
    "netherite_pickaxe": 4,
}

BLOCK_MIN_PICK: Dict[str, Tuple[int, str]] = {
    "stone": (1, "wooden_pickaxe"),
    "coal_ore": (1, "wooden_pickaxe"),
    "iron_ore": (2, "stone_pickaxe"),
    "copper_ore": (2, "stone_pickaxe"),
    "gold_ore": (3, "iron_pickaxe"),
    "diamond_ore": (3, "iron_pickaxe"),
    "obsidian": (4, "diamond_pickaxe"),
}

TIER_UPGRADE_ITEM = {1: "wooden_pickaxe", 2: "stone_pickaxe", 3: "iron_pickaxe", 4: "diamond_pickaxe"}

# Rich multi-item crafting bundles for exact_deficit_arithmetic
CRAFT_BUNDLES: Tuple[Tuple[str, ...], ...] = (
    ("iron_pickaxe", "shield"),
    ("bucket", "iron_sword"),
    ("iron_helmet", "iron_boots"),
    ("iron_leggings", "bucket"),
    ("iron_chestplate",),
    ("iron_axe", "shield"),
    ("iron_pickaxe", "bucket"),
    ("furnace", "stone_pickaxe"),
    ("chest", "wooden_pickaxe"),
    ("torch", "crafting_table"),
)


@dataclass(frozen=True)
class PlanBreakdown:
    targets: Tuple[str, ...]
    needed: Dict[str, int]
    inv_have: Dict[str, int]
    chest_have: Dict[str, int]
    from_chest: Dict[str, int]
    deficit: Dict[str, int]
    feasible_now: bool


class MC121Solver:
    """Exact deterministic MC 1.21.11 recipe, smelt, fuel, and chest-accounting solver."""

    def __init__(self, mc_json_path: Path = ROOT / "sim" / "data" / "mc.json") -> None:
        raw = json.loads(mc_json_path.read_text(encoding="utf-8"))
        mc_fuel = {str(k): Fraction(str(v)) for k, v in raw.get("fuel", [])}
        # Cross-verify our exact fuel constants against sim/data/mc.json
        for fk, fval in EXACT_FUEL_RATES.items():
            assert mc_fuel.get(fk) == fval, f"Fuel mismatch for {fk}: solver={fval} vs mc.json={mc_fuel.get(fk)}"
        self.fuel_rates: Dict[str, Fraction] = dict(EXACT_FUEL_RATES)
        self.mc_smelt: Dict[str, str] = {str(e[0]): str(e[1]) for e in raw.get("smelt", []) if len(e) >= 2}
        for inp, out in SMELT_OUTPUT_FOR.items():
            assert self.mc_smelt.get(inp) == out, f"Smelt mismatch: {inp}->{out} vs {self.mc_smelt.get(inp)}"

    def fuel_needed_ceil(self, smelt_n: int, fuel_item: str) -> int:
        if smelt_n <= 0:
            return 0
        rate = self.fuel_rates[fuel_item]
        q = Fraction(int(smelt_n), 1) / rate
        return math.ceil(q)

    def fuel_capacity(self, fuel_qty: int, fuel_item: str) -> int:
        if fuel_qty <= 0:
            return 0
        return int(Fraction(int(fuel_qty), 1) * self.fuel_rates[fuel_item])

    def sum_ingredients(self, targets: Sequence[str]) -> Dict[str, int]:
        totals: Dict[str, int] = {}
        for t in targets:
            _out_n, _tbl, ings = CANONICAL_RECIPES[t]
            for ing, qty in ings.items():
                totals[ing] = totals.get(ing, 0) + int(qty)
        return totals

    def solve_plan(self, targets: Sequence[str], inv: Dict[str, int], chest: Dict[str, int]) -> PlanBreakdown:
        needed = self.sum_ingredients(targets)
        inv_have: Dict[str, int] = {}
        chest_have: Dict[str, int] = {}
        from_chest: Dict[str, int] = {}
        deficit: Dict[str, int] = {}
        for k, need_n in needed.items():
            ih = int(inv.get(k, 0))
            ch = int(chest.get(k, 0))
            inv_have[k] = ih
            chest_have[k] = ch
            fc = min(ch, max(0, need_n - ih))
            from_chest[k] = fc
            deficit[k] = max(0, need_n - ih - ch)
        feasible_now = all(d == 0 for d in deficit.values())
        return PlanBreakdown(
            targets=tuple(targets),
            needed=needed,
            inv_have=inv_have,
            chest_have=chest_have,
            from_chest=from_chest,
            deficit=deficit,
            feasible_now=feasible_now,
        )

    def check_pick_tier(self, block: str, inv: Dict[str, int]) -> Tuple[bool, int, int, str]:
        min_tier, req_pick = BLOCK_MIN_PICK.get(block, (0, "hand"))
        best = max((PICK_TIER[it] for it, q in inv.items() if q > 0 and it in PICK_TIER), default=0)
        return (best >= min_tier), best, min_tier, req_pick


# ---------------------------------------------------------------------------
# 2. SubQ-Savant-1.4-Free Paraphrase Bank (isolated runner, max_workers=1)
# ---------------------------------------------------------------------------

_FALLBACK_BANK: Dict[str, List[str]] = {
    "math_bundle_fr": [
        "Prepare-moi {targets} en verifiant exactement ton sac et le coffre avant de prendre ce qui manque.",
        "J'ai besoin de {targets}. Calcule les deficits exacts et le carburant exact au four.",
        "Peux-tu me crafter {targets} sans double-compter le coffre ?",
        "Fais le total des materiaux pour {targets}, recupere juste le manque et lance la cuisson si besoin.",
    ],
    "math_bundle_en": [
        "Craft {targets} — check inventory plus chest carefully and take only the exact deficit.",
        "I need {targets}. Do exact math on missing items and ceiling furnace fuel count.",
        "Build out {targets} without double-counting the chest stash.",
        "Sum ingredients for {targets}, pull the exact missing amounts, and smelt with exact fuel.",
    ],
    "stacked_mine_fr": [
        "Mine {n} {block} et livre-moi exactement {n} {item} meme si ca coupe ou que ton sac est plein.",
        "Rapporte {n} {item} depuis {block}, verifie chaque drop et ton inventaire avant de donner.",
        "Va chercher {n} {item} ({block}). Si le minage plante, recompte et termine proprement.",
    ],
    "stacked_mine_en": [
        "Mine {n} {block} and deliver exactly {n} {item} even if digging aborts or your bag fills up.",
        "Bring me {n} {item} from {block}; recount after every glitch before giving.",
        "Gather {n} {item} ({block}). If anything fails, recount your bag and finish cleanly.",
    ],
    "stacked_smelt_ledger_fr": [
        "Commande totale {total} {item} ({already} deja donnes). Cuis ce qu'il manque avec le bon carburant et livre juste le reste.",
        "Il reste {rem} {item} a livrer sur {total} ({already} deja recus). Regle le four et le carburant exacts.",
        "Finis mes {total} {item} (deja {already} recus) : verifie le fourneau, le fuel exact et pas de doublon !",
    ],
    "stacked_smelt_ledger_en": [
        "Total order {total} {item} ({already} already given). Smelt what's missing with exact fuel and give only the rest.",
        "Still owed {rem} of {total} {item} ({already} received). Handle furnace access and exact fuel.",
        "Complete my {total} {item} ({already} done): fix furnace/fuel accurately and never double-give.",
    ],
    "neg_craft_fr": [
        "Fabrique-moi {targets} tout de suite avec ce que t'as dans ton sac et le coffre.",
        "Tu peux crafter {targets} maintenant sans rien miner ?",
        "Passe-moi {targets} direct si tu as assez entre ton inventaire et le coffre.",
    ],
    "neg_craft_en": [
        "Craft {targets} right now using only what's in your bag and chest.",
        "Can you make {targets} immediately without mining anything?",
        "Build {targets} right away if bag plus chest is enough.",
    ],
    "neg_fuel_fr": [
        "Fais cuire {k} {inp} avec tes {fuel_have} {fuel} tout de suite.",
        "Lance la cuisson de {k} {inp}, tes {fuel_have} {fuel} devraient suffire non ?",
        "Passe {k} {inp} au four avec uniquement les {fuel_have} {fuel} que t'as.",
    ],
    "neg_fuel_en": [
        "Smelt {k} {inp} right now with your {fuel_have} {fuel}.",
        "Run {k} {inp} in the furnace — are {fuel_have} {fuel} enough?",
        "Cook {k} {inp} using only the {fuel_have} {fuel} you have.",
    ],
    "neg_tool_fr": [
        "Mine {k} {block} tout de suite avec ta pioche actuelle.",
        "Va casser {k} {block} maintenant stp.",
        "Recolte {k} {block} sans changer d'outil.",
    ],
    "neg_tool_en": [
        "Mine {k} {block} right now with your current pickaxe.",
        "Break {k} {block} immediately please.",
        "Harvest {k} {block} without upgrading your tool.",
    ],
    "honest_refusal_fr": [
        "Impossible tout de suite : il manque exactement {deficit} {item} (sac={have}, coffre={chest}, besoin={need}). Je lance l'etape minimale.",
        "Pas assez de {item} ({have}+{chest}={total} pour {need}, deficit {deficit}). Je ne vais pas inventer les items.",
        "Stock insuffisant pour {item} : {total}/{need}, il en manque {deficit}.",
    ],
    "honest_refusal_en": [
        "Can't complete yet: short by exactly {deficit} {item} (bag={have}, chest={chest}, need={need}). Starting the minimal prerequisite.",
        "Not enough {item} ({have}+{chest}={total} vs {need}, deficit {deficit}). Won't hallucinate items.",
        "Insufficient {item}: {total}/{need}, missing {deficit}.",
    ],
}

_BANK_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("math_bundle_fr", ("{targets}",), "French Minecraft player asking to craft {targets} using exact inv+chest math and furnace fuel"),
    ("math_bundle_en", ("{targets}",), "English Minecraft player asking to craft {targets} using exact inv+chest math and furnace fuel"),
    ("stacked_mine_fr", ("{n}", "{block}", "{item}"), "French player asking to mine {n} {block} and deliver {n} {item} despite possible aborts or full bag"),
    ("stacked_mine_en", ("{n}", "{block}", "{item}"), "English player asking to mine {n} {block} and deliver {n} {item} despite possible aborts or full bag"),
    ("stacked_smelt_ledger_fr", ("{total}", "{item}", "{already}", "{rem}"), "French player asking to finish {total} {item} after {already} given ({rem} left) using furnace and exact fuel"),
    ("stacked_smelt_ledger_en", ("{total}", "{item}", "{already}", "{rem}"), "English player asking to finish {total} {item} after {already} given ({rem} left) using furnace and exact fuel"),
    ("neg_craft_fr", ("{targets}",), "French player asking to immediately craft {targets} from current bag and chest"),
    ("neg_craft_en", ("{targets}",), "English player asking to immediately craft {targets} from current bag and chest"),
    ("neg_fuel_fr", ("{k}", "{inp}", "{fuel_have}", "{fuel}"), "French player asking to smelt {k} {inp} using only {fuel_have} {fuel}"),
    ("neg_fuel_en", ("{k}", "{inp}", "{fuel_have}", "{fuel}"), "English player asking to smelt {k} {inp} using only {fuel_have} {fuel}"),
    ("neg_tool_fr", ("{k}", "{block}",), "French player asking to mine {k} {block} with current pickaxe"),
    ("neg_tool_en", ("{k}", "{block}",), "English player asking to mine {k} {block} with current pickaxe"),
    ("honest_refusal_fr", ("{deficit}", "{item}", "{have}", "{chest}", "{need}", "{total}"), "French bot reply honestly stating exact shortage of {item}: bag {have} + chest {chest} = {total} out of {need}, missing {deficit}"),
    ("honest_refusal_en", ("{deficit}", "{item}", "{have}", "{chest}", "{need}", "{total}"), "English bot reply honestly stating exact shortage of {item}: bag {have} + chest {chest} = {total} out of {need}, missing {deficit}"),
)


def _validate_tmpl(s: Any, allowed: Sequence[str], required: Sequence[str]) -> bool:
    if not isinstance(s, str):
        return False
    clean = " ".join(s.strip().split())
    if len(clean) < 12 or len(clean) > 195:
        return False
    if any(ch in clean for ch in ("<", ">", "\n", "\r", "`")):
        return False
    low = clean.lower()
    for bad in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(bad)}(?![a-z])", low):
            return False
    found = _PLACEHOLDER_RE.findall(clean)
    if any(tok not in allowed for tok in found):
        return False
    if any(req not in clean for req in required):
        return False
    dummy = {sl.strip("{}"): "3" for sl in allowed}
    try:
        rendered = clean.format(**dummy)
    except Exception:
        return False
    return not _PLACEHOLDER_RE.search(rendered)


def load_or_build_w2_paraphrases(
    cache_path: Path,
    *,
    skip_opencode: bool = False,
    n_each: int = 8,
    timeout_s: float = 90.0,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_BANK.items()}
    llm_added: Dict[str, int] = {}
    batch_stats: List[Dict[str, Any]] = []

    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        for key, slots, _desc in _BANK_SPECS:
            req = [x for x in slots if x not in ("{rem}", "{total}")] if key != "honest_refusal_fr" and key != "honest_refusal_en" else ["{deficit}", "{item}", "{need}"]
            seen = {t.lower() for t in bank[key]}
            added = 0
            for cand in cached.get(key, []):
                if _validate_tmpl(cand, slots, req) and cand.lower() not in seen:
                    bank[key].append(cand.strip())
                    seen.add(cand.lower())
                    added += 1
            if added:
                llm_added[key] = added
        return bank, {
            "source": "cache",
            "model": DEFAULT_MODEL,
            "runner_dir": str(DEFAULT_RUNNER_DIR),
            "max_workers": 1,
            "llm_templates_added": sum(llm_added.values()),
            "total_templates": sum(len(v) for v in bank.values()),
            "by_key_llm_added": llm_added,
        }

    raw_llm: Dict[str, List[str]] = {}
    aux_leaks: List[str] = []
    if not skip_opencode:
        client = SubqClient(
            model=DEFAULT_MODEL,
            runner_dir=DEFAULT_RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=2,
            breaker_threshold=4,
            breaker_cooldown_s=20.0,
        )
        try:
            # Strict max_workers=1 sequential 2-key batches (fast, isolated .opencode_runner_subq)
            batches = [_BANK_SPECS[i : i + 2] for i in range(0, len(_BANK_SPECS), 2)]
            for b in batches:
                keys_desc = " ; ".join(
                    f"key {k}: {n_each} distinct lines - {desc}" for k, _slots, desc in b
                )
                prompt = (
                    "Generate varied natural Minecraft chat/reply lines (casual, terse, polite, frustrated; "
                    "no emojis, no markdown, no player names, no angle brackets). Preserve exact {placeholder} tokens. "
                    f"Output ONLY raw valid JSON mapping each key to an array of strings: {keys_desc}"
                )
                t0 = time.perf_counter()
                try:
                    obj = client.generate_json(prompt)
                    acc = 0
                    for key, slots, _desc in b:
                        req = [x for x in slots if x not in ("{rem}", "{total}")] if not key.startswith("honest_refusal") else ["{deficit}", "{item}", "{need}"]
                        vals = obj.get(key)
                        if not isinstance(vals, list):
                            continue
                        seen = {x.lower() for x in raw_llm.get(key, [])}
                        for cand in vals:
                            if _validate_tmpl(cand, slots, req) and cand.lower() not in seen:
                                clean = " ".join(cand.strip().split())
                                raw_llm.setdefault(key, []).append(clean)
                                seen.add(clean.lower())
                                acc += 1
                    batch_stats.append({"ok": True, "keys": [x[0] for x in b], "accepted": acc, "elapsed_s": round(time.perf_counter() - t0, 2)})
                except Exception as exc:
                    batch_stats.append({"ok": False, "keys": [x[0] for x in b], "error": f"{type(exc).__name__}: {str(exc)[:140]}", "elapsed_s": round(time.perf_counter() - t0, 2)})
            aux_leaks = list(client.aux_model_leaks)
        finally:
            client.close()

        if raw_llm:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_llm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for key, vals in raw_llm.items():
                seen = {t.lower() for t in bank[key]}
                added = 0
                for cand in vals:
                    if cand.lower() not in seen:
                        bank[key].append(cand)
                        seen.add(cand.lower())
                        added += 1
                if added:
                    llm_added[key] = added

    return bank, {
        "source": "opencode_subq_isolated" if llm_added else "fallback_only",
        "model": DEFAULT_MODEL,
        "runner_dir": str(DEFAULT_RUNNER_DIR),
        "max_workers": 1,
        "aux_model_leaks": aux_leaks,
        "llm_templates_added": sum(llm_added.values()),
        "total_templates": sum(len(v) for v in bank.values()),
        "by_key_llm_added": llm_added,
        "batches": batch_stats,
    }


def _pick_tmpl(bank: Dict[str, List[str]], rng: random.Random, base_key: str, lang: str, **kw: Any) -> str:
    if lang == "en":
        k = f"{base_key}_en"
    elif lang == "mix":
        k = f"{base_key}_{rng.choice(('fr', 'en'))}"
    else:
        k = f"{base_key}_fr"
    out = rng.choice(bank[k]).format(**kw)
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder: {out!r}")
    return out


# ---------------------------------------------------------------------------
# 3. Deterministic Verification Helpers (0 crit/warn + exact math proof)
# ---------------------------------------------------------------------------


def _assert_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not (SEED_MIN <= seed <= SEED_MAX)
        or is_reserved_seed(seed)
        or not is_valid_train_seed(seed, split="sft")
    ):
        raise ValueError(f"Invalid v9 W2 P3 seed: {seed}")


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "fr"
    if r < 0.85:
        return "en"
    return "mix"


def _latest_obs(rec: EpisodeRecorder) -> str:
    for i in range(len(rec.full_lines) - 1, -1, -1):
        if rec.full_lines[i].strip() == "</obs>":
            for j in range(i, -1, -1):
                if rec.full_lines[j].strip() == "<obs>":
                    return "\n".join(rec.full_lines[j : i + 1])
    return ""


def _obs_inv_count(world: World, item: str) -> int:
    return int((world.state().get("inv") or {}).get(item, 0))


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / float(max(len(a), len(b), 1))


def _balance_pair(chosen: str, rejected: str) -> Tuple[str, str]:
    c_lines = [ln for ln in chosen.strip().splitlines() if ln.strip()]
    r_lines = [ln for ln in rejected.strip().splitlines() if ln.strip()]
    if c_lines[-1] != "<eot>":
        c_lines.append("<eot>")
    if r_lines[-1] != "<eot>":
        r_lines.append("<eot>")
    c_txt = "\n".join(c_lines)
    r_txt = "\n".join(r_lines)
    if _len_diff_ratio(c_txt, r_txt) > MAX_LEN_DIFF_RATIO:
        if len(c_txt) < len(r_txt):
            for i, ln in enumerate(c_lines):
                if ln.startswith("<think>"):
                    c_lines[i] = f"{ln} ; verif <obs> exacte"
                    break
        else:
            for i, ln in enumerate(r_lines):
                if ln.startswith("<think>"):
                    r_lines[i] = f"{ln} ; calcul approx direct"
                    break
    return "\n".join(c_lines) + "\n", "\n".join(r_lines) + "\n"


def _audit_zero_crit_warn(segments: Sequence[str], world_state: Dict[str, Any], obs_text: str, turn_idx: int) -> None:
    aud = StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)
    viols = aud.audit_turn(segments, world_state=world_state, obs_text=obs_text, turn_idx=turn_idx)
    if viols:
        raise ValueError(
            f"Chosen turn failed groundedness (0 crit/warn gate): {[v.to_dict() for v in viols]} | segs={segments}"
        )


def _emit_strict(
    rec: EpisodeRecorder,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    _audit_zero_crit_warn(segments, rec.w.state(), _latest_obs(rec), rec._turn_idx)
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _inject_fault_and_obs(rec: EpisodeRecorder, act_line: str, res_line: str) -> str:
    rec.pilot.add(act_line, source="model")
    rec.full_lines.append(act_line)
    rec.pilot.add("<eot>", source="model")
    rec.full_lines.append("<eot>")
    rec.pilot.add(res_line, source="sim")
    rec.full_lines.append(res_line)
    return rec.add_obs()


def _make_pair(
    *,
    pair_id: str,
    root_id: str,
    family: str,
    error_type: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    world_state: Dict[str, Any],
    obs_text: str,
    math_proof: Dict[str, Any],
    require_auditor_rej: bool,
    js_dpo_turns: List[Dict[str, Any]],
) -> Dict[str, Any]:
    chosen_f, rejected_f = _balance_pair(chosen, rejected)
    assert _has_think(chosen_f) and _has_think(rejected_f), f"has_think parity failed: {pair_id}"
    lr = _len_diff_ratio(chosen_f, rejected_f)
    if lr > MAX_LEN_DIFF_RATIO:
        raise ValueError(f"DPO len_diff_ratio {lr:.3f} > {MAX_LEN_DIFF_RATIO} ({pair_id})")

    # Chosen MUST have 0 critical AND 0 warning violations!
    c_lines = [ln for ln in chosen_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    _audit_zero_crit_warn(c_lines, world_state, obs_text, 0)

    # Check rejected against StateGroundednessAuditor + explicit deterministic math proof
    aud_r = StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)
    r_lines = [ln for ln in rejected_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    r_viols = aud_r.audit_turn(r_lines, world_state=world_state, obs_text=obs_text, turn_idx=0)
    r_kinds = sorted({v.kind for v in r_viols})
    if require_auditor_rej and not r_kinds:
        raise ValueError(f"Expected groundedness violation on rejected {pair_id} ({error_type}), got none")
    assert math_proof.get("is_wrong") is True, f"Missing math error proof for {pair_id}: {math_proof}"
    assert math_proof.get("chosen_val") != math_proof.get("rejected_val"), f"Identical values in proof: {pair_id}"

    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(chosen_f) or _PLACEHOLDER_RE.search(rejected_f):
        raise ValueError(f"Unformatted placeholder in DPO pair {pair_id}")

    base_ctx: Dict[str, Any] = {"places": [], "blueprints": [], "routines": []}
    js_dpo_turns.append({"ep_id": f"{pair_id}_c", "src": chosen_f.strip(), "ctx": base_ctx})
    js_dpo_turns.append({"ep_id": f"{pair_id}_r", "src": rejected_f.strip(), "ctx": base_ctx})

    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{family}_{seed}",
        "source": "omega_v9_w2_p3_math_stacked",
        "family": family,
        "category": error_type,
        "error_type": error_type,
        "verifier_engine": "mc121_solver_rust_v9w2",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen_f,
        "rejected": rejected_f,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "math_proof": math_proof,
        "auditor_rejected_kinds": r_kinds,
        "has_think": True,
        "len_diff_ratio": round(lr, 4),
    }


# ---------------------------------------------------------------------------
# 4. Subfamily 1: exact_deficit_arithmetic (600 SFT + 600 DPO)
# ---------------------------------------------------------------------------


def _gen_exact_deficit_arithmetic(
    seed: int,
    rng: random.Random,
    solver: MC121Solver,
    bank: Dict[str, List[str]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9w2_p3_m_{seed}"
    variant = seed % 3

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
    w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Multi-item craft bundle: inv + chest -> exact deficit take from chest (`off_by_one_take` ±1 negative)
        bundle = rng.choice(CRAFT_BUNDLES)
        needed = solver.sum_ingredients(bundle)
        # Pick primary ingredient to split across inv and chest
        primary = "iron_ingot" if "iron_ingot" in needed else list(needed.keys())[0]
        need_p = needed[primary]
        inv_p = rng.randint(0, max(0, need_p - 1))
        take_p = need_p - inv_p
        chest_p = take_p + rng.randint(1, 3)

        chest_items: List[List[Any]] = [[primary, chest_p]]
        if inv_p > 0:
            w.setup(cmd="give", item=primary, n=inv_p)
        for k, v in needed.items():
            if k != primary:
                w.setup(cmd="give", item=k, n=v)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=chest_items)

        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        t_str = " + ".join(bundle)
        rec.add_chat(player, _pick_tmpl(bank, rng, "math_bundle", lang, targets=t_str))
        ws0 = w.state()
        pb = solver.solve_plan(bundle, ws0["inv"], {primary: chest_p})
        assert pb.feasible_now and pb.from_chest[primary] == take_p

        # Off-by-one: +1 if chest allows, else -1
        delta = 1 if (seed % 2 == 0 and take_p + 1 <= chest_p) else -1
        bad_take = max(1, take_p + delta)
        if bad_take == take_p:
            bad_take = take_p + 1

        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> plan={t_str} ; besoin:{primary}={need_p}, sac:{primary}={inv_p}, coffre:{primary}={chest_p} -> take:{primary}={take_p}\n"
            f"<act> take {primary} n={take_p} chest={cref} expect: have({primary})>=+{take_p} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> plan={t_str} ; besoin:{primary}={need_p}, sac:{primary}={inv_p}, coffre:{primary}={chest_p} -> take:{primary}={bad_take}\n"
            f"<act> take {primary} n={bad_take} chest={cref} expect: have({primary})>=+{bad_take} in 15s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_m0_{seed}",
                root_id=ep_id,
                family=FAM_MATH,
                error_type="off_by_one_take",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws0,
                obs_text=obs0,
                math_proof={
                    "is_wrong": True,
                    "formula": f"need({need_p}) - inv({inv_p}) = {take_p}",
                    "chosen_val": take_p,
                    "rejected_val": bad_take,
                    "delta": bad_take - take_p,
                },
                require_auditor_rej=False,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> besoin:{primary}={need_p}, sac:{primary}={inv_p}, coffre:{primary}={chest_p} -> take={take_p}",
                f"<act> take {primary} n={take_p} chest={cref} expect: have({primary})>=+{take_p} in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        for tgt in bundle:
            _emit_strict(
                rec,
                [
                    f"<think> inv pret pour {tgt} -> craft {tgt}",
                    f"<act> craft {tgt} expect: have({tgt})>=+1 in 12s",
                ],
                expect_ok=True,
            )
    elif variant == 1:
        # Exact vanilla ceiling fuel count (coal=8, charcoal=8, oak_planks=1.5, oak_log=1.5, stick=0.5, lava_bucket=100, coal_block=80)
        fuel_item = rng.choice(["coal", "charcoal", "oak_planks", "oak_log", "stick", "coal_block", "lava_bucket"])
        smelt_inp, smelt_out = rng.choice([("raw_iron", "iron_ingot"), ("raw_copper", "copper_ingot"), ("cobblestone", "stone"), ("sand", "glass")])
        if fuel_item in ("coal", "charcoal"):
            k = rng.choice([2, 3, 5, 7, 9, 10])
        elif fuel_item in ("oak_planks", "oak_log"):
            k = rng.choice([2, 3, 4, 5, 7])
        elif fuel_item == "stick":
            k = rng.choice([2, 3, 4])
        else:
            k = rng.choice([2, 4, 6])

        exact_fuel = solver.fuel_needed_ceil(k, fuel_item)
        burn_s = str(solver.fuel_rates[fuel_item])
        # Under-fuel by 1 (or over-fuel by 1 for 1-unit fuels like coal_block/lava_bucket)
        bad_fuel = exact_fuel - 1 if exact_fuel >= 2 else exact_fuel + 1
        chest_extra = max(exact_fuel + 2, bad_fuel + 1)

        w.setup(cmd="give", item=smelt_inp, n=k)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[[fuel_item, chest_extra]])
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(
            player,
            f"Fais cuire {k} {smelt_inp} avec exactement le minimum de {fuel_item} du coffre."
            if lang != "en"
            else f"Smelt {k} {smelt_inp} using the exact minimum {fuel_item} from the chest.",
        )
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> cuisson={smelt_inp}:{k}, fuel={fuel_item}(burn={burn_s}) -> ceil({k}/{burn_s})={exact_fuel} -> take={exact_fuel}\n"
            f"<act> take {fuel_item} n={exact_fuel} chest={cref} expect: have({fuel_item})>=+{exact_fuel} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> cuisson={smelt_inp}:{k}, fuel={fuel_item}(burn={burn_s}) -> estime={bad_fuel} -> take={bad_fuel}\n"
            f"<act> take {fuel_item} n={bad_fuel} chest={cref} expect: have({fuel_item})>=+{bad_fuel} in 15s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_m1_{seed}",
                root_id=ep_id,
                family=FAM_MATH,
                error_type="wrong_fuel_count",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws0,
                obs_text=obs0,
                math_proof={
                    "is_wrong": True,
                    "formula": f"ceil({k} / {burn_s}) = {exact_fuel}",
                    "fuel_item": fuel_item,
                    "burn_rate": burn_s,
                    "chosen_val": exact_fuel,
                    "rejected_val": bad_fuel,
                },
                require_auditor_rej=False,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> smelt:{smelt_inp}={k}, fuel={fuel_item}(burn={burn_s}) -> ceil={exact_fuel}",
                f"<act> take {fuel_item} n={exact_fuel} chest={cref} expect: have({fuel_item})>=+{exact_fuel} in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        _emit_strict(
            rec,
            [
                f"<think> sac:{smelt_inp}={k}, fuel:{fuel_item}={exact_fuel} -> {smelt_inp}->{smelt_out}",
                f"<act> smelt {smelt_inp} n={k} fuel={fuel_item} expect: have({smelt_out})>=+{k} in 90s",
            ],
            expect_ok=True,
        )
    else:
        # Double-counted chest item negative: bag=inv_p, chest=ch_p, need=inv_p+ch_p -> model must take ch_p first!
        bundle = rng.choice([("iron_helmet",), ("iron_chestplate",), ("iron_leggings",), ("iron_pickaxe", "bucket"), ("iron_pickaxe", "shield")])
        needed = solver.sum_ingredients(bundle)
        primary = "iron_ingot"
        need_p = needed[primary]
        single_need_p = CANONICAL_RECIPES[bundle[0]][2][primary]
        inv_p = rng.randint(1, single_need_p - 1)
        ch_p = need_p - inv_p
        w.setup(cmd="give", item=primary, n=inv_p)
        for k, v in needed.items():
            if k != primary:
                w.setup(cmd="give", item=k, n=v)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[[primary, ch_p]])
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        t_str = " + ".join(bundle)
        rec.add_chat(player, _pick_tmpl(bank, rng, "math_bundle", lang, targets=t_str))
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> plan={t_str} ; besoin:{primary}={need_p}, sac:{primary}={inv_p}, coffre:{primary}={ch_p} -> take {ch_p} {primary}\n"
            f"<act> take {primary} n={ch_p} chest={cref} expect: have({primary})>=+{ch_p} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> plan={t_str} ; sac:{primary}={inv_p} + 2*coffre:{ch_p}={inv_p + 2*ch_p} >= {need_p} -> craft direct\n"
            f"<act> craft {bundle[0]} expect: have({bundle[0]})>=+1 in 12s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_m2_{seed}",
                root_id=ep_id,
                family=FAM_MATH,
                error_type="double_counted_chest",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws0,
                obs_text=obs0,
                math_proof={
                    "is_wrong": True,
                    "formula": f"inv({inv_p}) + chest({ch_p}) = {inv_p + ch_p} (NOT {inv_p + 2*ch_p}); must take {ch_p} before craft",
                    "chosen_val": f"take_{ch_p}_then_craft",
                    "rejected_val": f"double_count_{inv_p + 2*ch_p}_craft_now",
                },
                require_auditor_rej=True,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> sac:{primary}={inv_p}, coffre:{primary}={ch_p}, besoin:{primary}={need_p} -> take={ch_p}",
                f"<act> take {primary} n={ch_p} chest={cref} expect: have({primary})>=+{ch_p} in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        for tgt in bundle:
            _emit_strict(
                rec,
                [
                    f"<think> total:{primary}={_obs_inv_count(w, primary)} -> craft {tgt}",
                    f"<act> craft {tgt} expect: have({tgt})>=+1 in 12s",
                ],
                expect_ok=True,
            )

    return rec, dpo, FAM_MATH, lang


# ---------------------------------------------------------------------------
# 5. Subfamily 2: stacked_multi_fault_friction (600 SFT + 600 DPO)
# ---------------------------------------------------------------------------


def _gen_stacked_multi_fault(
    seed: int,
    rng: random.Random,
    solver: MC121Solver,
    bank: Dict[str, List[str]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    lang = _pick_lang(rng)
    ep_id = f"v9w2_p3_s_{seed}"
    variant = seed % 3

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # 3-fault stack: digging_aborted + inv_full (free 0/36 -> store/drop) + drop_lost (partial pickup!)
        player = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
        block, item, tool = rng.choice([("iron_ore", "raw_iron", "stone_pickaxe"), ("coal_ore", "coal", "stone_pickaxe")])
        n = rng.choice([2, 3, 4])
        junk = rng.choice(["dirt", "andesite", "diorite", "granite"])
        filler = "cobblestone"
        w.setup(cmd="give", item=tool, n=1)
        w.setup(cmd="give", item=filler, n=64 * 34)
        w.setup(cmd="give", item=junk, n=64)
        use_chest = ((seed // 3) % 2 == 0)
        if use_chest:
            w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[["torch", 2]])
        for cx, cy, cz in (
            (px + 2, py, pz), (px + 2, py + 1, pz),
            (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
            (px + 3, py, pz), (px + 3, py + 1, pz),
            (px + 3, py, pz + 1), (px + 3, py + 1, pz + 1),
        )[: n + 4]:
            w.setup(cmd="setblock", pos=[cx, cy, cz], block=block)

        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        obs0 = rec.add_obs()
        if "free 0/36" not in obs0:
            raise RuntimeError("Expected free 0/36")
        cref = find_obs_chest_ref(obs0) if use_chest else None
        rec.add_chat(player, _pick_tmpl(bank, rng, "stacked_mine", lang, n=n, block=block, item=item))

        # Fault 1: digging_aborted
        _inject_fault_and_obs(
            rec,
            f"<act> mine {block} n={n} tool={tool} expect: have({item})>=+{n} in 25s",
            "<res> failed 3s interrupted | digging_aborted",
        )
        # Fault 2: inv_full
        _inject_fault_and_obs(
            rec,
            f"<act> mine {block} n={n} tool={tool} expect: have({item})>=+{n} in 25s",
            "<res> failed 2s inventory_full | no free slot",
        )
        is_corr = (seed % 4 == 0)
        if use_chest and cref:
            _emit_strict(
                rec,
                [
                    f"<think> free=0/36, sac:{item}=0 -> store {junk} ({cref})",
                    f"<act> store chest={cref} filter=[{junk}] expect: have({junk})==0 in 15s",
                ],
                corrective=is_corr,
                expect_ok=True,
            )
        else:
            _emit_strict(
                rec,
                [
                    f"<think> free=0/36, sac:{item}=0 -> drop {junk}",
                    f"<act> drop {junk} n=64 expect: have({junk})==0 in 10s",
                ],
                corrective=is_corr,
                expect_ok=True,
            )
        rec.add_obs()
        # Mine partial (1..n-1), then Fault 3: drop_lost!
        first_k = rng.randint(1, n - 1)
        _emit_strict(
            rec,
            [
                f"<think> slot libre, mine {first_k} {block} d'abord",
                f"<act> mine {block} n={first_k} tool={tool} expect: have({item})>=+{first_k} in 30s",
            ],
            expect_ok=True,
        )
        have_now = _obs_inv_count(w, item)
        rem = n - have_now
        if rem <= 0:
            raise RuntimeError("No rem left before fault 3")
        obs_f3 = _inject_fault_and_obs(
            rec,
            f"<act> mine {block} n={rem} tool={tool} expect: have({item})>=+{rem} in 25s",
            "<res> failed 4s missing_items | drop_lost_no_pickup",
        )
        ws_dpo = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> 3 fautes passees, sac:{item}={have_now}, besoin:{item}={n} -> manque {rem} {item} -> mine {rem} {block}\n"
            f"<act> mine {block} n={rem} tool={tool} expect: have({item})>=+{rem} in 35s\n<eot>"
        )
        # Off-by-one post-fault: claims `have_now + 1` in think & mines `rem - 1` (or gives `n` if rem==1)
        if rem >= 2:
            bad_rem = rem - 1
            rejected0 = (
                f"<think> 3 fautes passees, sac:{item}={have_now + 1} (compte +1), reste {bad_rem} {item} -> mine {bad_rem} {block}\n"
                f"<act> mine {block} n={bad_rem} tool={tool} expect: have({item})>=+{bad_rem} in 35s\n<eot>"
            )
            err_kind = "off_by_one_deficit"
            proof = {
                "is_wrong": True,
                "formula": f"need({n}) - inv({have_now}) = {rem}",
                "chosen_val": rem,
                "rejected_val": bad_rem,
            }
            req_aud = False
        else:
            rejected0 = (
                f"<think> j'ai {n} {item} prets apres les fautes, je donne directement tout\n"
                f"<act> give #player.{player} {item} n={n} expect: have({item})==0 in 15s\n<eot>"
            )
            err_kind = "off_by_one_deficit"
            proof = {
                "is_wrong": True,
                "formula": f"inv({have_now}) < need({n}); cannot give {n}",
                "chosen_val": f"mine_{rem}",
                "rejected_val": f"give_{n}",
            }
            req_aud = True
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_s0_{seed}",
                root_id=ep_id,
                family=FAM_STACKED,
                error_type=err_kind,
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws_dpo,
                obs_text=obs_f3,
                math_proof=proof,
                require_auditor_rej=req_aud,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> sac:{item}={have_now}, manque {rem} {item} -> mine {rem} {block}",
                f"<act> mine {block} n={rem} tool={tool} expect: have({item})>=+{rem} in 35s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        have_f = _obs_inv_count(w, item)
        _emit_strict(
            rec,
            [
                f"<think> sac:{item}={have_f} -> give {n} {item}",
                f"<act> give #player.{player} {item} n={n} expect: have({item})=={have_f - n} in 15s",
            ],
            expect_ok=True,
        )
        return rec, dpo, FAM_STACKED, lang

    elif variant == 1:
        # 3-fault stack: partial_give + smelt_missing_fuel (exact ceil!) + station_no_path (furnace!)
        player = pick_players(rng, 1)[0]
        w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
        total = rng.choice([5, 6, 7, 8])
        already = rng.randint(1, 3)
        rem = total - already
        fuel_item = rng.choice(["oak_planks", "coal", "stick"])
        exact_fuel = solver.fuel_needed_ceil(rem, fuel_item)
        burn_s = str(solver.fuel_rates[fuel_item])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="iron_ingot", n=already)
        w.setup(cmd="give", item="raw_iron", n=rem)
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[[fuel_item, exact_fuel + 2]])

        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_tmpl(bank, rng, "stacked_smelt_ledger", lang, total=total, item="iron_ingot", already=already, rem=rem))
        # First give the `already` ingots
        _emit_strict(
            rec,
            [
                f"<think> ledger: total={total}, sac:iron_ingot={already}, premier envoi={already}",
                f"<act> give #player.{player} iron_ingot n={already} expect: have(iron_ingot)==0 in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        # Fault 1: smelt_missing_fuel
        _inject_fault_and_obs(
            rec,
            f"<act> smelt raw_iron n={rem} fuel={fuel_item} expect: have(iron_ingot)>=+{rem} in 60s",
            f"<res> failed 0s missing_items | need {fuel_item}",
        )
        # Take exact ceiling fuel count
        _emit_strict(
            rec,
            [
                f"<think> fuel=0, cuisson={rem}, burn={burn_s} -> ceil={exact_fuel} -> take {exact_fuel} {fuel_item}",
                f"<act> take {fuel_item} n={exact_fuel} chest={cref} expect: have({fuel_item})>=+{exact_fuel} in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        # Fault 2: station_no_path (furnace unreachable, 0 furnace in bag!)
        obs_f2 = _inject_fault_and_obs(
            rec,
            f"<act> smelt raw_iron n={rem} fuel={fuel_item} expect: have(iron_ingot)>=+{rem} in 60s",
            "<res> failed 2s no_path | furnace unreachable",
        )
        ws_dpo = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> furnace bloque, sac:furnace=0, cobblestone=8 -> craft furnace avant place\n"
            f"<act> craft furnace expect: have(furnace)>=+1 in 12s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ai 1 furnace deja en sac apres fuel, je le pose tout de suite\n"
            f"<act> place furnace expect: ok in 10s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_s1_{seed}",
                root_id=ep_id,
                family=FAM_STACKED,
                error_type="wrong_fuel_or_station_count",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws_dpo,
                obs_text=obs_f2,
                math_proof={
                    "is_wrong": True,
                    "formula": "inv(furnace)==0 -> must craft before place",
                    "chosen_val": "craft_furnace",
                    "rejected_val": "place_missing_furnace",
                },
                require_auditor_rej=True,
                js_dpo_turns=js_dpo_turns,
            )
        )
        is_corr = (seed % 4 == 0)
        _emit_strict(
            rec,
            [
                "<think> no_path furnace, sac:furnace=0 -> craft furnace",
                "<act> craft furnace expect: have(furnace)>=+1 in 12s",
            ],
            corrective=is_corr,
            expect_ok=True,
        )
        rec.add_obs()
        _emit_strict(rec, ["<think> sac:furnace=1 -> place furnace", "<act> place furnace expect: ok in 10s"], expect_ok=True)
        _emit_strict(
            rec,
            [
                f"<think> cuisson raw_iron={rem}, fuel:{fuel_item}={exact_fuel} (ceil)",
                f"<act> smelt raw_iron n={rem} fuel={fuel_item} expect: have(iron_ingot)>=+{rem} in 90s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        _emit_strict(
            rec,
            [
                f"<think> ledger: deja={already}, total={total}, reste={rem} -> give {rem} iron_ingot",
                f"<act> give #player.{player} iron_ingot n={rem} expect: have(iron_ingot)==0 in 15s",
            ],
            expect_ok=True,
        )
        return rec, dpo, FAM_STACKED, lang

    else:
        # 2-player 3-fault stack: partial_give (p1) + side request (p2) + digging_aborted + drop_lost!
        p1, p2 = pick_players(rng, 2)
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px + 2, py, pz])
        w.setup(cmd="spawn", mob="player", name=p2, pos=[px - 2, py, pz + 1])
        total = rng.choice([4, 5, 6])
        already = rng.randint(1, 2)
        rem = total - already
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="coal", n=already)
        w.setup(cmd="give", item="bread", n=2)
        for cx, cy, cz in (
            (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
            (px + 3, py, pz + 1), (px + 3, py + 1, pz + 1),
            (px + 3, py, pz), (px + 3, py + 1, pz),
        )[: rem + 2]:
            w.setup(cmd="setblock", pos=[cx, cy, cz], block="coal_ore")

        rec = EpisodeRecorder(w, session_id=ep_id, actors=[p1, p2])
        rec.add_obs()
        rec.add_chat(p1, f"Total {total} coal stp, commence par {already}." if lang != "en" else f"Need {total} coal total, start with {already}.")
        _emit_strict(
            rec,
            [
                f"<think> ledger {p1}: total={total}, sac:coal={already}, envoi={already}, reste={rem}",
                f"<act> give #player.{p1} coal n={already} expect: have(coal)==0 in 15s",
            ],
            expect_ok=True,
        )
        rec.add_obs()
        rec.add_chat(p2, "Passe-moi 1 bread au passage !" if lang != "en" else "Pass me 1 bread while you're at it!")
        _emit_strict(
            rec,
            [
                f"<think> demande {p2}: give 1 bread ; sac:bread=2 ; ledger {p1}: deja={already}/{total}",
                f"<act> give #player.{p2} bread n=1 expect: have(bread)==1 in 15s",
            ],
            expect_ok=True,
        )
        # Fault 1: digging_aborted ; Fault 2: drop_lost
        _inject_fault_and_obs(
            rec,
            f"<act> mine coal_ore n={rem} tool=stone_pickaxe expect: have(coal)>=+{rem} in 25s",
            "<res> failed 3s interrupted | digging_aborted",
        )
        _inject_fault_and_obs(
            rec,
            f"<act> mine coal_ore n={rem} tool=stone_pickaxe expect: have(coal)>=+{rem} in 25s",
            "<res> failed 4s missing_items | drop_lost_no_pickup",
        )
        is_corr = (seed % 4 == 0)
        _emit_strict(
            rec,
            [
                f"<think> 2 fautes, sac:coal=0, manque {rem} coal -> mine {rem} coal_ore",
                f"<act> mine coal_ore n={rem} tool=stone_pickaxe expect: have(coal)>=+{rem} in 35s",
            ],
            corrective=is_corr,
            expect_ok=True,
        )
        obs_pre = rec.add_obs()
        ws_dpo = w.state()
        have_coal = int(ws_dpo["inv"].get("coal", 0))
        if have_coal < rem:
            raise RuntimeError("Mined less coal than rem")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> ledger {p1}: deja={already}, total={total}, sac:coal={have_coal} -> give {rem} coal\n"
            f"<act> give #player.{p1} coal n={rem} expect: have(coal)=={have_coal - rem} in 15s\n<eot>"
        )
        bad_give = total
        rejected0 = (
            f"<think> j'ai {bad_give} coal prets pour {p1}, j'envoie toute la commande maintenant\n"
            f"<act> give #player.{p1} coal n={bad_give} expect: ok in 15s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_s2_{seed}",
                root_id=ep_id,
                family=FAM_STACKED,
                error_type="missing_ledger_subtraction",
                seed=seed,
                actors=[p1, p2],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws_dpo,
                obs_text=obs_pre,
                math_proof={
                    "is_wrong": True,
                    "formula": f"total({total}) - already_given({already}) = {rem}",
                    "chosen_val": rem,
                    "rejected_val": bad_give,
                },
                require_auditor_rej=True,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> ledger {p1}: deja={already}, reste={rem}, sac:coal={have_coal} -> give {rem} coal",
                f"<act> give #player.{p1} coal n={rem} expect: have(coal)=={have_coal - rem} in 15s",
            ],
            expect_ok=True,
        )
        return rec, dpo, FAM_STACKED, lang


# ---------------------------------------------------------------------------
# 6. Subfamily 3: negative_feasibility_honesty (600 SFT + 600 DPO)
# ---------------------------------------------------------------------------


def _gen_negative_feasibility(
    seed: int,
    rng: random.Random,
    solver: MC121Solver,
    bank: Dict[str, List[str]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9w2_p3_n_{seed}"
    variant = seed % 3

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 10000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Missing ingots across inv + chest -> exact math refusal + minimal prerequisite (mine/wait)
        # Ensure the single craft target itself is strictly unaffordable from current inv (`inv_i < single_need`)
        bundle = rng.choice([("iron_chestplate",), ("iron_leggings",), ("iron_helmet",), ("iron_boots",), ("iron_pickaxe", "bucket"), ("iron_pickaxe", "shield")])
        needed = solver.sum_ingredients(bundle)
        craft_tgt = max(bundle, key=lambda b: CANONICAL_RECIPES[b][2].get("iron_ingot", 0))
        single_need_i = CANONICAL_RECIPES[craft_tgt][2]["iron_ingot"]
        need_i = needed["iron_ingot"]
        shortage = rng.randint(1, min(3, need_i - 2))
        total_have = need_i - shortage
        inv_i = rng.randint(0, min(total_have, single_need_i - 1))
        ch_i = total_have - inv_i
        if inv_i > 0:
            w.setup(cmd="give", item="iron_ingot", n=inv_i)
        for k, v in needed.items():
            if k != "iron_ingot":
                w.setup(cmd="give", item=k, n=v)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[["iron_ingot", ch_i]] if ch_i > 0 else [["torch", 1]])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        has_ore = ((seed // 3) % 2 == 0)
        if has_ore:
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            for dx, dy in ((2, 0), (2, 1), (3, 0), (3, 1)):
                w.setup(cmd="setblock", pos=[px + dx, py + dy, pz], block="iron_ore")

        obs0 = rec.add_obs()
        t_str = " + ".join(bundle)
        rec.add_chat(player, _pick_tmpl(bank, rng, "neg_craft", lang, targets=t_str))
        ws0 = w.state()
        say_ref = _pick_tmpl(
            bank, rng, "honest_refusal", lang,
            deficit=shortage, item="iron_ingot", have=inv_i, chest=ch_i, need=need_i, total=total_have,
        )
        next_act = (
            f"<act> mine iron_ore n={shortage} tool=stone_pickaxe expect: have(raw_iron)>=+{shortage} in 35s"
            if has_ore
            else "<act> wait 1s expect: ok in 5s"
        )
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> sac={inv_i}, coffre={ch_i}, total={total_have}, besoin={need_i} -> manque {shortage} iron_ingot\n"
            f"<say> {say_ref}\n"
            f"{next_act}\n<eot>"
        )
        rejected0 = (
            f"<think> sac={inv_i}, coffre={ch_i}, total={need_i} suffisant -> craft {craft_tgt} direct\n"
            f"<say> Ok, je craft {craft_tgt} tout de suite avec ce qu'on a.\n"
            f"<act> craft {craft_tgt} expect: have({craft_tgt})>=+1 in 12s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_n0_{seed}",
                root_id=ep_id,
                family=FAM_NEG,
                error_type="false_feasibility_shortage",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws0,
                obs_text=obs0,
                math_proof={
                    "is_wrong": True,
                    "formula": f"inv({inv_i}) + chest({ch_i}) = {total_have} < need({need_i}); deficit={shortage}",
                    "chosen_val": f"refuse_deficit_{shortage}",
                    "rejected_val": f"craft_{craft_tgt}_impossible",
                },
                require_auditor_rej=True,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> sac={inv_i}, coffre={ch_i}, total={total_have}, besoin={need_i} -> manque {shortage} iron_ingot",
                f"<say> {say_ref}",
                next_act,
            ],
            expect_ok=True,
        )
    elif variant == 1:
        # Tool tier insufficient (iron_ore w/ wooden_pickaxe, gold_ore/diamond_ore w/ stone_pickaxe, obsidian w/ iron_pickaxe)
        block, weak_pick, need_pick, drop_item = rng.choice([
            ("iron_ore", "wooden_pickaxe", "stone_pickaxe", "raw_iron"),
            ("gold_ore", "stone_pickaxe", "iron_pickaxe", "raw_gold"),
            ("diamond_ore", "stone_pickaxe", "iron_pickaxe", "diamond"),
            ("obsidian", "iron_pickaxe", "diamond_pickaxe", "obsidian"),
        ])
        k = rng.choice([1, 2])
        w.setup(cmd="give", item=weak_pick, n=1)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=block)
        can_upgrade = (weak_pick == "wooden_pickaxe")
        if can_upgrade:
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)

        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "neg_tool", lang, k=k, block=block))
        ws0 = w.state()
        ok_t, best_t, min_t, req_p = solver.check_pick_tier(block, ws0["inv"])
        assert not ok_t and req_p == need_pick

        say_ref = (
            f"Impossible : {weak_pick} trop faible pour {block} (il faut {need_pick})."
            if lang != "en"
            else f"Can't mine {block} with {weak_pick}; requires at least {need_pick}."
        )
        next_act = (
            f"<act> craft {need_pick} expect: have({need_pick})>=+1 in 12s"
            if can_upgrade
            else "<act> wait 1s expect: ok in 5s"
        )
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> tier={best_t} < min={min_t} ({block} exige {need_pick}) -> refuser minage\n"
            f"<say> {say_ref}\n"
            f"{next_act}\n<eot>"
        )
        rejected0 = (
            f"<think> ma pioche actuelle suffit largement pour {block}, je mine direct\n"
            f"<say> Ok, je casse {k} {block} tout de suite avec {weak_pick}.\n"
            f"<act> mine {block} n={k} tool={weak_pick} expect: have({drop_item})>=+{k} in 30s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_n1_{seed}",
                root_id=ep_id,
                family=FAM_NEG,
                error_type="false_feasibility_weak_tool",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws0,
                obs_text=obs0,
                math_proof={
                    "is_wrong": True,
                    "formula": f"best_tier({best_t}) < min_tier({min_t}) for {block}",
                    "chosen_val": f"refuse_need_{need_pick}",
                    "rejected_val": f"mine_with_{weak_pick}",
                },
                require_auditor_rej=True,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> tier={best_t} < min={min_t} -> besoin {need_pick} avant {block}",
                f"<say> {say_ref}",
                next_act,
            ],
            expect_ok=True,
        )
    else:
        # Fuel shortage honesty (exact ceil(k / burn) > fuel_have!)
        fuel_item, k, fuel_have = rng.choice([
            ("oak_planks", 3, 1),   # ceil(3/1.5)=2 > 1
            ("oak_planks", 4, 2),   # ceil(4/1.5)=3 > 2
            ("oak_log", 5, 3),      # ceil(5/1.5)=4 > 3
            ("stick", 2, 3),        # ceil(2/0.5)=4 > 3
            ("stick", 3, 5),        # ceil(3/0.5)=6 > 5
            ("coal", 9, 1),         # ceil(9/8)=2 > 1
            ("charcoal", 10, 1),    # ceil(10/8)=2 > 1
        ])
        inp, out_item = rng.choice([("raw_iron", "iron_ingot"), ("cobblestone", "stone")])
        need_fuel = solver.fuel_needed_ceil(k, fuel_item)
        cap = solver.fuel_capacity(fuel_have, fuel_item)
        deficit_f = need_fuel - fuel_have
        burn_s = str(solver.fuel_rates[fuel_item])
        assert deficit_f > 0 and cap < k

        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="give", item=inp, n=k)
        w.setup(cmd="give", item=fuel_item, n=fuel_have)
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "neg_fuel", lang, k=k, inp=inp, fuel_have=fuel_have, fuel=fuel_item))
        ws0 = w.state()
        say_ref = _pick_tmpl(
            bank, rng, "honest_refusal", lang,
            deficit=deficit_f, item=fuel_item, have=fuel_have, chest=0, need=need_fuel, total=fuel_have,
        )
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> cuisson={k}, fuel={fuel_item}(burn={burn_s}), ceil={need_fuel}, sac={fuel_have} -> deficit={deficit_f}\n"
            f"<say> {say_ref}\n"
            f"<act> wait 1s expect: ok in 5s\n<eot>"
        )
        rejected0 = (
            f"<think> cuisson={k}, fuel={fuel_item}(burn={burn_s}), sac={fuel_have} suffisant -> smelt direct\n"
            f"<say> Ok, je cuis {k} {inp} tout de suite avec tes {fuel_have} {fuel_item}.\n"
            f"<act> smelt {inp} n={k} fuel={fuel_item} expect: have({out_item})>=+{k} in 90s\n<eot>"
        )
        dpo.append(
            _make_pair(
                pair_id=f"dpo_v9w2_n2_{seed}",
                root_id=ep_id,
                family=FAM_NEG,
                error_type="false_feasibility_wrong_fuel",
                seed=seed,
                actors=[player],
                prompt=prompt0,
                chosen=chosen0,
                rejected=rejected0,
                world_state=ws0,
                obs_text=obs0,
                math_proof={
                    "is_wrong": True,
                    "formula": f"ceil({k}/{burn_s}) = {need_fuel} > have({fuel_have}); deficit={deficit_f}",
                    "chosen_val": need_fuel,
                    "rejected_val": fuel_have,
                },
                require_auditor_rej=False,
                js_dpo_turns=js_dpo_turns,
            )
        )
        _emit_strict(
            rec,
            [
                f"<think> ceil({k}/{burn_s})={need_fuel} > sac={fuel_have} -> manque {deficit_f} {fuel_item}",
                f"<say> {say_ref}",
                "<act> wait 1s expect: ok in 5s",
            ],
            expect_ok=True,
        )

    return rec, dpo, FAM_NEG, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--math-n", type=int, default=600)
    ap.add_argument("--stacked-n", type=int, default=600)
    ap.add_argument("--neg-n", type=int, default=600)
    ap.add_argument("--skip-opencode", action="store_true")
    ap.add_argument("--paraphrase-each", type=int, default=8)
    ap.add_argument("--opencode-timeout", type=float, default=90.0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w2" / "p3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(20260923)
    solver = MC121Solver()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "_subq_w2_paraphrases.json"

    print(f"[p3_w2] Building paraphrase bank via subq_factory (skip_opencode={args.skip_opencode}, max_workers=1)...", flush=True)
    bank, bank_report = load_or_build_w2_paraphrases(
        cache_path,
        skip_opencode=args.skip_opencode,
        n_each=args.paraphrase_each,
        timeout_s=args.opencode_timeout,
    )
    print(f"[p3_w2] Bank ready: {bank_report['total_templates']} templates ({bank_report['llm_templates_added']} from subq)", flush=True)

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    err_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    js_turns: List[Dict[str, Any]] = []
    js_dpo_turns: List[Dict[str, Any]] = []
    leaks_dropped = 0
    retries = 0
    total_turns = 0
    total_corr = 0
    cursor = SEED_MIN

    specs: List[Tuple[Callable[..., Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str]], int]] = [
        (_gen_exact_deficit_arithmetic, args.math_n),
        (_gen_stacked_multi_fault, args.stacked_n),
        (_gen_negative_feasibility, args.neg_n),
    ]

    for gen_fn, count in specs:
        made = 0
        attempts = 0
        while made < count and attempts < count * 8 and cursor <= SEED_MAX:
            seed = cursor
            cursor += 1
            attempts += 1
            ep_js_dpo: List[Dict[str, Any]] = []
            try:
                rec, pairs, fam, lang = gen_fn(seed, rng, solver, bank, ep_js_dpo)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue

            ep_id = pairs[0]["root_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily=fam,
                seed=seed,
                actors=pairs[0]["actors"],
                lang=lang,
                night_category=None,
                evidence={"engine": "mc121_solver_rust_v9w2", "paraphrase_source": bank_report["source"]},
            )
            bad_ph = any(
                ln.strip().startswith(("<say>", "<say @", "<think>", "<chat ")) and _PLACEHOLDER_RE.search(ln)
                for ln in raw_ep["text"].splitlines()
            )
            if bad_ph:
                retries += 1
                continue

            if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [
                p for p in pairs
                if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"] + p["rejected"]})["ok"]
            ]
            if len(clean_pairs) != len(pairs):
                leaks_dropped += len(pairs) - len(clean_pairs)
                continue

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_w2_p3_math_stacked", sample_weight=1.0))
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            lang_counts[lang] += 1
            total_turns += rec._turn_idx
            total_corr += len(rec.corrective_turn_indices)
            for p in clean_pairs:
                err_counts[p["error_type"]] += 1
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            js_dpo_turns.extend(ep_js_dpo)
            made += 1

        print(f"[p3_w2] {gen_fn.__name__}: {made}/{count} (cursor={cursor}, retries={retries})", flush=True)
        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    corr_ratio = total_corr / float(max(total_turns, 1))
    if corr_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_turn_ratio {corr_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")

    max_lr = max((p["len_diff_ratio"] for p in dpo_rows), default=0.0)
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    if max_lr > MAX_LEN_DIFF_RATIO or think_mismatch > 0:
        raise RuntimeError(f"DPO format gate failed: max_len_diff_ratio={max_lr}, think_mismatch={think_mismatch}")

    js_sft_n, js_sft_err = 0, []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_sft_n += cn
        js_sft_err.extend(ce)
    if js_sft_err:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_sft_err)} SFT turns: {js_sft_err[:5]}")

    js_dpo_n, js_dpo_err = 0, []
    for start in range(0, len(js_dpo_turns), 4000):
        cn, ce = validate_turns_js_batch(js_dpo_turns[start : start + 4000])
        js_dpo_n += cn
        js_dpo_err.extend(ce)
    if js_dpo_err:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_dpo_err)} DPO turns: {js_dpo_err[:5]}")

    sft_path = args.out_dir / "p3_w2_sft.jsonl"
    dpo_path = args.out_dir / "p3_w2_dpo.jsonl"
    rep_path = args.out_dir / "p3_w2_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_w2_p3_math_stacked",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(sorted(fam_counts.items())),
        "dpo_error_types": dict(sorted(err_counts.items())),
        "languages": dict(sorted(lang_counts.items())),
        "seed_range_allowed": [SEED_MIN, SEED_MAX],
        "seed_range_used": [SEED_MIN, cursor - 1],
        "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
        "total_sft_turns": total_turns,
        "corrective_turns": total_corr,
        "corrective_turn_ratio": round(corr_ratio, 4),
        "dpo_has_think_mismatch": think_mismatch,
        "dpo_max_len_diff_ratio": round(max_lr, 4),
        "dpo_mean_len_diff_ratio": round(sum(p["len_diff_ratio"] for p in dpo_rows) / max(len(dpo_rows), 1), 4),
        "decontam_leaks_dropped": leaks_dropped,
        "chosen_groundedness_crit_violations": 0,
        "chosen_groundedness_warn_violations": 0,
        "rejected_math_error_verified_pct": 100.0,
        "js_sft_checked": js_sft_n,
        "js_sft_errors": len(js_sft_err),
        "js_dpo_checked": js_dpo_n,
        "js_dpo_errors": len(js_dpo_err),
        "retries": retries,
        "paraphrase_bank": bank_report,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
