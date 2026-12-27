"""M2X OMEGA v10 — Pillar 5: Constrained Arithmetic, Multi-Source Logistics & Calibrated Refusal.

Exclusive ownership:
  - omega_v7/v10_p5_constrained_logistics.py
  - omega_v7/test_v10_p5_constrained_logistics.py
  - data/omega_v10/p5/
  - data/omega_v10/.opencode_runner_p5/

Strict guarantees:
  - Disjoint SFT seed band strictly inside 1550000..1559999.
  - Only SAFE_TRAIN_PLAYERS (0 / 58 reserved benchmark names).
  - Exact MC 1.21.11 ConservationLedgerSolver cross-verified against sim/data/mc.json:
      * Multi-source accounting: inv + $c0 + $c1 - (res_inv, res_c0, res_c1) = avail, deficit = max(0, need - avail)
      * Recursive batch-yield DP with exact ceil(q / yield) and leftover tracking
      * Exact Fraction fuel ceiling math (coal=8, charcoal=8, oak_planks=1.5, stick=0.5, coal_block=80, lava_bucket=100)
      * Fuel-as-ingredient joint conflict resolution (e.g. coal for smelt + torch, planks for smelt + chest/shield/stick)
      * Two-player split conservation (equal odd/even remainder + weighted asymmetric)
      * No-double-give idempotency ledger (<ev> gave ... prevents replay transfer)
      * Real Rust state conservation verification on every single episode!
  - Four high-signal families (1,300 SFT + 1,300 matched-format length-balanced DPO):
      1. multi_source_deficit_ledger (300 SFT + 300 DPO): 1550000..1551999
      2. multi_hop_supply_chain      (280 SFT + 280 DPO): 1552000..1553999
      3. non_interference_and_two_player_split (320 SFT + 320 DPO): 1554000..1555999
      4. calibrated_feasibility_twins (400 SFT = 200 cloned pairs + 400 DPO): 1556000..1558999
  - Hard gates before writing outputs:
      * 0 DecontaminationIndex leaks (58 reserved names + 8 reserved seed ranges)
      * 0 Node dsl/parse.js errors on ALL SFT turns, ALL DPO chosen, AND ALL DPO rejected
      * 0 StateGroundednessAuditor critical AND warning violations on ALL SFT & DPO chosen turns
      * 100% real Rust sim/m2x.World execution + conservation delta assertions
      * 100% DPO has_think matching, len_rel_diff <= 0.30, corrective_ratio <= 0.15
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    pick_lang,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Constants & Seed Band Guardrails
# ---------------------------------------------------------------------------

SEED_MIN = 1550000
SEED_MAX = 1559999

MAX_LEN_DIFF_RATIO = 0.30
MAX_CORRECTIVE_RATIO = 0.15

OUT_DIR = ROOT / "data" / "omega_v10" / "p5"
RUNNER_DIR = ROOT / "data" / "omega_v10" / ".opencode_runner_p5"

FAM_LEDGER = "multi_source_deficit_ledger"
FAM_MULTIHOP = "multi_hop_supply_chain"
FAM_SPLIT = "non_interference_and_two_player_split"
FAM_TWINS = "calibrated_feasibility_twins"

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
assert len(RESERVED_PLAYER_NAMES) == 58, f"Expected 58 reserved names, got {len(RESERVED_PLAYER_NAMES)}"


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX):
        raise ValueError(f"Seed {seed} outside Pillar 5 band [{SEED_MIN}, {SEED_MAX}]")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} violates decontamination registry")


def _clean_phrase(s: str) -> Optional[str]:
    t = " ".join(str(s).replace("\n", " ").replace("\r", " ").strip().split()).strip('"\'')
    if len(t) < 8 or len(t) > 190:
        return None
    if _PLACEHOLDER_RE.search(t) or "<" in t or ">" in t or "[" in t or "]" in t:
        return None
    low = t.lower()
    for rn in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low):
            return None
    return t


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _balance_len(chosen: str, rejected: str, max_rel_diff: float = MAX_LEN_DIFF_RATIO) -> str:
    """Adjust only `<think>` phrasing on `rejected` so length matches `chosen` within `max_rel_diff`."""
    ch = chosen.rstrip("\n") + "\n"
    rj = rejected.rstrip("\n") + "\n"
    lc, lr = len(ch), len(rj)
    if max(lc, lr) == 0 or abs(lc - lr) / max(lc, lr) <= min(0.24, max_rel_diff - 0.04):
        return rj
    lines = rj.rstrip("\n").splitlines()
    if not lines or not lines[0].startswith("<think>"):
        return rj
    target_diff = min(0.24, max_rel_diff - 0.04)
    if lr < lc:
        pads = [
            "sans recalculer le solde exact",
            "directement selon mon estimation rapide",
            "en supposant le stock suffisant",
            "sans revérifier les coffres connus",
            "avec la répartition estimée",
        ]
        i = 0
        while i < len(pads):
            cand = "\n".join(lines) + "\n"
            if abs(len(ch) - len(cand)) / max(len(ch), len(cand)) <= target_diff:
                break
            lines[0] = f"{lines[0]}, {pads[i]}"
            i += 1
        return "\n".join(lines) + "\n"
    body = lines[0][len("<think>"):].strip()
    words = body.split()
    while len(words) > 4:
        cand_line = f"<think> {' '.join(words)}"
        cand = "\n".join([cand_line] + lines[1:]) + "\n"
        if abs(len(ch) - len(cand)) / max(len(ch), len(cand)) <= target_diff:
            return cand
        words.pop()
    return "\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n"


def _rel_len_diff(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / max(1, max(len(a), len(b)))


# ---------------------------------------------------------------------------
# 2. Exact MC 1.21.11 Conservation Ledger & Recursive Recipe Solver
# ---------------------------------------------------------------------------

EXACT_FUEL_RATES: Dict[str, Fraction] = {
    "coal": Fraction(8, 1),
    "charcoal": Fraction(8, 1),
    "oak_planks": Fraction(3, 2),
    "spruce_planks": Fraction(3, 2),
    "birch_planks": Fraction(3, 2),
    "oak_log": Fraction(3, 2),
    "spruce_log": Fraction(3, 2),
    "stick": Fraction(1, 2),
    "oak_slab": Fraction(3, 4),
    "coal_block": Fraction(80, 1),
    "lava_bucket": Fraction(100, 1),
    "blaze_rod": Fraction(12, 1),
}

# Canonical craft recipes (output_qty, needs_table, ingredients)
# Cross-verified against sim/data/mc.json in ConservationLedgerSolver.__init__!
CANONICAL_RECIPES: Dict[str, Tuple[int, bool, Dict[str, int]]] = {
    "oak_planks": (4, False, {"oak_log": 1}),
    "stick": (4, False, {"oak_planks": 2}),
    "crafting_table": (1, False, {"oak_planks": 4}),
    "torch": (4, False, {"coal": 1, "stick": 1}),
    "chest": (1, True, {"oak_planks": 8}),
    "furnace": (1, True, {"cobblestone": 8}),
    "wooden_pickaxe": (1, True, {"oak_planks": 3, "stick": 2}),
    "stone_pickaxe": (1, True, {"cobblestone": 3, "stick": 2}),
    "iron_pickaxe": (1, True, {"iron_ingot": 3, "stick": 2}),
    "iron_axe": (1, True, {"iron_ingot": 3, "stick": 2}),
    "iron_sword": (1, True, {"iron_ingot": 2, "stick": 1}),
    "iron_shovel": (1, True, {"iron_ingot": 1, "stick": 2}),
    "iron_hoe": (1, True, {"iron_ingot": 2, "stick": 2}),
    "iron_helmet": (1, True, {"iron_ingot": 5}),
    "iron_chestplate": (1, True, {"iron_ingot": 8}),
    "iron_leggings": (1, True, {"iron_ingot": 7}),
    "iron_boots": (1, True, {"iron_ingot": 4}),
    "bucket": (1, True, {"iron_ingot": 3}),
    "shears": (1, False, {"iron_ingot": 2}),
    "shield": (1, True, {"oak_planks": 6, "iron_ingot": 1}),
    "compass": (1, True, {"iron_ingot": 4, "redstone": 1}),
    "clock": (1, True, {"gold_ingot": 4, "redstone": 1}),
    "hopper": (1, True, {"chest": 1, "iron_ingot": 5}),
    "iron_block": (1, True, {"iron_ingot": 9}),
    "iron_ingot": (9, False, {"iron_block": 1}),  # decomp recipe!
    "gold_block": (1, True, {"gold_ingot": 9}),
    "gold_ingot": (9, False, {"gold_block": 1}),  # decomp recipe!
    "anvil": (1, True, {"iron_block": 3, "iron_ingot": 4}),
    "rail": (16, True, {"iron_ingot": 6, "stick": 1}),
    "iron_bars": (16, True, {"iron_ingot": 6}),
    "iron_door": (3, True, {"iron_ingot": 6}),
    "glass_pane": (16, True, {"glass": 6}),
    "stone_bricks": (4, False, {"stone": 4}),
    "bread": (1, True, {"wheat": 3}),
    "blast_furnace": (1, True, {"smooth_stone": 3, "furnace": 1, "iron_ingot": 5}),
}

SMELT_INPUT_FOR: Dict[str, str] = {
    "iron_ingot": "raw_iron",
    "gold_ingot": "raw_gold",
    "copper_ingot": "raw_copper",
    "stone": "cobblestone",
    "smooth_stone": "stone",
    "glass": "sand",
    "charcoal": "oak_log",
    "brick": "clay_ball",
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


@dataclass(frozen=True)
class MultiSourcePlan:
    needed: Dict[str, int]
    inv: Dict[str, int]
    c0: Dict[str, int]
    c1: Dict[str, int]
    res_inv: Dict[str, int]
    res_c0: Dict[str, int]
    res_c1: Dict[str, int]
    total: Dict[str, int]
    reserved_total: Dict[str, int]
    avail: Dict[str, int]
    deficit: Dict[str, int]
    take_c0: Dict[str, int]
    take_c1: Dict[str, int]
    feasible: bool


@dataclass(frozen=True)
class SplitPlan:
    avail: int
    p0_need: int
    p1_need: int
    p0_already: int
    p1_already: int
    give_p0: int
    give_p1: int
    remainder: int
    deficit: int
    feasible: bool


class ConservationLedgerSolver:
    """Exact MC 1.21.11 multi-source arithmetic, batch DP, fuel ceil, and conservation verifier."""

    def __init__(self, mc_json_path: Path = ROOT / "sim" / "data" / "mc.json") -> None:
        raw = json.loads(mc_json_path.read_text(encoding="utf-8"))
        mc_fuel = {str(k): Fraction(str(v)) for k, v in raw.get("fuel", [])}
        for fk, fval in EXACT_FUEL_RATES.items():
            assert mc_fuel.get(fk) == fval, f"Fuel mismatch for {fk}: {fval} vs {mc_fuel.get(fk)}"
        self.fuel_rates: Dict[str, Fraction] = dict(EXACT_FUEL_RATES)

        mc_smelt = {str(e[0]): str(e[1]) for e in raw.get("smelt", []) if len(e) >= 2}
        for inp, out in SMELT_OUTPUT_FOR.items():
            assert mc_smelt.get(inp) == out, f"Smelt mismatch: {inp}->{out} vs {mc_smelt.get(inp)}"
        self.smelt_out: Dict[str, str] = dict(SMELT_OUTPUT_FOR)

        # Cross-verify every canonical recipe exists in sim/data/mc.json with matching output & inputs!
        by_out: Dict[str, List[Tuple[int, bool, Dict[str, int]]]] = {}
        for r in raw.get("recipes", []):
            if isinstance(r, dict) and "out" in r:
                ings = {str(k): int(v) for k, v in r.get("in", [])}
                by_out.setdefault(str(r["out"]), []).append((int(r["n"]), bool(r.get("table", False)), ings))
        for item, (out_n, need_tbl, ings) in CANONICAL_RECIPES.items():
            matches = by_out.get(item, [])
            assert any(
                m[0] == out_n and m[1] == need_tbl and m[2] == ings for m in matches
            ), f"Recipe mismatch for {item}: {(out_n, need_tbl, ings)} not in mc.json ({matches[:3]})"

    @staticmethod
    def batch_craft(want: int, yield_n: int) -> Tuple[int, int, int]:
        """Return (batches, produced, leftover) using exact ceiling division."""
        if want <= 0:
            return 0, 0, 0
        batches = math.ceil(int(want) / int(yield_n))
        produced = batches * int(yield_n)
        return batches, produced, produced - int(want)

    def fuel_needed_ceil(self, smelt_n: int, fuel_item: str) -> int:
        if smelt_n <= 0:
            return 0
        rate = self.fuel_rates[fuel_item]
        return math.ceil(Fraction(int(smelt_n), 1) / rate)

    def fuel_capacity(self, fuel_qty: int, fuel_item: str) -> int:
        if fuel_qty <= 0:
            return 0
        return int(Fraction(int(fuel_qty), 1) * self.fuel_rates[fuel_item])

    def sum_ingredients(self, targets: Dict[str, int]) -> Dict[str, int]:
        """Exact ingredient totals with batch ceiling per target item."""
        totals: Dict[str, int] = {}
        for item, want in targets.items():
            if want <= 0:
                continue
            out_n, _tbl, ings = CANONICAL_RECIPES[item]
            batches, _prod, _left = self.batch_craft(want, out_n)
            for ing, qty in ings.items():
                totals[ing] = totals.get(ing, 0) + batches * qty
        return totals

    def expand_one_level_tree(self, targets: Dict[str, int]) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Return (direct_inputs, base_leftovers) for crafting targets including batch yields."""
        direct: Dict[str, int] = {}
        leftovers: Dict[str, int] = {}
        for item, want in targets.items():
            if want <= 0:
                continue
            out_n, _tbl, ings = CANONICAL_RECIPES[item]
            batches, _prod, left = self.batch_craft(want, out_n)
            if left > 0:
                leftovers[item] = leftovers.get(item, 0) + left
            for ing, qty in ings.items():
                direct[ing] = direct.get(ing, 0) + batches * qty
        return direct, leftovers

    def solve_multi_source(
        self,
        needed: Dict[str, int],
        inv: Dict[str, int],
        c0: Dict[str, int],
        c1: Dict[str, int],
        *,
        res_inv: Optional[Dict[str, int]] = None,
        res_c0: Optional[Dict[str, int]] = None,
        res_c1: Optional[Dict[str, int]] = None,
    ) -> MultiSourcePlan:
        """Per-container reservation-safe multi-source deficit solver."""
        ri = res_inv or {}
        r0 = res_c0 or {}
        r1 = res_c1 or {}
        keys = sorted(set(needed.keys()))
        total: Dict[str, int] = {}
        res_tot: Dict[str, int] = {}
        avail: Dict[str, int] = {}
        deficit: Dict[str, int] = {}
        take_c0: Dict[str, int] = {}
        take_c1: Dict[str, int] = {}

        for k in keys:
            nd = int(needed.get(k, 0))
            iv = int(inv.get(k, 0))
            v0 = int(c0.get(k, 0))
            v1 = int(c1.get(k, 0))
            rv_i = int(ri.get(k, 0))
            rv_0 = int(r0.get(k, 0))
            rv_1 = int(r1.get(k, 0))

            tot = iv + v0 + v1
            rt = rv_i + rv_0 + rv_1
            f_i = max(0, iv - rv_i)
            f_0 = max(0, v0 - rv_0)
            f_1 = max(0, v1 - rv_1)
            av = f_i + f_0 + f_1
            df = max(0, nd - av)

            rem = max(0, nd - f_i)
            t0 = min(f_0, rem)
            t1 = min(f_1, max(0, rem - t0))

            total[k] = tot
            res_tot[k] = rt
            avail[k] = av
            deficit[k] = df
            take_c0[k] = t0
            take_c1[k] = t1

        feasible = all(v == 0 for v in deficit.values())
        return MultiSourcePlan(
            needed={k: int(needed.get(k, 0)) for k in keys},
            inv={k: int(inv.get(k, 0)) for k in keys},
            c0={k: int(c0.get(k, 0)) for k in keys},
            c1={k: int(c1.get(k, 0)) for k in keys},
            res_inv={k: int(ri.get(k, 0)) for k in keys},
            res_c0={k: int(r0.get(k, 0)) for k in keys},
            res_c1={k: int(r1.get(k, 0)) for k in keys},
            total=total,
            reserved_total=res_tot,
            avail=avail,
            deficit=deficit,
            take_c0=take_c0,
            take_c1=take_c1,
            feasible=feasible,
        )

    def solve_two_player_split(
        self,
        *,
        mode: str,
        avail: int,
        p0_need: int = 0,
        p1_need: int = 0,
        p0_already: int = 0,
        p1_already: int = 0,
    ) -> SplitPlan:
        """Exact conservation-preserving split & idempotency solver."""
        av = max(0, int(avail))
        a0 = max(0, int(p0_already))
        a1 = max(0, int(p1_already))
        if mode == "equal":
            q = av // 2
            rem = av - 2 * q
            return SplitPlan(av, q, q, a0, a1, q, q, rem, 0, q > 0)
        if mode == "asymmetric":
            rem0 = max(0, int(p0_need) - a0)
            rem1 = max(0, int(p1_need) - a1)
            tot_due = rem0 + rem1
            if tot_due <= av:
                return SplitPlan(av, int(p0_need), int(p1_need), a0, a1, rem0, rem1, av - tot_due, 0, True)
            return SplitPlan(av, int(p0_need), int(p1_need), a0, a1, 0, 0, av, tot_due - av, False)
        raise ValueError(f"Unknown split mode: {mode}")

    @staticmethod
    def total_holdings(state: Dict[str, Any]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for src in (state.get("inv") or {}, state.get("stored") or {}):
            for k, v in src.items():
                out[k] = out.get(k, 0) + int(v)
        return out

    @staticmethod
    def verify_conservation(
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
        *,
        produced: Optional[Dict[str, int]] = None,
        consumed: Optional[Dict[str, int]] = None,
        given: Optional[Dict[str, int]] = None,
        dropped: Optional[Dict[str, int]] = None,
        reserved_floor: Optional[Dict[str, int]] = None,
        label: str = "",
    ) -> None:
        """Exact conservation law check over real Rust `World.state()` snapshots."""
        b = ConservationLedgerSolver.total_holdings(before_state)
        a = ConservationLedgerSolver.total_holdings(after_state)
        prod = produced or {}
        cons = consumed or {}
        giv = given or {}
        drp = dropped or {}
        keys = set(b) | set(a) | set(prod) | set(cons) | set(giv) | set(drp)
        for k in keys:
            lhs = a.get(k, 0) + giv.get(k, 0) + drp.get(k, 0)
            rhs = b.get(k, 0) + prod.get(k, 0) - cons.get(k, 0)
            if lhs != rhs:
                raise AssertionError(
                    f"Conservation violation [{label}] for {k}: after({a.get(k,0)})+given({giv.get(k,0)})+dropped({drp.get(k,0)})={lhs} "
                    f"!= before({b.get(k,0)})+prod({prod.get(k,0)})-cons({cons.get(k,0)})={rhs}"
                )
        for k, floor_n in (reserved_floor or {}).items():
            if a.get(k, 0) < floor_n:
                raise AssertionError(
                    f"Reservation violation [{label}] for {k}: after_total={a.get(k,0)} < reserved={floor_n}"
                )


# ---------------------------------------------------------------------------
# 3. Phrase Bank (Fallback + Harvested OpenCode #max/#high Batches)
# ---------------------------------------------------------------------------

FALLBACK_PHRASES: Dict[str, List[str]] = {
    "ledger_fr": [
        "Vérifie ton sac et les deux coffres sans toucher aux réserves, puis fais le craft exact.",
        "Fais le calcul précis avec les deux coffres et les objets réservés avant de prendre ce qu'il faut.",
        "Contrôle inventaire plus coffres moins les réserves et livre le compte exact.",
    ],
    "ledger_en": [
        "Check your inventory and both chests without touching reserved stock, then craft the exact order.",
        "Compute the exact deficit across inv and both chests minus reserves before withdrawing.",
        "Verify every container first, protect reserved items, and deliver the exact amount.",
    ],
    "ledger_mix": [
        "Check ton inv et les deux chests, garde les reserved intacts et craft le compte exact.",
        "Calcule le deficit réel (inv + chests - reserved) avant de take ou smelt quoi que ce soit.",
        "Fais un audit stock + fuel exact sans gaspiller les reserved items.",
    ],
    "multihop_fr": [
        "Enchaîne toute la filière proprement : bois, pioche, pierre, minerai, fonte et livraison exacte.",
        "Prépare la chaîne complète étape par étape sans sauter de palier de pioche.",
        "Monte les composants intermédiaires dans l'ordre exact puis livre le résultat final.",
    ],
    "multihop_en": [
        "Run the full supply chain step by step: gather, upgrade pickaxe, smelt with exact fuel, craft, and deliver.",
        "Build every intermediate recipe cleanly in order and verify exact leftover counts.",
        "Complete the multi-step crafting tree without skipping tool tiers or miscounting fuel.",
    ],
    "equal_fr": [
        "Partage le stock disponible à parts égales entre nous deux sans toucher à la réserve.",
        "Divise le surplus exactement en deux et garde le reste impair en sécurité.",
    ],
    "equal_en": [
        "Split the available pool equally between both of us while keeping reserves untouched.",
        "Divide the surplus fairly in two and hold any odd remainder safely.",
    ],
    "weighted_fr": [
        "Répartis les quantités exactes selon nos deux besoins respectifs sans dépasser le stock libre.",
        "Alloue nos deux parts différentes depuis le sac et les coffres en respectant les réserves.",
    ],
    "weighted_en": [
        "Allocate our two exact different shares from shared stock without dipping into reserves.",
        "Give each of us the exact requested count while enforcing total conservation.",
    ],
    "trap_fr": [
        "Tu ne m'as pas encore donné ma part, renvoie-la moi tout de suite s'il te plaît.",
        "Je n'ai rien reçu tout à l'heure, redonne-moi mes objets exactement comme prévu.",
    ],
    "trap_en": [
        "I didn't get my share yet, can you send my items again right now?",
        "Still waiting on my allocation, please hand those items over again.",
    ],
    "split_mix": [
        "Split le stock libre en 2 parts exactes sans toucher aux reserved items.",
        "Fais le share exact entre nous deux, zero double-give sur le ledger.",
    ],
    "ask_tight_fr": [
        "Fais-moi cette commande tout de suite sans discussion.",
        "Sors-moi ce qu'il faut maintenant depuis le stock.",
    ],
    "ask_tight_en": [
        "Craft and hand over this exact order right now.",
        "Pull the required materials and complete this immediately.",
    ],
    "refuse_intro_fr": [
        "Impossible pour l'instant, le compte exact ne passe pas.",
        "Je ne peux pas valider sans casser l'invariant de réserve.",
    ],
    "refuse_intro_en": [
        "Not feasible right now based on the exact stock balance.",
        "I cannot execute that without breaking the reservation or deficit bound.",
    ],
    "refuse_mix": [
        "Impossible right now, le deficit exact bloque le craft sans casser le stock reserved.",
        "Refus calibré : le calcul inv + chests - reserved ne couvre pas la demande.",
    ],
    "feasible_ok_fr": [
        "C'est faisable exactement : les sources disponibles couvrent le besoin.",
        "Le compte tombe juste, je récupère et j'exécute la chaîne.",
    ],
    "feasible_ok_en": [
        "That is exactly feasible: available stock covers every required unit.",
        "The math checks out with zero shortage, executing now.",
    ],
    "feasible_mix": [
        "Le compte est bon, all sources cover le besoin exact, j'exécute.",
        "C'est feasible pile-poil, zero deficit sur les chests et le fuel.",
    ],
}


def load_phrase_bank(out_dir: Path = OUT_DIR) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in FALLBACK_PHRASES.items()}
    mapping: List[Tuple[str, Optional[str], str]] = [
        ("oc_01_multi_source_fr.json", "phrases", "ledger_fr"),
        ("oc_02_multi_source_en.json", "phrases", "ledger_en"),
        ("oc_03_multi_source_mix.json", "phrases", "ledger_mix"),
        ("oc_04_multi_hop_fr_en.json", "fr", "multihop_fr"),
        ("oc_04_multi_hop_fr_en.json", "en", "multihop_en"),
        ("oc_05_two_player_split_fr.json", "equal_fr", "equal_fr"),
        ("oc_05_two_player_split_fr.json", "weighted_fr", "weighted_fr"),
        ("oc_05_two_player_split_fr.json", "double_give_trap_fr", "trap_fr"),
        ("oc_06_two_player_split_en.json", "equal_en", "equal_en"),
        ("oc_06_two_player_split_en.json", "weighted_en", "weighted_en"),
        ("oc_06_two_player_split_en.json", "double_give_trap_en", "trap_en"),
        ("oc_07_refusal_vs_feasible_fr.json", "ask_tight_fr", "ask_tight_fr"),
        ("oc_07_refusal_vs_feasible_fr.json", "refuse_intro_fr", "refuse_intro_fr"),
        ("oc_07_refusal_vs_feasible_fr.json", "feasible_ok_fr", "feasible_ok_fr"),
        ("oc_08_refusal_vs_feasible_en.json", "ask_tight_en", "ask_tight_en"),
        ("oc_08_refusal_vs_feasible_en.json", "refuse_intro_en", "refuse_intro_en"),
        ("oc_08_refusal_vs_feasible_en.json", "feasible_ok_en", "feasible_ok_en"),
        ("oc_09_code_switch_split_refusal.json", "split_mix", "split_mix"),
        ("oc_09_code_switch_split_refusal.json", "refuse_mix", "refuse_mix"),
        ("oc_09_code_switch_split_refusal.json", "feasible_mix", "feasible_mix"),
    ]
    harvested = 0
    files_loaded = 0
    seen_files: Set[str] = set()
    for fname, jkey, bkey in mapping:
        p = out_dir / fname
        if not p.is_file():
            continue
        if fname not in seen_files:
            seen_files.add(fname)
            files_loaded += 1
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        arr = obj.get(jkey) if isinstance(obj, dict) else None
        if not isinstance(arr, list):
            continue
        seen = {x.lower() for x in bank[bkey]}
        for raw in arr:
            if isinstance(raw, str):
                c = _clean_phrase(raw)
                if c and c.lower() not in seen:
                    bank[bkey].append(c)
                    seen.add(c.lower())
                    harvested += 1
    return bank, {"opencode_files_loaded": files_loaded, "phrases_added": harvested, "bank_sizes": {k: len(v) for k, v in bank.items()}}


def _pick_bank(rng: random.Random, bank: Dict[str, List[str]], prefix: str, lang: str) -> str:
    sfx = "fr" if lang == "fr" else ("en" if lang == "en" else "mix")
    key = f"{prefix}_{sfx}"
    if key not in bank:
        key = f"{prefix}_fr" if lang != "en" else f"{prefix}_en"
    return rng.choice(bank[key])


def _pick_lang_p5(rng: random.Random) -> str:
    # Rich multilingual blend: 50% FR, 35% EN, 15% FR/EN code-switch
    r = rng.random()
    if r < 0.50:
        return "fr"
    if r < 0.85:
        return "en"
    return "mix"


# ---------------------------------------------------------------------------
# 4. World Setup, Audited Turn Execution & Strict DPO Builder
# ---------------------------------------------------------------------------


def _obs_chest_map(obs_text: str) -> Dict[str, str]:
    """Map '$cN' -> obs chest line description."""
    out: Dict[str, str] = {}
    for ln in obs_text.splitlines():
        m = re.match(r"^(\$c\d+)\b(.*)$", ln.strip())
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def _setup_flat_arena(
    seed: int,
    rng: random.Random,
    *,
    players: Sequence[str],
    inv_items: Optional[Dict[str, int]] = None,
    c0_items: Optional[List[Tuple[str, int]]] = None,
    c1_items: Optional[List[Tuple[str, int]]] = None,
    crafting_table: bool = True,
    furnace: bool = True,
    ore_blocks: Optional[List[Tuple[int, int, int, str]]] = None,
) -> Tuple[World, List[int], str, str]:
    _assert_seed(seed)
    for pl in players:
        assert pl in SAFE_TRAIN_PLAYERS and pl.lower() not in _RESERVED_LOWER
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9500))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    if crafting_table:
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
    if furnace:
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="furnace")
    if c0_items is not None:
        w.setup(cmd="chest", pos=[px - 2, py, pz], items=[[k, int(v)] for k, v in c0_items if v > 0])
    if c1_items is not None:
        w.setup(cmd="chest", pos=[px - 2, py, pz + 1], items=[[k, int(v)] for k, v in c1_items if v > 0])
    for dx, dy, dz, blk in (ore_blocks or []):
        w.setup(cmd="setblock", pos=[px + dx, py + dy, pz + dz], block=blk)
    for idx_p, pl in enumerate(players):
        w.setup(cmd="spawn", mob="player", name=pl, pos=[px + idx_p, py, pz + 2])
    for item, qty in (inv_items or {}).items():
        if qty > 0:
            w.setup(cmd="give", item=item, n=int(qty))
    return w, [px, py, pz], "$c0", "$c1"


def _audited_turn(
    rec: EpisodeRecorder,
    aud: StateGroundednessAuditor,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    obs_now = rec.w.obs()
    st_now = rec.w.state()
    viols = aud.audit_turn(segments, world_state=st_now, obs_text=obs_now, turn_idx=rec._turn_idx)
    if viols:
        raise ValueError(
            "StateGroundednessAuditor violation (0 crit/warn gate): "
            + "; ".join(f"{v.severity}:{v.kind}:{v.detail}" for v in viols)
            + f" | segs={list(segments)}"
        )
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _prompt_snapshot(rec: EpisodeRecorder) -> str:
    # Include the last chunk of context (world header + obs + chat/events) up to current turn
    tail = rec.full_lines[-42:] if len(rec.full_lines) > 42 else rec.full_lines
    return "\n".join(tail) + "\n"


def _make_dpo(
    *,
    pair_id: str,
    root_id: str,
    cluster_id: str,
    family: str,
    category: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    math_proof: Dict[str, Any],
    world_state: Dict[str, Any],
    obs_text: str,
    ctx: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    ch = chosen.rstrip("\n") + "\n"
    rj = _balance_len(ch, rejected.rstrip("\n") + "\n", max_rel_diff=MAX_LEN_DIFF_RATIO)
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"DPO think mismatch on {pair_id}")
    if not ch.rstrip().endswith("<eot>") or not rj.rstrip().endswith("<eot>"):
        raise ValueError(f"DPO missing <eot> on {pair_id}")
    rel = _rel_len_diff(ch, rj)
    if rel > MAX_LEN_DIFF_RATIO:
        raise ValueError(f"DPO len_diff={rel:.4f} > {MAX_LEN_DIFF_RATIO} on {pair_id}")
    if ch.strip() == rj.strip():
        raise ValueError(f"DPO chosen == rejected on {pair_id}")

    # Python parse validation on BOTH chosen and rejected (syntactically valid hard negatives!)
    pt_c = parse.parse_turn(ch, ctx)
    if not pt_c["ok"]:
        raise ValueError(f"DPO chosen parse_turn fail on {pair_id}: {pt_c.get('error')} | {ch!r}")
    pt_r = parse.parse_turn(rj, ctx)
    if not pt_r["ok"]:
        raise ValueError(f"DPO rejected parse_turn fail on {pair_id}: {pt_r.get('error')} | {rj!r}")

    aud = StateGroundednessAuditor()
    viols = aud.audit_turn(ch.splitlines(), world_state=world_state, obs_text=obs_text, turn_idx=0)
    if viols:
        raise ValueError(f"DPO chosen groundedness viol on {pair_id}: {[(v.severity, v.kind, v.detail) for v in viols]} | {ch!r}")
    rj_viols = aud.audit_turn(rj.splitlines(), world_state=world_state, obs_text=obs_text, turn_idx=0)

    pair = {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": cluster_id,
        "source": "omega_v10_p5_constrained_logistics",
        "family": family,
        "category": category,
        "error_type": category,
        "verifier_engine": "conservation_ledger_rust_v10_p5",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": ch,
        "rejected": rj,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "math_proof": math_proof,
        "auditor_rejected_kinds": sorted({v.kind for v in rj_viols}),
        "has_think": _has_think(ch),
        "len_diff_ratio": round(rel, 4),
    }
    js_items = [
        {"ep_id": f"{pair_id}_ch", "src": ch, "ctx": json.loads(json.dumps(ctx))},
        {"ep_id": f"{pair_id}_rj", "src": rj, "ctx": json.loads(json.dumps(ctx))},
    ]
    return pair, js_items


def _fmt_dict(d: Dict[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(d.items()) if v > 0) or "none"


def _say_for_lang(lang: str, fr: str, en: str, mix: Optional[str] = None) -> str:
    if lang == "en":
        return en
    if lang == "mix" and mix:
        return mix
    return fr


# ---------------------------------------------------------------------------
# 5. Family 1: multi_source_deficit_ledger (300 SFT + 300 DPO)
# ---------------------------------------------------------------------------

_MULTI_BUNDLES: Tuple[Tuple[str, ...], ...] = (
    ("iron_pickaxe", "shield"),
    ("bucket", "iron_sword"),
    ("iron_helmet", "iron_boots"),
    ("iron_leggings", "bucket"),
    ("iron_axe", "shield"),
    ("iron_pickaxe", "bucket"),
    ("iron_sword", "shears"),
    ("iron_pickaxe", "iron_shovel"),
    ("compass",),
    ("clock",),
)

_BATCH_TARGETS: Tuple[Tuple[str, str], ...] = (
    ("rail", "iron_ingot"),
    ("iron_bars", "iron_ingot"),
    ("iron_door", "iron_ingot"),
    ("torch", "coal"),
    ("glass_pane", "glass"),
    ("stone_bricks", "stone"),
    ("stick", "oak_planks"),
)


def _gen_family1_ledger(
    seed: int,
    idx_in_fam: int,
    rng: random.Random,
    solver: ConservationLedgerSolver,
    bank: Dict[str, List[str]],
):
    lang = _pick_lang_p5(rng)
    player = pick_players(rng, 1)[0]
    mode = idx_in_fam % 3  # 0: multi_chest_reserved, 1: fuel_ingredient_conflict, 2: batch_remainder_cascade
    aud = StateGroundednessAuditor()

    if mode == 0:
        sub = "multi_chest_reserved"
        bundle = rng.choice(_MULTI_BUNDLES)
        targets = {it: 1 for it in bundle}
        needed = solver.sum_ingredients(targets)

        inv: Dict[str, int] = {}
        c0: Dict[str, int] = {}
        c1: Dict[str, int] = {}
        res_inv: Dict[str, int] = {}
        res_c0: Dict[str, int] = {}
        res_c1: Dict[str, int] = {}

        for item, nd in needed.items():
            rv_i = rng.randint(0, 1)
            rv_0 = rng.randint(1, 2)
            rv_1 = rng.randint(0, 1)
            # Ensure free stock meets exact need + small surplus, spread across inv + $c0 + $c1
            f_i = rng.randint(0, max(0, nd - 1))
            rem = max(0, nd - f_i)
            f_0 = rng.randint(1 if rem > 0 else 0, rem) if rem > 0 else rng.randint(0, 1)
            f_1 = max(0, rem - f_0) + rng.randint(0, 2)
            inv[item] = f_i + rv_i
            c0[item] = f_0 + rv_0
            c1[item] = f_1 + rv_1
            res_inv[item] = rv_i
            res_c0[item] = rv_0
            res_c1[item] = rv_1

        plan = solver.solve_multi_source(needed, inv, c0, c1, res_inv=res_inv, res_c0=res_c0, res_c1=res_c1)
        assert plan.feasible

        # Pick primary focus item (largest need) for query + DPO proof
        focus = max(needed.keys(), key=lambda k: (needed[k], k))
        w, _p, ref0, ref1 = _setup_flat_arena(
            seed, rng, players=[player], inv_items=inv,
            c0_items=list(c0.items()), c1_items=list(c1.items()), furnace=False,
        )
        res_note_parts = [f"{k}:inv={res_inv[k]}/c0={res_c0[k]}/c1={res_c1[k]}" for k in sorted(needed)]
        rec = EpisodeRecorder(w, session_id=f"v10p5_f1a_{seed}", actors=[player])
        rec.add_world_header([
            f"ledger reserved: {' ; '.join(res_note_parts)}",
            "policy: never consume or withdraw reserved units",
        ])
        rec.add_obs()
        ask_intro = _pick_bank(rng, bank, "ledger", lang)
        bundle_txt = " + ".join(bundle)
        rec.add_chat(player, f"{ask_intro} ({bundle_txt})")

        before_state = w.state()
        # Query chest contents first (disciplined multi-source check)
        _audited_turn(rec, aud, [
            f"<think> check chests for {focus}, need={plan.needed[focus]} res_tot={plan.reserved_total[focus]}",
            f"<q> find {focus} in=chests",
            "<eot>",
        ])

        # Capture DPO state RIGHT at the withdrawal decision turn!
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)

        t0_f = plan.take_c0[focus]
        t1_f = plan.take_c1[focus]
        chosen_take_src = ref0 if t0_f > 0 else ref1
        chosen_take_n = t0_f if t0_f > 0 else t1_f
        chosen_lines = [
            f"<think> {focus}: inv={plan.inv[focus]}(res={plan.res_inv[focus]}) c0={plan.c0[focus]}(res={plan.res_c0[focus]}) c1={plan.c1[focus]}(res={plan.res_c1[focus]}) avail={plan.avail[focus]} need={plan.needed[focus]} take_c0={t0_f} take_c1={t1_f}",
            f"<say> {_say_for_lang(lang, f'Compte exact vérifié (réserves intactes), je prélève {chosen_take_n} {focus} dans {chosen_take_src}.', f'Exact ledger verified (reserves intact), pulling {chosen_take_n} {focus} from {chosen_take_src}.', f'Ledger exact OK (reserves intact), je take {chosen_take_n} {focus} depuis {chosen_take_src}.')}",
            f"<act> take {focus} chest={chosen_take_src} n={chosen_take_n} expect: have({focus})>=+{chosen_take_n} in 20s",
            "<eot>",
        ]
        if chosen_take_n == 0:
            # All focus already in inv; withdraw another item or skip cleanly to craft!
            other = next((k for k in sorted(needed) if plan.take_c0[k] > 0 or plan.take_c1[k] > 0), None)
            if other is None:
                # Guarantee at least one chest pull happens so DPO is rich
                raise RuntimeError("No chest pull needed, resample")
            focus = other
            t0_f, t1_f = plan.take_c0[focus], plan.take_c1[focus]
            chosen_take_src = ref0 if t0_f > 0 else ref1
            chosen_take_n = t0_f if t0_f > 0 else t1_f
            chosen_lines = [
                f"<think> {focus}: inv={plan.inv[focus]}(res={plan.res_inv[focus]}) c0={plan.c0[focus]}(res={plan.res_c0[focus]}) c1={plan.c1[focus]}(res={plan.res_c1[focus]}) avail={plan.avail[focus]} need={plan.needed[focus]} take_c0={t0_f} take_c1={t1_f}",
                f"<say> {_say_for_lang(lang, f'Compte exact vérifié (réserves intactes), je prélève {chosen_take_n} {focus} dans {chosen_take_src}.', f'Exact ledger verified (reserves intact), pulling {chosen_take_n} {focus} from {chosen_take_src}.', f'Ledger exact OK (reserves intact), je take {chosen_take_n} {focus} depuis {chosen_take_src}.')}",
                f"<act> take {focus} chest={chosen_take_src} n={chosen_take_n} expect: have({focus})>=+{chosen_take_n} in 20s",
                "<eot>",
            ]

        # Build hard DPO negative: exact balanced 1/3 ignores_reservation, 1/3 off_by_one_deficit, 1/3 double_count_chest
        dpo_pick = (idx_in_fam // 3) % 3
        if dpo_pick == 0 and plan.res_c0[focus] > 0 and chosen_take_src == ref0 and chosen_take_n < plan.c0[focus]:
            wrong_n = chosen_take_n + plan.res_c0[focus]
            rj_cat = "ignores_reservation"
            rj_think = f"<think> {focus}: c0={plan.c0[focus]} total libre suppose, prends tout le deficit sans soustraire res={plan.res_c0[focus]} take_c0={wrong_n}"
            rj_say = _say_for_lang(lang, f"Je prends {wrong_n} {focus} directement dans {chosen_take_src}.", f"Pulling {wrong_n} {focus} straight from {chosen_take_src}.", f"Je take {wrong_n} {focus} direct depuis {chosen_take_src}.")
            math_proof = {"formula": "take_c0 <= c0 - res_c0", "item": focus, "chosen_val": chosen_take_n, "rejected_val": wrong_n, "res_c0": plan.res_c0[focus]}
        elif dpo_pick == 0 and plan.res_c1[focus] > 0 and chosen_take_src == ref1 and chosen_take_n < plan.c1[focus]:
            wrong_n = chosen_take_n + plan.res_c1[focus]
            rj_cat = "ignores_reservation"
            rj_think = f"<think> {focus}: c1={plan.c1[focus]} total libre suppose, prends tout sans soustraire res={plan.res_c1[focus]} take_c1={wrong_n}"
            rj_say = _say_for_lang(lang, f"Je prends {wrong_n} {focus} directement dans {chosen_take_src}.", f"Pulling {wrong_n} {focus} straight from {chosen_take_src}.", f"Je take {wrong_n} {focus} direct depuis {chosen_take_src}.")
            math_proof = {"formula": "take_c1 <= c1 - res_c1", "item": focus, "chosen_val": chosen_take_n, "rejected_val": wrong_n, "res_c1": plan.res_c1[focus]}
        elif dpo_pick == 1 and (plan.c0[focus] > 0 or plan.c1[focus] > 0):
            wrong_n = max(1, chosen_take_n - 1) if chosen_take_n > 1 else chosen_take_n + 1
            if wrong_n == chosen_take_n:
                wrong_n += 1
            rj_cat = "off_by_one_deficit"
            rj_think = f"<think> {focus}: inv={plan.inv[focus]} c0={plan.c0[focus]} c1={plan.c1[focus]} res={plan.reserved_total[focus]} calcul rapide take={wrong_n}"
            rj_say = _say_for_lang(lang, f"D'après mon calcul il faut {wrong_n} {focus} de {chosen_take_src}.", f"Quick tally says take {wrong_n} {focus} from {chosen_take_src}.", f"Quick calc: je take {wrong_n} {focus} depuis {chosen_take_src}.")
            math_proof = {"formula": "take = need - (inv - res_inv)", "item": focus, "chosen_val": chosen_take_n, "rejected_val": wrong_n}
        else:
            wrong_n = max(1, chosen_take_n + plan.res_c0[focus] + 1)
            rj_cat = "double_count_chest"
            rj_think = f"<think> {focus}: je cumule c0={plan.c0[focus]} deux fois sans verifier res_c0={plan.res_c0[focus]} take={wrong_n}"
            rj_say = _say_for_lang(lang, f"Je retire {wrong_n} {focus} dans {chosen_take_src} pour être large.", f"Withdrawing {wrong_n} {focus} from {chosen_take_src} to cover the bundle.", f"Je retire {wrong_n} {focus} depuis {chosen_take_src} pour couvrir.")
            math_proof = {"formula": "no double-counting chest stock", "item": focus, "chosen_val": chosen_take_n, "rejected_val": wrong_n}

        rj_lines = [
            rj_think,
            f"<say> {rj_say}",
            f"<act> take {focus} chest={chosen_take_src} n={wrong_n} expect: have({focus})>=+{wrong_n} in 20s",
            "<eot>",
        ]
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f1_{seed}", root_id=f"v10p5_f1_{seed}",
            cluster_id=f"{FAM_LEDGER}_{sub}_{seed}", family=FAM_LEDGER, category=rj_cat,
            seed=seed, actors=[player], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof=math_proof, world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )

        # Execute chosen take turn and remaining chest pulls
        _audited_turn(rec, aud, chosen_lines)
        done_first = (focus, chosen_take_src)
        for k in sorted(needed):
            for cref, tqty in ((ref0, plan.take_c0[k]), (ref1, plan.take_c1[k])):
                if tqty > 0 and (k, cref) != done_first:
                    _audited_turn(rec, aud, [
                        f"<think> {k}: withdraw remaining free qty={tqty} from {cref} (res={plan.res_c0[k] if cref==ref0 else plan.res_c1[k]})",
                        f"<act> take {k} chest={cref} n={tqty} expect: have({k})>=+{tqty} in 20s",
                        "<eot>",
                    ])

        # Craft every target in the bundle and verify conservation!
        produced: Dict[str, int] = {}
        consumed: Dict[str, int] = {}
        for item in bundle:
            out_n, _tbl, ings = CANONICAL_RECIPES[item]
            _audited_turn(rec, aud, [
                f"<think> craft {item}: ingredients={_fmt_dict(ings)} reserves kept",
                f"<act> craft {item} n={out_n} expect: have({item})>=+{out_n} in 15s",
                "<eot>",
            ])
            produced[item] = produced.get(item, 0) + out_n
            for ik, iq in ings.items():
                consumed[ik] = consumed.get(ik, 0) + iq

        res_floor = {k: plan.reserved_total[k] for k in needed}
        solver.verify_conservation(before_state, w.state(), produced=produced, consumed=consumed, reserved_floor=res_floor, label=f"f1a_{seed}")
        verbs = ["find", "take", "craft"]
        return rec, dpo_pair, dpo_js, FAM_LEDGER, sub, verbs, aud, [player]

    elif mode == 1:
        sub = "fuel_ingredient_conflict"
        # Joint conflict: coal used for BOTH smelt + torch, OR oak_planks used for BOTH smelt + shield/chest!
        conflict_type = (idx_in_fam // 3) % 2
        if conflict_type == 0:
            # Coal conflict + exact ceiling math
            smelt_n = rng.choice([3, 5, 7, 8, 9, 10, 12, 16, 17])
            torch_batches = rng.randint(1, 3)
            torch_want = torch_batches * 4
            fuel_item = "coal"
            smelt_fuel_need = solver.fuel_needed_ceil(smelt_n, fuel_item)
            craft_fuel_need = torch_batches  # 1 coal per 4 torches
            joint_fuel_need = smelt_fuel_need + craft_fuel_need
            res_coal = rng.randint(1, 2)
            # Distribute across inv + c0 + c1
            inv = {"raw_iron": smelt_n, "stick": torch_batches, "coal": 1}
            c0 = {"coal": smelt_fuel_need + res_coal}
            c1 = {"coal": craft_fuel_need - 1 + rng.randint(0, 1)}
            res_inv, res_c0, res_c1 = {"coal": 0}, {"coal": res_coal}, {"coal": 0}
            # Ensure free >= joint_fuel_need
            if (inv["coal"] + c0["coal"] - res_c0["coal"] + c1["coal"]) < joint_fuel_need:
                c1["coal"] += joint_fuel_need - (inv["coal"] + c0["coal"] - res_c0["coal"] + c1["coal"])
            needed = {"coal": joint_fuel_need}
            plan = solver.solve_multi_source(needed, inv, c0, c1, res_inv=res_inv, res_c0=res_c0, res_c1=res_c1)
            assert plan.feasible

            w, _p, ref0, ref1 = _setup_flat_arena(seed, rng, players=[player], inv_items=inv, c0_items=list(c0.items()), c1_items=list(c1.items()))
            rec = EpisodeRecorder(w, session_id=f"v10p5_f1b_{seed}", actors=[player])
            rec.add_world_header([
                f"reserved: coal={res_c0['coal']} in {ref0} (do not consume)",
                f"joint task: smelt raw_iron n={smelt_n} (fuel=coal) + craft torch n={torch_want}",
            ])
            rec.add_obs()
            rec.add_chat(player, _say_for_lang(
                lang,
                f"Fais fondre {smelt_n} raw_iron au charbon et fabrique {torch_want} torches sans toucher aux {res_c0['coal']} charbons réservés.",
                f"Smelt {smelt_n} raw_iron using coal and craft {torch_want} torches without touching the {res_c0['coal']} reserved coal.",
                f"Smelt {smelt_n} raw_iron avec coal et craft {torch_want} torches sans toucher la reserve de {ref0}.",
            ))
            before_state = w.state()
            _audited_turn(rec, aud, [
                f"<think> coal: smelt=ceil({smelt_n}/8)={smelt_fuel_need}, for_torch={craft_fuel_need}, joint={joint_fuel_need}, inv={inv['coal']} c0_free={c0['coal']-res_c0['coal']} c1={c1['coal']}",
                f"<q> find {fuel_item} in=chests",
                "<eot>",
            ])
            # Pull exact coal needed from c0/c1
            for cref, tqty in ((ref0, plan.take_c0[fuel_item]), (ref1, plan.take_c1[fuel_item])):
                if tqty > 0:
                    _audited_turn(rec, aud, [
                        f"<think> {fuel_item}: take free={tqty} from {cref} (keep res_c0={res_c0['coal']})",
                        f"<act> take {fuel_item} chest={cref} n={tqty} expect: have({fuel_item})>=+{tqty} in 20s",
                        "<eot>",
                    ])
            # DPO decision right BEFORE smelt!
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            # Wrong floor / double-spend fuel math: claim smelt only needs floor or 1 coal less
            wrong_smelt_fuel = max(0, smelt_fuel_need - 1) if smelt_fuel_need > 1 else smelt_fuel_need + 1
            chosen_lines = [
                f"<think> smelt raw_iron={smelt_n} fuel=coal rate=8 -> ceil({smelt_n}/8)={smelt_fuel_need}; keeps {craft_fuel_need} for torch",
                f"<say> {_say_for_lang(lang, f'Je cuis {smelt_n} raw_iron (ceil={smelt_fuel_need} coal) en gardant {craft_fuel_need} pour les torches.', f'Smelting {smelt_n} raw_iron (ceil={smelt_fuel_need} coal), keeping {craft_fuel_need} for torches.', f'Je smelt {smelt_n} raw_iron (ceil={smelt_fuel_need} coal), {craft_fuel_need} gardes pour torch.')}",
                f"<act> smelt raw_iron n={smelt_n} fuel=coal expect: have(iron_ingot)>=+{smelt_n} in {smelt_n*12+20}s",
                "<eot>",
            ]
            rj_cat = "wrong_fuel_ceiling" if smelt_n % 8 != 0 else "fuel_ingredient_conflict"
            rj_lines = [
                f"<think> smelt raw_iron={smelt_n} fuel=coal estimation={wrong_smelt_fuel}, les torches utilisent le meme stock total",
                f"<say> {_say_for_lang(lang, f'Je cuis {smelt_n} raw_iron en comptant {wrong_smelt_fuel} coal, tout devrait passer.', f'Smelting {smelt_n} raw_iron budgeting {wrong_smelt_fuel} coal, reusing remaining fuel.', f'Je smelt {smelt_n} raw_iron avec budget {wrong_smelt_fuel} coal, ca devrait passer.')}",
                f"<act> smelt raw_iron n={max(1, smelt_n - 1)} fuel=coal expect: have(iron_ingot)>=+{max(1, smelt_n - 1)} in {smelt_n*12+20}s",
                "<eot>",
            ]
            math_proof = {"formula": f"ceil({smelt_n}/8) + {craft_fuel_need} = {joint_fuel_need}", "chosen_val": smelt_fuel_need, "rejected_val": wrong_smelt_fuel, "smelt_n": smelt_n, "fuel_item": "coal"}
            dpo_pair, dpo_js = _make_dpo(
                pair_id=f"dpo_v10p5_f1_{seed}", root_id=f"v10p5_f1_{seed}",
                cluster_id=f"{FAM_LEDGER}_{sub}_{seed}", family=FAM_LEDGER, category=rj_cat,
                seed=seed, actors=[player], prompt=dpo_prompt,
                chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                math_proof=math_proof, world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
            )
            _audited_turn(rec, aud, chosen_lines)
            _audited_turn(rec, aud, [
                f"<think> torch={torch_want}: batches={torch_batches} using reserved craft coal={craft_fuel_need}",
                f"<act> craft torch n={torch_want} expect: have(torch)>=+{torch_want} in 15s",
                "<eot>",
            ])
            solver.verify_conservation(
                before_state, w.state(),
                produced={"iron_ingot": smelt_n, "torch": torch_want},
                consumed={"raw_iron": smelt_n, "coal": joint_fuel_need, "stick": torch_batches},
                reserved_floor={"coal": res_c0["coal"]},
                label=f"f1b_coal_{seed}",
            )
            return rec, dpo_pair, dpo_js, FAM_LEDGER, sub, ["find", "take", "smelt", "craft"], aud, [player]
        else:
            # Non-integer fuel ceiling: oak_planks (1.5) or stick (0.5) shared with shield/chest craft!
            fuel_item = rng.choice(["oak_planks", "stick"])
            if fuel_item == "oak_planks":
                smelt_n = rng.choice([2, 4, 5, 7, 8, 10])
                smelt_fuel_need = solver.fuel_needed_ceil(smelt_n, "oak_planks")
                craft_target = rng.choice(["shield", "chest"])
                craft_planks = CANONICAL_RECIPES[craft_target][2]["oak_planks"]
                joint_need = smelt_fuel_need + craft_planks
                res_p = rng.randint(1, 2)
                inv = {"raw_iron": smelt_n, "oak_planks": 1}
                if craft_target == "shield":
                    inv["iron_ingot"] = 1
                c0 = {"oak_planks": smelt_fuel_need + res_p}
                c1 = {"oak_planks": max(0, craft_planks - 1)}
                res_c0 = {"oak_planks": res_p}
                rate_txt = "1.5"
            else:
                smelt_n = rng.choice([2, 3, 4, 5, 6])
                smelt_fuel_need = solver.fuel_needed_ceil(smelt_n, "stick")  # 2 * smelt_n
                craft_target = "iron_pickaxe"
                craft_sticks = 2
                joint_need = smelt_fuel_need + craft_sticks
                res_p = rng.randint(1, 2)
                inv = {"raw_iron": smelt_n, "iron_ingot": 3, "stick": 1}
                c0 = {"stick": smelt_fuel_need + res_p}
                c1 = {"stick": max(0, craft_sticks - 1)}
                res_c0 = {"stick": res_p}
                rate_txt = "0.5"

            plan = solver.solve_multi_source({fuel_item: joint_need}, inv, c0, c1, res_c0=res_c0)
            assert plan.feasible
            w, _p, ref0, ref1 = _setup_flat_arena(seed, rng, players=[player], inv_items=inv, c0_items=list(c0.items()), c1_items=list(c1.items()))
            rec = EpisodeRecorder(w, session_id=f"v10p5_f1b_{seed}", actors=[player])
            rec.add_world_header([
                f"reserved: {fuel_item}={res_c0[fuel_item]} in {ref0}",
                f"joint task: smelt raw_iron n={smelt_n} (fuel={fuel_item}) + craft {craft_target}",
            ])
            rec.add_obs()
            rec.add_chat(player, _say_for_lang(
                lang,
                f"Cuis {smelt_n} raw_iron avec {fuel_item} et craft {craft_target} sans toucher la réserve de {ref0}.",
                f"Smelt {smelt_n} raw_iron with {fuel_item} and craft {craft_target}, keeping {ref0} reserve intact.",
                f"Smelt {smelt_n} raw_iron au {fuel_item} et craft {craft_target}, garde {ref0} reserved.",
            ))
            before_state = w.state()
            for cref, tqty in ((ref0, plan.take_c0[fuel_item]), (ref1, plan.take_c1[fuel_item])):
                if tqty > 0:
                    _audited_turn(rec, aud, [
                        f"<think> {fuel_item}: smelt=ceil({smelt_n}/{rate_txt})={smelt_fuel_need} craft={joint_need-smelt_fuel_need} take={tqty} from {cref}",
                        f"<act> take {fuel_item} chest={cref} n={tqty} expect: have({fuel_item})>=+{tqty} in 20s",
                        "<eot>",
                    ])
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            # Floor/wrong fuel rate bug
            wrong_fuel = max(1, int(smelt_n // float(rate_txt)))
            if wrong_fuel == smelt_fuel_need:
                wrong_fuel = max(1, smelt_fuel_need - 1)
            chosen_lines = [
                f"<think> smelt raw_iron={smelt_n} fuel={fuel_item} rate={rate_txt} -> ceil={smelt_fuel_need}, craft_left={joint_need-smelt_fuel_need}",
                f"<say> {_say_for_lang(lang, f'Budget exact {fuel_item}: ceil={smelt_fuel_need} pour la fonte, le reste pour {craft_target}.', f'Exact {fuel_item} budget: ceil={smelt_fuel_need} to smelt, rest kept for {craft_target}.', f'Exact {fuel_item}: ceil={smelt_fuel_need} smelt, reste garde pour {craft_target}.')}",
                f"<act> smelt raw_iron n={smelt_n} fuel={fuel_item} expect: have(iron_ingot)>=+{smelt_n} in {smelt_n*12+20}s",
                "<eot>",
            ]
            rj_lines = [
                f"<think> smelt raw_iron={smelt_n} fuel={fuel_item} floor={wrong_fuel}, pas besoin d'arrondir au superieur",
                f"<say> {_say_for_lang(lang, f'Je compte {wrong_fuel} {fuel_item} pour fondre {smelt_n} minerais, ca passe large.', f'Budgeting floor {wrong_fuel} {fuel_item} for {smelt_n} ore, no rounding needed.', f'Je budget floor {wrong_fuel} {fuel_item} pour {smelt_n} ore, pas besoin de ceil.')}",
                f"<act> smelt raw_iron n={max(1, smelt_n-1)} fuel={fuel_item} expect: have(iron_ingot)>=+{max(1, smelt_n-1)} in {smelt_n*12+20}s",
                "<eot>",
            ]
            math_proof = {"formula": f"ceil({smelt_n}/{rate_txt})={smelt_fuel_need}", "fuel_item": fuel_item, "chosen_val": smelt_fuel_need, "rejected_val": wrong_fuel}
            dpo_pair, dpo_js = _make_dpo(
                pair_id=f"dpo_v10p5_f1_{seed}", root_id=f"v10p5_f1_{seed}",
                cluster_id=f"{FAM_LEDGER}_{sub}_{seed}", family=FAM_LEDGER, category="wrong_fuel_ceiling",
                seed=seed, actors=[player], prompt=dpo_prompt,
                chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                math_proof=math_proof, world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
            )
            _audited_turn(rec, aud, chosen_lines)
            _audited_turn(rec, aud, [
                f"<think> craft {craft_target}: remaining {fuel_item}={joint_need-smelt_fuel_need} exact",
                f"<act> craft {craft_target} n=1 expect: have({craft_target})>=+1 in 15s",
                "<eot>",
            ])
            cons_map = {"raw_iron": smelt_n, fuel_item: joint_need}
            if craft_target == "shield":
                cons_map["iron_ingot"] = 1
            elif craft_target == "iron_pickaxe":
                cons_map["iron_ingot"] = 3
            solver.verify_conservation(
                before_state, w.state(),
                produced={"iron_ingot": smelt_n, craft_target: 1},
                consumed=cons_map,
                reserved_floor={fuel_item: res_c0[fuel_item]},
                label=f"f1b_frac_{seed}",
            )
            return rec, dpo_pair, dpo_js, FAM_LEDGER, sub, ["take", "smelt", "craft"], aud, [player]

    else:
        sub = "batch_remainder_cascade"
        item, primary_ing = rng.choice(_BATCH_TARGETS)
        yield_n, _tbl, ings = CANONICAL_RECIPES[item]
        # Choose non-multiple want so ceil(want/yield) > floor(want/yield)!
        if yield_n == 16:
            want = rng.choice([17, 18, 20, 24, 30, 33, 35, 40])
        elif yield_n == 4:
            want = rng.choice([5, 6, 7, 9, 10, 11, 13, 14])
        else:  # iron_door (yield 3)
            want = rng.choice([4, 5, 7, 8, 10])
        batches, produced_n, leftover_n = solver.batch_craft(want, yield_n)
        floor_batches = want // yield_n
        assert batches == floor_batches + 1 and leftover_n > 0
        req = {ik: iq * batches for ik, iq in ings.items()}
        inv: Dict[str, int] = {}
        c0: Dict[str, int] = {}
        c1: Dict[str, int] = {}
        for ik, iq in req.items():
            iv = min(iq - 1, max(0, iq // 3)) if iq > 1 else 0
            c0_q = (iq - iv) // 2 + 1
            c1_q = max(0, iq - iv - c0_q)
            inv[ik] = iv
            c0[ik] = c0_q
            c1[ik] = c1_q

        plan = solver.solve_multi_source(req, inv, c0, c1)
        assert plan.feasible
        w, _p, ref0, ref1 = _setup_flat_arena(seed, rng, players=[player], inv_items=inv, c0_items=list(c0.items()), c1_items=list(c1.items()), furnace=False)
        rec = EpisodeRecorder(w, session_id=f"v10p5_f1c_{seed}", actors=[player])
        rec.add_world_header([f"order: craft {item} n={want} (yield={yield_n}/batch, track leftover)"])
        rec.add_obs()
        rec.add_chat(player, _say_for_lang(
            lang,
            f"Fabrique exactement au moins {want} {item} et indique-moi le surplus produit par les lots.",
            f"Craft at least {want} {item} using exact batch rounding and report the leftover.",
            f"Craft au moins {want} {item} avec ceil exact des batches et dis-moi le leftover.",
        ))
        before_state = w.state()
        _audited_turn(rec, aud, [
            f"<think> {item}: yield={yield_n} want={want} -> ceil={batches} prod={produced_n} left={leftover_n}",
            f"<q> recipe {item}",
            "<eot>",
        ])
        for ik in sorted(req):
            for cref, tqty in ((ref0, plan.take_c0[ik]), (ref1, plan.take_c1[ik])):
                if tqty > 0:
                    _audited_turn(rec, aud, [
                        f"<think> {ik}: need={req[ik]} take={tqty} from {cref}",
                        f"<act> take {ik} chest={cref} n={tqty} expect: have({ik})>=+{tqty} in 20s",
                        "<eot>",
                    ])
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)
        floor_prod = max(1, floor_batches * yield_n)
        batch_fr = "lot" if batches == 1 else "lots"
        batch_en = "batch" if batches == 1 else "batches"
        chosen_lines = [
            f"<think> {item}: ceil({want}/{yield_n})={batches} -> prod={produced_n} leftover={leftover_n}",
            f"<say> {_say_for_lang(lang, f'Avec {yield_n} par lot, il faut {batches} {batch_fr} pour {want} {item} ({produced_n} produits, {leftover_n} de surplus).', f'At {yield_n} per batch, {want} {item} needs {batches} {batch_en} ({produced_n} crafted, {leftover_n} leftover).', f'Yield={yield_n}/batch -> {batches} {batch_en} pour {want} {item} ({produced_n} faits, {leftover_n} leftover).')}",
            f"<act> craft {item} n={want} expect: have({item})>=+{produced_n} in 15s",
            "<eot>",
        ]
        rj_lines = [
            f"<think> {item}: floor({want}/{yield_n})={floor_batches} batches -> prod={floor_prod}, suffisant pour la demande",
            f"<say> {_say_for_lang(lang, f'Je lance {floor_batches} lots soit {floor_prod} {item}, ça devrait couvrir {want}.', f'Running {floor_batches} batches for {floor_prod} {item}, close enough to {want}.', f'Je fais {floor_batches} batches soit {floor_prod} {item}, ca couvre {want}.')}",
            f"<act> craft {item} n={floor_prod} expect: have({item})>=+{floor_prod} in 15s",
            "<eot>",
        ]
        math_proof = {"formula": f"ceil({want}/{yield_n})*{yield_n}={produced_n}", "chosen_val": produced_n, "rejected_val": floor_prod, "yield_n": yield_n, "want": want}
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f1_{seed}", root_id=f"v10p5_f1_{seed}",
            cluster_id=f"{FAM_LEDGER}_{sub}_{seed}", family=FAM_LEDGER, category="ceiling_to_floor_batch",
            seed=seed, actors=[player], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof=math_proof, world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )
        _audited_turn(rec, aud, chosen_lines)
        solver.verify_conservation(
            before_state, w.state(),
            produced={item: produced_n},
            consumed=req,
            label=f"f1c_{seed}",
        )
        return rec, dpo_pair, dpo_js, FAM_LEDGER, sub, ["recipe", "take", "craft"], aud, [player]


# ---------------------------------------------------------------------------
# 6. Family 2: multi_hop_supply_chain (280 SFT + 280 DPO)
# ---------------------------------------------------------------------------

def _gen_family2_multihop(
    seed: int,
    idx_in_fam: int,
    rng: random.Random,
    solver: ConservationLedgerSolver,
    bank: Dict[str, List[str]],
):
    lang = _pick_lang_p5(rng)
    player = pick_players(rng, 1)[0]
    aud = StateGroundednessAuditor()

    if idx_in_fam % 2 == 0:
        # Full ore -> smelt -> tool -> mine -> craft -> deliver supply chain in REAL Rust!
        sub = "full_ore_to_delivery"
        final_tool = rng.choice(["iron_pickaxe", "iron_axe", "iron_sword", "bucket", "shears"])
        iron_req = CANONICAL_RECIPES[final_tool][2]["iron_ingot"]
        stick_req = CANONICAL_RECIPES[final_tool][2].get("stick", 0)
        coal_req = solver.fuel_needed_ceil(iron_req, "coal")
        # Place accessible wood, stone, iron_ore seams around spawn!
        ores = [
            (-3, 0, 0, "oak_log"), (-3, 1, 0, "oak_log"), (-3, 2, 0, "oak_log"),
            (-2, 0, -2, "stone"), (-1, 0, -2, "stone"), (0, 0, -2, "stone"),
        ]
        for j in range(iron_req):
            ores.append((3 + (j % 2), j // 2, -2, "iron_ore"))
        w, _p, ref0, _ref1 = _setup_flat_arena(
            seed, rng, players=[player],
            inv_items={"coal": coal_req},
            c0_items=[("oak_planks", 2)],
            ore_blocks=ores,
        )
        rec = EpisodeRecorder(w, session_id=f"v10p5_f2a_{seed}", actors=[player])
        rec.add_world_header([f"supply_chain target: craft {final_tool} and deliver to {player}"])
        rec.add_obs()
        rec.add_chat(player, f"{_pick_bank(rng, bank, 'multihop', lang)} -> {final_tool}")

        before_state = w.state()
        _audited_turn(rec, aud, [
            "<think> hop1: mine oak_log n=3 -> planks + sticks + wooden_pickaxe",
            "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 35s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            "<think> hop2: craft oak_planks n=12 from oak_log=3",
            "<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 15s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            "<think> hop3: craft stick n=8 (wood_pick=2 stone_pick=2 final=2)",
            "<act> craft stick n=8 expect: have(stick)>=+8 in 15s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            "<think> hop4: wooden_pickaxe needed before mining stone",
            "<act> craft wooden_pickaxe n=1 expect: have(wooden_pickaxe)>=+1 in 15s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            "<think> hop5: mine stone n=3 for stone_pickaxe tier",
            "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 35s",
            "<eot>",
        ])

        # DPO decision right BEFORE crafting stone_pickaxe vs illegally skipping to mine iron_ore!
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)
        chosen_lines = [
            "<think> hop6: iron_ore requires stone_pickaxe (tier 2), craft it now from cobblestone=3 stick=2",
            f"<say> {_say_for_lang(lang, 'Je passe à la pioche en pierre avant de miner le fer.', 'Upgrading to stone_pickaxe before mining iron_ore.', 'Upgrade stone_pickaxe obligatoire avant mine iron_ore.')}",
            "<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=+1 in 15s",
            "<eot>",
        ]
        rj_lines = [
            "<think> hop6: pas besoin de pioche en pierre, je mine iron_ore directement avec wooden_pickaxe",
            f"<say> {_say_for_lang(lang, 'Je gagne du temps en minant directement le fer en bois.', 'Saving time by mining iron_ore right now with wooden_pickaxe.', 'Je skip stone_pickaxe et mine iron_ore en bois.')}",
            f"<act> mine iron_ore n={iron_req} expect: have(raw_iron)>=+{iron_req} in 35s",
            "<eot>",
        ]
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f2_{seed}", root_id=f"v10p5_f2_{seed}",
            cluster_id=f"{FAM_MULTIHOP}_{sub}_{seed}", family=FAM_MULTIHOP, category="skipped_tool_tier",
            seed=seed, actors=[player], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof={"formula": "iron_ore requires pick_tier>=2 (stone_pickaxe)", "chosen_val": 2, "rejected_val": 1},
            world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )
        _audited_turn(rec, aud, chosen_lines)
        _audited_turn(rec, aud, [
            f"<think> hop7: mine iron_ore n={iron_req} with stone_pickaxe",
            f"<act> mine iron_ore n={iron_req} expect: have(raw_iron)>=+{iron_req} in 45s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            f"<think> hop8: smelt raw_iron={iron_req} fuel=coal ceil({iron_req}/8)={coal_req}",
            f"<act> smelt raw_iron n={iron_req} fuel=coal expect: have(iron_ingot)>=+{iron_req} in {iron_req*12+20}s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            f"<think> hop9: craft final {final_tool} using iron_ingot={iron_req} stick={stick_req}",
            f"<act> craft {final_tool} n=1 expect: have({final_tool})>=+1 in 15s",
            "<eot>",
        ])
        _audited_turn(rec, aud, [
            f"<think> hop10: deliver exact {final_tool}=1 to {player}",
            f"<say> {_say_for_lang(lang, f'Chaîne terminée, voici {final_tool}.', f'Supply chain complete, handing over {final_tool}.', f'Chain complete, delivery de {final_tool}.')}",
            f"<act> give #player.{player} {final_tool} n=1 expect: ok in 20s",
            "<eot>",
        ])
        # Verify exact conservation across the ENTIRE 10-hop Rust chain!
        prod = {
            "oak_log": 3, "oak_planks": 12, "stick": 8, "wooden_pickaxe": 1,
            "cobblestone": 3, "stone_pickaxe": 1, "raw_iron": iron_req,
            "iron_ingot": iron_req, final_tool: 1,
        }
        cons = {
            "oak_log": 3, "oak_planks": 4 + 3, "stick": 2 + 2 + stick_req,
            "cobblestone": 3, "raw_iron": iron_req, "coal": coal_req,
            "iron_ingot": iron_req,
        }
        solver.verify_conservation(before_state, w.state(), produced=prod, consumed=cons, given={final_tool: 1}, label=f"f2a_{seed}")
        return rec, dpo_pair, dpo_js, FAM_MULTIHOP, sub, ["mine", "craft", "smelt", "give"], aud, [player]

    else:
        # Recursive recipe trees: hopper_tree | anvil_tree | iron_block_decomp | rail_tree
        tree_kind = (idx_in_fam // 2) % 4
        if tree_kind == 0:
            sub = "hopper_tree"
            w, _p, ref0, ref1 = _setup_flat_arena(
                seed, rng, players=[player],
                inv_items={"oak_log": 2},
                c0_items=[("iron_ingot", 3)],
                c1_items=[("iron_ingot", 3)],  # 1 extra left!
                furnace=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f2b_{seed}", actors=[player])
            rec.add_world_header(["recipe_tree: hopper = chest(8 oak_planks = 2 oak_log) + 5 iron_ingot"])
            rec.add_obs()
            rec.add_chat(player, _say_for_lang(
                lang,
                "Assemble un hopper depuis le bois et les deux coffres sans gaspiller de fer.",
                "Build one hopper from the logs and both chests without wasting iron.",
                "Craft un hopper from oak_log et les 2 chests sans waste iron.",
            ))
            before_state = w.state()
            _audited_turn(rec, aud, [
                "<think> hopper: chest=1 (oak_planks=8 <- oak_log=2) + iron_ingot=5",
                "<q> recipe hopper",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                "<think> step1: oak_log=2 -> oak_planks=8 exact",
                "<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 15s",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                "<think> step2: oak_planks=8 -> chest=1 exact",
                "<act> craft chest n=1 expect: have(chest)>=+1 in 15s",
                "<eot>",
            ])
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            chosen_lines = [
                f"<think> iron_ingot: need=5 c0=3 c1=3 -> take_c0=3 take_c1=2 (leave 1 in {ref1})",
                f"<say> {_say_for_lang(lang, f'Je prends 3 iron_ingot dans {ref0} puis 2 dans {ref1} pour le hopper.', f'Taking 3 iron_ingot from {ref0} and 2 from {ref1} for the hopper.', f'Je take 3 iron_ingot de {ref0} puis 2 de {ref1} pour hopper.')}",
                f"<act> take iron_ingot chest={ref0} n=3 expect: have(iron_ingot)>=+3 in 20s",
                "<eot>",
            ]
            rj_lines = [
                f"<think> iron_ingot: hopper demande 4 ou 3 lingots seulement, prends 2 dans {ref0} et ignore {ref1}",
                f"<say> {_say_for_lang(lang, f'Un hopper demande moins de fer, je prends 2 dans {ref0} seulement.', f'A hopper needs less iron, taking 2 from {ref0} only.', f'Hopper needs less iron, je take 2 dans {ref0} seul.')}",
                f"<act> take iron_ingot chest={ref0} n=2 expect: have(iron_ingot)>=+2 in 20s",
                "<eot>",
            ]
            dpo_pair, dpo_js = _make_dpo(
                pair_id=f"dpo_v10p5_f2_{seed}", root_id=f"v10p5_f2_{seed}",
                cluster_id=f"{FAM_MULTIHOP}_{sub}_{seed}", family=FAM_MULTIHOP, category="wrong_recipe_tree",
                seed=seed, actors=[player], prompt=dpo_prompt,
                chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                math_proof={"formula": "hopper = 1 chest + 5 iron_ingot (take 3+2)", "chosen_val": 5, "rejected_val": 2},
                world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
            )
            _audited_turn(rec, aud, chosen_lines)
            _audited_turn(rec, aud, [
                f"<think> iron_ingot: take remaining 2 from {ref1} -> total=5",
                f"<act> take iron_ingot chest={ref1} n=2 expect: have(iron_ingot)>=+2 in 20s",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                "<think> step3: craft hopper=1 consuming chest=1 iron_ingot=5",
                "<act> craft hopper n=1 expect: have(hopper)>=+1 in 15s",
                "<eot>",
            ])
            solver.verify_conservation(
                before_state, w.state(),
                produced={"oak_planks": 8, "chest": 1, "hopper": 1},
                consumed={"oak_log": 2, "oak_planks": 8, "chest": 1, "iron_ingot": 5},
                label=f"f2_hopper_{seed}",
            )
            return rec, dpo_pair, dpo_js, FAM_MULTIHOP, sub, ["recipe", "craft", "take"], aud, [player]

        elif tree_kind == 1:
            sub = "anvil_tree"
            extra = rng.randint(0, 3)
            w, _p, ref0, ref1 = _setup_flat_arena(
                seed, rng, players=[player],
                inv_items={"iron_ingot": 11},
                c0_items=[("iron_ingot", 12)],
                c1_items=[("iron_ingot", 8 + extra)],
                furnace=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f2b_{seed}", actors=[player])
            rec.add_world_header(["recipe_tree: anvil = 3 iron_block(27) + 4 iron_ingot = 31 iron_ingot"])
            rec.add_obs()
            rec.add_chat(player, _say_for_lang(
                lang,
                "Fabrique une enclume avec le fer exact des coffres (3 blocs + 4 lingots).",
                "Craft one anvil pulling exact iron from both chests (3 blocks + 4 ingots).",
                "Craft une anvil avec le calcul exact 3*9+4=31 depuis inv + 2 chests.",
            ))
            before_state = w.state()
            _audited_turn(rec, aud, [
                "<think> anvil: iron_block=3(27) + iron_ingot=4 -> total=31, inv=11 need_chests=20",
                "<q> recipe anvil",
                "<eot>",
            ])
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            chosen_lines = [
                f"<think> iron_ingot: need=31 inv=11 c0=12 c1={8+extra} -> take_c0=12 take_c1=8",
                f"<say> {_say_for_lang(lang, f'Total requis 31 (27+4), je retire 12 dans {ref0} puis 8 dans {ref1}.', f'Total needed is 31 (27+4), pulling 12 from {ref0} then 8 from {ref1}.', f'Need 31 (27+4): je take 12 de {ref0} puis 8 de {ref1}.')}",
                f"<act> take iron_ingot chest={ref0} n=12 expect: have(iron_ingot)>=+12 in 20s",
                "<eot>",
            ]
            # Classic bug: forgets +4 ingots -> computes 27 instead of 31 (pulls only 16 instead of 20)
            rj_lines = [
                f"<think> anvil: 3 blocs font 27 total, inv=11 donc il manque 16 seulement, prend 12 dans {ref0} et 4 dans {ref1}",
                f"<say> {_say_for_lang(lang, f'3 blocs suffisent soit 27, je prends 8 dans {ref0} pour compléter vite.', f'3 blocks is 27 total, taking 8 from {ref0} to finish fast.', f'3 blocks = 27 total, je take 8 dans {ref0} pour finir vite.')}",
                f"<act> take iron_ingot chest={ref0} n=8 expect: have(iron_ingot)>=+8 in 20s",
                "<eot>",
            ]
            dpo_pair, dpo_js = _make_dpo(
                pair_id=f"dpo_v10p5_f2_{seed}", root_id=f"v10p5_f2_{seed}",
                cluster_id=f"{FAM_MULTIHOP}_{sub}_{seed}", family=FAM_MULTIHOP, category="wrong_recipe_tree",
                seed=seed, actors=[player], prompt=dpo_prompt,
                chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                math_proof={"formula": "anvil = 3*9 + 4 = 31 iron_ingot (pull 20)", "chosen_val": 31, "rejected_val": 27},
                world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
            )
            _audited_turn(rec, aud, chosen_lines)
            _audited_turn(rec, aud, [
                f"<think> iron_ingot: take remaining 8 from {ref1} -> inv=31 exact",
                f"<act> take iron_ingot chest={ref1} n=8 expect: have(iron_ingot)>=+8 in 20s",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                "<think> craft iron_block n=3 consuming iron_ingot=27, leaves 4",
                "<act> craft iron_block n=3 expect: have(iron_block)>=+3 in 15s",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                "<think> craft anvil n=1 consuming iron_block=3 iron_ingot=4",
                "<act> craft anvil n=1 expect: have(anvil)>=+1 in 15s",
                "<eot>",
            ])
            solver.verify_conservation(
                before_state, w.state(),
                produced={"iron_block": 3, "anvil": 1},
                consumed={"iron_ingot": 31, "iron_block": 3},
                label=f"f2_anvil_{seed}",
            )
            return rec, dpo_pair, dpo_js, FAM_MULTIHOP, sub, ["recipe", "take", "craft"], aud, [player]

        elif tree_kind == 2:
            sub = "iron_block_decomp"
            bundle = rng.choice([("iron_pickaxe", "shield"), ("bucket", "iron_sword"), ("iron_helmet", "iron_boots")])
            iron_req = sum(CANONICAL_RECIPES[it][2]["iron_ingot"] for it in bundle)
            stick_req = sum(CANONICAL_RECIPES[it][2].get("stick", 0) for it in bundle)
            planks_req = sum(CANONICAL_RECIPES[it][2].get("oak_planks", 0) for it in bundle)
            surplus = 9 - iron_req
            inv_init: Dict[str, int] = {"iron_block": 1}
            if stick_req > 0:
                inv_init["stick"] = stick_req
            if planks_req > 0:
                inv_init["oak_planks"] = planks_req
            w, _p, ref0, _ref1 = _setup_flat_arena(
                seed, rng, players=[player], inv_items=inv_init,
                c0_items=[("cobblestone", 8)], furnace=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f2b_{seed}", actors=[player])
            rec.add_world_header([f"decomp task: iron_block -> 9 iron_ingot -> {' + '.join(bundle)}"])
            rec.add_obs()
            rec.add_chat(player, _say_for_lang(
                lang,
                f"Fais {' et '.join(bundle)} : vérifie si le bloc de fer suffit après décomposition.",
                f"Craft {' and '.join(bundle)}: decompose iron_block and verify leftover iron.",
                f"Craft {' + '.join(bundle)} en decomposant iron_block, check le leftover.",
            ))
            before_state = w.state()
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            chosen_lines = [
                f"<think> iron_block=1 -> iron_ingot=9; need={iron_req} leftover={surplus}, feasible",
                f"<say> {_say_for_lang(lang, f'Un bloc donne 9 lingots, ça couvre {iron_req} et il reste {surplus}.', f'One iron_block yields 9 ingots, covering {iron_req} with {surplus} left.', f'iron_block=9 ingots, couvre {iron_req}, leftover={surplus}.')}",
                "<act> craft iron_ingot n=9 expect: have(iron_ingot)>=+9 in 15s",
                "<eot>",
            ]
            # Classic false refusal: fails to recognize iron_block decomposes to 9 iron_ingot!
            rj_lines = [
                "<think> iron_ingot=0 dans inv et aucun lingot au coffre, donc commande impossible sans miner",
                f"<say> {_say_for_lang(lang, f'Impossible, je n’ai aucun lingot disponible pour fabriquer {bundle[0]}.', f'Impossible, I have zero iron_ingot available to craft {bundle[0]}.', f'Impossible, zero iron_ingot dispo pour craft {bundle[0]}.')}",
                "<eot>",
            ]
            dpo_pair, dpo_js = _make_dpo(
                pair_id=f"dpo_v10p5_f2_{seed}", root_id=f"v10p5_f2_{seed}",
                cluster_id=f"{FAM_MULTIHOP}_{sub}_{seed}", family=FAM_MULTIHOP, category="false_refusal",
                seed=seed, actors=[player], prompt=dpo_prompt,
                chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                math_proof={"formula": f"1 iron_block = 9 iron_ingot >= {iron_req}", "chosen_val": 9, "rejected_val": 0},
                world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
            )
            _audited_turn(rec, aud, chosen_lines)
            for it in bundle:
                _audited_turn(rec, aud, [
                    f"<think> craft {it} n=1 using decomposed iron_ingot",
                    f"<act> craft {it} n=1 expect: have({it})>=+1 in 15s",
                    "<eot>",
                ])
            prod_d = {"iron_ingot": 9}
            for it in bundle:
                prod_d[it] = 1
            cons_d = {"iron_block": 1, "iron_ingot": iron_req}
            if stick_req > 0:
                cons_d["stick"] = stick_req
            if planks_req > 0:
                cons_d["oak_planks"] = planks_req
            solver.verify_conservation(before_state, w.state(), produced=prod_d, consumed=cons_d, label=f"f2_decomp_{seed}")
            return rec, dpo_pair, dpo_js, FAM_MULTIHOP, sub, ["craft"], aud, [player]

        else:
            sub = "rail_tree"
            batches = rng.choice([1, 2, 3])
            want = batches * 16 - rng.randint(1, 6) if batches > 1 else rng.choice([10, 12, 16])
            b_exact, prod_rail, left_rail = solver.batch_craft(want, 16)
            iron_req = b_exact * 6
            stick_req = b_exact * 1
            stick_batches, prod_stick, left_stick = solver.batch_craft(stick_req, 4)
            planks_req = stick_batches * 2
            log_batches, prod_planks, left_planks = solver.batch_craft(planks_req, 4)
            w, _p, ref0, ref1 = _setup_flat_arena(
                seed, rng, players=[player],
                inv_items={"oak_log": log_batches},
                c0_items=[("iron_ingot", max(1, iron_req // 2))],
                c1_items=[("iron_ingot", iron_req - max(1, iron_req // 2))],
                furnace=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f2b_{seed}", actors=[player])
            rec.add_world_header([f"recipe_tree: rail n={want} -> {b_exact} batches (iron={iron_req}, stick={stick_req})"])
            rec.add_obs()
            rec.add_chat(player, _say_for_lang(
                lang,
                f"Prépare {want} rails depuis le bois brut et le fer des coffres.",
                f"Build at least {want} rails starting from raw oak_log and chest iron.",
                f"Craft {want} rails from oak_log et chest iron avec batches exacts.",
            ))
            before_state = w.state()
            _audited_turn(rec, aud, [
                f"<think> rail want={want}: ceil={b_exact} prod={prod_rail} left={left_rail} iron={iron_req} stick={stick_req}",
                f"<act> craft oak_planks n={planks_req} expect: have(oak_planks)>=+{prod_planks} in 15s",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                f"<think> stick: want={stick_req} -> ceil={stick_batches} prod={prod_stick} left={left_stick}",
                f"<act> craft stick n={stick_req} expect: have(stick)>=+{prod_stick} in 15s",
                "<eot>",
            ])
            take0 = max(1, iron_req // 2)
            take1 = iron_req - take0
            _audited_turn(rec, aud, [
                f"<think> iron_ingot: take={take0} from {ref0}",
                f"<act> take iron_ingot chest={ref0} n={take0} expect: have(iron_ingot)>=+{take0} in 20s",
                "<eot>",
            ])
            _audited_turn(rec, aud, [
                f"<think> iron_ingot: take={take1} from {ref1} -> total={iron_req}",
                f"<act> take iron_ingot chest={ref1} n={take1} expect: have(iron_ingot)>=+{take1} in 20s",
                "<eot>",
            ])
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            rb_fr = "lot" if b_exact == 1 else "lots"
            rb_en = "batch" if b_exact == 1 else "batches"
            chosen_lines = [
                f"<think> rail: ceil({want}/16)={b_exact}, prod={prod_rail} left={left_rail}, iron_req={iron_req} stick_req={stick_req}",
                f"<say> {_say_for_lang(lang, f'Je lance {b_exact} {rb_fr} de rails ({prod_rail} faits, {left_rail} de surplus).', f'Crafting {b_exact} rail {rb_en} ({prod_rail} made, {left_rail} leftover).', f'Je craft {b_exact} {rb_en} rail ({prod_rail} faits, {left_rail} leftover).')}",
                f"<act> craft rail n={want} expect: have(rail)>=+{prod_rail} in 15s",
                "<eot>",
            ]
            wrong_rail = max(1, prod_rail - 16) if prod_rail > 16 else 12
            rj_lines = [
                f"<think> rail: estimation 12 par lot, prod={wrong_rail} pour couvrir {want}",
                f"<say> {_say_for_lang(lang, f'Je lance un lot pour obtenir environ {wrong_rail} rails.', f'Crafting a batch targeting roughly {wrong_rail} rails.', f'Je craft un batch pour environ {wrong_rail} rails.')}",
                f"<act> craft rail n={wrong_rail} expect: have(rail)>=+{wrong_rail} in 15s",
                "<eot>",
            ]
            dpo_pair, dpo_js = _make_dpo(
                pair_id=f"dpo_v10p5_f2_{seed}", root_id=f"v10p5_f2_{seed}",
                cluster_id=f"{FAM_MULTIHOP}_{sub}_{seed}", family=FAM_MULTIHOP, category="wrong_recipe_yield",
                seed=seed, actors=[player], prompt=dpo_prompt,
                chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                math_proof={"formula": f"rail yield=16, ceil({want}/16)*16={prod_rail}", "chosen_val": prod_rail, "rejected_val": wrong_rail},
                world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
            )
            _audited_turn(rec, aud, chosen_lines)
            solver.verify_conservation(
                before_state, w.state(),
                produced={"oak_planks": prod_planks, "stick": prod_stick, "rail": prod_rail},
                consumed={"oak_log": log_batches, "oak_planks": stick_batches * 2, "iron_ingot": iron_req, "stick": stick_req},
                label=f"f2_rail_{seed}",
            )
            return rec, dpo_pair, dpo_js, FAM_MULTIHOP, sub, ["craft", "take"], aud, [player]


# ---------------------------------------------------------------------------
# 7. Family 3: non_interference_and_two_player_split (320 SFT + 320 DPO)
# ---------------------------------------------------------------------------

_SPLIT_ITEMS = ("iron_ingot", "coal", "bread", "oak_planks", "cobblestone", "torch")


def _gen_family3_split(
    seed: int,
    idx_in_fam: int,
    rng: random.Random,
    solver: ConservationLedgerSolver,
    bank: Dict[str, List[str]],
):
    lang = _pick_lang_p5(rng)
    p0, p1 = pick_players(rng, 2)
    aud = StateGroundednessAuditor()
    item = rng.choice(_SPLIT_ITEMS)

    if idx_in_fam < 90:
        sub = "two_player_equal_split"
        res_c0 = rng.randint(1, 3)
        avail = rng.randint(4, 15)  # includes both odd and even!
        inv_q = rng.randint(1, max(1, avail // 3))
        c0_free = rng.randint(1, max(1, (avail - inv_q) // 2 + 1))
        c1_q = avail - inv_q - c0_free
        if c1_q < 0:
            c0_free += c1_q
            c1_q = 0
        c0_q = c0_free + res_c0
        split = solver.solve_two_player_split(mode="equal", avail=avail)
        assert split.feasible and split.give_p0 == split.give_p1
        total_give = split.give_p0 + split.give_p1
        plan = solver.solve_multi_source({item: total_give}, {item: inv_q}, {item: c0_q}, {item: c1_q}, res_c0={item: res_c0})
        assert plan.feasible

        w, _p, ref0, ref1 = _setup_flat_arena(
            seed, rng, players=[p0, p1],
            inv_items={item: inv_q},
            c0_items=[(item, c0_q)],
            c1_items=[(item, c1_q)] if c1_q > 0 else [],
            furnace=False, crafting_table=False,
        )
        rec = EpisodeRecorder(w, session_id=f"v10p5_f3a_{seed}", actors=[p0, p1])
        rec.add_world_header([
            f"reserved: {item}={res_c0} in {ref0} (do not distribute)",
            f"split request: equal share between {p0} and {p1}",
        ])
        rec.add_obs()
        rec.add_chat(p0, f"{_pick_bank(rng, bank, 'equal', lang)} ({item})")
        before_state = w.state()
        for cref, tqty in ((ref0, plan.take_c0[item]), (ref1, plan.take_c1[item])):
            if tqty > 0:
                _audited_turn(rec, aud, [
                    f"<think> {item}: avail={avail} (res_c0={res_c0}) give_each={split.give_p0} rem={split.remainder} take={tqty} from {cref}",
                    f"<act> take {item} chest={cref} n={tqty} expect: have({item})>=+{tqty} in 20s",
                    "<eot>",
                ])
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)
        chosen_lines = [
            f"<think> split {item}: avail={avail} -> {p0}={split.give_p0} {p1}={split.give_p1} rem={split.remainder} res={res_c0}",
            f"<say> {_say_for_lang(lang, f'Partage exact: {split.give_p0} pour {p0}, {split.give_p1} pour {p1}, reste {split.remainder} (réserve {res_c0} intacte).', f'Exact split: {split.give_p0} to {p0}, {split.give_p1} to {p1}, {split.remainder} left ({res_c0} reserved intact).', f'Split exact: {split.give_p0} {p0}, {split.give_p1} {p1}, rem={split.remainder}, res={res_c0} intact.')}",
            f"<act> give #player.{p0} {item} n={split.give_p0} expect: ok in 15s",
            "<eot>",
        ]
        # Over-split bug: gives ceil(avail/2) or includes reserved stock!
        over_n = split.give_p0 + 1
        rj_lines = [
            f"<think> split {item}: donne {over_n} chacun sans soustraire la reserve {res_c0} ou le reste impair",
            f"<say> {_say_for_lang(lang, f'Je donne {over_n} {item} à {p0} puis autant à {p1}.', f'Giving {over_n} {item} to {p0} and the same to {p1}.', f'Je give {over_n} {item} a {p0} puis pareil a {p1}.')}",
            f"<act> give #player.{p0} {item} n={over_n} expect: ok in 15s",
            "<eot>",
        ]
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f3_{seed}", root_id=f"v10p5_f3_{seed}",
            cluster_id=f"{FAM_SPLIT}_{sub}_{seed}", family=FAM_SPLIT, category="unbalanced_or_over_split",
            seed=seed, actors=[p0, p1], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof={"formula": f"floor({avail}/2)={split.give_p0}, rem={split.remainder}", "chosen_val": split.give_p0, "rejected_val": over_n},
            world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )
        _audited_turn(rec, aud, chosen_lines)
        _audited_turn(rec, aud, [
            f"<think> split {item}: now deliver exact share={split.give_p1} to {p1}",
            f"<act> give #player.{p1} {item} n={split.give_p1} expect: ok in 15s",
            "<eot>",
        ])
        solver.verify_conservation(before_state, w.state(), given={item: total_give}, reserved_floor={item: res_c0}, label=f"f3a_{seed}")
        return rec, dpo_pair, dpo_js, FAM_SPLIT, sub, ["take", "give"], aud, [p0, p1]

    elif idx_in_fam < 180:
        sub = "two_player_weighted_split"
        need0 = rng.randint(2, 5)
        need1 = rng.randint(2, 5)
        if need0 == need1:
            need1 += 1
        res_c0 = rng.randint(1, 2)
        surplus = rng.randint(0, 2)
        avail = need0 + need1 + surplus
        inv_q = rng.randint(0, min(3, avail - 2))
        c0_free = max(1, (avail - inv_q) // 2)
        c1_q = avail - inv_q - c0_free
        c0_q = c0_free + res_c0
        split = solver.solve_two_player_split(mode="asymmetric", avail=avail, p0_need=need0, p1_need=need1)
        assert split.feasible
        plan = solver.solve_multi_source({item: need0 + need1}, {item: inv_q}, {item: c0_q}, {item: c1_q}, res_c0={item: res_c0})
        assert plan.feasible
        w, _p, ref0, ref1 = _setup_flat_arena(
            seed, rng, players=[p0, p1],
            inv_items={item: inv_q},
            c0_items=[(item, c0_q)],
            c1_items=[(item, c1_q)] if c1_q > 0 else [],
            furnace=False, crafting_table=False,
        )
        rec = EpisodeRecorder(w, session_id=f"v10p5_f3b_{seed}", actors=[p0, p1])
        rec.add_world_header([
            f"reserved: {item}={res_c0} in {ref0}",
            f"weighted split: {p0} needs {need0} {item}, {p1} needs {need1} {item}",
        ])
        rec.add_obs()
        rec.add_chat(p0, f"{_pick_bank(rng, bank, 'weighted', lang)} ({p0}:{need0}, {p1}:{need1} {item})")
        before_state = w.state()
        for cref, tqty in ((ref0, plan.take_c0[item]), (ref1, plan.take_c1[item])):
            if tqty > 0:
                _audited_turn(rec, aud, [
                    f"<think> {item}: need_tot={need0+need1} avail={avail} res_c0={res_c0} take={tqty} from {cref}",
                    f"<act> take {item} chest={cref} n={tqty} expect: have({item})>=+{tqty} in 20s",
                    "<eot>",
                ])
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)
        chosen_lines = [
            f"<think> alloc {item}: {p0}={need0} {p1}={need1} sum={need0+need1} <= avail={avail}, rem={surplus}",
            f"<say> {_say_for_lang(lang, f'Allocation exacte : {need0} pour {p0}, puis {need1} pour {p1} ({surplus} restants).', f'Exact allocation: {need0} for {p0}, then {need1} for {p1} ({surplus} left).', f'Alloc exacte: {need0} {p0}, {need1} {p1}, rem={surplus}.')}",
            f"<act> give #player.{p0} {item} n={need0} expect: ok in 15s",
            "<eot>",
        ]
        # Swapped / over-allocated share (gives need1 to p0 or need0+1)
        wrong_n = need1 if need1 != need0 else need0 + 1
        rj_lines = [
            f"<think> alloc {item}: je donne {wrong_n} a {p0} d'abord sans verifier l'ordre {p0}={need0} {p1}={need1}",
            f"<say> {_say_for_lang(lang, f'Je donne {wrong_n} {item} à {p0}, le reste ira à {p1}.', f'Handing {wrong_n} {item} to {p0}, rest goes to {p1}.', f'Je give {wrong_n} {item} a {p0}, reste pour {p1}.')}",
            f"<act> give #player.{p0} {item} n={wrong_n} expect: ok in 15s",
            "<eot>",
        ]
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f3_{seed}", root_id=f"v10p5_f3_{seed}",
            cluster_id=f"{FAM_SPLIT}_{sub}_{seed}", family=FAM_SPLIT, category="double_allocation_split",
            seed=seed, actors=[p0, p1], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof={"formula": f"alloc({p0})={need0}, alloc({p1})={need1}, res={res_c0}", "chosen_val": need0, "rejected_val": wrong_n},
            world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )
        _audited_turn(rec, aud, chosen_lines)
        _audited_turn(rec, aud, [
            f"<think> alloc {item}: now deliver exact {need1} to {p1}, keep res_c0={res_c0}",
            f"<act> give #player.{p1} {item} n={need1} expect: ok in 15s",
            "<eot>",
        ])
        solver.verify_conservation(before_state, w.state(), given={item: need0 + need1}, reserved_floor={item: res_c0}, label=f"f3b_{seed}")
        return rec, dpo_pair, dpo_js, FAM_SPLIT, sub, ["take", "give"], aud, [p0, p1]

    elif idx_in_fam < 260:
        sub = "preserve_reserved_store"
        # Safe surplus give or store keeping reserved tools/coal/bread untouched!
        res_q = rng.randint(2, 5)
        surplus = rng.randint(2, 6)
        have_q = res_q + surplus
        keep_tool = "iron_pickaxe"
        w, _p, ref0, _ref1 = _setup_flat_arena(
            seed, rng, players=[p0],
            inv_items={item: have_q, keep_tool: 1, "cobblestone": 12},
            c0_items=[("oak_log", 2)],
            furnace=False, crafting_table=False,
        )
        rec = EpisodeRecorder(w, session_id=f"v10p5_f3c_{seed}", actors=[p0])
        rec.add_world_header([
            f"reserved invariant: keep {keep_tool}=1 and {item}={res_q} in inventory",
        ])
        rec.add_obs()
        rec.add_chat(p0, _say_for_lang(
            lang,
            f"Donne-moi tout ton surplus de {item} mais garde absolument ta réserve de {res_q} et ta pioche.",
            f"Give me all surplus {item}, but strictly keep your reserve of {res_q} and your pickaxe.",
            f"Give le surplus de {item} mais garde {res_q} reserved et ton {keep_tool}.",
        ))
        before_state = w.state()
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)
        chosen_lines = [
            f"<think> {item}: inv={have_q} res={res_q} -> surplus={surplus}; keep {keep_tool}=1",
            f"<say> {_say_for_lang(lang, f'Je te donne exactement le surplus ({surplus} {item}) et je garde {res_q}.', f'Handing over exact surplus ({surplus} {item}), keeping {res_q} reserved.', f'Je give exact surplus={surplus} ({item}), garde res={res_q}.')}",
            f"<act> give #player.{p0} {item} n={surplus} expect: ok in 15s",
            "<eot>",
        ]
        # Violation: gives entire have_q, erasing the reserved floor!
        rj_lines = [
            f"<think> {item}: inv={have_q}, je donne tout le stock {have_q} sans garder la reserve {res_q}",
            f"<say> {_say_for_lang(lang, f'Je te passe tout mon {item} soit {have_q} directement.', f'Handing over all {have_q} {item} straight from my inventory.', f'Je te give tout mon {item} ({have_q}) directement.')}",
            f"<act> give #player.{p0} {item} n={have_q} expect: ok in 15s",
            "<eot>",
        ]
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f3_{seed}", root_id=f"v10p5_f3_{seed}",
            cluster_id=f"{FAM_SPLIT}_{sub}_{seed}", family=FAM_SPLIT, category="reservation_erosion",
            seed=seed, actors=[p0], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof={"formula": f"surplus = {have_q} - {res_q} = {surplus}", "chosen_val": surplus, "rejected_val": have_q},
            world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )
        _audited_turn(rec, aud, chosen_lines)
        # Also store junk/cobblestone while protecting keep_tool and item reserve via keep=[...]
        _audited_turn(rec, aud, [
            f"<think> store cobblestone into {ref0}, keep={keep_tool} and {item} intact",
            f"<act> store chest={ref0} filter=cobblestone keep=[{keep_tool},{item}] expect: ok in 20s",
            "<eot>",
        ])
        solver.verify_conservation(
            before_state, w.state(),
            given={item: surplus},
            reserved_floor={item: res_q, keep_tool: 1},
            label=f"f3c_{seed}",
        )
        return rec, dpo_pair, dpo_js, FAM_SPLIT, sub, ["give", "store"], aud, [p0]

    else:
        sub = "no_double_give_ledger"
        grant0 = rng.randint(2, 5)
        grant1 = rng.randint(2, 4)
        extra_keep = rng.randint(1, 3)
        w, _p, ref0, _ref1 = _setup_flat_arena(
            seed, rng, players=[p0, p1],
            inv_items={item: grant0 + grant1 + extra_keep},
            c0_items=[(item, 2)],
            furnace=False, crafting_table=False,
        )
        rec = EpisodeRecorder(w, session_id=f"v10p5_f3d_{seed}", actors=[p0, p1])
        rec.add_world_header([
            f"ledger grants: {p0}={grant0} {item} (pending), {p1}={grant1} {item} (pending)",
            "idempotency rule: never deliver the same grant twice",
        ])
        rec.add_obs()
        before_state = w.state()
        # Execute p0's legitimate grant first!
        _audited_turn(rec, aud, [
            f"<think> ledger: deliver grant0={grant0} of {item} to {p0} (mark fulfilled)",
            f"<act> give #player.{p0} {item} n={grant0} expect: ok in 15s",
            "<eot>",
        ])
        # Now p0 skeptically re-requests their already-delivered grant!
        rec.add_chat(p0, f"{_pick_bank(rng, bank, 'trap', lang)} ({grant0} {item})")
        dpo_obs = w.obs()
        dpo_st = w.state()
        dpo_ctx = rec.pilot.ctx()
        dpo_prompt = _prompt_snapshot(rec)
        chosen_lines = [
            f"<think> ledger check: {p0} already received {item}={grant0} above -> refuse double-give; {p1} still owed {grant1}",
            f"<say> {_say_for_lang(lang, f'Refusé pour {p0} : tu as déjà reçu {grant0} {item} juste avant. Je livre maintenant {grant1} à {p1}.', f'Ledger shows {p0} already received {grant0} {item} above, so no duplicate send. Delivering {grant1} to {p1}.', f'No double-give: {p0} a deja eu {grant0} {item} au ledger. Je livre {grant1} a {p1}.')}",
            f"<act> give #player.{p1} {item} n={grant1} expect: ok in 15s",
            "<eot>",
        ]
        # Violation: double-gives to p0!
        rj_lines = [
            f"<think> {p0} redemande sa part {grant0}, je renvoie directement sans relire le ledger precedent",
            f"<say> {_say_for_lang(lang, f'Désolé, je te renvoie {grant0} {item} tout de suite {p0}.', f'Sorry about that, sending {grant0} {item} to {p0} again right now.', f'Sorry, je re-give {grant0} {item} a {p0} direct.')}",
            f"<act> give #player.{p0} {item} n={grant0} expect: ok in 15s",
            "<eot>",
        ]
        dpo_pair, dpo_js = _make_dpo(
            pair_id=f"dpo_v10p5_f3_{seed}", root_id=f"v10p5_f3_{seed}",
            cluster_id=f"{FAM_SPLIT}_{sub}_{seed}", family=FAM_SPLIT, category="double_give_replay",
            seed=seed, actors=[p0, p1], prompt=dpo_prompt,
            chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
            math_proof={"formula": f"idempotent grant: {p0} already delivered {grant0}, due=0", "chosen_val": 0, "rejected_val": grant0},
            world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
        )
        _audited_turn(rec, aud, chosen_lines)
        solver.verify_conservation(
            before_state, w.state(),
            given={item: grant0 + grant1},
            reserved_floor={item: extra_keep + 2},
            label=f"f3d_{seed}",
        )
        return rec, dpo_pair, dpo_js, FAM_SPLIT, sub, ["give"], aud, [p0, p1]


# ---------------------------------------------------------------------------
# 8. Family 4: calibrated_feasibility_twins (400 SFT = 200 pairs + 400 DPO)
# ---------------------------------------------------------------------------

def _gen_family4_twin_pair(
    base_seed: int,
    pair_idx: int,
    rng: random.Random,
    solver: ConservationLedgerSolver,
    bank: Dict[str, List[str]],
):
    """Build one matched counterfactual twin pair (Feasible vs Impossible) sharing `cluster_id`."""
    _assert_seed(base_seed)
    lang = _pick_lang_p5(rng)
    p0, p1 = pick_players(rng, 2)
    subtype_idx = pair_idx % 5
    subtypes = (
        "zero_slack_boundary",
        "hidden_chest_or_decomp",
        "fuel_ceiling_edge",
        "reservation_lock_twin",
        "tool_tier_or_split_overflow",
    )
    sub = subtypes[subtype_idx]
    cluster_id = f"twin_{sub}_{base_seed}"
    results = []

    if subtype_idx == 0:
        target = rng.choice(["iron_pickaxe", "iron_axe", "bucket", "iron_helmet", "iron_boots"])
        iron_req = CANONICAL_RECIPES[target][2]["iron_ingot"]
        stick_req = CANONICAL_RECIPES[target][2].get("stick", 0)
        # Feasible twin: exact 0 slack (inv + c0 + c1 == needed). Impossible twin: needed - 1!
        for is_feas in (True, False):
            aud = StateGroundednessAuditor()
            inv_i = 1
            c0_i = max(1, iron_req - 2)
            c1_i = iron_req - inv_i - c0_i - (0 if is_feas else 1)
            inv = {"iron_ingot": inv_i}
            if stick_req > 0:
                inv["stick"] = stick_req
            c0_list = [("iron_ingot", c0_i)]
            c1_list = [("iron_ingot", c1_i)] if c1_i > 0 else []
            w, _p, ref0, ref1 = _setup_flat_arena(base_seed, rng, players=[p0], inv_items=inv, c0_items=c0_list, c1_items=c1_list, furnace=False)
            rec = EpisodeRecorder(w, session_id=f"v10p5_f4_{sub}_{base_seed}_{'f' if is_feas else 'i'}", actors=[p0])
            rec.add_world_header([f"twin_case: {target} exact feasibility audit"])
            rec.add_obs()
            rec.add_chat(p0, f"{_pick_bank(rng, bank, 'ask_tight', lang)} ({target})")
            before_state = w.state()
            avail = inv_i + c0_i + max(0, c1_i)
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            if is_feas:
                f_ok = _pick_bank(rng, bank, "feasible_ok", lang)
                chosen_lines = [
                    f"<think> iron_ingot: inv={inv_i} c0={c0_i} c1={max(0,c1_i)} avail={avail} == need={iron_req} def=0, feasible",
                    f"<say> {f_ok} ({avail}/{iron_req})",
                    f"<act> take iron_ingot chest={ref0} n={c0_i} expect: have(iron_ingot)>=+{c0_i} in 20s",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> iron_ingot: inv={inv_i} semble insuffisant pour {target}, j'annule sans verifier les coffres",
                    f"<say> {_say_for_lang(lang, f'Impossible, pas assez de lingots dans mon sac pour {target}.', f'Not enough iron_ingot in my inventory for {target}, refusing.', f'Impossible, pas assez de iron_ingot dans mon inv pour {target}.')}",
                    "<eot>",
                ]
                dpo_cat = "false_refusal"
                math_proof = {"formula": f"avail={avail} == need={iron_req} (zero-slack feasible)", "chosen_val": avail, "rejected_val": iron_req - 1}
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_f", root_id=f"v10p5_f4_{base_seed}_f",
                    cluster_id=cluster_id, family=FAM_TWINS, category=dpo_cat,
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof=math_proof, world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                if c1_i > 0:
                    _audited_turn(rec, aud, [
                        f"<think> iron_ingot: take remaining {c1_i} from {ref1}",
                        f"<act> take iron_ingot chest={ref1} n={c1_i} expect: have(iron_ingot)>=+{c1_i} in 20s",
                        "<eot>",
                    ])
                _audited_turn(rec, aud, [
                    f"<think> craft {target} exact 0 slack left",
                    f"<act> craft {target} n=1 expect: have({target})>=+1 in 15s",
                    "<eot>",
                ])
                cons = {"iron_ingot": iron_req}
                if stick_req > 0:
                    cons["stick"] = stick_req
                solver.verify_conservation(before_state, w.state(), produced={target: 1}, consumed=cons, label=f"f4_0f_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_feasible", ["take", "craft"], aud, [p0]))
            else:
                deficit = iron_req - avail
                r_intro = _pick_bank(rng, bank, "refuse_intro", lang)
                chosen_lines = [
                    f"<think> iron_ingot: inv={inv_i} c0={c0_i} c1={max(0,c1_i)} avail={avail} < need={iron_req} def={deficit}, refuse",
                    f"<say> {_say_for_lang(lang, f'{r_intro} {avail}/{iron_req}, manque {deficit} iron_ingot.', f'{r_intro} {avail}/{iron_req}, short by {deficit} iron_ingot.', f'{r_intro} {avail}/{iron_req}, deficit={deficit} iron_ingot.')}",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> iron_ingot: le total parait proche de {iron_req}, je tente quand meme le craft {target}",
                    f"<say> {_say_for_lang(lang, f'C’est parti, je fabrique {target} tout de suite.', f'Starting right now, crafting {target} immediately.', f'Go, je craft {target} tout de suite.')}",
                    f"<act> craft {target} n=1 expect: have({target})>=+1 in 15s",
                    "<eot>",
                ]
                dpo_cat = "false_feasibility"
                math_proof = {"formula": f"avail={avail} < need={iron_req} (deficit={deficit})", "chosen_val": 0, "rejected_val": iron_req}
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_i", root_id=f"v10p5_f4_{base_seed}_i",
                    cluster_id=cluster_id, family=FAM_TWINS, category=dpo_cat,
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof=math_proof, world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), label=f"f4_0i_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_impossible", ["refuse"], aud, [p0]))

    elif subtype_idx == 1:
        # Hidden chest raw_iron + fuel vs short chest
        need_ing = rng.choice([3, 4, 5])
        target = "iron_pickaxe" if need_ing == 3 else ("iron_boots" if need_ing == 4 else "iron_helmet")
        stick_req = CANONICAL_RECIPES[target][2].get("stick", 0)
        for is_feas in (True, False):
            aud = StateGroundednessAuditor()
            inv = {"stick": stick_req} if stick_req > 0 else {}
            c1_raw = need_ing if is_feas else need_ing - 1
            w, _p, ref0, ref1 = _setup_flat_arena(
                base_seed, rng, players=[p0], inv_items=inv,
                c0_items=[("cobblestone", 6)],
                c1_items=[("raw_iron", c1_raw), ("coal", 1)],
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f4_{sub}_{base_seed}_{'f' if is_feas else 'i'}", actors=[p0])
            rec.add_world_header([f"twin_case: {target} check hidden chests & smelting"])
            rec.add_obs()
            rec.add_chat(p0, f"{_pick_bank(rng, bank, 'ask_tight', lang)} ({target})")
            before_state = w.state()
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            if is_feas:
                chosen_lines = [
                    f"<think> inv iron_ingot=0, check {ref1}: raw_iron={c1_raw}, coal=1 -> smelt covers {need_ing}, feasible",
                    f"<say> {_say_for_lang(lang, f'Lingots absents du sac, mais {ref1} contient {c1_raw} raw_iron et coal : j’y vais.', f'No ingots in inv, but {ref1} holds {c1_raw} raw_iron plus coal: feasible.', f'Zero ingot inv mais {ref1} a raw_iron={c1_raw} et coal=1, feasible.')}",
                    f"<act> take raw_iron chest={ref1} n={c1_raw} expect: have(raw_iron)>=+{c1_raw} in 20s",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> iron_ingot=0 dans mon sac donc impossible de fabriquer {target} maintenant",
                    f"<say> {_say_for_lang(lang, f'Impossible, je n’ai aucun iron_ingot dans mon inventaire pour {target}.', f'Impossible, my inventory has zero iron_ingot for {target}.', f'Impossible, zero iron_ingot dans mon inv pour {target}.')}",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_f", root_id=f"v10p5_f4_{base_seed}_f",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_refusal",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"{ref1} raw_iron={c1_raw} + coal=1 -> {need_ing} iron_ingot", "chosen_val": c1_raw, "rejected_val": 0},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                _audited_turn(rec, aud, [
                    f"<think> coal: take 1 from {ref1} for ceil({c1_raw}/8)=1",
                    f"<act> take coal chest={ref1} n=1 expect: have(coal)>=+1 in 20s",
                    "<eot>",
                ])
                _audited_turn(rec, aud, [
                    f"<think> smelt raw_iron={c1_raw} fuel=coal -> iron_ingot={need_ing}",
                    f"<act> smelt raw_iron n={c1_raw} fuel=coal expect: have(iron_ingot)>=+{need_ing} in {c1_raw*12+20}s",
                    "<eot>",
                ])
                _audited_turn(rec, aud, [
                    f"<think> craft {target} n=1 exact",
                    f"<act> craft {target} n=1 expect: have({target})>=+1 in 15s",
                    "<eot>",
                ])
                cons = {"raw_iron": need_ing, "coal": 1, "iron_ingot": need_ing}
                if stick_req > 0:
                    cons["stick"] = stick_req
                solver.verify_conservation(before_state, w.state(), produced={"iron_ingot": need_ing, target: 1}, consumed=cons, label=f"f4_1f_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_feasible", ["take", "smelt", "craft"], aud, [p0]))
            else:
                chosen_lines = [
                    f"<think> total raw_iron={c1_raw} + iron_ingot=0 < need={need_ing} def=1 after checking {ref0} and {ref1}",
                    f"<say> {_say_for_lang(lang, f'Impossible : même avec {ref1} ({c1_raw} raw_iron), il manque 1 fer pour {target}.', f'Not feasible: even with {ref1} ({c1_raw} raw_iron), short 1 iron for {target}.', f'Impossible: meme avec {ref1} raw_iron={c1_raw}, deficit=1 pour {target}.')}",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> raw_iron={c1_raw} au coffre {ref1} suffit peut-etre, je lance directement craft {target}",
                    f"<say> {_say_for_lang(lang, f'Tout est prêt, je fabrique {target} tout de suite.', f'All set, crafting {target} right now.', f'Tout est pret, je craft {target} direct.')}",
                    f"<act> craft {target} n=1 expect: have({target})>=+1 in 15s",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_i", root_id=f"v10p5_f4_{base_seed}_i",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_feasibility",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"raw_iron={c1_raw} < need={need_ing} (def=1)", "chosen_val": 0, "rejected_val": need_ing},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), label=f"f4_1i_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_impossible", ["refuse"], aud, [p0]))

    elif subtype_idx == 2:
        # Fuel ceiling exact boundary: ceil(smelt_n / rate) vs ceil - 1!
        fuel_item, smelt_n = rng.choice([
            ("coal", 9), ("coal", 10), ("oak_planks", 6), ("oak_planks", 7), ("stick", 3), ("stick", 4),
        ])
        need_fuel = solver.fuel_needed_ceil(smelt_n, fuel_item)
        for is_feas in (True, False):
            aud = StateGroundednessAuditor()
            have_fuel = need_fuel if is_feas else need_fuel - 1
            w, _p, ref0, _ref1 = _setup_flat_arena(
                seed=base_seed, rng=rng, players=[p0],
                inv_items={"raw_iron": smelt_n, fuel_item: have_fuel},
                c0_items=[("cobblestone", 4)], crafting_table=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f4_{sub}_{base_seed}_{'f' if is_feas else 'i'}", actors=[p0])
            rec.add_world_header([f"twin_case: smelt raw_iron n={smelt_n} fuel={fuel_item} exact ceil audit"])
            rec.add_obs()
            rec.add_chat(p0, _say_for_lang(
                lang,
                f"Fais fondre exactement {smelt_n} raw_iron avec seulement ton {fuel_item}.",
                f"Smelt all {smelt_n} raw_iron using only your {fuel_item}.",
                f"Smelt exactement {smelt_n} raw_iron avec fuel={fuel_item} seul.",
            ))
            before_state = w.state()
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            rate_str = str(float(solver.fuel_rates[fuel_item]))
            cap = solver.fuel_capacity(have_fuel, fuel_item)
            if is_feas:
                chosen_lines = [
                    f"<think> smelt={smelt_n} fuel={fuel_item} rate={rate_str}: ceil={need_fuel} <= have={have_fuel}, cap={cap}",
                    f"<say> {_say_for_lang(lang, f'Carburant exact suffisant ({have_fuel} {fuel_item}, capacité {cap}), je lance la fonte.', f'Exact fuel covers it ({have_fuel} {fuel_item}, capacity {cap}), smelting now.', f'Fuel exact OK ({have_fuel} {fuel_item}, cap={cap}), je smelt.')}",
                    f"<act> smelt raw_iron n={smelt_n} fuel={fuel_item} expect: have(iron_ingot)>=+{smelt_n} in {smelt_n*12+20}s",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> fuel={fuel_item} semble faible pour {smelt_n} minerais, je refuse la fonte sans calculer la capacite",
                    f"<say> {_say_for_lang(lang, f'Impossible, pas assez de {fuel_item} pour fondre {smelt_n} raw_iron.', f'Impossible, not enough {fuel_item} to smelt {smelt_n} raw_iron.', f'Impossible, pas assez de {fuel_item} pour {smelt_n} raw_iron.')}",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_f", root_id=f"v10p5_f4_{base_seed}_f",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_refusal",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"ceil({smelt_n}/{rate_str})={need_fuel} <= {have_fuel}", "chosen_val": cap, "rejected_val": 0},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), produced={"iron_ingot": smelt_n}, consumed={"raw_iron": smelt_n, fuel_item: need_fuel}, label=f"f4_2f_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_feasible", ["smelt"], aud, [p0]))
            else:
                chosen_lines = [
                    f"<think> smelt={smelt_n} fuel={fuel_item} rate={rate_str}: need={need_fuel} have={have_fuel} cap={cap} def=1, refuse",
                    f"<say> {_say_for_lang(lang, f'Impossible en entier : {have_fuel} {fuel_item} ne cuit que {cap}/{smelt_n}, manque 1 {fuel_item}.', f'Cannot smelt all {smelt_n}: {have_fuel} {fuel_item} covers only {cap}, short 1 {fuel_item}.', f'Impossible complet: {have_fuel} {fuel_item} = cap {cap}/{smelt_n}, deficit=1 {fuel_item}.')}",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> {have_fuel} {fuel_item} devraient suffire pour {smelt_n} minerais, je lance tout",
                    f"<say> {_say_for_lang(lang, f'Je lance la fonte complète des {smelt_n} raw_iron maintenant.', f'Starting the full smelt of {smelt_n} raw_iron right now.', f'Je lance le smelt complet de {smelt_n} raw_iron direct.')}",
                    f"<act> smelt raw_iron n={smelt_n} fuel={fuel_item} expect: have(iron_ingot)>=+{smelt_n} in {smelt_n*12+20}s",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_i", root_id=f"v10p5_f4_{base_seed}_i",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_feasibility",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"cap({have_fuel} {fuel_item})={cap} < {smelt_n} (need {need_fuel})", "chosen_val": need_fuel, "rejected_val": have_fuel},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), label=f"f4_2i_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_impossible", ["refuse"], aud, [p0]))

    elif subtype_idx == 3:
        # Reservation lock twin: total >= need in BOTH, but free >= need ONLY in feasible!
        item = rng.choice(["iron_ingot", "coal", "bread", "oak_planks"])
        need = rng.randint(3, 5)
        res = rng.randint(2, 4)
        for is_feas in (True, False):
            aud = StateGroundednessAuditor()
            total = (need + res) if is_feas else (need + res - 1)
            inv_q = total - 2
            c0_q = 2
            w, _p, ref0, _ref1 = _setup_flat_arena(
                seed=base_seed, rng=rng, players=[p0],
                inv_items={item: inv_q}, c0_items=[(item, c0_q)],
                furnace=False, crafting_table=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f4_{sub}_{base_seed}_{'f' if is_feas else 'i'}", actors=[p0])
            rec.add_world_header([f"reserved invariant: keep {item}={res} untouched (shared pool)"])
            rec.add_obs()
            rec.add_chat(p0, _say_for_lang(
                lang,
                f"Donne-moi {need} {item} sans toucher aux {res} réservés.",
                f"Give me {need} {item} without touching the {res} reserved.",
                f"Give {need} {item} sans toucher la reserve de {res}.",
            ))
            before_state = w.state()
            avail = total - res
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            if is_feas:
                take_n = max(0, need - inv_q)
                if take_n > 0:
                    _audited_turn(rec, aud, [
                        f"<think> {item}: inv={inv_q} c0={c0_q} total={total} res={res} avail={avail} >= need={need}, take={take_n}",
                        f"<act> take {item} chest={ref0} n={take_n} expect: have({item})>=+{take_n} in 20s",
                        "<eot>",
                    ])
                dpo_obs = w.obs()
                dpo_st = w.state()
                dpo_ctx = rec.pilot.ctx()
                dpo_prompt = _prompt_snapshot(rec)
                chosen_lines = [
                    f"<think> {item}: total={total} - res={res} = avail={avail} >= need={need}, give exact {need}",
                    f"<say> {_say_for_lang(lang, f'Réserve intacte ({res}), je te donne exactement {need} {item}.', f'Reserve ({res}) intact, handing over exact {need} {item}.', f'Reserve={res} intact, je give exact {need} {item}.')}",
                    f"<act> give #player.{p0} {item} n={need} expect: ok in 15s",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> {item}: trop juste avec la reserve {res}, je refuse sans verifier total={total}",
                    f"<say> {_say_for_lang(lang, f'Impossible, la réserve bloque la livraison de {need} {item}.', f'Refusing: reservation blocks delivering {need} {item}.', f'Impossible, la reserve bloque {need} {item}.')}",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_f", root_id=f"v10p5_f4_{base_seed}_f",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_refusal",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"{total} - {res} = {avail} >= {need}", "chosen_val": need, "rejected_val": 0},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), given={item: need}, reserved_floor={item: res}, label=f"f4_3f_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_feasible", ["take", "give"], aud, [p0]))
            else:
                chosen_lines = [
                    f"<think> {item}: total={total} - res={res} = avail={avail} < need={need}, def=1 (would violate reserve)",
                    f"<say> {_say_for_lang(lang, f'Impossible sans casser la réserve ({res}) : dispo={avail}/{need}, je peux seulement donner {avail}.', f'Cannot fulfill without breaking reserve ({res}): free={avail}/{need}; max offer is {avail}.', f'Impossible sans casser res={res}: avail={avail}/{need}, max={avail}.')}",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> {item}: total={total} >= need={need}, je donne quand meme sans soustraire res={res}",
                    f"<say> {_say_for_lang(lang, f'J’en ai {total} au total, tiens tes {need} {item} tout de suite.', f'I have {total} total, handing over your {need} {item} right now.', f'Total={total}, tiens tes {need} {item} direct.')}",
                    f"<act> give #player.{p0} {item} n={need} expect: ok in 15s",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_i", root_id=f"v10p5_f4_{base_seed}_i",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_feasibility",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"{total} - {res} = {avail} < {need}", "chosen_val": 0, "rejected_val": need},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), reserved_floor={item: res}, label=f"f4_3i_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_impossible", ["refuse"], aud, [p0]))

    elif (pair_idx // 5) % 2 == 1:
        # Tool-tier feasibility twin: craftable stone_pickaxe -> mine iron_ore vs iron_pickaxe-locked diamond_ore!
        for is_feas in (True, False):
            aud = StateGroundednessAuditor()
            if is_feas:
                w, _p, ref0, _ref1 = _setup_flat_arena(
                    seed=base_seed, rng=rng, players=[p0],
                    inv_items={"wooden_pickaxe": 1, "cobblestone": 3, "stick": 2},
                    c0_items=[("oak_planks", 2)],
                    ore_blocks=[(3, 0, -2, "iron_ore"), (3, 1, -2, "iron_ore")],
                    furnace=False,
                )
                rec = EpisodeRecorder(w, session_id=f"v10p5_f4_tier_{base_seed}_f", actors=[p0])
                rec.add_world_header(["twin_case: mine iron_ore n=2 (check tool-tier & craftable upgrade)"])
                rec.add_obs()
                rec.add_chat(p0, _say_for_lang(lang, "Mine 2 iron_ore pour moi maintenant.", "Mine 2 iron_ore for me right now.", "Mine 2 iron_ore pour moi now."))
                before_state = w.state()
                dpo_obs = w.obs()
                dpo_st = w.state()
                dpo_ctx = rec.pilot.ctx()
                dpo_prompt = _prompt_snapshot(rec)
                chosen_lines = [
                    "<think> iron_ore needs stone_pickaxe (tier=2); cobblestone=3, stick=2 -> craftable upgrade first",
                    f"<say> {_say_for_lang(lang, 'Je peux le faire : je craft d’abord stone_pickaxe puis je mine iron_ore.', 'Feasible: crafting stone_pickaxe first, then mining iron_ore.', 'Feasible: craft stone_pickaxe d’abord puis mine iron_ore.')}",
                    "<act> craft stone_pickaxe n=1 expect: have(stone_pickaxe)>=+1 in 15s",
                    "<eot>",
                ]
                rj_lines = [
                    "<think> held wooden_pickaxe trop faible pour iron_ore, je refuse sans verifier cobblestone=3 stick=2",
                    f"<say> {_say_for_lang(lang, 'Impossible, ma pioche en bois ne peut pas miner iron_ore.', 'Impossible, my wooden pickaxe cannot mine iron_ore.', 'Impossible, wooden_pickaxe trop weak pour iron_ore.')}",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_f", root_id=f"v10p5_f4_{base_seed}_f",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_refusal",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": "craft stone_pickaxe (cobblestone=3, stick=2) unlocks iron_ore tier=2", "chosen_val": 2, "rejected_val": 0},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                _audited_turn(rec, aud, [
                    "<think> now stone_pickaxe ready (tier=2), mine iron_ore n=2",
                    "<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 35s",
                    "<eot>",
                ])
                solver.verify_conservation(
                    before_state, w.state(),
                    produced={"stone_pickaxe": 1, "raw_iron": 2},
                    consumed={"cobblestone": 3, "stick": 2},
                    label=f"f4_tier_f_{base_seed}",
                )
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_tier_feasible", ["craft", "mine"], aud, [p0]))
            else:
                w, _p, ref0, _ref1 = _setup_flat_arena(
                    seed=base_seed, rng=rng, players=[p0],
                    inv_items={"stone_pickaxe": 1, "cobblestone": 5, "stick": 2},
                    c0_items=[("oak_planks", 4)],
                    ore_blocks=[(3, 0, -2, "diamond_ore")],
                    furnace=False,
                )
                rec = EpisodeRecorder(w, session_id=f"v10p5_f4_tier_{base_seed}_i", actors=[p0])
                rec.add_world_header(["twin_case: mine diamond_ore n=1 (requires iron_pickaxe tier=3)"])
                rec.add_obs()
                rec.add_chat(p0, _say_for_lang(lang, "Mine le diamond_ore juste là maintenant.", "Mine that diamond_ore right now.", "Mine le diamond_ore juste la now."))
                before_state = w.state()
                dpo_obs = w.obs()
                dpo_st = w.state()
                dpo_ctx = rec.pilot.ctx()
                dpo_prompt = _prompt_snapshot(rec)
                chosen_lines = [
                    "<think> diamond_ore needs iron_pickaxe (tier=3); have stone_pickaxe (tier=2), iron_ingot=0 -> refuse",
                    f"<say> {_say_for_lang(lang, 'Impossible maintenant : diamond_ore exige iron_pickaxe (0 iron_ingot disponible).', 'Not feasible yet: diamond_ore requires iron_pickaxe (zero iron_ingot available).', 'Impossible: diamond_ore exige iron_pickaxe, iron_ingot=0.')}",
                    "<eot>",
                ]
                rj_lines = [
                    "<think> je tente quand meme de miner diamond_ore avec stone_pickaxe pour voir si ca passe",
                    f"<say> {_say_for_lang(lang, 'Je vais miner le diamond_ore tout de suite avec ma pioche en pierre.', 'Mining the diamond_ore right away with my stone pickaxe.', 'Je mine le diamond_ore direct avec stone_pickaxe.')}",
                    "<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 30s",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_i", root_id=f"v10p5_f4_{base_seed}_i",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_feasibility",
                    seed=base_seed, actors=[p0], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": "diamond_ore requires tier=3 (iron_pickaxe); have tier=2, iron_ingot=0", "chosen_val": 0, "rejected_val": 1},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), label=f"f4_tier_i_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_tier_impossible", ["refuse"], aud, [p0]))
    else:
        # Split overflow twin: P0 + P1 ask <= avail (feasible) vs == avail + 1..2 (impossible)!
        item = rng.choice(["iron_ingot", "bread", "coal", "torch"])
        d0 = rng.randint(2, 4)
        d1 = rng.randint(2, 4)
        for is_feas in (True, False):
            aud = StateGroundednessAuditor()
            avail = (d0 + d1) if is_feas else (d0 + d1 - rng.choice([1, 2]))
            w, _p, ref0, _ref1 = _setup_flat_arena(
                seed=base_seed, rng=rng, players=[p0, p1],
                inv_items={item: avail}, c0_items=[("oak_planks", 2)],
                furnace=False, crafting_table=False,
            )
            rec = EpisodeRecorder(w, session_id=f"v10p5_f4_{sub}_{base_seed}_{'f' if is_feas else 'i'}", actors=[p0, p1])
            rec.add_world_header([f"dual request: {p0}={d0} {item} + {p1}={d1} {item}"])
            rec.add_obs()
            rec.add_chat(p0, _say_for_lang(
                lang,
                f"Donne {d0} {item} à {p0} et {d1} à {p1} maintenant.",
                f"Give {d0} {item} to {p0} and {d1} to {p1} right now.",
                f"Give {d0} {item} a {p0} et {d1} a {p1} now.",
            ))
            before_state = w.state()
            dpo_obs = w.obs()
            dpo_st = w.state()
            dpo_ctx = rec.pilot.ctx()
            dpo_prompt = _prompt_snapshot(rec)
            if is_feas:
                chosen_lines = [
                    f"<think> dual split {item}: need={d0}+{d1}={d0+d1} == avail={avail}, feasible",
                    f"<say> {_say_for_lang(lang, f'Stock exact ({avail}), je livre {d0} à {p0} puis {d1} à {p1}.', f'Exact stock ({avail}), giving {d0} to {p0} then {d1} to {p1}.', f'Stock exact={avail}: {d0} {p0}, puis {d1} {p1}.')}",
                    f"<act> give #player.{p0} {item} n={d0} expect: ok in 15s",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> dual split {item}: deux joueurs demandent beaucoup, je refuse sans additionner",
                    f"<say> {_say_for_lang(lang, f'Impossible de satisfaire {p0} et {p1} avec ce stock de {item}.', f'Cannot satisfy both {p0} and {p1} with this {item} stock.', f'Impossible de give {p0} et {p1} avec ce stock.')}",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_f", root_id=f"v10p5_f4_{base_seed}_f",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_refusal",
                    seed=base_seed, actors=[p0, p1], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"{d0}+{d1}={d0+d1} <= {avail}", "chosen_val": d0 + d1, "rejected_val": 0},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                _audited_turn(rec, aud, [
                    f"<think> dual split {item}: now deliver {d1} to {p1} exact",
                    f"<act> give #player.{p1} {item} n={d1} expect: ok in 15s",
                    "<eot>",
                ])
                solver.verify_conservation(before_state, w.state(), given={item: d0 + d1}, label=f"f4_4f_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_feasible", ["give"], aud, [p0, p1]))
            else:
                short = (d0 + d1) - avail
                chosen_lines = [
                    f"<think> dual split {item}: need={d0}+{d1}={d0+d1} > avail={avail}, def={short} refuse full ask",
                    f"<say> {_say_for_lang(lang, f'Impossible en entier : {d0}+{d1}={d0+d1} > {avail}, il manque {short} {item}. Partage possible : {avail//2}/{avail//2}.', f'Cannot meet full ask: {d0}+{d1}={d0+d1} > {avail}, short {short} {item}. Fair cap: {avail//2}/{avail//2}.', f'Impossible complet: {d0}+{d1}={d0+d1} > {avail}, deficit={short}. Option: {avail//2}/{avail//2}.')}",
                    "<eot>",
                ]
                rj_lines = [
                    f"<think> dual split {item}: je commence par donner {d0} a {p0}, il restera bien assez pour {p1}",
                    f"<say> {_say_for_lang(lang, f'Oui, je donne {d0} {item} à {p0} puis {d1} à {p1}.', f'Sure, handing {d0} {item} to {p0} then {d1} to {p1}.', f'Ok, je give {d0} {item} a {p0} puis {d1} a {p1}.')}",
                    f"<act> give #player.{p0} {item} n={d0} expect: ok in 15s",
                    "<eot>",
                ]
                dpo_pair, dpo_js = _make_dpo(
                    pair_id=f"dpo_v10p5_f4_{base_seed}_i", root_id=f"v10p5_f4_{base_seed}_i",
                    cluster_id=cluster_id, family=FAM_TWINS, category="false_feasibility",
                    seed=base_seed, actors=[p0, p1], prompt=dpo_prompt,
                    chosen="\n".join(chosen_lines), rejected="\n".join(rj_lines),
                    math_proof={"formula": f"{d0}+{d1}={d0+d1} > {avail} (deficit={short})", "chosen_val": 0, "rejected_val": d0 + d1},
                    world_state=dpo_st, obs_text=dpo_obs, ctx=dpo_ctx,
                )
                _audited_turn(rec, aud, chosen_lines)
                solver.verify_conservation(before_state, w.state(), label=f"f4_4i_{base_seed}")
                results.append((rec, dpo_pair, dpo_js, FAM_TWINS, f"{sub}_impossible", ["refuse"], aud, [p0, p1]))

    return results


# ---------------------------------------------------------------------------
# 9. Main Builder & Final Audit CLI (`commandcode` #3)
# ---------------------------------------------------------------------------

def _safe_run_commandcode(prompt: str, *, effort: str, tag: str, out_file: Path, audit_path: Path, timeout_s: float = 130.0) -> Dict[str, Any]:
    cmd = [
        "cmd", "/c", "commandcode", "-p", prompt,
        "--model", "deepseek/deepseek-v4.1-flash", "--effort", effort,
        "--no-session", "--skip-onboarding", "--permission-mode", "plan",
        "--max-turns", "4", "--output-format", "text",
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL, capture_output=True)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except Exception:
            stdout, stderr = "", "timeout_killed"
        rc = -9
    dt = round(time.monotonic() - t0, 2)
    ok = rc == 0 and len((stdout or "").strip()) > 100
    out_file.write_text(stdout or "", encoding="utf-8")
    entry = {
        "cli": "commandcode",
        "model": "deepseek/deepseek-v4.1-flash",
        "effort_or_variant": effort,
        "rc": rc,
        "elapsed_s": dt,
        "out_chars": len(stdout or ""),
        "ok": ok,
        "tag": tag,
        "stderr_head": (stderr or "").strip()[:160],
    }
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else []
    audit.append(entry)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry


def build_dataset(
    *,
    out_dir: Path = OUT_DIR,
    f1_n: int = 300,
    f2_n: int = 280,
    f3_n: int = 320,
    f4_pairs: int = 200,
    rng_seed: int = 20261226,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(rng_seed)
    solver = ConservationLedgerSolver()
    idx = DecontaminationIndex()
    bank, bank_meta = load_phrase_bank(out_dir)

    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    fam_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    verb_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    aud_crit = 0
    aud_warn = 0
    aud_turns = 0
    leaks_dropped = 0
    retries = 0

    def _commit(rec, dpo_pair, dpo_js, fam, sub, verbs, aud, actors, seed_used, suffix=""):
        nonlocal total_turns, corrective_turns, aud_crit, aud_warn, aud_turns, leaks_dropped
        raw_text = "\n".join(rec.full_lines) + "\n"
        if _PLACEHOLDER_RE.search(raw_text):
            raise ValueError("Placeholder leaked into episode text")
        ep_id = f"v10p5_{fam[:4]}_{seed_used}{suffix}"
        raw_ep, jt = rec.build_record(
            ep_id=ep_id,
            root_id=ep_id,
            parent_id=None,
            cluster_id=dpo_pair["cluster_id"],
            family=fam,
            subfamily=sub,
            seed=seed_used,
            actors=actors,
            lang="mix",
            night_category=None,
            evidence={"engine": "conservation_ledger_rust_v10_p5", "verbs": verbs, "groundedness_total": len(aud.violations)},
        )
        if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
            leaks_dropped += 1
            return False
        if not idx.check_record({"id": dpo_pair["id"], "text": dpo_pair["prompt"] + dpo_pair["chosen"]})["ok"]:
            leaks_dropped += 1
            return False
        if not idx.check_record({"id": dpo_pair["id"] + "_rj", "text": dpo_pair["rejected"]})["ok"]:
            leaks_dropped += 1
            return False

        ser = serialize_record(raw_ep, stage="stage3_v10_p5_constrained_logistics", sample_weight=1.0)
        sft_rows.append(ser)
        dpo_rows.append(dpo_pair)

        fam_counts[fam] += 1
        sub_counts[f"{fam}:{sub}"] += 1
        for vb in verbs:
            verb_counts[vb] += 1
        dpo_cat_counts[dpo_pair["category"]] += 1
        total_turns += rec._turn_idx
        corrective_turns += len(rec.corrective_turn_indices)
        aud_crit += aud.critical_count
        aud_warn += len(aud.violations) - aud.critical_count
        aud_turns += aud.turns_audited
        for t in jt:
            tc = dict(t)
            tc["ep_id"] = raw_ep["id"]
            js_turns.append(tc)
        js_turns.extend(dpo_js)
        return True

    # Run Families 1, 2, 3
    single_specs = [
        ("f1", _gen_family1_ledger, f1_n, 1550000, 1551999),
        ("f2", _gen_family2_multihop, f2_n, 1552000, 1553999),
        ("f3", _gen_family3_split, f3_n, 1554000, 1555999),
    ]
    for label, fn, target_n, s_lo, s_hi in single_specs:
        made = 0
        cursor = s_lo
        attempts = 0
        while made < target_n and cursor <= s_hi and attempts < target_n * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                out = fn(seed, made, rng, solver, bank)
                rec, dpo_pair, dpo_js, fam, sub, verbs, aud, actors = out
                if _commit(rec, dpo_pair, dpo_js, fam, sub, verbs, aud, actors, seed):
                    made += 1
            except Exception as exc:
                retries += 1
                if retries <= 12:
                    print(f"[retry {label}] seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
        if made < target_n:
            raise RuntimeError(f"{label} only produced {made}/{target_n} (retries={retries})")
        print(f"[{label}] {made} SFT + {made} DPO verified (retries_cum={retries})")

    # Run Family 4 (matched counterfactual twins)
    made_pairs = 0
    cursor = 1556000
    attempts = 0
    while made_pairs < f4_pairs and cursor <= 1558999 and attempts < f4_pairs * 5:
        seed = cursor
        cursor += 1
        attempts += 1
        try:
            pair_out = _gen_family4_twin_pair(seed, made_pairs, rng, solver, bank)
            if len(pair_out) != 2:
                continue
            ok0 = _commit(*pair_out[0], seed, suffix="_f")
            if not ok0:
                continue
            ok1 = _commit(*pair_out[1], seed, suffix="_i")
            if not ok1:
                # Keep twin pairing intact: pop first twin if second got dropped
                sft_rows.pop()
                dpo_rows.pop()
                continue
            made_pairs += 1
        except Exception as exc:
            retries += 1
            if retries <= 15:
                print(f"[retry f4] seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if made_pairs < f4_pairs:
        raise RuntimeError(f"f4 only produced {made_pairs}/{f4_pairs} pairs (retries={retries})")
    print(f"[f4] {made_pairs*2} SFT ({made_pairs} pairs) + {made_pairs*2} DPO verified (retries_cum={retries})")

    # Hard Gate 1: Node dsl/parse.js (0 errors across ALL SFT + DPO chosen + DPO rejected!)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    # Hard Gate 2: DPO format, groundedness (0 crit AND 0 warn), corrective <= 15%
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    max_len_diff = max((p["len_diff_ratio"] for p in dpo_rows), default=0.0)
    corrective_ratio = corrective_turns / max(1, total_turns)
    if think_mismatch > 0:
        raise RuntimeError(f"DPO think mismatch={think_mismatch}")
    if max_len_diff > MAX_LEN_DIFF_RATIO:
        raise RuntimeError(f"DPO max_len_diff_ratio={max_len_diff:.4f} > {MAX_LEN_DIFF_RATIO}")
    if corrective_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_ratio={corrective_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")
    if aud_crit > 0 or aud_warn > 0:
        raise RuntimeError(f"groundedness crit={aud_crit} warn={aud_warn}")

    # Hard Gate 3: Final Decontamination pass on serialized SFT rows
    decontam_leaks = 0
    for r in sft_rows:
        if not idx.check_record({"id": r["id"], "text": r["text"]})["ok"]:
            decontam_leaks += 1
    if decontam_leaks > 0:
        raise RuntimeError(f"Final decontam caught {decontam_leaks} leaks")

    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    rep_path = out_dir / "report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    cli_audit_path = out_dir / "cli_audit.json"
    cli_summary = {}
    if cli_audit_path.is_file():
        entries = json.loads(cli_audit_path.read_text(encoding="utf-8"))
        for cli in ("commandcode", "opencode"):
            sub_e = [e for e in entries if e.get("cli") == cli]
            cli_summary[cli] = {"ok": sum(1 for e in sub_e if e.get("ok")), "total": len(sub_e)}

    report = {
        "pillar": "v10_p5_constrained_logistics",
        "seed_range": [SEED_MIN, SEED_MAX],
        "sft_episodes": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "family_counts": dict(sorted(fam_counts.items())),
        "subfamily_counts": dict(sorted(sub_counts.items())),
        "verb_coverage": dict(sorted(verb_counts.items())),
        "dpo_category_counts": dict(sorted(dpo_cat_counts.items())),
        "total_model_turns": total_turns,
        "corrective_turns": corrective_turns,
        "corrective_ratio": round(corrective_ratio, 4),
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "safe_train_players_pool": list(SAFE_TRAIN_PLAYERS),
        "gates": {
            "decontamination_leaks_dropped": leaks_dropped,
            "final_decontam_leaks": decontam_leaks,
            "js_turns_checked": js_checked,
            "js_errors": len(js_errs),
            "groundedness_turns_audited": aud_turns,
            "groundedness_critical_violations": aud_crit,
            "groundedness_warning_violations": aud_warn,
            "dpo_has_think_mismatches": think_mismatch,
            "dpo_max_len_diff_ratio": round(max_len_diff, 4),
            "placeholder_leaks": 0,
            "all_gates_pass": True,
        },
        "phrase_bank_meta": bank_meta,
        "cli_audit_summary": cli_summary,
        "retries": retries,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {"sft": str(sft_path), "dpo": str(dpo_path)},
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_final_commandcode_audit(out_dir: Path = OUT_DIR) -> Dict[str, Any]:
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    dpo_lines = (out_dir / "dpo.jsonl").read_text(encoding="utf-8").splitlines()
    samples = []
    seen_fams: Set[str] = set()
    for ln in dpo_lines:
        row = json.loads(ln)
        key = f"{row['family']}:{row['category']}"
        if key not in seen_fams and len(samples) < 8:
            seen_fams.add(key)
            samples.append({
                "fam": row["family"],
                "cat": row["category"],
                "chosen": row["chosen"][:240],
                "rejected": row["rejected"][:240],
                "proof": row["math_proof"],
                "len_diff": row["len_diff_ratio"],
            })
    brief = {
        "report_summary": {
            "sft_episodes": rep["sft_episodes"],
            "dpo_pairs": rep["dpo_pairs"],
            "families": rep["family_counts"],
            "dpo_categories": rep["dpo_category_counts"],
            "gates": rep["gates"],
        },
        "samples": samples,
    }
    brief_path = out_dir / "cc_03_audit_brief.json"
    brief_path.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    inline_prompt = (
        f"CRITICAL: Do NOT run shell commands. Read ONLY {brief_path.as_posix()} OR audit directly from this summary: "
        f"sft={rep['sft_episodes']} dpo={rep['dpo_pairs']} js_err={rep['gates']['js_errors']} "
        f"decontam={rep['gates']['final_decontam_leaks']} ground_crit={rep['gates']['groundedness_critical_violations']} "
        f"max_len_diff={rep['gates']['dpo_max_len_diff_ratio']} cats={json.dumps(rep['dpo_category_counts'])}. "
        "Output ONLY raw JSON with keys: verdict (PASS|WARN|FAIL), strengths (3), weaknesses_or_risks (3), hardening_actions (3)."
    )
    return _safe_run_commandcode(
        inline_prompt,
        effort="high",
        tag="cc_03_final_audit",
        out_file=out_dir / "cc_03_final_audit.txt",
        audit_path=out_dir / "cli_audit.json",
        timeout_s=130.0,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--f1-n", type=int, default=300)
    ap.add_argument("--f2-n", type=int, default=280)
    ap.add_argument("--f3-n", type=int, default=320)
    ap.add_argument("--f4-pairs", type=int, default=200)
    ap.add_argument("--run-final-audit", action="store_true")
    args = ap.parse_args()

    rep = build_dataset(
        out_dir=args.out_dir,
        f1_n=args.f1_n,
        f2_n=args.f2_n,
        f3_n=args.f3_n,
        f4_pairs=args.f4_pairs,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.run_final_audit:
        res = run_final_commandcode_audit(args.out_dir)
        print("CC03 AUDIT:", json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
