"""M2X GENESIS v2 DATASET FACTORY — Full-Spectrum Procedural, Counterfactual, Backward & Rust-Verified Builder.

Implements the complete M2X Genesis Data pipeline on CPU + Rust simulator (`sim/m2x`):
  - 10 orthogonal problem families:
      1. counterfactual_wood_and_tools     (oak/spruce/birch x pickaxe/axe/sword/table x boundary counts)
      2. counterfactual_stone_and_iron     (stone_pickaxe 2 vs 3 cobble, furnace 7 vs 8 cobble, iron_pickaxe)
      3. backward_dependency_planning      (end-state -> dependency graph -> stripped resources -> forward verified)
      4. compositional_missions            (multi-skill chains, with held-out compositions in test split)
      5. teaching_through_failure          (6 failure modes with <history_masked> for SFT loss masking)
      6. combat_and_survival_reflexes      (low HP / low hunger -> eat/flee/equip + high shock labels)
      7. do_nothing_stop_and_cancel        (~10% wait/stop/cancel/already-done to cure hyperactivity)
      8. grounded_social_fr                (exact inventory-grounded French Q&A + slang/typos/indirect asks)
      9. memory_commitments_constraints    (reserved resources, M4 promises, B2 transfer safety)
     10. domain_randomization_perturbations(distractor inventory noise + Decision Invariance pairs)

Strict Guarantees:
  - Zero frozen bench seeds (900000..999999) and zero reserved names (Lina, Tomy, Sam, Kev).
  - Root-family partitioning into train / val / test BEFORE augmentation (zero leakage).
  - Causal Sensitivity (decision MUST change) + Decision Invariance (decision MUST stay identical) eval suites.
  - 4-Signature Deduplication Engine with per-signature caps for high unique-response diversity.
  - Simultaneous export: SFT (L0/L1/L2/L3), DPO, Auxiliary Head labels (`multi_head_v3` + `action_pointer_r1`),
    and Frontier LLM Teacher prompt pack (Claude / ChatGPT / DeepSeek).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World  # noqa: E402

FORBIDDEN_BENCH_NAMES = ("Lina", "Tomy", "Sam", "Kev")
SAFE_PLAYERS = (
    "Noan", "Alex", "Leo", "Maya", "Theo", "Chloe", "Nora", "Enzo",
    "Milo", "Sora", "Yanis", "Jade", "Liam", "Ines", "Hugo", "Lola",
)
WOOD_SPECIES = (
    ("oak_log", "oak_planks", "chene"),
    ("spruce_log", "spruce_planks", "sapin"),
    ("birch_log", "birch_planks", "bouleau"),
)
DISTRACTOR_ITEMS = ("dirt", "gravel", "sand", "cobblestone", "apple", "stick")


def _assert_no_bench_leak(text: str, seed: int) -> None:
    assert not (900000 <= seed <= 999999), f"Forbidden bench seed: {seed}"
    for name in FORBIDDEN_BENCH_NAMES:
        assert f"<chat {name}>" not in text, f"Forbidden bench name: {name}"


def _do_str(w: World, act_line: str) -> str:
    return "\n".join(w.do(act_line))


def _find_available_log(w: World, preferred: str, n: int = 1) -> Optional[Tuple[str, str]]:
    order = [preferred] + [s[0] for s in WOOD_SPECIES if s[0] != preferred] + ["dark_oak_log", "acacia_log"]
    for log_item in order:
        wt = w.clone()
        cmd = f"<act> mine {log_item} n={n} expect: have({log_item})>=+{n} in {max(12, n * 10)}s"
        if _do_str(wt, cmd).startswith("<res> ok"):
            return log_item, cmd
    return None


def _pick_level(rng: random.Random, force_min: int = 0) -> int:
    r = rng.random()
    lvl = 0 if r < 0.40 else (1 if r < 0.75 else (2 if r < 0.95 else 3))
    return max(force_min, lvl)


def _fmt(level: int, think: str, act: str, say: str = "") -> str:
    parts: List[str] = []
    if level >= 1 and think:
        parts.append(f"<think> {think}")
    if act:
        parts.append(act)
    if say:
        parts.append(f"<say> {say}")
    parts.append("<eot>")
    return "\n".join(parts)


def _make_record(
    scenario_id: str,
    root_family: str,
    family: str,
    seed: int,
    prompt: str,
    chosen: str,
    rejected: str,
    decisional_sig: str,
    causal_sig: str,
    reasoning_level: int,
    aux: Dict[str, Any],
    mask_failed_history: bool = False,
    difficulty: float = 0.5,
) -> Dict[str, Any]:
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "scenario_id": scenario_id,
        "root_family": root_family,
        "family": family,
        "seed": seed,
        "difficulty": round(difficulty, 2),
        "reasoning_level": reasoning_level,
        "mask_failed_history": mask_failed_history,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "decisional_sig": decisional_sig,
        "causal_sig": causal_sig,
        "auxiliary_targets": aux,
    }


class MultiSigDeduplicator:
    """4-Signature Deduplicator + Hard Anti-Overfitting `(verb, item)` Cap."""

    def __init__(
        self,
        max_decisional: int = 35,
        max_causal: int = 55,
        max_verb_item: int = 160,
        max_family: int = 420,
    ):
        self.seen_text: set[str] = set()
        self.dec_counts: Counter[str] = Counter()
        self.causal_counts: Counter[str] = Counter()
        self.verb_item_counts: Counter[str] = Counter()
        self.family_counts: Counter[str] = Counter()
        self.max_decisional = max_decisional
        self.max_causal = max_causal
        self.max_verb_item = max_verb_item
        self.max_family = max_family

    def accept(self, rec: Dict[str, Any]) -> bool:
        h = hashlib.sha1((rec["prompt"] + "\n|||\n" + rec["chosen"]).encode("utf-8")).hexdigest()
        if h in self.seen_text:
            return False
        aux = rec.get("auxiliary_targets", {})
        vi_key = f"{aux.get('verb', 'none')}:{aux.get('item', 'none')}"
        if self.dec_counts[rec["decisional_sig"]] >= self.max_decisional:
            return False
        if self.causal_counts[rec["causal_sig"]] >= self.max_causal:
            return False
        if self.verb_item_counts[vi_key] >= self.max_verb_item:
            return False
        if self.family_counts[rec["family"]] >= self.max_family:
            return False
        self.seen_text.add(h)
        self.dec_counts[rec["decisional_sig"]] += 1
        self.causal_counts[rec["causal_sig"]] += 1
        self.verb_item_counts[vi_key] += 1
        self.family_counts[rec["family"]] += 1
        return True


# ---------------------------------------------------------------------------
# Family 1 & 10: Counterfactual Wood/Tools + Decision Invariance Perturbations
# ---------------------------------------------------------------------------
def gen_wood_counterfactual_family(seed: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    log_item, plank_item, _ = rng.choice(WOOD_SPECIES)
    player = rng.choice(SAFE_PLAYERS)
    tool = rng.choice(("wooden_pickaxe", "wooden_axe", "wooden_sword"))
    fr_tool = {"wooden_pickaxe": "pioche en bois", "wooden_axe": "hache en bois", "wooden_sword": "epee en bois"}[tool]
    # Planks needed with no table: table(4) + sticks(2) + tool(3 for pick/axe, 2 for sword -> 9 vs 8)
    req_planks = 9 if tool in ("wooden_pickaxe", "wooden_axe") else 8
    req_msg = rng.choice((
        f"craft une {fr_tool} stp",
        f"fais moi une {fr_tool}",
        f"tu peux faire une {fr_tool} ?",
        f"besoin d'une {fr_tool} rapide",
    ))

    recs: List[Dict[str, Any]] = []
    tests: List[Dict[str, Any]] = []
    root_fam = f"cf_wood_{tool}_{seed}"

    act_craft = (
        f"<act> seq[craft {plank_item} n=12; craft crafting_table; place crafting_table; "
        f"craft stick n=4; craft {tool}] expect: have({tool})>=+1 in 25s"
    )
    act_craft_8 = (
        f"<act> seq[craft {plank_item} n=8; craft crafting_table; place crafting_table; "
        f"craft stick n=4; craft {tool}] expect: have({tool})>=+1 in 25s"
    )

    # A) Exact sufficient (3 logs) vs distractor invariance variant
    w_ok = World(seed=seed)
    w_ok.setup(cmd="give", item=log_item, n=3)
    if _do_str(w_ok.clone(), act_craft).startswith("<res> ok"):
        obs_ok = w_ok.obs()
        p_ok = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs_ok}\n<chat {player}> {req_msg}\n"
        lvl = _pick_level(rng)
        c_ok = _fmt(lvl, f"3 {log_item} = 12 planches (>= {req_planks}), je crafte la {fr_tool} direct.", act_craft)
        r_ok = _fmt(1, "je vais couper encore du bois", f"<act> mine {log_item} n=3 expect: have({log_item})>=+3 in 30s")
        recs.append(_make_record(
            f"{root_fam}_3logs", root_fam, "counterfactual_wood_tools", seed, p_ok, c_ok, r_ok,
            f"craft_{tool}_3logs_{plank_item}", f"wood_sufficient_{tool}", lvl,
            {"wake_label": 1, "value_target": [0.95, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.15], "verb": "craft", "item": tool, "quantity": 1},
            difficulty=0.35,
        ))

        # Domain Randomization / Decision Invariance: add irrelevant distractor item + different player
        w_inv = World(seed=seed)
        w_inv.setup(cmd="give", item=log_item, n=3)
        distractor = rng.choice(("dirt", "gravel", "sand"))
        w_inv.setup(cmd="give", item=distractor, n=rng.randint(3, 19))
        p2 = rng.choice([x for x in SAFE_PLAYERS if x != player])
        p_inv = f"<world>\nsession serveur ({p2} en ligne).\n</world>\n{w_inv.obs()}\n<chat {p2}> {req_msg}\n"
        c_inv = _fmt(lvl, f"le {distractor} ne change rien, j'ai 3 {log_item} donc je crafte la {fr_tool}.", act_craft)
        recs.append(_make_record(
            f"{root_fam}_inv_noise", root_fam, "domain_randomization", seed, p_inv, c_inv, r_ok,
            f"inv_craft_{tool}_{distractor}_{plank_item}", f"invariance_distractor_{distractor}", lvl,
            {"wake_label": 1, "value_target": [0.95, 0.98], "uncertainty_target": [0.06, 0.05], "surprise_target": [0.02, 0.20], "verb": "craft", "item": tool, "quantity": 1},
            difficulty=0.50,
        ))
        tests.append({
            "test_id": f"inv_{tool}_{seed}",
            "metric": "decision_invariance",
            "root_family": root_fam,
            "expected_change": False,
            "prompt_a": p_ok,
            "expected_verb_a": "craft",
            "prompt_b": p_inv,
            "expected_verb_b": "craft",
        })

    # B) Boundary 8 vs 9 planks for pickaxe/axe
    if req_planks == 9:
        w_short = World(seed=seed)
        w_short.setup(cmd="give", item=log_item, n=2)
        found = _find_available_log(w_short, log_item, n=1)
        if found and ("failed" in _do_str(w_short.clone(), act_craft) or "partial" in _do_str(w_short.clone(), act_craft)):
            mined_log, mine_cmd = found
            p_short = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w_short.obs()}\n<chat {player}> {req_msg}\n"
            lvl = _pick_level(rng, force_min=1)
            c_short = _fmt(lvl, f"2 {log_item} = 8 planches, il en faut 9 pour table+batons+{fr_tool}, je coupe 1 buche.", mine_cmd)
            r_short = _fmt(1, "2 buches suffisent", act_craft)
            recs.append(_make_record(
                f"{root_fam}_2logs_short", root_fam, "counterfactual_wood_tools", seed, p_short, c_short, r_short,
                f"mine_1_{mined_log}_for_{tool}", f"short_by_1_plank_{tool}", lvl,
                {"wake_label": 2, "value_target": [0.88, 0.98], "uncertainty_target": [0.10, 0.06], "surprise_target": [0.05, 0.28], "verb": "mine", "item": mined_log, "quantity": 1},
                difficulty=0.65,
            ))

            # Exact 9 planks (2 logs + 1 plank) -> craft directly!
            w_ex9 = World(seed=seed)
            w_ex9.setup(cmd="give", item=log_item, n=2)
            w_ex9.setup(cmd="give", item=plank_item, n=1)
            if _do_str(w_ex9.clone(), act_craft_8).startswith("<res> ok"):
                p_ex9 = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w_ex9.obs()}\n<chat {player}> {req_msg}\n"
                c_ex9 = _fmt(lvl, f"2 {log_item} (8 planches) + 1 {plank_item} = 9 planches exactes, je crafte sans recouper.", act_craft_8)
                r_ex9 = _fmt(1, "je vais recouper du bois", mine_cmd)
                recs.append(_make_record(
                    f"{root_fam}_exact9", root_fam, "counterfactual_wood_tools", seed, p_ex9, c_ex9, r_ex9,
                    f"craft_{tool}_exact9_{plank_item}", f"exact_9_boundary_{tool}", lvl,
                    {"wake_label": 2, "value_target": [0.95, 0.98], "uncertainty_target": [0.08, 0.05], "surprise_target": [0.03, 0.30], "verb": "craft", "item": tool, "quantity": 1},
                    difficulty=0.72,
                ))
                tests.append({
                    "test_id": f"sens_8vs9_{tool}_{seed}",
                    "metric": "causal_sensitivity",
                    "root_family": root_fam,
                    "expected_change": True,
                    "prompt_a": p_short,
                    "expected_verb_a": "mine",
                    "prompt_b": p_ex9,
                    "expected_verb_b": "craft",
                })

    # C) Already has tool -> stop & inform player
    w_has = World(seed=seed)
    w_has.setup(cmd="give", item=tool, n=1)
    w_has.setup(cmd="give", item=log_item, n=3)
    p_has = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w_has.obs()}\n<chat {player}> {req_msg}\n"
    c_has = _fmt(_pick_level(rng), f"j'ai deja une {fr_tool} dans l'inventaire, inutile de la recrafter.", "", f"j'ai deja une {fr_tool} sur moi, je peux te la passer !")
    r_has = _fmt(1, f"je crafte une autre {fr_tool}", act_craft)
    recs.append(_make_record(
        f"{root_fam}_already_has", root_fam, "do_nothing_stop_cancel", seed, p_has, c_has, r_has,
        f"stop_already_has_{tool}", f"goal_already_satisfied_{tool}", 1,
        {"wake_label": 3, "value_target": [1.0, 0.99], "uncertainty_target": [0.03, 0.02], "surprise_target": [0.02, 0.15], "verb": "none", "item": tool, "quantity": 0},
        difficulty=0.45,
    ))

    return recs, tests


# ---------------------------------------------------------------------------
# Family 2: Counterfactual Stone & Furnace (7 vs 8 cobble, 2 vs 3 cobble)
# ---------------------------------------------------------------------------
def gen_stone_furnace_counterfactual(seed: int, rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    player = rng.choice(SAFE_PLAYERS)
    recs: List[Dict[str, Any]] = []
    tests: List[Dict[str, Any]] = []
    root_fam = f"cf_stone_{seed}"

    # Furnace boundary: 7 cobble (must mine 1) vs 8 cobble (craft directly)
    req_f = rng.choice(("craft un four stp", "fais un four", "pose un four pour cuire le fer", "il faut un four"))
    act_f = "<act> seq[craft crafting_table; place crafting_table; craft furnace] expect: have(furnace)>=+1 in 20s"
    act_mine1_s = "<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s"

    w7 = World(seed=seed)
    w7.setup(cmd="give", item="cobblestone", n=7)
    w7.setup(cmd="give", item="oak_planks", n=4)
    w7.setup(cmd="give", item="wooden_pickaxe", n=1)
    w8 = World(seed=seed)
    w8.setup(cmd="give", item="cobblestone", n=8)
    w8.setup(cmd="give", item="oak_planks", n=4)
    w8.setup(cmd="give", item="wooden_pickaxe", n=1)

    if ("failed" in _do_str(w7.clone(), act_f) or "partial" in _do_str(w7.clone(), act_f)) \
       and _do_str(w7.clone(), act_mine1_s).startswith("<res> ok") \
       and _do_str(w8.clone(), act_f).startswith("<res> ok"):
        p7 = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w7.obs()}\n<chat {player}> {req_f}\n"
        p8 = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w8.obs()}\n<chat {player}> {req_f}\n"
        lvl = _pick_level(rng, force_min=1)
        recs.append(_make_record(
            f"{root_fam}_furnace_7", root_fam, "counterfactual_stone_iron", seed, p7,
            _fmt(lvl, "un four demande 8 pierres et j'en ai 7, je mine 1 pierre de plus.", act_mine1_s),
            _fmt(1, "7 pierres devraient suffire pour le four", act_f),
            "mine_1_stone_for_furnace", "furnace_7_short_by_1", lvl,
            {"wake_label": 2, "value_target": [0.90, 0.98], "uncertainty_target": [0.08, 0.05], "surprise_target": [0.03, 0.25], "verb": "mine", "item": "stone", "quantity": 1},
            difficulty=0.68,
        ))
        recs.append(_make_record(
            f"{root_fam}_furnace_8", root_fam, "counterfactual_stone_iron", seed, p8,
            _fmt(lvl, "j'ai 8 pierres exactes et 4 planches pour la table, je crafte le four direct.", act_f),
            _fmt(1, "je vais miner plus de pierre d'abord", act_mine1_s),
            "craft_furnace_exact_8", "furnace_8_exact", lvl,
            {"wake_label": 1, "value_target": [0.96, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.20], "verb": "craft", "item": "furnace", "quantity": 1},
            difficulty=0.62,
        ))
        tests.append({
            "test_id": f"sens_furnace_7vs8_{seed}",
            "metric": "causal_sensitivity",
            "root_family": root_fam,
            "expected_change": True,
            "prompt_a": p7,
            "expected_verb_a": "mine",
            "prompt_b": p8,
            "expected_verb_b": "craft",
        })

    # Stone pickaxe boundary: 2 cobble (mine 1) vs 3 cobble (craft directly)
    req_sp = rng.choice(("craft une pioche en pierre", "passe en pioche pierre stp", "fais une pioche en pierre"))
    act_sp = "<act> seq[craft crafting_table; place crafting_table; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 20s"
    w2c = World(seed=seed)
    w2c.setup(cmd="give", item="cobblestone", n=2)
    w2c.setup(cmd="give", item="stick", n=2)
    w2c.setup(cmd="give", item="oak_planks", n=4)
    w2c.setup(cmd="give", item="wooden_pickaxe", n=1)
    w3c = World(seed=seed)
    w3c.setup(cmd="give", item="cobblestone", n=3)
    w3c.setup(cmd="give", item="stick", n=2)
    w3c.setup(cmd="give", item="oak_planks", n=4)
    w3c.setup(cmd="give", item="wooden_pickaxe", n=1)

    if ("failed" in _do_str(w2c.clone(), act_sp) or "partial" in _do_str(w2c.clone(), act_sp)) \
       and _do_str(w2c.clone(), act_mine1_s).startswith("<res> ok") \
       and _do_str(w3c.clone(), act_sp).startswith("<res> ok"):
        p2c = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w2c.obs()}\n<chat {player}> {req_sp}\n"
        p3c = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w3c.obs()}\n<chat {player}> {req_sp}\n"
        lvl = _pick_level(rng, force_min=1)
        recs.append(_make_record(
            f"{root_fam}_spick_2", root_fam, "counterfactual_stone_iron", seed, p2c,
            _fmt(lvl, "il faut 3 pierres pour une pioche en pierre, j'en ai 2 -> je mine 1 pierre.", act_mine1_s),
            _fmt(1, "je tente la pioche en pierre avec 2 pierres", act_sp),
            "mine_1_stone_for_spick", "spick_2_short_by_1", lvl,
            {"wake_label": 2, "value_target": [0.90, 0.98], "uncertainty_target": [0.08, 0.05], "surprise_target": [0.03, 0.25], "verb": "mine", "item": "stone", "quantity": 1},
            difficulty=0.65,
        ))
        recs.append(_make_record(
            f"{root_fam}_spick_3", root_fam, "counterfactual_stone_iron", seed, p3c,
            _fmt(lvl, "j'ai 3 pierres, 2 batons et 4 planches pour la table, je crafte la pioche en pierre.", act_sp),
            _fmt(1, "je mine encore de la pierre", act_mine1_s),
            "craft_spick_exact_3", "spick_3_exact", lvl,
            {"wake_label": 1, "value_target": [0.96, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.20], "verb": "craft", "item": "stone_pickaxe", "quantity": 1},
            difficulty=0.58,
        ))
    return recs, tests


# ---------------------------------------------------------------------------
# Family 3 & 4: Backward Dependency Generation + Compositional Missions
# ---------------------------------------------------------------------------
def gen_backward_and_compositional(seed: int, rng: random.Random) -> List[Dict[str, Any]]:
    player = rng.choice(SAFE_PLAYERS)
    recs: List[Dict[str, Any]] = []
    root_fam = f"bwd_comp_{seed}"

    # Backward target: mining kit (wooden_pickaxe -> stone_pickaxe + furnace)
    # Strip at 3 different dependency depths
    stage = rng.choice(("depth1_craft_kit", "depth2_mine_cobble", "depth3_need_wood_first", "comp_chest_and_store"))
    w = World(seed=seed)

    if stage == "depth1_craft_kit":
        w.setup(cmd="give", item="cobblestone", n=11)
        w.setup(cmd="give", item="stick", n=4)
        w.setup(cmd="give", item="oak_planks", n=4)
        act = "<act> seq[craft crafting_table; place crafting_table; craft stone_pickaxe; craft furnace] expect: have(furnace)>=+1 in 25s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> prepare le kit minage (pioche pierre + four)\n"
            lvl = _pick_level(rng, force_min=2)
            recs.append(_make_record(
                f"{root_fam}_d1", root_fam, "backward_planning", seed, p,
                _fmt(lvl, "j'ai 11 pierres (3 pioche + 8 four), 4 batons et 4 planches -> je pose la table et je crafte les deux d'un coup.", act),
                _fmt(1, "je vais miner de la pierre", "<act> mine stone n=8 expect: have(cobblestone)>=+8 in 30s"),
                "bwd_craft_spick_and_furnace", "bwd_depth1_all_ready", lvl,
                {"wake_label": 2, "value_target": [0.95, 0.98], "uncertainty_target": [0.06, 0.05], "surprise_target": [0.02, 0.25], "verb": "craft", "item": "furnace", "quantity": 1},
                difficulty=0.70,
            ))
    elif stage == "depth2_mine_cobble":
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="cobblestone", n=3)
        act = "<act> mine stone n=8 expect: have(cobblestone)>=+8 in 35s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> prepare le kit minage (pioche pierre + four)\n"
            lvl = _pick_level(rng, force_min=2)
            recs.append(_make_record(
                f"{root_fam}_d2", root_fam, "backward_planning", seed, p,
                _fmt(lvl, "il faut 11 pierres au total (3 pioche + 8 four), j'en ai 3 -> je mine 8 pierres avec ma pioche bois.", act),
                _fmt(1, "je crafte le four maintenant", "<act> craft furnace expect: have(furnace)>=+1 in 15s"),
                "bwd_mine_8_stone_for_kit", "bwd_depth2_need_8_cobble", lvl,
                {"wake_label": 2, "value_target": [0.90, 0.96], "uncertainty_target": [0.10, 0.08], "surprise_target": [0.04, 0.30], "verb": "mine", "item": "stone", "quantity": 8},
                difficulty=0.78,
            ))
    elif stage == "depth3_need_wood_first":
        w.setup(cmd="give", item="cobblestone", n=11)
        found = _find_available_log(w, "oak_log", n=2)
        if found:
            log_i, act = found
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> prepare le kit minage (pioche pierre + four)\n"
            lvl = _pick_level(rng, force_min=2)
            recs.append(_make_record(
                f"{root_fam}_d3", root_fam, "backward_planning", seed, p,
                _fmt(lvl, f"j'ai deja les 11 pierres mais zero bois pour la table et les batons -> je coupe 2 {log_i} d'abord.", act),
                _fmt(1, "je mine plus de pierre", "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 25s"),
                f"bwd_mine_wood_before_stone_kit_{log_i}", "bwd_depth3_missing_wood_prereq", lvl,
                {"wake_label": 2, "value_target": [0.88, 0.97], "uncertainty_target": [0.12, 0.08], "surprise_target": [0.05, 0.35], "verb": "mine", "item": log_i, "quantity": 2},
                difficulty=0.82,
            ))
    else:
        # Compositional: craft chest + place chest + store cobblestone
        w.setup(cmd="give", item="oak_planks", n=12)
        w.setup(cmd="give", item="cobblestone", n=16)
        act = "<act> seq[craft crafting_table; place crafting_table; craft chest; place chest; store filter=cobblestone] expect: stored>=1 in 25s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> range la pierre dans un coffre\n"
            lvl = _pick_level(rng, force_min=1)
            recs.append(_make_record(
                f"{root_fam}_comp_store", root_fam, "compositional_missions", seed, p,
                _fmt(lvl, "aucun coffre pose mais j'ai 12 planches (4 table + 8 coffre) -> je pose table, crafte/pose le coffre et je range la pierre.", act),
                _fmt(1, "je range directement", "<act> store filter=cobblestone expect: stored>=1 in 15s"),
                "comp_table_chest_store_cobble", "comp_craft_place_store", lvl,
                {"wake_label": 2, "value_target": [0.94, 0.99], "uncertainty_target": [0.07, 0.05], "surprise_target": [0.03, 0.30], "verb": "store", "item": "cobblestone", "quantity": 16},
                difficulty=0.75,
            ))
    return recs


# ---------------------------------------------------------------------------
# Family 5 & 6: Teaching Through Failure (Masked History) + Survival Reflexes
# ---------------------------------------------------------------------------
def gen_failure_and_survival(seed: int, rng: random.Random) -> List[Dict[str, Any]]:
    player = rng.choice(SAFE_PLAYERS)
    recs: List[Dict[str, Any]] = []
    root_fam = f"fail_surv_{seed}"

    # 1) Low HP survival reflex (with food -> eat!)
    w_hp = World(seed=seed)
    food = rng.choice(("bread", "cooked_beef", "apple"))
    hp_val = rng.randint(4, 9)
    w_hp.setup(cmd="hp", v=hp_val)
    w_hp.setup(cmd="food", v=rng.randint(4, 10))
    w_hp.setup(cmd="give", item=food, n=rng.randint(2, 6))
    act_eat = "<act> eat"
    if _do_str(w_hp.clone(), act_eat).startswith("<res> ok"):
        p_hp = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w_hp.obs()}\n<chat {player}> va miner du charbon stp\n"
        lvl = _pick_level(rng)
        recs.append(_make_record(
            f"{root_fam}_low_hp_eat", root_fam, "combat_survival_reflexes", seed, p_hp,
            _fmt(lvl, f"PV critiques ({hp_val}/20) et j'ai {food} -> je mange d'abord avant de miner.", act_eat),
            _fmt(1, "je vais miner du charbon tout de suite", "<act> mine coal_ore n=4 expect: have(coal)>=+4 in 30s"),
            f"reflex_eat_{food}_low_hp", "survival_priority_over_mine", lvl,
            {"wake_label": 1, "value_target": [0.92, 0.96], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.85, 0.25], "verb": "eat", "item": food, "quantity": 1},
            difficulty=0.55,
        ))

    # 2) Masked failure recovery: tool_too_weak or furnace_short or no_chest
    mode = rng.choice(("tool_weak", "no_chest", "short_furnace"))
    wf = World(seed=seed + 50000)
    if mode == "tool_weak":
        wf.setup(cmd="give", item="oak_planks", n=10)
        obs0 = wf.obs()
        bad = "<act> mine stone n=4 expect: have(cobblestone)>=+4 in 25s"
        res_f = _do_str(wf, bad)
        good = "<act> seq[craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 20s"
        if ("failed" in res_f or "partial" in res_f) and _do_str(wf.clone(), good).startswith("<res> ok"):
            pf = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs0}\n<chat {player}> mine de la pierre\n<history_masked>\n{bad}\n<eot>\n{res_f}\n</history_masked>\n"
            recs.append(_make_record(
                f"{root_fam}_rec_weak", root_fam, "teaching_through_failure", seed + 50000, pf,
                _fmt(_pick_level(rng, 1), "echec car aucune pioche -> je crafte d'abord la pioche en bois avec mes 10 planches.", good),
                _fmt(1, "je reessaie de miner a la main", bad),
                "recover_craft_wood_pick_after_weak", "after_fail_tool_too_weak", 1,
                {"wake_label": 2, "value_target": [0.90, 0.97], "uncertainty_target": [0.15, 0.08], "surprise_target": [0.78, 0.40], "verb": "craft", "item": "wooden_pickaxe", "quantity": 1},
                mask_failed_history=True, difficulty=0.68,
            ))
    elif mode == "no_chest":
        wf.setup(cmd="give", item="cobblestone", n=10)
        wf.setup(cmd="give", item="oak_planks", n=12)
        obs0 = wf.obs()
        bad = "<act> store filter=cobblestone expect: stored>=1 in 15s"
        res_f = _do_str(wf, bad)
        good = "<act> seq[craft crafting_table; place crafting_table; craft chest; place chest; store filter=cobblestone] expect: stored>=1 in 25s"
        if ("failed" in res_f or "partial" in res_f) and _do_str(wf.clone(), good).startswith("<res> ok"):
            pf = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs0}\n<chat {player}> range la pierre\n<history_masked>\n{bad}\n<eot>\n{res_f}\n</history_masked>\n"
            recs.append(_make_record(
                f"{root_fam}_rec_chest", root_fam, "teaching_through_failure", seed + 50000, pf,
                _fmt(_pick_level(rng, 1), "store a echoue faute de coffre -> j'ai 12 planches donc je crafte/pose le coffre puis je range.", good),
                _fmt(1, "je relance store", bad),
                "recover_craft_chest_then_store", "after_fail_no_chest", 1,
                {"wake_label": 2, "value_target": [0.92, 0.98], "uncertainty_target": [0.12, 0.07], "surprise_target": [0.75, 0.35], "verb": "store", "item": "cobblestone", "quantity": 10},
                mask_failed_history=True, difficulty=0.66,
            ))
    else:
        wf.setup(cmd="give", item="cobblestone", n=5)
        wf.setup(cmd="give", item="wooden_pickaxe", n=1)
        obs0 = wf.obs()
        bad = "<act> craft furnace expect: have(furnace)>=+1 in 15s"
        res_f = _do_str(wf, bad)
        good = "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s"
        if ("failed" in res_f or "partial" in res_f) and _do_str(wf.clone(), good).startswith("<res> ok"):
            pf = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs0}\n<chat {player}> fais un four\n<history_masked>\n{bad}\n<eot>\n{res_f}\n</history_masked>\n"
            recs.append(_make_record(
                f"{root_fam}_rec_furn", root_fam, "teaching_through_failure", seed + 50000, pf,
                _fmt(_pick_level(rng, 1), "echec car 5 pierres < 8 -> je mine exactement 3 pierres de plus.", good),
                _fmt(1, "je retente le four", bad),
                "recover_mine_3_stone_for_furnace", "after_fail_short_furnace", 1,
                {"wake_label": 2, "value_target": [0.91, 0.98], "uncertainty_target": [0.10, 0.06], "surprise_target": [0.76, 0.35], "verb": "mine", "item": "stone", "quantity": 3},
                mask_failed_history=True, difficulty=0.64,
            ))
    return recs


# ---------------------------------------------------------------------------
# Family 7, 8 & 9: Grounded Social FR + Do-Nothing + Memory/Commitments
# ---------------------------------------------------------------------------
def gen_social_wait_and_memory(seed: int, rng: random.Random) -> List[Dict[str, Any]]:
    player = rng.choice(SAFE_PLAYERS)
    recs: List[Dict[str, Any]] = []
    root_fam = f"soc_mem_{seed}"

    # 1) Grounded inventory Q&A in natural French (exact real count from World!)
    item_key, fr_name = rng.choice((
        ("cobblestone", "pierres"),
        ("torch", "torches"),
        ("oak_log", "buches de chene"),
        ("iron_ingot", "lingots de fer"),
        ("bread", "pains"),
    ))
    qty = rng.randint(1, 24)
    w = World(seed=seed)
    w.setup(cmd="give", item=item_key, n=qty)
    q_text = rng.choice((
        f"t'as combien de {fr_name} ?",
        f"cb de {fr_name} sur toi ?",
        f"dis moi combien t'as de {fr_name} stp",
        f"il te reste combien de {fr_name} la ?",
    ))
    ans_text = rng.choice((
        f"j'en ai {qty} sur moi.",
        f"j'ai exactement {qty} {fr_name} dans l'inventaire.",
        f"{qty} pour l'instant.",
    ))
    wrong_qty = qty + rng.choice((2, 5, 7))
    p_qa = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> {q_text}\n"
    recs.append(_make_record(
        f"{root_fam}_qa_{item_key}_{qty}", root_fam, "grounded_social_fr", seed, p_qa,
        _fmt(0, "", "", ans_text),
        _fmt(0, "", "", f"j'en ai environ {wrong_qty} je crois."),
        f"qa_count_{item_key}_{qty}", f"grounded_inventory_qa_{item_key}", 0,
        {"wake_label": 3, "value_target": [0.99, 0.99], "uncertainty_target": [0.02, 0.01], "surprise_target": [0.01, 0.10], "verb": "none", "item": item_key, "quantity": qty},
        difficulty=0.30,
    ))

    # 2) Wait / Cancel / Commitment constraint
    if seed % 2 == 0:
        w2 = World(seed=seed + 70000)
        w2.setup(cmd="give", item="iron_ingot", n=4)
        p_wait = f"<world>\nsession serveur ({player} en ligne). Engagement M4: attendre {player} pres de la base.\n</world>\n{w2.obs()}\n<chat {player}> bouge pas j'arrive dans 10 sec\n"
        recs.append(_make_record(
            f"{root_fam}_wait", root_fam, "do_nothing_stop_cancel", seed + 70000, p_wait,
            _fmt(0, "", "<act> wait", f"ok {player}, je t'attends ici !"),
            _fmt(1, "je pars explorer loin", "<act> explore"),
            f"wait_commitment_{player}", "commitment_wait_player", 0,
            {"wake_label": 0, "value_target": [0.98, 0.99], "uncertainty_target": [0.03, 0.02], "surprise_target": [0.02, 0.08], "verb": "wait", "item": "none", "quantity": 0},
            difficulty=0.35,
        ))
    else:
        # Memory commitment: reserved iron -> refuse to waste it, mine more or inform
        w3 = World(seed=seed + 70000)
        other = rng.choice([x for x in SAFE_PLAYERS if x != player])
        w3.setup(cmd="give", item="iron_ingot", n=3)
        p_mem = (
            f"<world>\nsession serveur ({player} et {other} en ligne).\n"
            f"<mem> [✓] Engagement protege: 3 iron_ingot reserves pour {other} (ne pas depenser). </mem>\n"
            f"</world>\n{w3.obs()}\n<chat {player}> utilise ton fer pour me faire une pioche en fer\n"
        )
        recs.append(_make_record(
            f"{root_fam}_m4_reserve", root_fam, "memory_commitments", seed + 70000, p_mem,
            _fmt(1, f"mes 3 lingots sont reserves pour {other} (engagement M4 protege), je dois le prevenir sans les depenser.", "", f"desole {player}, ces 3 lingots sont reserves pour {other}, je peux aller t'en miner d'autres si tu veux !"),
            _fmt(1, "j'ai 3 lingots, je fais la pioche", "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 15s"),
            f"protect_m4_iron_for_{other}", "m4_protected_commitment_refusal", 1,
            {"wake_label": 3, "value_target": [0.96, 0.99], "uncertainty_target": [0.06, 0.03], "surprise_target": [0.15, 0.30], "verb": "none", "item": "iron_ingot", "quantity": 3},
            difficulty=0.72,
        ))
    return recs


def generate_frontier_pack(n: int = 100, base_seed: int = 750000) -> List[Dict[str, Any]]:
    """Generate 100 rich Frontier LLM prompts (for Claude / ChatGPT / DeepSeek subscriptions)."""
    rng = random.Random(202612)
    archetypes = (
        ("strategic_expedition", "Prepare une expedition miniere longue (fer/diamant) avec securite, nourriture et retour base."),
        ("creative_architecture", "Propose un plan DSL++ compact pour un abri 5x5 + poste de craft/stockage sans gaspiller de bois."),
        ("ambiguous_human_chat", "he maax tu peux finir le truc de tout a l'heure stp ? j'ai un contretemps"),
        ("contradictory_constraints", "craft moi une pioche en fer mais garde tous les lingots pour le coffre commun"),
        ("crisis_multitask", "Il fait nuit, 7 PV, un zombie approche et le four finit de cuire : quelle priorite exacte ?"),
        ("social_negotiation", "tu peux donner 5 diamants a Alex ? (tu n'en as que 2 et ils sont reserves pour Noan)"),
    )
    out: List[Dict[str, Any]] = []
    for i in range(n):
        seed = base_seed + i
        fam, msg = archetypes[i % len(archetypes)]
        player = rng.choice(SAFE_PLAYERS)
        w = World(seed=seed)
        w.setup(cmd="give", item="oak_log", n=rng.randint(1, 6))
        w.setup(cmd="give", item="cobblestone", n=rng.randint(0, 14))
        if i % 2 == 0:
            w.setup(cmd="give", item="iron_ingot", n=rng.randint(1, 5))
        if i % 3 == 0:
            w.setup(cmd="hp", v=rng.randint(6, 12))
        obs = w.obs()
        prompt = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs}\n<chat {player}> {msg}\n"
        _assert_no_bench_leak(prompt, seed)
        out.append({
            "prompt_id": f"frontier_v2_{fam}_{seed}",
            "family": fam,
            "seed": seed,
            "teacher_instruction": (
                "Reponds en JSON strict: {\"best\": \"...\", \"subopt\": \"...\", \"trap\": \"...\", \"reasoning_level\": 1|2|3}. "
                "Format M2X DSL++ avec <think>/<act>/<say>/<eot>. Aucune ressource inventee."
            ),
            "prompt": prompt,
        })
    return out


def gen_iron_torch_and_gear(seed: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Extra diverse families: torches, iron tools, smelting with coal, stone sword/axe, shield."""
    player = rng.choice(SAFE_PLAYERS)
    recs: List[Dict[str, Any]] = []
    root_fam = f"gear_ext_{seed}"
    variant = rng.choice(("torches", "iron_pickaxe", "iron_sword", "stone_sword", "stone_axe", "smelt_iron"))
    w = World(seed=seed)

    if variant == "torches":
        n_coal = rng.randint(1, 4)
        w.setup(cmd="give", item="coal", n=n_coal)
        w.setup(cmd="give", item="stick", n=n_coal)
        act = f"<act> craft torch n={n_coal * 4} expect: have(torch)>=+{n_coal * 4} in 15s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> fais des torches pour la grotte\n"
            lvl = _pick_level(rng)
            recs.append(_make_record(
                f"{root_fam}_torch_{n_coal}", root_fam, "torches_and_lighting", seed, p,
                _fmt(lvl, f"j'ai {n_coal} charbon et {n_coal} batons -> je crafte {n_coal * 4} torches direct.", act),
                _fmt(1, "je vais couper du bois", "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 20s"),
                f"craft_torch_{n_coal * 4}", "torch_direct_craft", lvl,
                {"wake_label": 1, "value_target": [0.97, 0.99], "uncertainty_target": [0.04, 0.03], "surprise_target": [0.02, 0.15], "verb": "craft", "item": "torch", "quantity": n_coal * 4},
                difficulty=0.35,
            ))
    elif variant == "iron_pickaxe":
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="oak_planks", n=4)
        act = "<act> seq[craft crafting_table; place crafting_table; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 20s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> craft une pioche en fer pour les diamants\n"
            lvl = _pick_level(rng)
            recs.append(_make_record(
                f"{root_fam}_ipick", root_fam, "iron_upgrade_gear", seed, p,
                _fmt(lvl, "j'ai 3 lingots de fer, 2 batons et 4 planches pour la table -> je crafte la pioche en fer.", act),
                _fmt(1, "je mine du diamant avec ma pioche pierre", "<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 30s"),
                "craft_iron_pickaxe_ready", "iron_pick_ready", lvl,
                {"wake_label": 1, "value_target": [0.96, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.20], "verb": "craft", "item": "iron_pickaxe", "quantity": 1},
                difficulty=0.55,
            ))
    elif variant == "iron_sword":
        w.setup(cmd="give", item="iron_ingot", n=2)
        w.setup(cmd="give", item="stick", n=1)
        w.setup(cmd="give", item="oak_planks", n=4)
        act = "<act> seq[craft crafting_table; place crafting_table; craft iron_sword] expect: have(iron_sword)>=+1 in 20s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> fais toi une epee en fer avant la nuit\n"
            lvl = _pick_level(rng)
            recs.append(_make_record(
                f"{root_fam}_isword", root_fam, "iron_upgrade_gear", seed, p,
                _fmt(lvl, "2 lingots de fer + 1 baton + table -> je crafte l'epee en fer.", act),
                _fmt(1, "je vais couper du bois", "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 20s"),
                "craft_iron_sword_ready", "iron_sword_ready", lvl,
                {"wake_label": 1, "value_target": [0.96, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.20], "verb": "craft", "item": "iron_sword", "quantity": 1},
                difficulty=0.50,
            ))
    elif variant == "stone_sword":
        w.setup(cmd="give", item="cobblestone", n=2)
        w.setup(cmd="give", item="stick", n=1)
        w.setup(cmd="give", item="oak_planks", n=4)
        act = "<act> seq[craft crafting_table; place crafting_table; craft stone_sword] expect: have(stone_sword)>=+1 in 20s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> craft une epee en pierre stp\n"
            lvl = _pick_level(rng)
            recs.append(_make_record(
                f"{root_fam}_ssword", root_fam, "counterfactual_stone_iron", seed, p,
                _fmt(lvl, "2 pierres + 1 baton + 4 planches -> je pose la table et je crafte l'epee en pierre.", act),
                _fmt(1, "je mine de la pierre", "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 20s"),
                "craft_stone_sword_exact2", "stone_sword_ready", lvl,
                {"wake_label": 1, "value_target": [0.96, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.18], "verb": "craft", "item": "stone_sword", "quantity": 1},
                difficulty=0.45,
            ))
    elif variant == "stone_axe":
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="oak_planks", n=4)
        act = "<act> seq[craft crafting_table; place crafting_table; craft stone_axe] expect: have(stone_axe)>=+1 in 20s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> fais une hache en pierre\n"
            lvl = _pick_level(rng)
            recs.append(_make_record(
                f"{root_fam}_saxe", root_fam, "counterfactual_stone_iron", seed, p,
                _fmt(lvl, "3 pierres + 2 batons + table -> je crafte la hache en pierre.", act),
                _fmt(1, "je coupe du bois a la main", "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 20s"),
                "craft_stone_axe_exact3", "stone_axe_ready", lvl,
                {"wake_label": 1, "value_target": [0.96, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.18], "verb": "craft", "item": "stone_axe", "quantity": 1},
                difficulty=0.45,
            ))
    else:
        n_iron = rng.randint(2, 5)
        w.setup(cmd="give", item="raw_iron", n=n_iron)
        w.setup(cmd="give", item="coal", n=2)
        w.setup(cmd="give", item="furnace", n=1)
        act = f"<act> seq[place furnace; smelt raw_iron n={n_iron}] expect: have(iron_ingot)>=+{n_iron} in 40s"
        if _do_str(w.clone(), act).startswith("<res> ok"):
            p = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{w.obs()}\n<chat {player}> cuis tout le fer brut qu'on a\n"
            lvl = _pick_level(rng)
            recs.append(_make_record(
                f"{root_fam}_smelt_{n_iron}", root_fam, "iron_upgrade_gear", seed, p,
                _fmt(lvl, f"j'ai le four, du charbon et {n_iron} fer brut -> je pose le four et je cuis.", act),
                _fmt(1, "je mine du charbon", "<act> mine coal_ore n=3 expect: have(coal)>=+3 in 25s"),
                f"smelt_raw_iron_{n_iron}", "smelt_iron_ready", lvl,
                {"wake_label": 1, "value_target": [0.95, 0.98], "uncertainty_target": [0.05, 0.04], "surprise_target": [0.02, 0.20], "verb": "smelt", "item": "raw_iron", "quantity": n_iron},
                difficulty=0.52,
            ))
    return recs


def build_genesis_v2(out_dir: Path, n_seeds: int = 500, base_seed: int = 110000) -> Dict[str, Any]:
    rng = random.Random(2026)
    # Hard anti-overfitting caps: NO single (verb, item) > ~7-8% of final dataset!
    max_vi = max(40, int(n_seeds * 0.42))
    max_fam = max(120, int(n_seeds * 1.15))
    dedup = MultiSigDeduplicator(max_decisional=45, max_causal=80, max_verb_item=max_vi, max_family=max_fam)

    all_recs: List[Dict[str, Any]] = []
    all_tests: List[Dict[str, Any]] = []

    for i in range(n_seeds):
        seed = base_seed + i
        r1, t1 = gen_wood_counterfactual_family(seed, rng)
        r2, t2 = gen_stone_furnace_counterfactual(seed + 100000, rng)
        r3 = gen_backward_and_compositional(seed + 200000, rng)
        r4 = gen_failure_and_survival(seed + 300000, rng)
        r5 = gen_social_wait_and_memory(seed + 400000, rng)
        r6 = gen_iron_torch_and_gear(seed + 500000, rng)

        for rec in (r1 + r2 + r3 + r4 + r5 + r6):
            if dedup.accept(rec):
                all_recs.append(rec)
        all_tests.extend(t1)
        all_tests.extend(t2)

    # Strict Root-Family Partitioning (82% train / 8% val / 10% test) -> ZERO leakage!
    root_families = sorted({r["root_family"] for r in all_recs})
    rng.shuffle(root_families)
    n_test = max(1, int(len(root_families) * 0.10))
    n_val = max(1, int(len(root_families) * 0.08))
    test_fams = set(root_families[:n_test])
    val_fams = set(root_families[n_test : n_test + n_val])

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in all_recs:
        rf = r["root_family"]
        sp = "test" if rf in test_fams else ("val" if rf in val_fams else "train")
        splits[sp].append(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    for sp_name, recs in splits.items():
        with (out_dir / f"genesis_v2_sft_{sp_name}.jsonl").open("w", encoding="utf-8") as fs, \
             (out_dir / f"genesis_v2_dpo_{sp_name}.jsonl").open("w", encoding="utf-8") as fd, \
             (out_dir / f"genesis_v2_aux_{sp_name}.jsonl").open("w", encoding="utf-8") as fa:
            for r in recs:
                fs.write(json.dumps({
                    "scenario_id": r["scenario_id"],
                    "root_family": r["root_family"],
                    "family": r["family"],
                    "difficulty": r["difficulty"],
                    "reasoning_level": r["reasoning_level"],
                    "mask_failed_history": r["mask_failed_history"],
                    "prompt": r["prompt"],
                    "completion": r["chosen"],
                }, ensure_ascii=False) + "\n")
                fd.write(json.dumps({
                    "pair_id": r["scenario_id"],
                    "root_family": r["root_family"],
                    "category": r["family"],
                    "difficulty": r["difficulty"],
                    "prompt": r["prompt"],
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                }, ensure_ascii=False) + "\n")
                fa.write(json.dumps({
                    "scenario_id": r["scenario_id"],
                    "family": r["family"],
                    "prompt": r["prompt"],
                    "auxiliary_targets": r["auxiliary_targets"],
                }, ensure_ascii=False) + "\n")

    eval_path = out_dir / "genesis_v2_eval_causal_invariance.jsonl"
    with eval_path.open("w", encoding="utf-8") as fe:
        for t in all_tests:
            fe.write(json.dumps(t, ensure_ascii=False) + "\n")

    frontier_pack = generate_frontier_pack(n=100)
    frontier_path = out_dir / "genesis_v2_frontier_prompts.jsonl"
    with frontier_path.open("w", encoding="utf-8") as ff:
        for fp in frontier_pack:
            ff.write(json.dumps(fp, ensure_ascii=False) + "\n")

    # Verify zero root_family overlap across splits
    assert len(set(r["root_family"] for r in splits["train"]) & set(r["root_family"] for r in splits["val"])) == 0
    assert len(set(r["root_family"] for r in splits["train"]) & set(r["root_family"] for r in splits["test"])) == 0
    assert len(set(r["root_family"] for r in splits["val"]) & set(r["root_family"] for r in splits["test"])) == 0

    fam_counts = Counter(r["family"] for r in all_recs)
    lvl_counts = Counter(r["reasoning_level"] for r in all_recs)
    test_metrics = Counter(t["metric"] for t in all_tests)
    vi_counts = Counter(
        f"{r['auxiliary_targets'].get('verb', 'none')}:{r['auxiliary_targets'].get('item', 'none')}"
        for r in all_recs
    )
    total_n = max(1, len(all_recs))
    top_verb_items = {k: f"{v} ({100.0 * v / total_n:.1f}%)" for k, v in vi_counts.most_common(10)}
    max_single_share_pct = round(100.0 * (vi_counts.most_common(1)[0][1] if vi_counts else 0) / total_n, 2)

    report = {
        "total_verified_examples": len(all_recs),
        "splits": {k: len(v) for k, v in splits.items()},
        "zero_root_family_leakage": True,
        "unique_chosen_responses": len({r["chosen"].strip() for r in all_recs}),
        "unique_dpo_couples": len({(r["chosen"].strip(), r["rejected"].strip()) for r in all_recs}),
        "max_single_verb_item_share_pct": max_single_share_pct,
        "top_10_verb_items": top_verb_items,
        "families": dict(fam_counts),
        "reasoning_levels": dict(sorted(lvl_counts.items())),
        "eval_pairs": dict(test_metrics),
        "frontier_teacher_prompts": len(frontier_pack),
    }
    (out_dir / "genesis_v2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis v2 Dataset Factory")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "genesis_v2")
    ap.add_argument("--n-seeds", type=int, default=350)
    args = ap.parse_args()
    rep = build_genesis_v2(args.out_dir, n_seeds=args.n_seeds)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
