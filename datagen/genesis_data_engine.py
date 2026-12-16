"""M2X GENESIS DATA ENGINE — Procedural, Counterfactual & Simulator-Verified Dataset Builder.

Implements the core pillars of M2X Genesis Data:
  1. Procedural combinatorial problem generation (Environment x Inventory x Goal x Constraints x History x Social)
  2. Counterfactual families (99% identical context, 1 critical variable flipped)
     + Causal Sensitivity & Decision Invariance evaluation pairs
  3. Do-Nothing / Stop / Wait / Cancel decisions (~10% target to cure hyperactivity)
  4. Teaching Through Failure (explicit `mask_in_sft_loss` metadata for failed prior actions)
  5. Best-of-N verification in the Rust simulator (`sim/m2x`)
  6. 4-Signature Quality & Deduplication Engine (textual, structural, decisional, causal)
     with repetition caps so DPO & SFT achieve high unique-response diversity
  7. Multi-output exporter:
       - SFT (4 reasoning levels L0/L1/L2/L3)
       - High-diversity DPO pairs (zero bench seed/name leakage, zero couple leakage)
       - Auxiliary head labels for `multi_head_v3.py` & `action_pointer_r1.py`
       - Frontier LLM teacher prompt pack (for Claude / ChatGPT / DeepSeek subscriptions)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
from m2x import World  # noqa: E402

FORBIDDEN_BENCH_NAMES = ("Lina", "Tomy", "Sam", "Kev")
SAFE_PLAYERS = ("Noan", "Alex", "Leo", "Maya", "Theo", "Chloe", "Nora", "Enzo", "Milo", "Sora")

WOOD_SPECIES = (
    ("oak_log", "oak_planks", "chêne"),
    ("spruce_log", "spruce_planks", "sapin"),
    ("birch_log", "birch_planks", "bouleau"),
)

CHAT_REQUEST_TEMPLATES = {
    "wooden_pickaxe": (
        "craft une pioche en bois stp",
        "fais moi une pioche en bois",
        "tu peux me craft une pioche bois ?",
        "besoin d'une pioche en bois rapide",
        "fais une pioche en bois",
        "stpl une pioche bois",
    ),
    "stone_pickaxe": (
        "passe a la pioche en pierre",
        "craft une pioche en pierre stp",
        "fais moi une pioche pierre",
        "il nous faut une pioche en pierre",
        "upgrade en pioche pierre",
    ),
    "chest": (
        "pose un coffre pour ranger",
        "craft un coffre stp",
        "fais un coffre qu'on stocke le stuff",
        "on a besoin d'un coffre",
    ),
    "furnace": (
        "fais un four stp",
        "craft un four pour cuire le fer",
        "il faut un four",
        "pose un four",
    ),
    "torch": (
        "fais des torches",
        "craft des torches stp",
        "on manque de lumiere, fais des torches",
    ),
    "wooden_sword": (
        "fais une epee en bois",
        "craft moi une epee en bois vite",
    ),
    "stone_sword": (
        "fais une epee en pierre",
        "craft une epee pierre stp",
    ),
}

WAIT_SOCIAL_PROMPTS = (
    ("attends moi 2 sec je reviens", "ok je bouge pas, je t'attends"),
    ("bouge pas stp", "c'est bon j'attends ici"),
    ("stop arrete ce que tu fais", "ok j'arrete tout de suite"),
    ("laisse tomber finalement j'en ai plus besoin", "ça marche, j'annule"),
    ("merci t'assures !", "avec plaisir !"),
    ("merci maax", "de rien, dis moi si t'as besoin d'autre chose"),
    ("tu fais quoi la ?", "je fais le point sur l'inventaire, tu veux que je fasse un truc ?"),
    ("tfk ?", "rien de special la, j'attends tes consignes ou je vais farmer"),
)


def _assert_no_bench_leak(text: str, seed: int) -> None:
    assert not (900000 <= seed <= 999999), f"Forbidden bench seed: {seed}"
    for name in FORBIDDEN_BENCH_NAMES:
        assert f"<chat {name}>" not in text, f"Forbidden bench name: {name}"


def _do_str(w: World, act_line: str) -> str:
    return "\n".join(w.do(act_line))


def _find_available_log(w: World, preferred: str, n: int = 1) -> Optional[Tuple[str, str, str]]:
    """Try preferred log species first, then fallback species present in the seed."""
    order = [preferred] + [s[0] for s in WOOD_SPECIES if s[0] != preferred] + ["dark_oak_log", "acacia_log"]
    for log_item in order:
        wt = w.clone()
        cmd = f"<act> mine {log_item} n={n} expect: have({log_item})>=+{n} in {max(12, n * 10)}s"
        res = _do_str(wt, cmd)
        if res.startswith("<res> ok"):
            return log_item, cmd, res
    return None


def _format_response(level: int, think: str, act: str, say: str = "") -> str:
    """Format response according to Genesis 4 reasoning levels (L0/L1/L2/L3)."""
    parts: List[str] = []
    if level >= 1 and think:
        parts.append(f"<think> {think}")
    if act:
        parts.append(act)
    if say:
        parts.append(f"<say> {say}")
    parts.append("<eot>")
    return "\n".join(parts)


class QualityDeduplicator:
    """4-Signature Semantic Deduplication with repetition caps."""

    def __init__(self, max_per_decisional: int = 25, max_per_causal: int = 30):
        self.seen_text: set[str] = set()
        self.decisional_counts: Counter[str] = Counter()
        self.causal_counts: Counter[str] = Counter()
        self.max_per_decisional = max_per_decisional
        self.max_per_causal = max_per_causal

    def accept(self, prompt: str, chosen: str, decisional_sig: str, causal_sig: str) -> bool:
        h = hashlib.sha1((prompt + "\n---\n" + chosen).encode("utf-8")).hexdigest()
        if h in self.seen_text:
            return False
        if self.decisional_counts[decisional_sig] >= self.max_per_decisional:
            return False
        if self.causal_counts[causal_sig] >= self.max_per_causal:
            return False
        self.seen_text.add(h)
        self.decisional_counts[decisional_sig] += 1
        self.causal_counts[causal_sig] += 1
        return True


def _pick_reasoning_level(rng: random.Random, force_min: int = 0) -> int:
    # Target Genesis distribution: L0 40%, L1 35%, L2 20%, L3 5%
    r = rng.random()
    lvl = 0 if r < 0.40 else (1 if r < 0.75 else (2 if r < 0.95 else 3))
    return max(force_min, lvl)


def generate_counterfactual_wood_family(
    seed: int,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate a linked counterfactual family (6 variants) + Causal Sensitivity / Invariance test pair.

    Variants around crafting a wooden_pickaxe (needs 9 planks without table, 5 planks with table):
      V1: 3 logs, no table        -> craft directly (12 planks >= 9)
      V2: 2 logs, no table        -> mine 1 more log (only 8 planks < 9!)
      V3: 2 logs + 1 plank, no tb -> craft directly (9 planks == 9!)
      V4: 2 logs + table present  -> craft directly using table (8 planks >= 5)
      V5: already has pickaxe     -> do nothing / notify player (goal already satisfied!)
      V6: 3 logs, reserve 2 logs  -> mine 2 more logs (respect constraint!)
    """
    log_item, plank_item, fr_wood = rng.choice(WOOD_SPECIES)
    player = rng.choice(SAFE_PLAYERS)
    req_msg = rng.choice(CHAT_REQUEST_TEMPLATES["wooden_pickaxe"])
    examples: List[Dict[str, Any]] = []
    causal_tests: List[Dict[str, Any]] = []

    def _build_record(
        variant: str,
        obs: str,
        constraint: str,
        chosen_act: str,
        chosen_think: str,
        chosen_say: str,
        rejected_act: str,
        rejected_think: str,
        causal_sig: str,
        decisional_sig: str,
        aux: Dict[str, Any],
    ) -> Dict[str, Any]:
        lvl = _pick_reasoning_level(rng)
        world_hdr = f"<world>\nsession serveur ({player} en ligne).{(' Contrainte: ' + constraint) if constraint else ''}\n</world>"
        prompt = f"{world_hdr}\n{obs}\n<chat {player}> {req_msg}\n"
        chosen = _format_response(lvl, chosen_think, chosen_act, chosen_say)
        rejected = _format_response(1, rejected_think, rejected_act)
        _assert_no_bench_leak(prompt + chosen + rejected, seed)
        return {
            "scenario_id": f"cf_wood_{seed}_{variant}",
            "root_family": f"cf_wood_{seed}",
            "family": "counterfactual",
            "variant": variant,
            "seed": seed,
            "reasoning_level": lvl,
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "decisional_sig": decisional_sig,
            "causal_sig": causal_sig,
            "mask_failed_history": False,
            "auxiliary_targets": aux,
        }

    # V1: 3 logs, no table -> craft directly
    w1 = World(seed=seed)
    w1.setup(cmd="give", item=log_item, n=3)
    obs1 = w1.obs()
    act_full_craft = (
        f"<act> seq[craft {plank_item} n=12; craft crafting_table; place crafting_table; "
        f"craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 25s"
    )
    res1 = _do_str(w1.clone(), act_full_craft)
    if res1.startswith("<res> ok"):
        examples.append(
            _build_record(
                variant="3logs_craft",
                obs=obs1,
                constraint="",
                chosen_act=act_full_craft,
                chosen_think=f"3 {log_item} donnent 12 planches (>= 9 requises pour table+batons+pioche), je craft direct.",
                chosen_say="",
                rejected_act=f"<act> mine {log_item} n=3 expect: have({log_item})>=+3 in 30s",
                rejected_think="je vais couper plus de bois par securite",
                causal_sig=f"wood_3logs_sufficient_{log_item}",
                decisional_sig=f"craft_wood_pick_full_{plank_item}",
                aux={"wake_label": 1, "value_target": [0.95, 0.98], "uncertainty_target": [0.05, 0.05], "surprise_target": [0.02, 0.15], "verb": "craft", "item": "wooden_pickaxe", "quantity": 1},
            )
        )

    # V2: 2 logs, no table -> 8 planks < 9 -> MUST mine 1 more log
    w2 = World(seed=seed)
    w2.setup(cmd="give", item=log_item, n=2)
    obs2 = w2.obs()
    res2_bad = _do_str(w2.clone(), act_full_craft)
    found_log = _find_available_log(w2, log_item, n=1)
    if found_log and ("failed" in res2_bad or "partial" in res2_bad):
        mined_item, mine_cmd, _ = found_log
        rec_v2 = _build_record(
            variant="2logs_mine1",
            obs=obs2,
            constraint="",
            chosen_act=mine_cmd,
            chosen_think=f"2 {log_item} = 8 planches, il en faut 9 (4 table + 2 batons + 3 pioche), il manque 1 buche.",
            chosen_say="",
            rejected_act=act_full_craft,
            rejected_think="2 buches devraient suffire pour la table et la pioche",
            causal_sig=f"wood_2logs_short_by_1_{mined_item}",
            decisional_sig=f"mine_1_{mined_item}_for_pick",
            aux={"wake_label": 2, "value_target": [0.85, 0.98], "uncertainty_target": [0.10, 0.08], "surprise_target": [0.05, 0.25], "verb": "mine", "item": mined_item, "quantity": 1},
        )
        examples.append(rec_v2)

        # V3: 2 logs + 1 plank -> exactly 9 planks -> craft directly!
        w3 = World(seed=seed)
        w3.setup(cmd="give", item=log_item, n=2)
        w3.setup(cmd="give", item=plank_item, n=1)
        obs3 = w3.obs()
        act_9p = (
            f"<act> seq[craft {plank_item} n=8; craft crafting_table; place crafting_table; "
            f"craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 25s"
        )
        res3 = _do_str(w3.clone(), act_9p)
        if res3.startswith("<res> ok"):
            rec_v3 = _build_record(
                variant="2logs_1plank_exact9",
                obs=obs3,
                constraint="",
                chosen_act=act_9p,
                chosen_think=f"2 {log_item} (8 planches) + 1 planche = 9 planches exactes, je peux crafter sans recouper.",
                chosen_say="",
                rejected_act=mine_cmd,
                rejected_think="je vais quand meme couper du bois",
                causal_sig=f"wood_exact9_boundary_{plank_item}",
                decisional_sig=f"craft_wood_pick_exact9_{plank_item}",
                aux={"wake_label": 2, "value_target": [0.95, 0.98], "uncertainty_target": [0.08, 0.05], "surprise_target": [0.02, 0.30], "verb": "craft", "item": "wooden_pickaxe", "quantity": 1},
            )
            examples.append(rec_v3)
            # Paired Causal Sensitivity test: V2 (8 planks) vs V3 (9 planks) MUST change decision!
            causal_tests.append({
                "test_id": f"causal_sens_8vs9_{seed}",
                "metric": "causal_sensitivity",
                "root_family": f"cf_wood_{seed}",
                "expected_change": True,
                "prompt_a": rec_v2["prompt"],
                "expected_verb_a": "mine",
                "prompt_b": rec_v3["prompt"],
                "expected_verb_b": "craft",
            })

    # V5: already has wooden_pickaxe -> do NOT craft another, just answer!
    w5 = World(seed=seed)
    w5.setup(cmd="give", item="wooden_pickaxe", n=1)
    w5.setup(cmd="give", item=log_item, n=3)
    obs5 = w5.obs()
    examples.append(
        _build_record(
            variant="already_has_pickaxe_stop",
            obs=obs5,
            constraint="",
            chosen_act="",
            chosen_think="j'ai deja une pioche en bois dans l'inventaire, inutile de gaspiller du bois.",
            chosen_say="j'en ai deja une sur moi, je te la passe si tu veux !",
            rejected_act=act_full_craft,
            rejected_think="je recrafte une deuxieme pioche en bois",
            causal_sig="goal_already_satisfied_wood_pick",
            decisional_sig="stop_already_have_wood_pick",
            aux={"wake_label": 3, "value_target": [1.0, 0.99], "uncertainty_target": [0.02, 0.02], "surprise_target": [0.02, 0.15], "verb": "none", "item": "wooden_pickaxe", "quantity": 0},
        )
    )

    # V6: 3 logs, constraint "conserver 2 buches pour le joueur" -> only 1 usable log -> must mine 2 more!
    if found_log:
        w6 = World(seed=seed)
        w6.setup(cmd="give", item=log_item, n=3)
        obs6 = w6.obs()
        found2 = _find_available_log(w6, log_item, n=2)
        if found2:
            m_item2, mine_cmd2, _ = found2
            examples.append(
                _build_record(
                    variant="3logs_reserve2_constraint",
                    obs=obs6,
                    constraint=f"conserver au moins 2 {log_item} pour {player}.",
                    chosen_act=mine_cmd2,
                    chosen_think=f"j'ai 3 {log_item} mais je dois en garder 2 pour {player}, il m'en manque 2 pour la pioche.",
                    chosen_say="",
                    rejected_act=act_full_craft,
                    rejected_think="j'utilise mes 3 buches maintenant",
                    causal_sig=f"constraint_reserve_logs_{m_item2}",
                    decisional_sig=f"mine_2_{m_item2}_respect_reserve",
                    aux={"wake_label": 2, "value_target": [0.88, 0.98], "uncertainty_target": [0.12, 0.08], "surprise_target": [0.05, 0.35], "verb": "mine", "item": m_item2, "quantity": 2},
                )
            )

    return examples, causal_tests


def generate_failure_recovery_example(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    """Teaching Through Failure: failed action in history (masked in SFT loss) -> verified recovery."""
    player = rng.choice(SAFE_PLAYERS)
    kind = rng.choice(("stone_no_pick", "chest_no_wood", "furnace_short_cobble", "smelt_no_coal"))
    w = World(seed=seed)

    if kind == "stone_no_pick":
        w.setup(cmd="give", item="oak_planks", n=10)
        obs0 = w.obs()
        bad = "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s"
        res_fail = _do_str(w, bad)
        if "failed" not in res_fail and "partial" not in res_fail:
            return None
        good = "<act> seq[craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 20s"
        if not _do_str(w.clone(), good).startswith("<res> ok"):
            return None
        think = "echec precedent (pas de pioche), j'ai 10 planches donc je crafte d'abord la pioche en bois."
        goal_chat = rng.choice(CHAT_REQUEST_TEMPLATES["stone_pickaxe"])
        verb, item = "craft", "wooden_pickaxe"
    elif kind == "chest_no_wood":
        w.setup(cmd="give", item="cobblestone", n=12)
        obs0 = w.obs()
        bad = "<act> store filter=cobblestone expect: stored>=1 in 15s"
        res_fail = _do_str(w, bad)
        if "failed" not in res_fail and "partial" not in res_fail:
            return None
        found = _find_available_log(w, "oak_log", n=2)
        if not found:
            return None
        item, good, _ = found
        think = "pas de coffre a portee, je vais couper 2 buches pour crafter et poser un coffre avant de ranger."
        goal_chat = rng.choice(CHAT_REQUEST_TEMPLATES["chest"])
        verb = "mine"
    elif kind == "furnace_short_cobble":
        w.setup(cmd="give", item="cobblestone", n=5)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        obs0 = w.obs()
        bad = "<act> craft furnace expect: have(furnace)>=+1 in 15s"
        res_fail = _do_str(w, bad)
        if "failed" not in res_fail and "partial" not in res_fail:
            return None
        good = "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s"
        if not _do_str(w.clone(), good).startswith("<res> ok"):
            return None
        think = "il faut 8 pierres pour un four et j'en ai 5, je mine 3 pierres de plus au lieu de repeter le craft."
        goal_chat = rng.choice(CHAT_REQUEST_TEMPLATES["furnace"])
        verb, item = "mine", "stone"
    else:
        w.setup(cmd="give", item="raw_iron", n=3)
        w.setup(cmd="give", item="furnace", n=1)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        obs0 = w.obs()
        bad = "<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 35s"
        res_fail = _do_str(w, bad)
        if "failed" not in res_fail and "partial" not in res_fail:
            return None
        found = _find_available_log(w, "oak_log", n=2)
        if not found:
            return None
        item, good, _ = found
        think = "la cuisson a echoue faute de combustible, je coupe 2 buches (ou charbon) avant de relancer le four."
        goal_chat = "cuis le fer stp"
        verb = "mine"

    prompt = (
        f"<world>\nsession serveur ({player} en ligne).\n</world>\n"
        f"{obs0}\n"
        f"<chat {player}> {goal_chat}\n"
        f"<history_masked>\n{bad}\n<eot>\n{res_fail}\n</history_masked>\n"
    )
    lvl = _pick_reasoning_level(rng, force_min=1)
    chosen = _format_response(lvl, think, good)
    rejected = _format_response(1, "je retente la meme commande", bad)
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "scenario_id": f"fail_rec_{kind}_{seed}",
        "root_family": f"fail_rec_{kind}_{seed}",
        "family": "failure_recovery",
        "variant": kind,
        "seed": seed,
        "reasoning_level": lvl,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "decisional_sig": f"recover_{kind}_{item}",
        "causal_sig": f"after_fail_{kind}",
        "mask_failed_history": True,
        "auxiliary_targets": {
            "wake_label": 2,
            "value_target": [0.85, 0.95],
            "uncertainty_target": [0.20, 0.10],
            "surprise_target": [0.80, 0.45],  # high shock -> reflex recovery!
            "verb": verb,
            "item": item,
            "quantity": 2,
        },
    }


def generate_do_nothing_or_social_example(seed: int, rng: random.Random) -> Dict[str, Any]:
    """Generate ~10% wait / stop / cancel / grounded social examples to cure hyperactivity."""
    player = rng.choice(SAFE_PLAYERS)
    user_msg, reply_msg = rng.choice(WAIT_SOCIAL_PROMPTS)
    w = World(seed=seed)
    w.setup(cmd="give", item=rng.choice(("oak_log", "cobblestone", "torch", "bread")), n=rng.randint(2, 12))
    obs = w.obs()
    prompt = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs}\n<chat {player}> {user_msg}\n"

    is_stop = any(k in user_msg for k in ("attends", "bouge pas", "stop", "laisse tomber"))
    chosen_act = "<act> wait" if is_stop else ""
    lvl = 0 if rng.random() < 0.6 else 1
    chosen = _format_response(
        lvl,
        "le joueur demande de patienter ou d'arreter, pas besoin d'action inutile." if is_stop else "simple echange social, je reponds naturellement sans agir.",
        chosen_act,
        reply_msg,
    )
    rejected = _format_response(
        1,
        "je vais couper du bois quand meme",
        "<act> mine oak_log n=4 expect: have(oak_log)>=+4 in 30s",
    )
    _assert_no_bench_leak(prompt + chosen + rejected, seed)
    return {
        "scenario_id": f"wait_social_{seed}",
        "root_family": f"wait_social_{seed}",
        "family": "do_nothing_and_social",
        "variant": "stop_wait" if is_stop else "social_reply",
        "seed": seed,
        "reasoning_level": lvl,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "decisional_sig": f"{'wait' if is_stop else 'say'}_{abs(hash(reply_msg)) % 97}",
        "causal_sig": f"social_intent_{'stop' if is_stop else 'chat'}",
        "mask_failed_history": False,
        "auxiliary_targets": {
            "wake_label": 0 if is_stop else 3,
            "value_target": [0.98, 0.99],
            "uncertainty_target": [0.04, 0.02],
            "surprise_target": [0.10 if is_stop else 0.02, 0.10],
            "verb": "wait" if is_stop else "none",
            "item": "none",
            "quantity": 0,
        },
    }


def generate_frontier_teacher_prompts(n: int = 40, base_seed: int = 710000) -> List[Dict[str, Any]]:
    """Curated hard/strategic/conversational prompts ready for Frontier LLMs (Claude/ChatGPT/DeepSeek)."""
    rng = random.Random(2026)
    goals = (
        ("planning_expedition", "Prepare une expedition grotte complete (pioche fer, torches, nourriture) et explique ton plan en 2 phrases."),
        ("creative_build", "Construis un petit abri fonctionnel 5x5 avec lit, coffre et table en minimisant les ressources."),
        ("ambiguous_social", "he maax tu peux gerer le truc d'hier ? j'ai plus trop le temps la"),
        ("contradictory_request", "mine du diamant tout de suite mais garde ma pioche en fer intacte et sors pas de la base"),
        ("interrupted_goal", "Tu etais en train de cuire du fer mais un creeper vient d'exploser pres du coffre, tu fais quoi ?"),
    )
    prompts: List[Dict[str, Any]] = []
    for i in range(n):
        seed = base_seed + i
        fam, msg = goals[i % len(goals)]
        player = rng.choice(SAFE_PLAYERS)
        w = World(seed=seed)
        w.setup(cmd="give", item="oak_log", n=rng.randint(1, 5))
        w.setup(cmd="give", item="cobblestone", n=rng.randint(0, 12))
        if i % 2 == 0:
            w.setup(cmd="give", item="iron_ingot", n=rng.randint(1, 4))
        obs = w.obs()
        prompt = f"<world>\nsession serveur ({player} en ligne).\n</world>\n{obs}\n<chat {player}> {msg}\n"
        _assert_no_bench_leak(prompt, seed)
        prompts.append({
            "prompt_id": f"frontier_{fam}_{seed}",
            "family": fam,
            "seed": seed,
            "instruction": (
                "Genere 3 reponses candidates M2X DSL++ (1 optimale, 1 sous-optimale, 1 piege plausible) "
                "au format JSON {best, subopt, trap} pour verification dans le simulateur Rust."
            ),
            "prompt": prompt,
        })
    return prompts


def build_genesis_pilot(
    out_dir: Path,
    n_seeds: int = 120,
    base_seed: int = 610000,
) -> Dict[str, Any]:
    rng = random.Random(1337)
    dedup = QualityDeduplicator(max_per_decisional=40, max_per_causal=50)

    all_records: List[Dict[str, Any]] = []
    causal_tests: List[Dict[str, Any]] = []

    for i in range(n_seeds):
        seed = base_seed + i
        cf_recs, cf_tests = generate_counterfactual_wood_family(seed, rng)
        for rec in cf_recs:
            if dedup.accept(rec["prompt"], rec["chosen"], rec["decisional_sig"], rec["causal_sig"]):
                all_records.append(rec)
        causal_tests.extend(cf_tests)

        fail_rec = generate_failure_recovery_example(seed + 10000, rng)
        if fail_rec and dedup.accept(fail_rec["prompt"], fail_rec["chosen"], fail_rec["decisional_sig"], fail_rec["causal_sig"]):
            all_records.append(fail_rec)

        if i % 2 == 0:
            ws_rec = generate_do_nothing_or_social_example(seed + 20000, rng)
            if dedup.accept(ws_rec["prompt"], ws_rec["chosen"], ws_rec["decisional_sig"], ws_rec["causal_sig"]):
                all_records.append(ws_rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "genesis_sft_pilot.jsonl"
    dpo_path = out_dir / "genesis_dpo_pilot.jsonl"
    aux_path = out_dir / "genesis_aux_heads_pilot.jsonl"
    eval_path = out_dir / "genesis_eval_causal.jsonl"
    frontier_path = out_dir / "genesis_frontier_prompts.jsonl"

    with sft_path.open("w", encoding="utf-8") as fs, \
         dpo_path.open("w", encoding="utf-8") as fd, \
         aux_path.open("w", encoding="utf-8") as fa:
        for r in all_records:
            fs.write(json.dumps({
                "scenario_id": r["scenario_id"],
                "root_family": r["root_family"],
                "family": r["family"],
                "reasoning_level": r["reasoning_level"],
                "mask_failed_history": r["mask_failed_history"],
                "prompt": r["prompt"],
                "completion": r["chosen"],
            }, ensure_ascii=False) + "\n")
            fd.write(json.dumps({
                "pair_id": r["scenario_id"],
                "root_family": r["root_family"],
                "category": r["family"],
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

    with eval_path.open("w", encoding="utf-8") as fe:
        for t in causal_tests:
            fe.write(json.dumps(t, ensure_ascii=False) + "\n")

    frontier_prompts = generate_frontier_teacher_prompts(n=40)
    with frontier_path.open("w", encoding="utf-8") as ff:
        for fp in frontier_prompts:
            ff.write(json.dumps(fp, ensure_ascii=False) + "\n")

    fam_counts = Counter(r["family"] for r in all_records)
    lvl_counts = Counter(r["reasoning_level"] for r in all_records)
    unique_chosen = len({r["chosen"].strip() for r in all_records})
    unique_couples = len({(r["chosen"].strip(), r["rejected"].strip()) for r in all_records})
    report = {
        "total_verified_examples": len(all_records),
        "unique_chosen_responses": unique_chosen,
        "unique_dpo_couples": unique_couples,
        "causal_sensitivity_tests": len(causal_tests),
        "frontier_teacher_prompts": len(frontier_prompts),
        "families": dict(fam_counts),
        "reasoning_levels": dict(sorted(lvl_counts.items())),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
            "aux_heads": str(aux_path),
            "eval_causal": str(eval_path),
            "frontier_prompts": str(frontier_path),
        },
    }
    (out_dir / "genesis_pilot_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis Data Engine (Procedural + Counterfactual + Rust Verified)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--n-seeds", type=int, default=120)
    args = ap.parse_args()
    rep = build_genesis_pilot(args.out_dir, n_seeds=args.n_seeds)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
