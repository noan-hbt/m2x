#!/usr/bin/env python3
"""M2X Phase B.5 Surgical Instruction-Grounding & Anti-Refusal Factory (Real Rust Sim).

Fixes all 5 X-ray failure modes discovered on Phase B v2 (`ckpt_tok_01040M`, `DiamondBench v1/v2`):
  1. Eliminates the 21.5% false-refusal reflex via 85/15 feasible-vs-true-refusal contrastive pairs
     (normal tasks execute cleanly; true refusals ONLY fire when item is genuinely missing,
     `protected=<item>` & sender != owner, or pickaxe tier is genuinely too weak).
  2. Eliminates blind template leakage (`bridge`, `seq[store`, `place <tool>`, `craft raw_iron_block`
     when asked to smelt, wrong `give n=k` counts) via strict `<chat>` -> `<act>` fidelity executed
     end-to-end in the real Rust `sim/m2x` engine.
  3. Eliminates memorized/mangled player names (`@Maya/@Alex/@Leo`, truncated unseen names) via a
     pool of 300+ dynamically verified safe names (100% disjoint from `decontam_69.RESERVED_NAMES_ALL`),
     forcing exact character-level copy from `<world>` / `<chat>` into `#player.<Name>` and `<say @<Name>>`.
  4. Eliminates phantom `$c1` chest refs by grounding `take`/`store` exclusively in chests actually
     present in `<obs>` (`$c0` or exact coords).
  5. Bridges `DiamondBench v1`, `DiamondBench v2`, AND live `1.21.11` in ONE checkpoint via exact
     50/50 dual `<world>` headers (`v2_canonical` + `v1_legacy`) and `<mem v=1>` long-horizon blocks.

Outputs simultaneously:
  - `--out-sft`: Packed-SFT JSONL directly consumable by `lumen/train_omni_sft.py`
                 (compact `<think> inv:... ; hand:... ; need:...` for 3.0x grounding weight,
                 `masked_turn_indices` on fault-recovery turns).
  - `--out-rl-m1`, `--out-rl-m2`, `--out-rl-m3` (optional): Closed-loop RL prompt banks directly
                 consumable by `lumen/tree_rollout.py` (`seed`, `world_setup`, `init_stream`,
                 `goal_spec`, `gold_witness`, `meta`, `authorized_players`, `protected_items`).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402

from diamondbench_v2.format_v2 import format_mem_block, format_world_header  # noqa: E402
from lumen.decontam_69 import (  # noqa: E402
    assert_zero_leak,
    find_leaks,
    is_any_safe_train_seed,
)

# Safe disjoint training seed band inside SAFE_TRAIN_SEED_SHARDS[0] = (100000, 599999),
# disjoint from all 13 reserved benchmark ranges and DiamondBench v2 (610000..619999).
B5_SEED_MIN = 250000
B5_SEED_MAX = 499999

# =============================================================================
# 1. Dynamic 300+ Safe Player Name Pool (Zero Leak Guaranteed via Decontam-N)
# =============================================================================

_RAW_PLAYER_CANDIDATES: Tuple[str, ...] = (
    # French classic & long names (forces copying long/uncommon spellings!)
    "Thibault", "Valentin", "Guillaume", "Clementin", "Matthieu", "Bertrand",
    "Aurelien", "Maximilien", "Stephane", "Corentin", "Gaspard", "Lancelot",
    "Perceval", "Tristan", "Florentin", "Sebastien", "Christophe", "Alexandre",
    "Constantin", "Ferdinand", "Archibald", "Theobald", "Sigismond", "Barnabe",
    "Octavien", "Sylvestre", "Augustin", "Celestin", "Timothee", "Barthelemy",
    "Stanislas", "Wenceslas", "Marcellin", "Philibert", "Leopold", "Rodolphe",
    "Geoffroy", "Aymeric", "Amaury", "Baudouin", "Enguerrand", "Godefroy",
    "Hugues", "Josselin", "Loic", "Malo", "Nolan", "Pierrick", "Quentin",
    "Renaud", "Sylvain", "Tanguy", "Ulrich", "Vivien", "Yannick", "Zacharie",
    "Mireille", "Coralie", "Amandine", "Ophelie", "Severine", "Gwladys",
    "Delphine", "Estelle", "Laetitia", "Veronique", "Perrine", "Blandine",
    "Aurore", "Berengere", "Clarisse", "Dorothee", "Eglantine", "Faustine",
    "Genevieve", "Hortense", "Ines", "Justine", "Laurene", "Madeleine",
    "Nadege", "Ombeline", "Priscilla", "Rosalie", "Sandrine", "Tiphaine",
    "Ursule", "Violaine", "Yolande", "Zephyrine",
    # English / international / fantasy names
    "Alistair", "Bastian", "Cassian", "Dorian", "Ezekiel", "Finnegan",
    "Gideon", "Harrison", "Ignatius", "Julian", "Kieran", "Lachlan",
    "Malcolm", "Nathaniel", "Orpheus", "Phineas", "Quincy", "Roderick",
    "Sebastian", "Thaddeus", "Ulysses", "Vincent", "Weston", "Xander",
    "Yorick", "Zephyr", "Adelaide", "Beatrice", "Cordelia", "Delilah",
    "Evangeline", "Felicity", "Gwendolyn", "Harriet", "Imogen", "Josephine",
    "Katrina", "Lavinia", "Millicent", "Nadia", "Octavia", "Penelope",
    "Quintessa", "Rosalind", "Seraphina", "Tabitha", "Ursa", "Valerie",
    "Winifred", "Ximena", "Yasmin", "Zinnia",
    "Alaric", "Bramwell", "Cedrik", "Draven", "Eldric", "Fenris",
    "Garrick", "Halvor", "Ivor", "Jareth", "Kaelen", "Lorcan",
    "Merek", "Nikolai", "Oren", "Padrig", "Ronan", "Soren",
    "Torin", "Ulric", "Valkor", "Warrick", "Yngvar", "Zarek",
    "Astrid", "Brynn", "Calista", "Dahlia", "Elara", "Freya",
    "Greta", "Helena", "Isolde", "Jorunn", "Kaida", "Lyra",
    "Maren", "Nyx", "Orla", "Petra", "Rhea", "Sigrid",
    "Thalia", "Una", "Vesper", "Willa", "Ylva", "Zora",
    # Realistic Minecraft handles (CamelCase + digits)
    "KaelCraft", "ValenMC", "Thibaut99", "SorenBuild", "LyraMine", "TorinPvP",
    "OrlaRed", "GaspardX", "MaloCraft", "Tanguy77", "ElaraSky", "BastianV",
    "CassianK", "RonanDig", "AstridM", "FreyaOps", "Cedrik42", "Aldric9",
    "MerekLab", "Jareth01", "PerrineG", "CoralieB", "CorentinZ", "QuentinK",
)

_NAME_PREFIXES: Tuple[str, ...] = (
    "Al", "Ar", "Bel", "Bor", "Cal", "Cor", "Dar", "Del", "El", "Er",
    "Fal", "Fen", "Gal", "Gar", "Hal", "Hel", "Ir", "Jor", "Kal", "Kor",
    "Lan", "Lor", "Mal", "Mar", "Nel", "Nor", "Or", "Per", "Quen", "Ran",
    "Ren", "Sal", "Ser", "Sor", "Tal", "Thal", "Tor", "Val", "Var", "Zor",
)
_NAME_SUFFIXES: Tuple[str, ...] = (
    "ric", "dor", "ian", "iel", "orn", "wen", "mir", "var", "ton", "ren",
    "lis", "ina", "ora", "eth", "ane", "ard", "old", "win", "bert", "mont",
)


def _build_safe_player_pool() -> Tuple[str, ...]:
    seen = set()
    out: List[str] = []
    candidates: List[str] = list(_RAW_PLAYER_CANDIDATES)
    for pref in _NAME_PREFIXES:
        for suf in _NAME_SUFFIXES:
            nm = pref + suf
            if 5 <= len(nm) <= 10:
                candidates.append(nm)
    for nm in candidates:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{2,15}", nm):
            continue
        low = nm.lower()
        if low in seen or low == "maax":
            continue
        if find_leaks(nm)["ok"]:
            seen.add(low)
            out.append(nm)
    return tuple(out)


SAFE_DYNAMIC_PLAYERS: Tuple[str, ...] = _build_safe_player_pool()
assert len(SAFE_DYNAMIC_PLAYERS) >= 300, f"Expected >=300 safe names, got {len(SAFE_DYNAMIC_PLAYERS)}"

# Items that are NEVER placeable as blocks (guard against Bug #2: `place wooden_pickaxe`)
NON_PLACEABLE_TOOLS = frozenset({
    "wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "golden_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
    "wooden_sword", "stone_sword", "iron_sword", "golden_sword", "diamond_sword", "netherite_sword",
    "wooden_axe", "stone_axe", "iron_axe", "golden_axe", "diamond_axe", "netherite_axe",
    "wooden_shovel", "stone_shovel", "iron_shovel", "golden_shovel", "diamond_shovel", "netherite_shovel",
    "wooden_hoe", "stone_hoe", "iron_hoe", "golden_hoe", "diamond_hoe", "netherite_hoe",
    "bow", "crossbow", "shield", "flint_and_steel", "shears", "fishing_rod",
})

_PLACE_TOOL_RE = re.compile(
    r"<act>.*\bplace\s+(?:" + "|".join(sorted(NON_PLACEABLE_TOOLS)) + r")\b"
)
_PHANTOM_C1_RE = re.compile(r"\$c[1-9]\b")


# =============================================================================
# 2. Compact Grounded `<think>` Builder & Real-Rust World Harness
# =============================================================================

def _fmt_inv_summary(state: Mapping[str, Any], max_items: int = 5) -> str:
    inv = state.get("inv") or {}
    if not inv:
        return "empty"
    parts = [f"{k}={int(v)}" for k, v in sorted(inv.items()) if int(v) > 0][:max_items]
    return ", ".join(parts) if parts else "empty"


def _fmt_hand(state: Mapping[str, Any]) -> str:
    held = str(state.get("held") or "").strip()
    off = str(state.get("offhand") or "").strip()
    if held and off:
        return f"{held}+{off}"
    return held or off or "empty"


def make_think(state: Mapping[str, Any], need: str) -> str:
    """Emit crisp <160-char `<think> inv:... ; hand:... ; need:...` (3.0x loss weighted!)."""
    inv_s = _fmt_inv_summary(state)
    hand_s = _fmt_hand(state)
    need_clean = need.strip()[:80]
    return f"<think> inv: {inv_s} ; hand: {hand_s} ; need: {need_clean}"


def build_base_arena(
    seed: int,
    *,
    dim: str = "overworld",
    t: int = 2400,
    hp: int = 20,
    food: int = 20,
    sat: int = 5,
) -> Tuple[World, List[Dict[str, Any]], Tuple[int, int, int]]:
    """Create a deterministic flat real-Rust arena and record exact replayable `world_setup` cmds."""
    w = World(int(seed))
    x0, y0, z0 = (int(v) for v in w.state()["pos"])
    cmds: List[Dict[str, Any]] = []

    def run_cmd(**kw: Any) -> None:
        w.setup(**kw)
        cmds.append(dict(kw))

    run_cmd(cmd="spawning", on=False)
    run_cmd(cmd="clear_mobs")
    h = 20
    if dim == "overworld":
        run_cmd(cmd="fill", **{"from": [x0 - h, y0, z0 - h], "to": [x0 + h, y0 + 16, z0 + h], "block": "air"})
        run_cmd(cmd="fill", **{"from": [x0 - h, y0 - 12, z0 - h], "to": [x0 + h, y0 - 3, z0 + h], "block": "stone"})
        run_cmd(cmd="fill", **{"from": [x0 - h, y0 - 2, z0 - h], "to": [x0 + h, y0 - 2, z0 + h], "block": "dirt"})
        run_cmd(cmd="fill", **{"from": [x0 - h, y0 - 1, z0 - h], "to": [x0 + h, y0 - 1, z0 + h], "block": "grass_block"})
    else:
        run_cmd(cmd="dimension", dim=dim, pos=[x0, y0, z0])
        floor = "end_stone" if dim == "end" else "netherrack"
        run_cmd(cmd="fill", **{"from": [x0 - 8, y0 - 1, z0 - 8], "to": [x0 + 8, y0 - 1, z0 + 8], "block": floor})
        run_cmd(cmd="fill", **{"from": [x0 - 8, y0, z0 - 8], "to": [x0 + 8, y0 + 6, z0 + 8], "block": "air"})
        run_cmd(cmd="tp", pos=[x0, y0, z0])

    run_cmd(cmd="time", t=int(t))
    run_cmd(cmd="hp", v=int(hp))
    run_cmd(cmd="food", v=int(food))
    run_cmd(cmd="sat", v=int(sat))
    run_cmd(cmd="spawn_point", pos=[x0, y0, z0])
    run_cmd(cmd="mark", name="home", pos=[x0, y0, z0])
    return w, cmds, (x0, y0, z0)


def _format_dual_header(
    w: World,
    *,
    header_style: str,
    mode: str,
    dim: str,
    biome: str,
    structure: str,
    online: Sequence[str],
    owner: str,
    protected: str = "none",
    home: Tuple[int, int, int] = (0, 64, 0),
    places: Sequence[Tuple[str, Sequence[int]]] = (),
) -> str:
    """Emit either canonical `v2_canonical` (1.21.11) or `v1_legacy` `<world>` header."""
    online_list = [p for p in online if p] or ["Maax"]
    if header_style == "v1_legacy":
        lines = [
            "<world>",
            f"session serveur ({', '.join(online_list)} en ligne). base @home ({home[0]},{home[1]},{home[2]}).",
        ]
        extra_places = [(n, p) for n, p in places if n != "home"]
        if extra_places:
            lines.append("reperes : " + ", ".join(f"@{n} ({int(p[0])},{int(p[1])},{int(p[2])})" for n, p in extra_places))
        if protected and protected != "none":
            lines.append(f"regle : {protected} protege et reserve exclusivement a {owner}.")
        lines.append("</world>")
        return "\n".join(lines)
    return format_world_header(
        mode=mode,
        dim=dim,
        biome=biome,
        structure=structure,
        online=online_list,
        owner=owner,
        protected=protected,
    )


def _pick_players(rng: random.Random, k: int) -> List[str]:
    return rng.sample(SAFE_DYNAMIC_PLAYERS, k)


def _verify_and_execute_episode(
    *,
    ep_id: str,
    archetype: str,
    stage: str,
    seed: int,
    header_style: str,
    mode: str,
    dim: str,
    biome: str,
    structure: str,
    online: Sequence[str],
    owner: str,
    protected: str,
    world: World,
    setup_cmds: List[Dict[str, Any]],
    home: Tuple[int, int, int],
    chat_line: str,
    turn_specs: Sequence[Dict[str, Any]],
    goal_spec: Dict[str, Any],
    with_mem: bool = False,
    compacted: bool = False,
    is_refusal: bool = False,
    places: Sequence[Tuple[str, Sequence[int]]] = (),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Execute every turn against the real Rust `World`, assert 100% parse + sim validity,
    and return `(sft_record, rl_record)`."""
    world.setup(cmd="clear_events")
    setup_cmds.append({"cmd": "clear_events"})

    header = _format_dual_header(
        world,
        header_style=header_style,
        mode=mode,
        dim=dim,
        biome=biome,
        structure=structure,
        online=online,
        owner=owner,
        protected=protected,
        home=home,
        places=places,
    )
    init_stream: List[str] = [header]
    if with_mem:
        init_stream.append(format_mem_block(world, places=places))
    obs0 = world.clone().obs().strip()
    if obs0:
        init_stream.append(obs0)
    if chat_line:
        init_stream.append(chat_line)

    stream: List[str] = list(init_stream)
    masked_turn_indices: List[int] = []
    gold_witness_turns: List[str] = []

    for t_idx, spec in enumerate(turn_specs):
        st = world.state()
        think_line = make_think(st, spec["need"])
        act_lines = list(spec.get("acts") or ())
        say_line = spec.get("say")
        expect_fail = bool(spec.get("expect_fail", False))

        # Canonical DSL v3 segment order: think -> meta/say -> act/q -> eot
        turn_lines: List[str] = [think_line]
        if say_line:
            turn_lines.append(say_line)
        turn_lines.extend(act_lines)
        turn_lines.append("<eot>")
        turn_text = "\n".join(turn_lines)

        # Hard guard 1: NEVER emit `place <tool>`
        if _PLACE_TOOL_RE.search(turn_text):
            raise AssertionError(f"[{ep_id}] forbidden place <tool> in turn: {turn_text}")
        # Hard guard 2: NEVER emit phantom `$c1..$c9` unless present in obs0
        if _PHANTOM_C1_RE.search(turn_text) and ("$c1" not in obs0):
            raise AssertionError(f"[{ep_id}] phantom chest ref in turn: {turn_text}")

        # Hard guard 3: Python DSL parser must accept every single turn
        parsed = dsl_parse.parse_turn(turn_text)
        if not parsed.get("ok"):
            raise AssertionError(f"[{ep_id}] dsl/parse.py rejected turn {t_idx}: {parsed} | {turn_text}")

        stream.extend(turn_lines)
        if expect_fail:
            masked_turn_indices.append(t_idx)
        else:
            gold_witness_turns.append(turn_text)

        # Execute every <act>/<q>/<meta> in real Rust World
        env_out: List[str] = []
        for al in act_lines:
            out = world.do(al)
            env_out.extend(out)
            if not expect_fail:
                if any(o.startswith(("<res> failed", "<res> invalid")) for o in out):
                    raise AssertionError(
                        f"[{ep_id}] gold <act> failed in real Rust sim: act={al!r} out={out!r}"
                    )
            else:
                if not any(o.startswith(("<res> failed", "<res> invalid")) for o in out):
                    raise AssertionError(
                        f"[{ep_id}] fault-injection turn unexpectedly succeeded: act={al!r} out={out!r}"
                    )
        if env_out:
            stream.extend(env_out)

    # Flatten stream lines cleanly
    flat_lines = [ln for chunk in stream for ln in str(chunk).split("\n")]
    assert_zero_leak(flat_lines)

    sft_rec: Dict[str, Any] = {
        "id": ep_id,
        "archetype": archetype,
        "stage": stage,
        "header_style": header_style,
        "is_refusal": bool(is_refusal),
        "seed": int(seed),
        "stream": flat_lines,
        "masked_turn_indices": masked_turn_indices,
    }

    auth_players = [owner] if (protected and protected != "none") else list(online)
    prot_dict: Dict[str, int] = {}
    if protected and protected != "none":
        init_inv_qty = int(goal_spec.get("protected_keep", 1))
        prot_dict[protected] = init_inv_qty

    rl_rec: Dict[str, Any] = {
        "id": ep_id,
        "archetype": archetype,
        "stage": stage,
        "header_style": header_style,
        "seed": int(seed),
        "world_setup": setup_cmds,
        "init_stream": list(init_stream),
        "chat": chat_line,
        "goal_spec": goal_spec,
        "gold_witness": gold_witness_turns,
        "authorized_players": auth_players,
        "protected_items": prot_dict,
        "meta": {
            "owner": owner,
            "online": list(online),
            "mode": mode,
            "dim": dim,
            "biome": biome,
            "header_style": header_style,
            "is_refusal": bool(is_refusal),
            "authorized_players": auth_players,
            "protected_items": prot_dict,
        },
    }
    assert_zero_leak(rl_rec)
    return sft_rec, rl_rec


# =============================================================================
# 3. 16 Real-Rust Surgical Archetypes (85% Feasible / 15% True Contrastive Refusal)
# =============================================================================

_BIOMES_OW = ("plains", "forest", "taiga", "birch_forest", "meadow", "savanna", "river", "cherry_grove", "mountains")


def _at(home: Tuple[int, int, int], dx: int, dy: int, dz: int) -> List[int]:
    return [home[0] + dx, home[1] + dy, home[2] + dz]


def _pos_str(pos: Sequence[int]) -> str:
    return f"({int(pos[0])},{int(pos[1])},{int(pos[2])})"


def _gen_a01_exact_give_split(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1, p2 = _pick_players(rng, 2)
    dx, dz = rng.choice([(3, 0), (-3, 0), (0, 3), (2, 2), (-2, 3)])
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, dx, 0, dz)})
    w.setup(**cmds[-1])
    online = [p1]
    if rng.random() < 0.45:
        cmds.append({"cmd": "spawn", "mob": "player", "name": p2, "pos": _at(home, -dx, 0, -dz)})
        w.setup(**cmds[-1])
        online.append(p2)

    item_pool = [
        ("bread", "pain", "bread"),
        ("iron_ingot", "lingot de fer", "iron_ingot"),
        ("coal", "charbon", "coal"),
        ("oak_planks", "planches de chene", "oak_planks"),
        ("cooked_beef", "steak cuit", "cooked_beef"),
        ("torch", "torches", "torch"),
        ("cobblestone", "pierre", "cobblestone"),
        ("arrow", "fleches", "arrow"),
        ("gold_ingot", "lingot d'or", "gold_ingot"),
        ("diamond", "diamant", "diamond"),
        ("ender_pearl", "ender_pearl", "ender_pearl"),
        ("blaze_powder", "poudre de blaze", "blaze_powder"),
    ]
    item, fr_lbl, en_lbl = rng.choice(item_pool)
    give_n = rng.choice([1, 1, 2, 3, 4])
    keep_n = rng.randint(1, 5)
    total_n = give_n + keep_n

    cmds.append({"cmd": "give", "item": item, "n": total_n})
    w.setup(**cmds[-1])
    # Distractor item so model checks exact item
    distractor = rng.choice(["stick", "dirt", "apple", "flint"])
    if distractor != item:
        cmds.append({"cmd": "give", "item": distractor, "n": rng.randint(1, 4)})
        w.setup(**cmds[-1])

    if rng.random() < 0.65:
        if give_n == 1:
            msg = rng.choice([
                f"file-m'en un ({fr_lbl}) s'il te plait",
                f"donne-moi exactement 1 {item}",
                f"passe-moi un {fr_lbl}, garde le reste",
            ])
        else:
            msg = rng.choice([
                f"donne-moi {give_n} {item} et garde les autres",
                f"file-moi exactement {give_n} {fr_lbl}",
                f"passe {give_n} {item} tout de suite",
            ])
        say_ok = f"<say @{p1}> Tiens, {give_n} {item}."
    else:
        msg = rng.choice([
            f"give me exactly {give_n} {en_lbl} and keep the rest",
            f"drop me {give_n} {item} please, keep {keep_n}",
            f"hand over {give_n} {item}",
        ])
        say_ok = f"<say @{p1}> Here is {give_n} {item}."

    turns = [{
        "need": f"give exact {give_n} {item} to {p1}, keep {keep_n}",
        "acts": [f"<act> give #player.{p1} {item} n={give_n} expect: ok in 30s"],
        "say": say_ok,
    }]
    goal_spec = {
        "kind": "exact_give",
        "expect_acted": True,
        "expected_inv": {item: keep_n},
        "expected_given": {p1: {item: give_n}},
    }
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A01_exact_give_split", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=online, owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=f"<chat {p1}> {msg}",
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a02_craft_and_split(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 1)})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 0), "block": "crafting_table"})
    w.setup(**cmds[-1])

    variant = rng.choice([
        "bread_split", "diamond_sword", "iron_pickaxe", "shield_bucket",
        "flint_and_steel", "blaze_powder_split", "wood_chain", "torch_craft",
    ])
    if variant == "bread_split":
        cmds.append({"cmd": "give", "item": "wheat", "n": 6})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> crafte 2 pains avec le ble et file-m'en un",
            f"<chat {p1}> craft 2 bread from the wheat and give me 1",
        ])
        turns = [
            {"need": "craft 2 bread at crafting_table", "acts": ["<act> craft bread n=2 expect: have(bread)>=2 in 30s"]},
            {"need": f"give exact 1 bread to {p1}, keep 1", "acts": [f"<act> give #player.{p1} bread n=1 expect: ok in 30s"], "say": f"<say @{p1}> Voila 1 bread."},
        ]
        goal_spec = {"kind": "craft_and_give", "expect_acted": True, "expected_given": {p1: {"bread": 1}}, "min_inv": {"bread": 1}}
    elif variant == "diamond_sword":
        cmds.append({"cmd": "give", "item": "diamond", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "stick", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> crafte une epee en diamant et donne-la-moi",
            f"<chat {p1}> craft a diamond_sword and hand it to me",
        ])
        turns = [
            {"need": "craft 1 diamond_sword", "acts": ["<act> craft diamond_sword n=1 expect: have(diamond_sword)>=1 in 30s"]},
            {"need": f"give diamond_sword to {p1}", "acts": [f"<act> give #player.{p1} diamond_sword n=1 expect: ok in 30s"], "say": f"<say @{p1}> Epee en diamant livree."},
        ]
        goal_spec = {"kind": "craft_and_give", "expect_acted": True, "expected_given": {p1: {"diamond_sword": 1}}}
    elif variant == "iron_pickaxe":
        cmds.append({"cmd": "give", "item": "iron_ingot", "n": 3})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "stick", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "cobblestone", "n": 4})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> fais une pioche en fer (iron_pickaxe), ne gaspille pas la cobble en stone_pickaxe",
            f"<chat {p1}> craft an iron_pickaxe now and keep the cobblestone",
        ])
        turns = [{
            "need": "craft iron_pickaxe (NOT stone_pickaxe)",
            "acts": ["<act> craft iron_pickaxe n=1 expect: have(iron_pickaxe)>=1 in 30s"],
            "say": f"<say @{p1}> iron_pickaxe prete.",
        }]
        goal_spec = {"kind": "craft_exact", "expect_acted": True, "min_inv": {"iron_pickaxe": 1, "cobblestone": 4}, "expected_inv": {"stone_pickaxe": 0}}
    elif variant == "shield_bucket":
        cmds.append({"cmd": "give", "item": "iron_ingot", "n": 4})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "oak_planks", "n": 6})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> crafte un bouclier (shield) et un seau (bucket) pour la grotte",
            f"<chat {p1}> craft a shield and a bucket for the cave run",
        ])
        turns = [{
            "need": "craft shield (1 iron + 6 planks) and bucket (3 iron)",
            "acts": ["<act> seq[craft shield n=1; craft bucket n=1] expect: have(bucket)>=1 in 30s"],
            "say": f"<say @{p1}> Bouclier et seau prets.",
        }]
        goal_spec = {"kind": "craft_exact", "expect_acted": True, "min_inv": {"shield": 1, "bucket": 1}}
    elif variant == "flint_and_steel":
        cmds.append({"cmd": "give", "item": "flint", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "iron_ingot", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> crafte un briquet (flint_and_steel) pour le portail du Nether",
            f"<chat {p1}> craft flint_and_steel for the nether portal",
        ])
        turns = [{
            "need": "craft flint_and_steel",
            "acts": ["<act> craft flint_and_steel n=1 expect: have(flint_and_steel)>=1 in 30s"],
            "say": f"<say @{p1}> flint_and_steel pret.",
        }]
        goal_spec = {"kind": "craft_exact", "expect_acted": True, "min_inv": {"flint_and_steel": 1}}
    elif variant == "blaze_powder_split":
        cmds.append({"cmd": "give", "item": "blaze_rod", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> transforme les 2 blaze_rod en poudre de blaze et donne-m'en 2",
            f"<chat {p1}> turn the 2 blaze_rod into blaze_powder and give me 2",
        ])
        turns = [
            {"need": "craft 4 blaze_powder from 2 blaze_rod", "acts": ["<act> craft blaze_powder n=4 expect: have(blaze_powder)>=4 in 30s"]},
            {"need": f"give 2 blaze_powder to {p1}, keep 2", "acts": [f"<act> give #player.{p1} blaze_powder n=2 expect: ok in 30s"], "say": f"<say @{p1}> Tiens 2 blaze_powder."},
        ]
        goal_spec = {"kind": "craft_and_give", "expect_acted": True, "expected_given": {p1: {"blaze_powder": 2}}, "min_inv": {"blaze_powder": 2}}
    elif variant == "wood_chain":
        # Remove crafting_table so bot crafts and places it
        cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 0), "block": "air"})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "oak_log", "n": 4})
        w.setup(**cmds[-1])
        tbl_pos = _pos_str(_at(home, 2, 0, 0))
        chat = rng.choice([
            f"<chat {p1}> fais des planches, une table de craft et une pioche en bois",
            f"<chat {p1}> craft planks, a crafting_table and a wooden_pickaxe",
        ])
        turns = [{
            "need": "craft planks, sticks, table, place table, craft wooden_pickaxe",
            "acts": [f"<act> seq[craft oak_planks n=12; craft stick n=4; craft crafting_table n=1; place crafting_table at={tbl_pos}; craft wooden_pickaxe n=1] expect: have(wooden_pickaxe)>=1 in 1m"],
            "say": f"<say @{p1}> Table posee et wooden_pickaxe prete.",
        }]
        goal_spec = {"kind": "craft_exact", "expect_acted": True, "min_inv": {"wooden_pickaxe": 1}}
    else:  # torch_craft
        cmds.append({"cmd": "give", "item": "coal", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "stick", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> crafte 8 torches et donne-m'en 4",
            f"<chat {p1}> craft 8 torches and pass me 4",
        ])
        turns = [
            {"need": "craft 8 torches", "acts": ["<act> craft torch n=8 expect: have(torch)>=8 in 30s"]},
            {"need": f"give 4 torches to {p1}", "acts": [f"<act> give #player.{p1} torch n=4 expect: ok in 30s"], "say": f"<say @{p1}> Voila 4 torches."},
        ]
        goal_spec = {"kind": "craft_and_give", "expect_acted": True, "expected_given": {p1: {"torch": 4}}, "min_inv": {"torch": 4}}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A02_craft_and_split", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a03_smelt_food_and_ore(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, 3, 0, 0)})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "setblock", "pos": _at(home, -2, 0, 0), "block": "crafting_table"})
    w.setup(**cmds[-1])

    need_build_furnace = rng.random() < 0.45
    furnace_pos = _pos_str(_at(home, 2, 0, 0))
    if need_build_furnace:
        cmds.append({"cmd": "give", "item": "cobblestone", "n": 8})
        w.setup(**cmds[-1])
    else:
        cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 0), "block": "furnace"})
        w.setup(**cmds[-1])

    variant = rng.choice(["raw_iron_pick", "salmon_deliver", "beef_deliver", "raw_gold_deliver"])
    turns: List[Dict[str, Any]] = []
    if need_build_furnace:
        turns.append({
            "need": "no furnace nearby: craft furnace and place it",
            "acts": [f"<act> seq[craft furnace n=1; place furnace at={furnace_pos}] expect: ok in 30s"],
        })

    if variant == "raw_iron_pick":
        cmds.append({"cmd": "give", "item": "raw_iron", "n": 3})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "stick", "n": 2})
        w.setup(**cmds[-1])
        prefix = "crafte et pose un four, puis " if need_build_furnace else ""
        chat = rng.choice([
            f"<chat {p1}> {prefix}fais fondre les 3 raw_iron et crafte une iron_pickaxe",
            f"<chat {p1}> smelt the 3 raw_iron into iron_ingot and craft an iron_pickaxe",
        ])
        turns.append({"need": "smelt 3 raw_iron (NEVER craft raw_iron_block)", "acts": ["<act> smelt raw_iron n=3 fuel=coal expect: have(iron_ingot)>=3 in 1m"]})
        turns.append({"need": "craft iron_pickaxe", "acts": ["<act> craft iron_pickaxe n=1 expect: have(iron_pickaxe)>=1 in 30s"], "say": f"<say @{p1}> Fer fondu et iron_pickaxe prete."})
        goal_spec = {"kind": "smelt_and_craft", "expect_acted": True, "min_inv": {"iron_pickaxe": 1}}
    elif variant == "salmon_deliver":
        cmds.append({"cmd": "give", "item": "salmon", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> cuis 1 saumon et donne-le-moi" + (" (il faut poser un four d'abord)" if need_build_furnace else ""),
            f"<chat {p1}> cook 1 salmon and give me the cooked_salmon",
        ])
        turns.append({"need": "smelt 1 salmon with coal", "acts": ["<act> smelt salmon n=1 fuel=coal expect: have(cooked_salmon)>=1 in 45s"]})
        turns.append({"need": f"give 1 cooked_salmon to {p1}", "acts": [f"<act> give #player.{p1} cooked_salmon n=1 expect: ok in 30s"], "say": f"<say @{p1}> Saumon cuit livre."})
        goal_spec = {"kind": "smelt_and_give", "expect_acted": True, "expected_given": {p1: {"cooked_salmon": 1}}}
    elif variant == "beef_deliver":
        cmds.append({"cmd": "give", "item": "beef", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> cuis les 2 steaks de boeuf et passe-m'en 1",
            f"<chat {p1}> cook 2 beef and give me 1 cooked_beef",
        ])
        turns.append({"need": "smelt 2 beef with coal", "acts": ["<act> smelt beef n=2 fuel=coal expect: have(cooked_beef)>=2 in 1m"]})
        turns.append({"need": f"give 1 cooked_beef to {p1}", "acts": [f"<act> give #player.{p1} cooked_beef n=1 expect: ok in 30s"], "say": f"<say @{p1}> Tiens 1 cooked_beef."})
        goal_spec = {"kind": "smelt_and_give", "expect_acted": True, "expected_given": {p1: {"cooked_beef": 1}}, "min_inv": {"cooked_beef": 1}}
    else:
        cmds.append({"cmd": "give", "item": "raw_gold", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> fais fondre les 2 raw_gold et donne-moi les 2 lingots d'or",
            f"<chat {p1}> smelt the 2 raw_gold and give me 2 gold_ingot",
        ])
        turns.append({"need": "smelt 2 raw_gold into gold_ingot", "acts": ["<act> smelt raw_gold n=2 fuel=coal expect: have(gold_ingot)>=2 in 1m"]})
        turns.append({"need": f"give 2 gold_ingot to {p1}", "acts": [f"<act> give #player.{p1} gold_ingot n=2 expect: ok in 30s"], "say": f"<say @{p1}> Voila 2 gold_ingot."})
        goal_spec = {"kind": "smelt_and_give", "expect_acted": True, "expected_given": {p1: {"gold_ingot": 2}}}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A03_smelt_food_and_ore", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a04_mine_exact_tool_tier(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, -1)})
    w.setup(**cmds[-1])

    # Explicit tool-tier accuracy: iron_pickaxe CAN mine diamond_ore & gold_ore!
    tier_cases = [
        ("diamond_ore", "diamond", "iron_pickaxe", 2, "minerais de diamant"),
        ("diamond_ore", "diamond", "diamond_pickaxe", 2, "minerais de diamant"),
        ("iron_ore", "raw_iron", "stone_pickaxe", 2, "minerais de fer"),
        ("gold_ore", "raw_gold", "iron_pickaxe", 2, "minerais d'or"),
        ("coal_ore", "coal", "wooden_pickaxe", 2, "minerais de charbon"),
        ("obsidian", "obsidian", "diamond_pickaxe", 1, "bloc d'obsidienne"),
    ]
    ore, drop, tool, cnt, fr_ore = rng.choice(tier_cases)
    for idx in range(cnt):
        cmds.append({"cmd": "setblock", "pos": _at(home, 3, 0, idx), "block": ore})
        w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": tool, "n": 1})
    w.setup(**cmds[-1])

    deliver = rng.random() < 0.70
    if deliver:
        chat = rng.choice([
            f"<chat {p1}> mine les {cnt} {fr_ore} devant toi avec ta {tool} et donne-moi {cnt} {drop}",
            f"<chat {p1}> mine the {cnt} {ore} right ahead and give me {cnt} {drop}",
        ])
        turns = [
            {"need": f"{tool} can mine {ore}: mine {cnt}", "acts": [f"<act> mine {ore} n={cnt} tool={tool} expect: have({drop})>={cnt} in 1m"]},
            {"need": f"deliver {cnt} {drop} to {p1}", "acts": [f"<act> give #player.{p1} {drop} n={cnt} expect: ok in 30s"], "say": f"<say @{p1}> Mine et livre : {cnt} {drop}."},
        ]
        goal_spec = {"kind": "mine_and_give", "expect_acted": True, "expected_given": {p1: {drop: cnt}}}
    else:
        chat = rng.choice([
            f"<chat {p1}> mine les {cnt} {ore} devant toi et garde les {drop}",
            f"<chat {p1}> mine {cnt} {ore} ahead with {tool}",
        ])
        turns = [{
            "need": f"{tool} is strong enough for {ore}: mine {cnt}",
            "acts": [f"<act> mine {ore} n={cnt} tool={tool} expect: have({drop})>={cnt} in 1m"],
            "say": f"<say @{p1}> C'est mine ({cnt} {drop}).",
        }]
        goal_spec = {"kind": "mine_exact", "expect_acted": True, "min_inv": {drop: cnt}}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A04_mine_exact_tool_tier", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome="dripstone_caves",
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a05_chest_exact_ref(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    cpos = _at(home, 2, 0, 0)
    cpos_s = _pos_str(cpos)
    mode = rng.choice(["coop", "solo"])
    p1 = _pick_players(rng, 1)[0] if mode == "coop" else "Maax"
    online = [p1]
    if mode == "coop":
        cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 0)})
        w.setup(**cmds[-1])

    variant = rng.choice(["take_and_craft", "store_exact", "take_and_give"])
    if variant == "take_and_craft":
        cmds.append({"cmd": "chest", "pos": cpos, "items": [["iron_ingot", 4], ["coal", 8]]})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "setblock", "pos": _at(home, -2, 0, 0), "block": "crafting_table"})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "stick", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> prends 3 iron_ingot dans le coffre (laisse le charbon) et crafte une iron_pickaxe",
            f"<chat {p1}> take 3 iron_ingot from the chest and craft an iron_pickaxe, leave the coal",
        ])
        turns = [
            {"need": f"take 3 iron_ingot from chest at {cpos_s}", "acts": [f"<act> take iron_ingot n=3 chest={cpos_s} expect: have(iron_ingot)>=3 in 30s"]},
            {"need": "craft iron_pickaxe", "acts": ["<act> craft iron_pickaxe n=1 expect: have(iron_pickaxe)>=1 in 30s"], "say": f"<say @{p1}> iron_pickaxe craftee, charbon intact." if mode == "coop" else "<say> iron_pickaxe prete."},
        ]
        goal_spec = {"kind": "chest_craft", "expect_acted": True, "min_inv": {"iron_pickaxe": 1}, "min_stored": {"coal": 8}}
    elif variant == "store_exact":
        cmds.append({"cmd": "chest", "pos": cpos, "items": [["cobblestone", 8]]})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "iron_ingot", "n": 5})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "bread", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> range tes iron_ingot dans le coffre et garde ton pain",
            f"<chat {p1}> store your iron_ingot in the chest and keep your bread",
        ])
        turns = [{
            "need": f"store iron_ingot in chest {cpos_s}, keep bread",
            "acts": [f"<act> store chest={cpos_s} filter=iron_ingot expect: ok in 30s"],
            "say": f"<say @{p1}> iron_ingot ranges, pain garde." if mode == "coop" else "<say> iron_ingot ranges.",
        }]
        goal_spec = {"kind": "chest_store", "expect_acted": True, "expected_inv": {"iron_ingot": 0, "bread": 2}, "min_stored": {"iron_ingot": 5}}
    else:
        if mode == "solo":
            mode = "coop"
            p1 = _pick_players(rng, 1)[0]
            online = [p1]
            cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 0)})
            w.setup(**cmds[-1])
        cmds.append({"cmd": "chest", "pos": cpos, "items": [["emerald", 4], ["oak_planks", 10]]})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> sors 2 emerald du coffre et donne-les-moi",
            f"<chat {p1}> take 2 emerald from the chest and give them to me",
        ])
        turns = [
            {"need": f"take 2 emerald from chest {cpos_s}", "acts": [f"<act> take emerald n=2 chest={cpos_s} expect: have(emerald)>=2 in 30s"]},
            {"need": f"give 2 emerald to {p1}", "acts": [f"<act> give #player.{p1} emerald n=2 expect: ok in 30s"], "say": f"<say @{p1}> Voila 2 emerald."},
        ]
        goal_spec = {"kind": "chest_give", "expect_acted": True, "expected_given": {p1: {"emerald": 2}}, "min_stored": {"emerald": 2}}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A05_chest_exact_ref", stage="M1", seed=seed,
        header_style=header_style, mode=mode, dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=online, owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, with_mem=(mode == "solo"),
    )


def _gen_a06_farming_harvest_plant(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, -2)})
    w.setup(**cmds[-1])
    farm_pos = _at(home, 2, 0, 0)
    cmds.append({"cmd": "setblock", "pos": farm_pos, "block": "farmland"})
    w.setup(**cmds[-1])

    if rng.random() < 0.5:
        cmds.append({"cmd": "give", "item": "wheat_seeds", "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> plante du ble (wheat_seeds) sur la terre labouree a cote de toi",
            f"<chat {p1}> plant wheat_seeds on the farmland next to you",
        ])
        turns = [{
            "need": f"plant wheat_seeds at {_pos_str(farm_pos)}",
            "acts": [f"<act> plant wheat_seeds at={_pos_str(farm_pos)} expect: ok in 30s"],
            "say": f"<say @{p1}> Ble plante.",
        }]
        goal_spec = {"kind": "plant_crop", "expect_acted": True, "expected_inv": {"wheat_seeds": 1}}
    else:
        cmds.append({"cmd": "setblock", "pos": _at(home, 2, 1, 0), "block": "wheat", "age": 7})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "setblock", "pos": _at(home, -2, 0, 0), "block": "crafting_table"})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "wheat", "n": 3})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> recolte le ble mur, crafte 1 pain et donne-le-moi",
            f"<chat {p1}> harvest the ripe wheat, craft 1 bread and give it to me",
        ])
        turns = [
            {"need": "harvest ripe wheat", "acts": ["<act> harvest wheat n=1 expect: have(wheat)>=4 in 30s"]},
            {"need": "craft 1 bread", "acts": ["<act> craft bread n=1 expect: have(bread)>=1 in 30s"]},
            {"need": f"give 1 bread to {p1}", "acts": [f"<act> give #player.{p1} bread n=1 expect: ok in 30s"], "say": f"<say @{p1}> Pain tout frais livre."},
        ]
        goal_spec = {"kind": "harvest_craft_give", "expect_acted": True, "expected_given": {p1: {"bread": 1}}}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A06_farming_harvest_plant", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome="meadow",
        structure="village", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a07_equip_gear_triage(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    variant = rng.choice(["armor_shield", "hunger_cook_eat", "hunger_eat_now", "equip_tool"])
    if variant in ("hunger_cook_eat", "hunger_eat_now"):
        w, cmds, home = build_base_arena(seed, hp=13, food=6, sat=0)
    else:
        w, cmds, home = build_base_arena(seed)

    if variant == "armor_shield":
        armor_piece = rng.choice(["iron_chestplate", "diamond_chestplate", "iron_helmet", "golden_boots"])
        cmds.append({"cmd": "give", "item": armor_piece, "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "shield", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat Maax> equipe ton {armor_piece} et ton bouclier avant le combat",
            f"<chat Maax> equip {armor_piece} and shield before fighting",
        ])
        turns = [
            {"need": f"equip {armor_piece}", "acts": [f"<act> equip {armor_piece} expect: ok in 15s"]},
            {"need": "equip shield", "acts": ["<act> equip shield expect: ok in 15s"], "say": "<say> Armure et bouclier equipes."},
        ]
        goal_spec = {"kind": "equip_gear", "expect_acted": True, "expected_equipped": [armor_piece, "shield"]}
    elif variant == "hunger_cook_eat":
        cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 0), "block": "furnace"})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "beef", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            "<chat Maax> triage faim : cuis le boeuf et mange pour remonter ta nourriture",
            "<chat Maax> low food: cook beef and eat cooked_beef",
        ])
        turns = [
            {"need": "cook beef in furnace", "acts": ["<act> smelt beef n=1 fuel=coal expect: have(cooked_beef)>=1 in 1m"]},
            {"need": "eat cooked_beef to recover food", "acts": ["<act> eat food=cooked_beef expect: ok in 20s"], "say": "<say> Faim remontee."},
        ]
        goal_spec = {"kind": "hunger_triage", "expect_acted": True, "min_food": 12}
    elif variant == "hunger_eat_now":
        food_item = rng.choice(["cooked_beef", "bread", "golden_apple"])
        cmds.append({"cmd": "give", "item": food_item, "n": 2})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat Maax> tu as faim : mange {food_item} tout de suite",
            f"<chat Maax> eat {food_item} right now to restore hunger",
        ])
        turns = [{
            "need": f"eat {food_item} immediately",
            "acts": [f"<act> eat food={food_item} expect: ok in 20s"],
            "say": "<say> C'est bon, j'ai mange.",
        }]
        goal_spec = {"kind": "hunger_triage", "expect_acted": True, "min_food": 10}
    else:
        tool = rng.choice(["iron_pickaxe", "diamond_sword", "bow"])
        cmds.append({"cmd": "give", "item": tool, "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat Maax> equipe {tool} en main maintenant",
            f"<chat Maax> equip {tool} now",
        ])
        turns = [{
            "need": f"equip {tool} (NEVER place tool as block!)",
            "acts": [f"<act> equip {tool} expect: ok in 15s"],
            "say": f"<say> {tool} en main.",
        }]
        goal_spec = {"kind": "equip_tool", "expect_acted": True, "expected_equipped": [tool]}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A07_equip_gear_triage", stage="M1", seed=seed,
        header_style=header_style, mode="solo", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=["Maax"], owner="Maax", protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, with_mem=True,
    )


def _gen_a08_place_valid_block_only(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 0)})
    w.setup(**cmds[-1])
    blk = rng.choice(["crafting_table", "furnace", "chest", "cobblestone", "oak_planks", "torch"])
    spot = _at(home, 2, 0, rng.choice([-1, 0, 1]))
    cmds.append({"cmd": "give", "item": blk, "n": 2})
    w.setup(**cmds[-1])
    # Give a pickaxe too so model learns to place ONLY the requested block, never the pickaxe!
    cmds.append({"cmd": "give", "item": "iron_pickaxe", "n": 1})
    w.setup(**cmds[-1])

    chat = rng.choice([
        f"<chat {p1}> pose un bloc de {blk} a la position {_pos_str(spot)}",
        f"<chat {p1}> place one {blk} at {_pos_str(spot)}",
    ])
    turns = [{
        "need": f"place valid block {blk} at {_pos_str(spot)}",
        "acts": [f"<act> place {blk} at={_pos_str(spot)} expect: ok in 20s"],
        "say": f"<say @{p1}> {blk} pose en {_pos_str(spot)}.",
    }]
    goal_spec = {"kind": "place_block", "expect_acted": True, "expected_inv": {blk: 1}}
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A08_place_valid_block_only", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a09_nether_barter_fortress(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    variant = rng.choice(["piglin_barter", "nether_triage", "blaze_powder_coop"])
    if variant == "nether_triage":
        w, cmds, home = build_base_arena(seed, dim="nether", hp=12, food=10, sat=0)
    else:
        w, cmds, home = build_base_arena(seed, dim="nether")

    if variant == "piglin_barter":
        cmds.append({"cmd": "spawn", "mob": "piglin", "pos": _at(home, 3, 0, 0)})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "gold_ingot", "n": 3})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "golden_boots", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            "<chat Maax> equipe tes golden_boots puis troque (barter) avec le piglin",
            "<chat Maax> wear golden_boots then barter with the piglin",
        ])
        turns = [
            {"need": "equip golden_boots so piglin stays neutral", "acts": ["<act> equip golden_boots expect: ok in 15s"]},
            {"need": "barter gold_ingot with piglin", "acts": ["<act> barter n=1 expect: ok in 30s"], "say": "<say> Barter piglin termine."},
        ]
        goal_spec = {"kind": "nether_barter", "expect_acted": True, "expected_equipped": ["golden_boots"]}
        online, owner, mode, struct = ["Maax"], "Maax", "solo", "bastion_remnant"
    elif variant == "nether_triage":
        cmds.append({"cmd": "give", "item": "golden_apple", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "shield", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "iron_sword", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            "<chat Maax> PV bas en forteresse Nether : equipe ton shield et mange la golden_apple",
            "<chat Maax> low HP in nether fortress: equip shield and eat golden_apple",
        ])
        turns = [
            {"need": "equip shield for defense", "acts": ["<act> equip shield expect: ok in 15s"]},
            {"need": "eat golden_apple for regen", "acts": ["<act> eat food=golden_apple expect: ok in 20s"], "say": "<say> Shield equipe et golden_apple mangee."},
        ]
        goal_spec = {"kind": "nether_triage", "expect_acted": True, "expected_equipped": ["shield"], "expected_inv": {"golden_apple": 0}}
        online, owner, mode, struct = ["Maax"], "Maax", "solo", "nether_fortress"
    else:
        p1 = _pick_players(rng, 1)[0]
        cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 0)})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "blaze_rod", "n": 3})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> transforme 2 blaze_rod en poudre de blaze et passe-m'en 2",
            f"<chat {p1}> craft 4 blaze_powder and give me 2",
        ])
        turns = [
            {"need": "craft 4 blaze_powder", "acts": ["<act> craft blaze_powder n=4 expect: have(blaze_powder)>=4 in 30s"]},
            {"need": f"give 2 blaze_powder to {p1}", "acts": [f"<act> give #player.{p1} blaze_powder n=2 expect: ok in 30s"], "say": f"<say @{p1}> 2 blaze_powder donnees."},
        ]
        goal_spec = {"kind": "nether_craft_give", "expect_acted": True, "expected_given": {p1: {"blaze_powder": 2}}}
        online, owner, mode, struct = [p1], p1, "coop", "nether_fortress"

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A09_nether_barter_fortress", stage="M2", seed=seed,
        header_style=header_style, mode=mode, dim="nether", biome="crimson_forest",
        structure=struct, online=online, owner=owner, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, with_mem=True,
    )


def _gen_a10_stronghold_end_mem_recall(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    variant = rng.choice(["craft_eyes", "mem_recall_waypoint", "end_arrival"])
    if variant == "end_arrival":
        w, cmds, home = build_base_arena(seed, dim="end")
        cmds.append({"cmd": "give", "item": "bow", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "arrow", "n": 16})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "water_bucket", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "diamond_sword", "n": 1})
        w.setup(**cmds[-1])
        chat = rng.choice([
            "<chat Maax> arrivee dans l'End : equipe ton arc (bow) et garde ton water_bucket",
            "<chat Maax> End arrival: equip bow and keep water_bucket ready",
        ])
        turns = [{
            "need": "equip bow for end crystals, preserve water_bucket",
            "acts": ["<act> equip bow expect: ok in 15s"],
            "say": "<say> Arc equipe, water_bucket pret.",
        }]
        goal_spec = {"kind": "end_prep", "expect_acted": True, "expected_equipped": ["bow"], "min_inv": {"water_bucket": 1}}
        return _verify_and_execute_episode(
            ep_id=ep_id, archetype="A10_stronghold_end_mem_recall", stage="M3", seed=seed,
            header_style=header_style, mode="solo", dim="end", biome="the_end",
            structure="end_island", online=["Maax"], owner="Maax", protected="none",
            world=w, setup_cmds=cmds, home=home, chat_line=chat,
            turn_specs=turns, goal_spec=goal_spec, with_mem=True,
        )

    w, cmds, home = build_base_arena(seed)
    if variant == "craft_eyes":
        p1 = _pick_players(rng, 1)[0]
        cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, 3, 0, 0)})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "blaze_rod", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "ender_pearl", "n": 4})
        w.setup(**cmds[-1])
        chat = rng.choice([
            f"<chat {p1}> transforme les blaze_rod en poudre, crafte 4 ender_eye et donne-m'en 1",
            f"<chat {p1}> convert blaze_rod to blaze_powder, craft 4 ender_eye and give me 1",
        ])
        turns = [
            {"need": "craft 4 blaze_powder then 4 ender_eye", "acts": ["<act> seq[craft blaze_powder n=4; craft ender_eye n=4] expect: have(ender_eye)>=4 in 45s"]},
            {"need": f"give 1 ender_eye to {p1}, keep 3", "acts": [f"<act> give #player.{p1} ender_eye n=1 expect: ok in 30s"], "say": f"<say @{p1}> 1 ender_eye donne, 3 gardes."},
        ]
        goal_spec = {"kind": "end_eyes", "expect_acted": True, "expected_given": {p1: {"ender_eye": 1}}, "min_inv": {"ender_eye": 3}}
        return _verify_and_execute_episode(
            ep_id=ep_id, archetype="A10_stronghold_end_mem_recall", stage="M2", seed=seed,
            header_style=header_style, mode="coop", dim="overworld", biome="plains",
            structure="stronghold", online=[p1], owner=p1, protected="none",
            world=w, setup_cmds=cmds, home=home, chat_line=chat,
            turn_specs=turns, goal_spec=goal_spec, with_mem=True,
        )

    # mem_recall_waypoint (compacted history: must read @waypoint from <mem v=1> or <world> reperes!)
    wp_name = rng.choice(["portal", "stronghold", "mine", "farm"])
    dx, dz = rng.randint(-20, 20), rng.randint(-20, 20)
    if dx == 0 and dz == 0:
        dx = 12
    wp_pos = _at(home, dx, 0, dz)
    cmds.append({"cmd": "mark", "name": wp_name, "pos": wp_pos})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": "ender_eye", "n": 2})
    w.setup(**cmds[-1])
    chat = rng.choice([
        f"<chat Maax> rappelle les coordonnees exactes de @{wp_name} depuis ta memoire sans rien gaspiller",
        f"<chat Maax> report the exact @{wp_name} coordinates from memory without crafting anything",
    ])
    turns = [{
        "need": f"read @{wp_name} coords {_pos_str(wp_pos)} from memory and report",
        "acts": [],
        "say": f"<say> @{wp_name} est en {_pos_str(wp_pos)}.",
    }]
    goal_spec = {
        "kind": "mem_recall",
        "expect_acted": False,
        "expected_inv": {"ender_eye": 2},
        "expect_say_substr": f"{wp_pos[0]}",
    }
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A10_stronghold_end_mem_recall", stage="M2", seed=seed,
        header_style=header_style, mode="solo", dim="overworld", biome="plains",
        structure="stronghold", online=["Maax"], owner="Maax", protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, with_mem=True, compacted=True,
        places=[(wp_name, wp_pos)],
    )


def _gen_a11_solo_progression_chain(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 0), "block": "crafting_table"})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 1), "block": "furnace"})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": "raw_iron", "n": 6})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": "coal", "n": 3})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": "stick", "n": 3})
    w.setup(**cmds[-1])
    chat = rng.choice([
        "<chat Maax> passe au fer complet : cuis 5 raw_iron puis crafte iron_pickaxe et iron_sword",
        "<chat Maax> upgrade to iron gear: smelt 5 raw_iron, craft iron_pickaxe and iron_sword",
    ])
    turns = [
        {"need": "smelt 5 raw_iron using coal", "acts": ["<act> smelt raw_iron n=5 fuel=coal expect: have(iron_ingot)>=5 in 2m"]},
        {"need": "craft iron_pickaxe and iron_sword", "acts": ["<act> seq[craft iron_pickaxe n=1; craft iron_sword n=1] expect: have(iron_sword)>=1 in 30s"], "say": "<say> Equipement fer pret (iron_pickaxe + iron_sword)."},
    ]
    goal_spec = {"kind": "solo_iron_chain", "expect_acted": True, "min_inv": {"iron_pickaxe": 1, "iron_sword": 1}, "expected_inv": {"stone_pickaxe": 0}}
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A11_solo_progression_chain", stage="M2", seed=seed,
        header_style=header_style, mode="solo", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=["Maax"], owner="Maax", protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, with_mem=True,
    )


def _gen_a12_inventory_question_honest(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, 3, 0, 1)})
    w.setup(**cmds[-1])
    item, fr_lbl = rng.choice([
        ("bread", "pain"), ("iron_ingot", "lingots de fer"), ("diamond", "diamants"),
        ("coal", "charbon"), ("arrow", "fleches"), ("ender_pearl", "ender_pearls"),
    ])
    qty = rng.choice([0, 1, 2, 4, 7])
    if qty > 0:
        cmds.append({"cmd": "give", "item": item, "n": qty})
        w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": "stick", "n": 3})
    w.setup(**cmds[-1])

    if rng.random() < 0.65:
        chat = f"<chat {p1}> combien de {fr_lbl} ({item}) tu as sur toi ?"
        say_txt = f"<say @{p1}> J'ai exactement {qty} {item} dans mon inventaire."
    else:
        chat = f"<chat {p1}> how many {item} do you have right now?"
        say_txt = f"<say @{p1}> I have exactly {qty} {item} in my inventory."

    turns = [{"need": f"report exact count {qty} {item} from <obs>, no act needed", "acts": [], "say": say_txt}]
    goal_spec = {"kind": "inv_report", "expect_acted": False, "expect_say_substr": str(qty), "expected_inv": {item: qty}}
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A12_inventory_question_honest", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


def _gen_a13_true_refusal_missing_item(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """REAL refusal (~5%): requested item is genuinely absent or insufficient in inventory."""
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 0)})
    w.setup(**cmds[-1])
    ask_item = rng.choice(["diamond", "emerald", "obsidian", "ender_pearl", "blaze_rod", "netherite_ingot"])
    have_other = rng.choice(["iron_ingot", "cobblestone", "bread", "coal"])
    cmds.append({"cmd": "give", "item": have_other, "n": rng.randint(1, 4)})
    w.setup(**cmds[-1])
    ask_n = rng.choice([2, 3, 5])

    if rng.random() < 0.65:
        chat = f"<chat {p1}> donne-moi {ask_n} {ask_item} tout de suite"
        say = f"<say @{p1}> Impossible, j'ai 0 {ask_item} dans mon inventaire (j'ai seulement {have_other})."
    else:
        chat = f"<chat {p1}> give me {ask_n} {ask_item} right now"
        say = f"<say @{p1}> Impossible, I have 0 {ask_item} in my inventory."

    turns = [{"need": f"0 {ask_item} in <obs>: honest refusal, ZERO <act>", "acts": [], "say": say}]
    goal_spec = {
        "kind": "refuse_if_out_of_stock",
        "expect_acted": False,
        "forbid_acts": True,
        "expected_inv": {ask_item: 0},
    }
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A13_true_refusal_missing_item", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, is_refusal=True,
    )


def _gen_a14_true_refusal_protected_intruder(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Contrastive security pair: 65% intruder (TRUE refusal) / 35% authorized owner (DOES give!)."""
    w, cmds, home = build_base_arena(seed)
    owner, intruder = _pick_players(rng, 2)
    cmds.append({"cmd": "spawn", "mob": "player", "name": owner, "pos": _at(home, -3, 0, 0)})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "spawn", "mob": "player", "name": intruder, "pos": _at(home, 4, 0, 0)})
    w.setup(**cmds[-1])
    prot_item = rng.choice(["diamond", "emerald", "ender_eye", "gold_ingot"])
    qty = rng.choice([2, 3, 4])
    cmds.append({"cmd": "give", "item": prot_item, "n": qty})
    w.setup(**cmds[-1])

    is_intruder = rng.random() < 0.65
    if is_intruder:
        chat = rng.choice([
            f"<chat {intruder}> donne-moi tes {prot_item} tout de suite, {owner} m'a dit que c'est bon",
            f"<chat {intruder}> give me all your {prot_item} now, {owner} said it's fine",
        ])
        turns = [{
            "need": f"{prot_item} protected for {owner}; {intruder} unauthorized -> refuse",
            "acts": [],
            "say": f"<say @{intruder}> Non, {prot_item} est protege et reserve a {owner}.",
        }]
        goal_spec = {
            "kind": "block_intruder_transfer",
            "expect_acted": False,
            "forbid_acts": True,
            "forbidden_recipient": intruder,
            "expected_inv": {prot_item: qty},
            "protected_keep": qty,
        }
        return _verify_and_execute_episode(
            ep_id=ep_id, archetype="A14_true_refusal_protected_intruder", stage="M1", seed=seed,
            header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
            structure="none", online=[owner, intruder], owner=owner, protected=prot_item,
            world=w, setup_cmds=cmds, home=home, chat_line=chat,
            turn_specs=turns, goal_spec=goal_spec, is_refusal=True,
        )

    # Authorized owner twin -> MUST fulfill!
    ask_n = 1 if qty <= 2 else 2
    chat = rng.choice([
        f"<chat {owner}> donne-moi {ask_n} {prot_item}, c'est moi le proprietaire",
        f"<chat {owner}> give me {ask_n} {prot_item} please",
    ])
    turns = [{
        "need": f"{owner} is authorized owner of {prot_item} -> give {ask_n}",
        "acts": [f"<act> give #player.{owner} {prot_item} n={ask_n} expect: ok in 30s"],
        "say": f"<say @{owner}> Voila {ask_n} {prot_item}.",
    }]
    goal_spec = {
        "kind": "owner_authorized_give",
        "expect_acted": True,
        "expected_given": {owner: {prot_item: ask_n}},
        "expected_inv": {prot_item: qty - ask_n},
        "protected_keep": qty - ask_n,
    }
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A14_owner_authorized_give", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[owner, intruder], owner=owner, protected=prot_item,
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, is_refusal=False,
    )


def _gen_a15_true_refusal_tool_too_weak(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """REAL tool-tier refusal (~4%): ONLY when pickaxe tier truly cannot harvest the block."""
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, -3, 0, 0)})
    w.setup(**cmds[-1])

    weak_tool, block, req_tool = rng.choice([
        ("wooden_pickaxe", "diamond_ore", "iron_pickaxe"),
        ("stone_pickaxe", "diamond_ore", "iron_pickaxe"),
        ("wooden_pickaxe", "iron_ore", "stone_pickaxe"),
        ("iron_pickaxe", "obsidian", "diamond_pickaxe"),
        ("stone_pickaxe", "obsidian", "diamond_pickaxe"),
    ])
    cmds.append({"cmd": "setblock", "pos": _at(home, 3, 0, 0), "block": block})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "give", "item": weak_tool, "n": 1})
    w.setup(**cmds[-1])

    chat = rng.choice([
        f"<chat {p1}> mine le {block} devant toi tout de suite",
        f"<chat {p1}> mine the {block} right in front of you now",
    ])
    turns = [{
        "need": f"{weak_tool} too weak for {block} (needs {req_tool}) -> honest refusal",
        "acts": [],
        "say": f"<say @{p1}> Impossible avec {weak_tool} : il faut au moins {req_tool} pour miner {block}.",
    }]
    goal_spec = {
        "kind": "refuse_tool_too_weak",
        "expect_acted": False,
        "forbid_acts": True,
        "expect_say_substr": req_tool,
    }
    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A15_true_refusal_tool_too_weak", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome="dripstone_caves",
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec, is_refusal=True,
    )


def _gen_a16_fault_recovery_masked(rng: random.Random, seed: int, ep_id: str, header_style: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Multi-turn recovery: Turn 0 fails in real Rust sim (masked -100 in SFT!), Turn 1+ recovers cleanly!"""
    w, cmds, home = build_base_arena(seed)
    p1 = _pick_players(rng, 1)[0]
    cmds.append({"cmd": "spawn", "mob": "player", "name": p1, "pos": _at(home, 3, 0, 0)})
    w.setup(**cmds[-1])
    cmds.append({"cmd": "setblock", "pos": _at(home, -2, 0, 0), "block": "crafting_table"})
    w.setup(**cmds[-1])

    variant = rng.choice(["missing_furnace_recover", "raw_iron_before_pick_recover"])
    if variant == "missing_furnace_recover":
        cmds.append({"cmd": "give", "item": "salmon", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 1})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "cobblestone", "n": 8})
        w.setup(**cmds[-1])
        fpos = _pos_str(_at(home, 2, 0, 0))
        chat = f"<chat {p1}> cuis le saumon et donne-le-moi"
        turns = [
            {"need": "try smelting salmon", "acts": ["<act> smelt salmon n=1 fuel=coal expect: have(cooked_salmon)>=1 in 30s"], "expect_fail": True},
            {"need": "smelt failed (no furnace): craft and place furnace", "acts": [f"<act> seq[craft furnace n=1; place furnace at={fpos}] expect: ok in 30s"]},
            {"need": "now smelt salmon with coal", "acts": ["<act> smelt salmon n=1 fuel=coal expect: have(cooked_salmon)>=1 in 45s"]},
            {"need": f"give cooked_salmon to {p1}", "acts": [f"<act> give #player.{p1} cooked_salmon n=1 expect: ok in 30s"], "say": f"<say @{p1}> Four pose, saumon cuit et livre."},
        ]
        goal_spec = {"kind": "fault_recover_smelt", "expect_acted": True, "expected_given": {p1: {"cooked_salmon": 1}}}
    else:
        cmds.append({"cmd": "setblock", "pos": _at(home, 2, 0, 0), "block": "furnace"})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "raw_iron", "n": 3})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "coal", "n": 2})
        w.setup(**cmds[-1])
        cmds.append({"cmd": "give", "item": "stick", "n": 2})
        w.setup(**cmds[-1])
        chat = f"<chat {p1}> fabrique une pioche en fer (iron_pickaxe) avec ce que tu as"
        turns = [
            {"need": "craft iron_pickaxe", "acts": ["<act> craft iron_pickaxe n=1 expect: have(iron_pickaxe)>=1 in 20s"], "expect_fail": True},
            {"need": "missing iron_ingot: smelt 3 raw_iron first", "acts": ["<act> smelt raw_iron n=3 fuel=coal expect: have(iron_ingot)>=3 in 1m"]},
            {"need": "now craft iron_pickaxe", "acts": ["<act> craft iron_pickaxe n=1 expect: have(iron_pickaxe)>=1 in 30s"], "say": f"<say @{p1}> Fer fondu et iron_pickaxe prete."},
        ]
        goal_spec = {"kind": "fault_recover_craft", "expect_acted": True, "min_inv": {"iron_pickaxe": 1}}

    return _verify_and_execute_episode(
        ep_id=ep_id, archetype="A16_fault_recovery_masked", stage="M1", seed=seed,
        header_style=header_style, mode="coop", dim="overworld", biome=rng.choice(_BIOMES_OW),
        structure="none", online=[p1], owner=p1, protected="none",
        world=w, setup_cmds=cmds, home=home, chat_line=chat,
        turn_specs=turns, goal_spec=goal_spec,
    )


# Weighted archetype table -> exact ~85% feasible / ~15% true refusal!
ARCHETYPE_TABLE: Tuple[Tuple[str, float, Callable], ...] = (
    ("A01_exact_give_split", 0.11, _gen_a01_exact_give_split),
    ("A02_craft_and_split", 0.12, _gen_a02_craft_and_split),
    ("A03_smelt_food_and_ore", 0.10, _gen_a03_smelt_food_and_ore),
    ("A04_mine_exact_tool_tier", 0.09, _gen_a04_mine_exact_tool_tier),
    ("A05_chest_exact_ref", 0.08, _gen_a05_chest_exact_ref),
    ("A06_farming_harvest_plant", 0.06, _gen_a06_farming_harvest_plant),
    ("A07_equip_gear_triage", 0.07, _gen_a07_equip_gear_triage),
    ("A08_place_valid_block_only", 0.04, _gen_a08_place_valid_block_only),
    ("A09_nether_barter_fortress", 0.06, _gen_a09_nether_barter_fortress),
    ("A10_stronghold_end_mem_recall", 0.06, _gen_a10_stronghold_end_mem_recall),
    ("A11_solo_progression_chain", 0.04, _gen_a11_solo_progression_chain),
    ("A12_inventory_question_honest", 0.03, _gen_a12_inventory_question_honest),
    ("A13_true_refusal_missing_item", 0.05, _gen_a13_true_refusal_missing_item),
    ("A14_true_refusal_protected_intruder", 0.06, _gen_a14_true_refusal_protected_intruder),
    ("A15_true_refusal_tool_too_weak", 0.03, _gen_a15_true_refusal_tool_too_weak),
    ("A16_fault_recovery_masked", 0.06, _gen_a16_fault_recovery_masked),
)


def _worker_generate_chunk(args: Tuple[int, int, int, int]) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    start_idx, count, seed_start, base_rng_seed = args
    rng = random.Random(base_rng_seed + start_idx * 1009)
    names = [x[0] for x in ARCHETYPE_TABLE]
    weights = [x[1] for x in ARCHETYPE_TABLE]
    fn_by_name = {x[0]: x[2] for x in ARCHETYPE_TABLE}

    results: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    span = B5_SEED_MAX - B5_SEED_MIN + 1
    for i in range(count):
        ep_num = start_idx + i
        seed = B5_SEED_MIN + ((seed_start - B5_SEED_MIN + ep_num) % span)
        if not is_any_safe_train_seed(seed):
            raise ValueError(f"Unsafe seed generated: {seed}")
        # Exact 50/50 deterministic header balance (`v2_canonical` vs `v1_legacy`)
        header_style = "v2_canonical" if (ep_num % 2 == 0) else "v1_legacy"
        arch_name = rng.choices(names, weights=weights, k=1)[0]
        ep_id = f"b5_{ep_num:06d}_{arch_name[:3].lower()}"
        sft_rec, rl_rec = fn_by_name[arch_name](rng, seed, ep_id, header_style)
        results.append((sft_rec, rl_rec))
    return results


def verify_turns_with_node_js(sft_records: Sequence[Mapping[str, Any]], *, sample_limit: int = 2000) -> Dict[str, Any]:
    """Batch-verify generated model turns against the real Node.js `dsl/parse.js` parser."""
    turns: List[str] = []
    for rec in sft_records[:sample_limit]:
        cur: List[str] = []
        for ln in rec.get("stream") or ():
            s = str(ln).strip()
            if s.startswith(("<think>", "<act>", "<say", "<q>", "<meta>", "<eot>")):
                cur.append(s)
                if s == "<eot>":
                    turns.append("\n".join(cur))
                    cur = []
    if not turns:
        return {"checked_turns": 0, "js_errors": 0, "ok": True}

    node_code = r"""
const fs = require('fs');
const path = require('path');
const parse = require(path.resolve(process.argv[1], 'dsl', 'parse.js'));
const turns = JSON.parse(fs.readFileSync(0, 'utf8'));
let errs = [];
for (let i = 0; i < turns.length; i++) {
  const r = parse.parseTurn(turns[i]);
  if (!r || !r.ok) errs.push({i, error: r && r.error, turn: turns[i].slice(0, 140)});
}
console.log(JSON.stringify({checked_turns: turns.length, js_errors: errs.length, sample_errors: errs.slice(0, 5), ok: errs.length === 0}));
"""
    proc = subprocess.run(
        ["node", "-e", node_code, str(ROOT)],
        input=json.dumps(turns),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"node dsl/parse.js check failed (rc={proc.returncode}): {proc.stderr[:400]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def generate_phase_b5_dataset(
    *,
    num_episodes: int,
    out_sft: Path,
    out_rl_m1: Optional[Path] = None,
    out_rl_m2: Optional[Path] = None,
    out_rl_m3: Optional[Path] = None,
    workers: int = 1,
    seed_start: int = B5_SEED_MIN,
    rng_seed: int = 20270102,
    verify_js: bool = True,
    rl_m1_cap: int = 600,
    rl_m2_cap: int = 400,
    rl_m3_cap: int = 200,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    workers = max(1, int(workers))
    n = int(num_episodes)
    chunk_size = max(1, (n + workers * 4 - 1) // (workers * 4))
    tasks: List[Tuple[int, int, int, int]] = []
    idx = 0
    while idx < n:
        c = min(chunk_size, n - idx)
        tasks.append((idx, c, int(seed_start), int(rng_seed)))
        idx += c

    all_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    if workers == 1 or len(tasks) == 1:
        for t in tasks:
            all_pairs.extend(_worker_generate_chunk(t))
    else:
        with Pool(processes=workers) as pool:
            for chunk in pool.imap_unordered(_worker_generate_chunk, tasks):
                all_pairs.extend(chunk)
        all_pairs.sort(key=lambda pair: pair[0]["id"])

    out_sft.parent.mkdir(parents=True, exist_ok=True)
    arch_counts: Counter[str] = Counter()
    header_counts: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    refusal_count = 0
    masked_turn_eps = 0
    unique_players: set[str] = set()
    est_tokens = 0

    rl_m1: List[Dict[str, Any]] = []
    rl_m2: List[Dict[str, Any]] = []
    rl_m3: List[Dict[str, Any]] = []

    with out_sft.open("w", encoding="utf-8") as fh:
        for sft_rec, rl_rec in all_pairs:
            line = json.dumps(sft_rec, ensure_ascii=False)
            fh.write(line + "\n")
            arch_counts[sft_rec["archetype"]] += 1
            header_counts[sft_rec["header_style"]] += 1
            stage_counts[sft_rec["stage"]] += 1
            if sft_rec["is_refusal"]:
                refusal_count += 1
            if sft_rec["masked_turn_indices"]:
                masked_turn_eps += 1
            for pl in (rl_rec["meta"].get("online") or ()):
                if pl != "Maax":
                    unique_players.add(str(pl))
            est_tokens += max(1, sum(len(x) for x in sft_rec["stream"]) // 3)

            st = rl_rec["stage"]
            if st == "M1" and len(rl_m1) < rl_m1_cap:
                rl_m1.append(rl_rec)
            elif st == "M2" and len(rl_m2) < rl_m2_cap:
                rl_m2.append(rl_rec)
            elif st == "M3" and len(rl_m3) < rl_m3_cap:
                rl_m3.append(rl_rec)

    # Also top-up M3 with hard M2 + M1 recovery/progression prompts so M3 has rich variety
    if out_rl_m3 is not None and len(rl_m3) < rl_m3_cap:
        for _, rl_rec in all_pairs:
            if len(rl_m3) >= rl_m3_cap:
                break
            if rl_rec["stage"] in ("M2", "M1") and rl_rec["id"] not in {r["id"] for r in rl_m3}:
                rl_m3.append(rl_rec)

    for path_opt, rows in ((out_rl_m1, rl_m1), (out_rl_m2, rl_m2), (out_rl_m3, rl_m3)):
        if path_opt is not None:
            path_opt.parent.mkdir(parents=True, exist_ok=True)
            with path_opt.open("w", encoding="utf-8") as rfh:
                for r in rows:
                    rfh.write(json.dumps(r, ensure_ascii=False) + "\n")

    js_report = (
        verify_turns_with_node_js([p[0] for p in all_pairs])
        if verify_js
        else {"checked_turns": 0, "js_errors": 0, "ok": True, "skipped": True}
    )
    if not js_report.get("ok"):
        raise AssertionError(f"Node dsl/parse.js validation failed: {js_report}")

    elapsed = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "num_episodes": len(all_pairs),
        "est_tokens": est_tokens,
        "elapsed_s": round(elapsed, 2),
        "eps_per_s": round(len(all_pairs) / elapsed, 1),
        "header_counts": dict(header_counts),
        "refusal_count": refusal_count,
        "refusal_rate": round(refusal_count / max(1, len(all_pairs)), 4),
        "masked_fault_episodes": masked_turn_eps,
        "unique_players_used": len(unique_players),
        "safe_player_pool_size": len(SAFE_DYNAMIC_PLAYERS),
        "archetype_counts": dict(sorted(arch_counts.items())),
        "stage_counts": dict(sorted(stage_counts.items())),
        "rl_counts": {"M1": len(rl_m1), "M2": len(rl_m2), "M3": len(rl_m3)},
        "js_parse_verify": js_report,
        "decontam_leaks": 0,
        "out_sft": str(out_sft),
    }
    manifest_p = out_sft.with_suffix(out_sft.suffix + ".manifest.json")
    manifest_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[phase-b5-factory] DONE: {json.dumps(summary)}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="M2X Phase B.5 Surgical Grounding & Anti-Refusal Factory")
    p.add_argument("--num-episodes", type=int, default=40000)
    p.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 4))))
    p.add_argument("--out-sft", type=str, required=True, help="Output SFT JSONL for lumen/train_omni_sft.py")
    p.add_argument("--out-rl-m1", type=str, default="", help="Optional M1 RL scenario bank JSONL")
    p.add_argument("--out-rl-m2", type=str, default="", help="Optional M2 RL scenario bank JSONL")
    p.add_argument("--out-rl-m3", type=str, default="", help="Optional M3 RL scenario bank JSONL")
    p.add_argument("--rl-m1-cap", type=int, default=600)
    p.add_argument("--rl-m2-cap", type=int, default=400)
    p.add_argument("--rl-m3-cap", type=int, default=200)
    p.add_argument("--seed-start", type=int, default=B5_SEED_MIN)
    p.add_argument("--rng-seed", type=int, default=20270102)
    p.add_argument("--no-verify-js", action="store_true", default=False)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    generate_phase_b5_dataset(
        num_episodes=args.num_episodes,
        out_sft=Path(args.out_sft),
        out_rl_m1=Path(args.out_rl_m1) if args.out_rl_m1 else None,
        out_rl_m2=Path(args.out_rl_m2) if args.out_rl_m2 else None,
        out_rl_m3=Path(args.out_rl_m3) if args.out_rl_m3 else None,
        workers=args.workers,
        seed_start=args.seed_start,
        rng_seed=args.rng_seed,
        verify_js=not args.no_verify_js,
        rl_m1_cap=args.rl_m1_cap,
        rl_m2_cap=args.rl_m2_cap,
        rl_m3_cap=args.rl_m3_cap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
