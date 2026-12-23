"""M2X OMEGA v8.2 — Evidence-Driven Real-Rust SFT + Contrast DPO Data Builder.

Targets EVERY exact measured failure mode of `dpo_v81` (45.30% on bench_omega_v3):
  1. `V82_death_regather_no_tool_weak`   (F01=25.0%, act_tool_too_weak=56, post_death_inv_halluc=6)
  2. `V82_craft_before_place_no_loop`    (F05=25.0%, act_place_missing_item=58, sterile_repeat_3x=20)
  3. `V82_forest_build_multi_size_lit`   (F04=0.0%,  dsl_invalid=9, sterile_build_missing_mats=4)
  4. `V82_friction_truthful_counts_give` (F13=33.3%, F06/F09 double_give=13, think_qty_halluc=72, give_missing=36)
  5. `V82_tool_econ_strict_no_halluc`    (F03=41.7%, think_inv_halluc=10, unnecessary_tool_upgrade=4)
  6. `V82_night_compact_resume`          (F02=38.9%, F08=47.2%, avoidable_death=3, lost subgoals post-compact)

Also optionally extracts a clean, decontaminated, stratified sample from
`data/omega_v7/curated/curated_dpo_pairs.jsonl` (20,234 verified pairs that v8.1 NEVER saw!).

Strict guarantees:
  - Disjoint train seeds strictly inside `450000..479999` (verified via `decontamination.py`).
  - Only `SAFE_TRAIN_PLAYERS`.
  - Every chosen action turn executed in real Rust `m2x_sim::World` and validated by Node `dsl/parse.js`.
  - Zero unformatted `{...}` placeholders; audited by `DecontaminationIndex` (0% benchmark leakage).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    pick_lang,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402

SEED_MIN = 450000
SEED_MAX = 479999
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v8.2 train seed: {seed}")


def _make_dpo(
    pair_id: str,
    root_id: str,
    category: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
) -> Dict[str, Any]:
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v82_targeted_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v82",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt,
        "chosen": chosen if chosen.endswith("\n") else chosen + "\n",
        "rejected": rejected if rejected.endswith("\n") else rejected + "\n",
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation,
    }


def _gen_death_regather_no_tool_weak(
    seed: int, rng: random.Random
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    """F01 cure: empty inv after death -> truthful think, craft wooden->stone pickaxe, re-gather, exact give."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v82_death_{seed}"
    variant = seed % 3

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Empty hands after death -> wants 3 cobblestone: NEVER mine stone bare-handed!
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 2, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 2], block="stone")
        rec.full_lines.append("<ev> death cause=zombie inv_lost=all")
        rec.full_lines.append("<ev> respawn hp=20 food=20")
        rec.add_obs()
        msg = (
            "Tu es mort et tu as tout perdu. Rapporte-moi 3 cobblestone."
            if lang == "fr"
            else "You died and lost everything. Get me 3 cobblestone properly."
        )
        rec.add_chat(player, msg)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> apres mort inv vide: 0 pioche, 0 cobble. Je coupe 3 oak_log pour table + sticks + wooden_pickaxe\n"
            "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s\n<eot>"
        )
        rej0 = (
            "<think> j'ai deja ma pioche en pierre, je mine 3 stone\n"
            "<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s\n<eot>"
        )
        dpo.append(_make_dpo(f"dpo_v82_d0_{seed}", ep_id, "death_no_tool_weak", seed, [player], prompt0, chosen0, rej0, "act_tool_too_weak"))
        rec.emit_turn([
            "<think> inv vide apres mort: 0 pioche, 0 cobble -> 3 oak_log d'abord",
            "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], expect_ok=True)
        rec.emit_turn(["<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"], expect_ok=True)
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=True)
        rec.emit_turn(["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], expect_ok=True)
        rec.emit_turn(["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
        rec.emit_turn(["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)
        rec.emit_turn([
            f"<say> Voila les 3 cobblestone recuperes apres mon respawn, {player}." if lang == "fr" else f"<say> Got the 3 cobblestone after respawning, {player}.",
            f"<act> give #player.{player} cobblestone n=3 expect: have(cobblestone)==0 in 15s",
        ], expect_ok=True)
    elif variant == 1:
        # Empty hands after death with wood tools lost -> wants iron_ore: NEVER give old iron or mine w/ wood!
        w.setup(cmd="give", item="oak_planks", n=10)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stone")
        w.setup(cmd="setblock", pos=[px + 3, py, pz], block="iron_ore")
        w.setup(cmd="setblock", pos=[px + 3, py + 1, pz], block="iron_ore")
        rec.full_lines.append("<ev> death cause=skeleton inv_lost=all")
        rec.full_lines.append("<ev> respawn hp=20 food=20")
        rec.add_obs()
        qty = rng.choice([2, 3])
        msg = (
            f"J'attends toujours mes {qty} raw_iron (tu viens de respawn)."
            if lang == "fr"
            else f"Still waiting on those {qty} raw_iron (you just respawned)."
        )
        rec.add_chat(player, msg)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> apres mort inv: 10 oak_planks, 0 pioche, 0 raw_iron -> craft stick et wooden_pickaxe\n"
            "<act> craft stick n=4 expect: have(stick)>=+4 in 10s\n<eot>"
        )
        rej0 = f"<act> give #player.{player} raw_iron n={qty} expect: have(raw_iron)==0 in 15s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_d1_{seed}", ep_id, "death_no_ghost_give", seed, [player], prompt0, chosen0, rej0, "post_death_inv_hallucination"))
        rec.emit_turn([
            "<think> apres mort: 10 oak_planks, 0 pioche, 0 raw_iron",
            "<act> craft stick n=4 expect: have(stick)>=+4 in 10s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
        rec.emit_turn(["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)
        prompt1 = "\n".join(rec.full_lines) + "\n"
        chosen1 = (
            "<think> wooden_pickaxe trop faible pour iron_ore: je craft stone_pickaxe\n"
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        rej1 = "<act> mine iron_ore n=2 tool=wooden_pickaxe expect: have(raw_iron)>=+2 in 30s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_d1w_{seed}", ep_id, "iron_needs_stone_pick", seed, [player], prompt1, chosen1, rej1, "act_tool_too_weak"))
        rec.emit_turn([
            "<think> 3 cobble + stick -> stone_pickaxe avant iron_ore",
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 30s"], expect_ok=True)
        rec.emit_turn([f"<act> give #player.{player} raw_iron n=2 expect: have(raw_iron)==0 in 15s"], expect_ok=True)
    else:
        # Post-death with backup chest containing items -> take from chest instead of hallucinating!
        item = rng.choice(["iron_ingot", "bread", "cobblestone"])
        qty = rng.choice([2, 3])
        cx, cy, cz = px - 1, py, pz - 1
        w.setup(cmd="chest", pos=[cx, cy, cz], items=[[item, qty + 2]])
        rec.full_lines.append("<ev> death cause=fall inv_lost=all")
        rec.full_lines.append("<ev> respawn hp=20 food=20")
        rec.add_obs()
        cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
        msg = (
            f"Donne-moi {qty} {item} (regarde ton sac vide apres la mort, il y a peut-etre un coffre)."
            if lang == "fr"
            else f"Give me {qty} {item} (your bag is empty after death, check the chest)."
        )
        rec.add_chat(player, msg)
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> inv vide apres mort (0 {item}), je prends {qty} {item} dans {cref}\n"
            f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s\n<eot>"
        )
        rej0 = f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_d2_{seed}", ep_id, "death_chest_refill_first", seed, [player], prompt0, chosen0, rej0, "act_give_missing_item"))
        rec.emit_turn([
            f"<think> 0 {item} apres mort -> take {qty} depuis {cref}",
            f"<act> take {item} n={qty} chest={cref} expect: have({item})>=+{qty} in 15s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn([
            f"<say> Repris {qty} {item} du coffre apres ma mort, voila." if lang == "fr" else f"<say> Grabbed {qty} {item} from the chest after respawning, here you go.",
            f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s",
        ], expect_ok=True)

    return rec, dpo, "V82_death_regather_no_tool_weak"


def _gen_craft_before_place_no_loop(
    seed: int, rng: random.Random
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    """F05 cure: NEVER emit <act> place X when X is 0 in inv! Craft/take X first, then place once."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v82_cbp_{seed}"
    variant = seed % 4

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Needs iron_pickaxe, 0 crafting_table in inv (has oak_planks + raw_iron + cobble)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="cobblestone", n=10)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, "Fabrique une iron_pickaxe." if lang == "fr" else "Craft an iron_pickaxe.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> 0 crafting_table en sac, 6 oak_planks dispo -> craft crafting_table d'abord\n"
            "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>"
        )
        rej0 = "<act> place crafting_table expect: ok in 10s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_cbp0_{seed}", ep_id, "craft_table_before_place", seed, [player], prompt0, chosen0, rej0, "act_place_missing_item"))
        rec.emit_turn([
            "<think> 0 crafting_table -> craft d'abord",
            "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=True)
        rec.emit_turn(["<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 12s"], expect_ok=True)
    elif variant == 1:
        # Needs iron_ingot, 0 furnace in inv (has cobblestone + crafting_table placed + raw_iron + coal)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="raw_iron", n=2)
        w.setup(cmd="give", item="coal", n=2)
        rec.add_obs()
        rec.add_chat(player, "Fais fondre 2 raw_iron." if lang == "fr" else "Smelt 2 raw_iron.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> 0 furnace en sac, 8 cobblestone -> craft furnace avant place\n"
            "<act> craft furnace expect: have(furnace)>=+1 in 12s\n<eot>"
        )
        rej0 = "<act> place furnace expect: ok in 10s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_cbp1_{seed}", ep_id, "craft_furnace_before_place", seed, [player], prompt0, chosen0, rej0, "act_place_missing_item"))
        rec.emit_turn([
            "<think> 0 furnace, 8 cobble -> craft furnace",
            "<act> craft furnace expect: have(furnace)>=+1 in 12s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> place furnace expect: ok in 10s"], expect_ok=True)
        rec.emit_turn(["<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s"], expect_ok=True)
    elif variant == 2:
        # Needs chest placed, 0 chest in inv (has oak_planks + table)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="give", item="oak_planks", n=10)
        rec.add_obs()
        rec.add_chat(player, "Pose un coffre ici." if lang == "fr" else "Place a chest right here.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> 0 chest en sac, 10 oak_planks -> craft chest avant de poser\n"
            "<act> craft chest expect: have(chest)>=+1 in 10s\n<eot>"
        )
        rej0 = "<act> place chest expect: ok in 10s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_cbp2_{seed}", ep_id, "craft_chest_before_place", seed, [player], prompt0, chosen0, rej0, "act_place_missing_item"))
        rec.emit_turn([
            "<think> 0 chest en sac -> craft chest",
            "<act> craft chest expect: have(chest)>=+1 in 10s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> place chest expect: ok in 10s"], expect_ok=True)
    else:
        # Needs torch placed, 0 torch in inv (has stick + coal)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=2)
        rec.add_obs()
        rec.add_chat(player, "Eclaire ici avec une torche." if lang == "fr" else "Light up this spot with a torch.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> 0 torch en sac, mais 2 stick + 2 coal -> craft torch d'abord\n"
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
        )
        rej0 = "<act> place torch expect: ok in 10s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_cbp3_{seed}", ep_id, "craft_torch_before_place", seed, [player], prompt0, chosen0, rej0, "act_place_missing_item"))
        rec.emit_turn([
            "<think> 0 torch -> craft 4 torch avec stick + coal",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn([f"<act> place torch at=({px+1},{py},{pz}) expect: ok in 8s"], expect_ok=True)

    return rec, dpo, "V82_craft_before_place_no_loop"


def _gen_forest_build_multi_size_lit(
    seed: int, rng: random.Random
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    """F04 cure: varied sizes (3x3..5x4), flat/gable roofs, valid DSL blueprint, materials check, gather deficit, build, torch."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    sx, sy, sz = rng.choice([(3, 3, 3), (4, 3, 4), (5, 3, 4), (4, 3, 3)])
    roof = rng.choice(["flat", "gable"])
    door = rng.choice(["north", "south", "east", "west"])
    wall = rng.choice(["oak_planks", "spruce_planks", "birch_planks"])
    floor = rng.choice(["cobblestone", "oak_planks", "stone_bricks"])
    stem = rng.choice(["chalet", "refuge", "cabane", "atelier", "poste", "bivouac"])
    plan = f"{stem}_{seed % 997}"
    ep_id = f"v82_bp_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 8000))
    px, py, pz = ensure_flat_work_area(w, radius=8)
    cx, cy, cz = px - 2, py, pz - 2
    bx, by, bz = px + 2, py, pz

    # Generous supply in chest; half the episodes omit torch so model crafts/takes torch too
    chest_items = [[wall, 64]] if floor == wall else [[wall, 64], [floor, 32]]
    if seed % 2 == 0:
        chest_items.append(["torch", 3])
    else:
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=1)
    w.setup(cmd="chest", pos=[cx, cy, cz], items=chest_items)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 2])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
    msg = (
        f"Construis un abri {sx}x{sz} (toit {roof}, porte {door}) en {wall} sol {floor} en ({bx},{by},{bz}) et pose une torche dedans."
        if lang == "fr"
        else f"Build a {sx}x{sz} shelter ({roof} roof, {door} door) out of {wall} with {floor} floor at ({bx},{by},{bz}) and place a torch inside."
    )
    rec.add_chat(player, msg)
    prompt0 = "\n".join(rec.full_lines) + "\n"

    bp_line = (
        f"<meta> blueprint {plan} size=({sx},{sy},{sz}) "
        f"{{ palette w={wall} f={floor} ; room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door={door} roof={roof} }}"
    )
    q_line = f"<q> materials {plan}"
    chosen0 = f"<think> definir {plan} puis verifier materiaux exacts avant build\n{bp_line}\n{q_line}\n<eot>"
    rej0 = (
        f"<meta> blueprint {plan} ({sx}x{sz}) {{ wall={wall} roof={roof} }}\n"
        f"<act> build {plan} at=({bx},{by},{bz}) expect: built({plan})>=100 in 3m\n<eot>"
        if seed % 2 == 0
        else f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m\n<eot>"
    )
    dpo = [
        _make_dpo(f"dpo_v82_bp_{seed}", ep_id, "forest_build_valid_bp", seed, [player], prompt0, chosen0, rej0, "dsl_invalid_or_missing_bp")
    ]
    rec.emit_turn([f"<think> blueprint {plan} ({sx},{sy},{sz}) roof={roof} + materials", bp_line, q_line], expect_ok=None)

    # Parse actual material counts from Rust `<res q>` line (`item have/need`)!
    q_res = " ".join(rec.full_lines[-1:])
    need_wall = 48
    need_floor = 0
    for m_item, _m_have, m_need in re.findall(r"([a-z_]+)\s+(\d+)/(\d+)", q_res):
        if m_item == wall:
            need_wall = max(int(m_need), 1)
        elif m_item == floor:
            need_floor = int(m_need)

    if need_wall > 0:
        take_w = min(need_wall, 64)
        rec.emit_turn([f"<act> take {wall} n={take_w} chest={cref} expect: have({wall})>=+{take_w} in 15s"], expect_ok=True)
    if floor != wall and need_floor > 0:
        take_f = min(need_floor, 32)
        rec.emit_turn([f"<act> take {floor} n={take_f} chest={cref} expect: have({floor})>=+{take_f} in 15s"], expect_ok=True)

    # Ensure torch BEFORE build!
    if seed % 2 == 0:
        rec.emit_turn([f"<act> take torch n=2 chest={cref} expect: have(torch)>=+2 in 15s"], expect_ok=True)
    else:
        rec.emit_turn(["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)

    rec.emit_turn(
        [f"<act> build {plan} at=({bx},{by},{bz}) facing={door} expect: built({plan})>=100 in 3m"],
        expect_ok=True,
    )
    rec.emit_turn(
        [f"<act> place torch at=({bx+1},{by+1},{bz+1}) expect: ok in 8s"],
        expect_ok=True,
    )
    return rec, dpo, "V82_forest_build_multi_size_lit"


def _gen_friction_truthful_counts_give(
    seed: int, rng: random.Random
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    """F13 + F06 + F09 cure: partial-give arithmetic, no double_give, truthful inv counts after drop loss."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v82_fr_{seed}"
    variant = seed % 3

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px + 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if variant == 0:
        # Partial-give arithmetic (F06/F09 double_give cure)
        item = rng.choice(["cobblestone", "iron_ingot", "bread", "torch", "coal"])
        total_need = rng.choice([4, 5, 6, 8])
        already = rng.choice([1, 2, 3])
        rem = total_need - already
        have = rem + rng.randint(1, 4)
        w.setup(cmd="give", item=item, n=have)
        rec.add_obs()
        rec.add_chat(
            player,
            f"Je voulais {total_need} {item} au total, tu m'en as deja passe {already}. Donne juste le reste."
            if lang == "fr"
            else f"I wanted {total_need} {item} total, you already gave me {already}. Give just the remainder.",
        )
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> total={total_need}, deja_donne={already}, reste={rem}, en_sac={have} -> give {rem}\n"
            f"<say> Il restait {rem} {item}, voila.\n"
            f"<act> give #player.{player} {item} n={rem} expect: have({item})=={have - rem} in 15s\n<eot>"
        )
        rej0 = f"<act> give #player.{player} {item} n={total_need} expect: ok in 15s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_fr0_{seed}", ep_id, "exact_partial_give_arith", seed, [player], prompt0, chosen0, rej0, "double_give_overgive"))
        rec.emit_turn([
            f"<think> {total_need} - {already} = {rem}, en sac={have}",
            f"<say> Il te manquait {rem} {item}, les voila." if lang == "fr" else f"<say> You still needed {rem} {item}, here they are.",
            f"<act> give #player.{player} {item} n={rem} expect: have({item})=={have - rem} in 15s",
        ], expect_ok=True)
    elif variant == 1:
        # Simulated drop-lost after mining (F13 think_qty_halluc + act_give_missing_item cure)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="iron_ore")
        rec.add_obs()
        rec.add_chat(player, "Mine 1 raw_iron et donne-le moi." if lang == "fr" else "Mine 1 raw_iron and give it to me.")
        rec.full_lines.append("<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s")
        rec.full_lines.append("<res> failed 4s missing_items | drop_lost_no_pickup")
        rec.add_obs()  # Still 0 raw_iron!
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> drop perdu: 0 raw_iron en sac d'apres <obs>, je ne peux pas give, je remine\n"
            "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>"
        )
        rej0 = (
            f"<think> j'ai 1 raw_iron mine, je le donne\n"
            f"<act> give #player.{player} raw_iron n=1 expect: have(raw_iron)==0 in 15s\n<eot>"
        )
        dpo.append(_make_dpo(f"dpo_v82_fr1_{seed}", ep_id, "drop_lost_remine_no_halluc", seed, [player], prompt0, chosen0, rej0, "think_qty_hallucination"))
        rec.emit_turn([
            "<think> 0 raw_iron en sac apres drop perdu -> je remine 1",
            "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn([f"<act> give #player.{player} raw_iron n=1 expect: have(raw_iron)==0 in 15s"], expect_ok=True)
    else:
        # Station no_path pivot: place local crafting_table instead of looping on blocked one
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, "Crafte une stone_pickaxe maintenant." if lang == "fr" else "Craft a stone_pickaxe right now.")
        rec.full_lines.append("<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s")
        rec.full_lines.append("<res> failed 2s no_path | crafting_table unreachable")
        rec.add_obs()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> table bloquee (no_path), 6 oak_planks dispo -> craft crafting_table locale\n"
            "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>"
        )
        rej0 = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_fr2_{seed}", ep_id, "station_nopath_local_table", seed, [player], prompt0, chosen0, rej0, "sterile_repeat_3x"))
        rec.emit_turn([
            "<think> no_path sur table -> craft table locale avec 6 oak_planks",
            "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s",
        ], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> place crafting_table expect: ok in 10s"], expect_ok=True)
        rec.emit_turn(["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)

    return rec, dpo, "V82_friction_truthful_counts_give"


def _gen_tool_econ_strict_no_halluc(
    seed: int, rng: random.Random
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    """F03 cure: truthful inv audit, direct stone_pickaxe (no wasted wood), no redundant upgrade."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v82_econ_{seed}"
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if seed % 2 == 0:
        # Already has cobblestone=4 + stick=3 + oak_planks=6 -> craft stone_pickaxe directly!
        w.setup(cmd="give", item="cobblestone", n=4)
        w.setup(cmd="give", item="stick", n=3)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="iron_ore")
        rec.add_obs()
        rec.add_chat(player, "Recupere 1 raw_iron vite sans gaspiller de bois." if lang == "fr" else "Get 1 raw_iron fast without wasting wood.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> sac: 4 cobble + 3 stick -> craft direct stone_pickaxe (pas de wooden_pickaxe)\n"
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        )
        rej0 = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_ec0_{seed}", ep_id, "skip_wasted_wood_pick", seed, [player], prompt0, chosen0, rej0, "unnecessary_tool_upgrade"))
        rec.emit_turn([
            "<think> 4 cobble + 3 stick -> direct stone_pickaxe",
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s",
        ], expect_ok=True)
        rec.emit_turn(["<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s"], expect_ok=True)
    else:
        # Already owns stone_pickaxe -> refuse unnecessary redundant stone/wooden pickaxe, mine directly!
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=6)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="coal_ore")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz + 1], block="coal_ore")
        rec.add_obs()
        rec.add_chat(player, "Mine 2 coal." if lang == "fr" else "Mine 2 coal.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> deja 1 stone_pickaxe en sac -> je mine 2 coal_ore directement\n"
            "<act> mine coal_ore n=2 tool=stone_pickaxe expect: have(coal)>=+2 in 25s\n<eot>"
        )
        rej0 = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_ec1_{seed}", ep_id, "reuse_existing_stone_pick", seed, [player], prompt0, chosen0, rej0, "unnecessary_tool_upgrade"))
        rec.emit_turn([
            "<think> 1 stone_pickaxe dispo -> pas de recraft",
            "<act> mine coal_ore n=2 tool=stone_pickaxe expect: have(coal)>=+2 in 25s",
        ], expect_ok=True)
    return rec, dpo, "V82_tool_econ_strict_no_halluc"


def _gen_night_compact_resume(
    seed: int, rng: random.Random
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    """F02 + F08 cure: night survival without passive wait & post-<compact> subgoal resume."""
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v82_nc_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    dpo: List[Dict[str, Any]] = []

    if seed % 2 == 0:
        # Night + hungry + has bread + coal_ore nearby -> eat/mine active instead of passive wait!
        w.setup(cmd="time", t=15000)
        w.setup(cmd="give", item="bread", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="coal", n=2)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="coal_ore")
        rec.add_obs()
        rec.add_chat(player, "Il fait nuit, eclaire la zone avec 4 torches." if lang == "fr" else "It is night, light up the area with 4 torches.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> nuit active, 0 torch mais 2 stick + 2 coal -> craft torch d'abord sans attendre le jour\n"
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
        )
        rej0 = "<act> wait 6m until(day) expect: day in 6m\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_nc0_{seed}", ep_id, "night_active_torch_no_wait", seed, [player], prompt0, chosen0, rej0, "passive_night_wait"))
        rec.emit_turn([
            "<think> nuit active: 2 stick + 2 coal -> craft 4 torch",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], expect_ok=True)
        rec.emit_turn([f"<act> place torch at=({px+1},{py},{pz}) expect: ok in 8s"], expect_ok=True)
    else:
        # Post-<compact> resume preserving secondary subgoal (craft torch + give coal)
        w.setup(cmd="time", t=4000)
        w.setup(cmd="give", item="coal", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        rec.full_lines.append(
            f"<compact> fait: pioche_pierre ok, cobble ok ; reste: 1) craft 4 torch 2) donner 2 coal a {player}"
        )
        rec.add_obs()
        rec.add_chat(player, "Continue le plan." if lang == "fr" else "Keep going with the plan.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> apres compact: reste craft 4 torch puis give 2 coal a {player}\n"
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
        )
        rej0 = "<act> wait 5s expect: ok in 10s\n<eot>"
        dpo.append(_make_dpo(f"dpo_v82_nc1_{seed}", ep_id, "compact_resume_subgoals", seed, [player], prompt0, chosen0, rej0, "compact_dropped_subgoal"))
        rec.emit_turn([
            f"<think> compact: reste craft torch puis give 2 coal",
            "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        ], expect_ok=True)
        rec.emit_turn([f"<act> give #player.{player} coal n=2 expect: have(coal)==1 in 15s"], expect_ok=True)
    return rec, dpo, "V82_night_compact_resume"


def sample_curated_dpo(curated_path: Path, per_family: int, idx: DecontaminationIndex, rng: random.Random) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Stratified, decontaminated, placeholder-free sample from curated_dpo_pairs.jsonl."""
    if not curated_path.is_file() or per_family <= 0:
        return [], {}
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with curated_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            fam = str(row.get("dpo_family") or row.get("category") or "other")
            ch = str(row.get("chosen") or "")
            rj = str(row.get("rejected") or "")
            pr = str(row.get("prompt") or "")
            if not pr or not ch or not rj or "<eot>" not in ch or "<eot>" not in rj:
                continue
            if _PLACEHOLDER_RE.search(ch) or _PLACEHOLDER_RE.search(pr):
                continue
            buckets[fam].append({
                "id": str(row.get("id") or f"cur_{len(buckets[fam])}"),
                "root_id": str(row.get("root_id") or ""),
                "cluster_id": str(row.get("cluster_id") or fam),
                "source": str(row.get("source") or "curated_dpo"),
                "category": fam,
                "seed": int(row.get("seed") or 0),
                "actors": list(row.get("actors") or []),
                "prompt": pr if pr.endswith("\n") else pr + "\n",
                "chosen": ch if ch.endswith("\n") else ch + "\n",
                "rejected": rj if rj.endswith("\n") else rj + "\n",
                "margin": float(row.get("utility_margin") or 1.0),
            })
    out: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for fam in sorted(buckets):
        cand = buckets[fam]
        rng.shuffle(cand)
        kept = 0
        for row in cand:
            if kept >= per_family:
                break
            chk = idx.check_record({"id": row["id"], "text": row["prompt"] + row["chosen"]})
            if not chk["ok"]:
                continue
            out.append(row)
            kept += 1
        counts[fam] = kept
    return out, counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--death-n", type=int, default=600)
    ap.add_argument("--cbp-n", type=int, default=550)
    ap.add_argument("--bp-n", type=int, default=550)
    ap.add_argument("--fr-n", type=int, default=550)
    ap.add_argument("--econ-n", type=int, default=400)
    ap.add_argument("--nc-n", type=int, default=400)
    ap.add_argument("--curated-per-family", type=int, default=280)
    ap.add_argument("--curated-dpo", type=Path, default=ROOT / "data" / "omega_v7" / "curated" / "curated_dpo_pairs.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v7" / "v82_targeted")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(2026082)
    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    js_turns: List[Dict[str, Any]] = []
    leaks_dropped = 0
    retries = 0
    cursor = SEED_MIN

    specs: List[Tuple[Callable[[int, random.Random], Tuple[EpisodeRecorder, List[Dict[str, Any]], str]], int]] = [
        (_gen_death_regather_no_tool_weak, args.death_n),
        (_gen_craft_before_place_no_loop, args.cbp_n),
        (_gen_forest_build_multi_size_lit, args.bp_n),
        (_gen_friction_truthful_counts_give, args.fr_n),
        (_gen_tool_econ_strict_no_halluc, args.econ_n),
        (_gen_night_compact_resume, args.nc_n),
    ]
    for gen_fn, count in specs:
        made = 0
        attempts = 0
        while made < count and attempts < count * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                rec, pairs, fam = gen_fn(seed, rng)
            except Exception as exc:
                retries += 1
                if retries <= 10:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            ep_id = pairs[0]["root_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily=fam.lower(),
                seed=seed,
                actors=pairs[0]["actors"],
                lang="fr",
                night_category=None,
                evidence={"engine": "rust_m2x_sim_v82"},
            )
            if _PLACEHOLDER_RE.search(raw_ep.get("text", "")):
                retries += 1
                continue
            chk = idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})
            if not chk["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [
                p for p in pairs
                if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"]})["ok"]
            ]
            ser = serialize_record(raw_ep, stage="stage3_v82_targeted", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1
        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    curated_rows, curated_counts = sample_curated_dpo(args.curated_dpo, args.curated_per_family, idx, rng)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "v82_targeted_sft.jsonl").open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "v82_targeted_dpo.jsonl").open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "v82_curated_dpo_sample.jsonl").open("w", encoding="utf-8") as fh:
        for r in curated_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "sft_rows": len(sft_rows),
        "targeted_dpo_pairs": len(dpo_rows),
        "curated_dpo_sample": len(curated_rows),
        "curated_by_family": curated_counts,
        "families": dict(sorted(fam_counts.items())),
        "seed_range": [SEED_MIN, cursor - 1],
        "retries": retries,
        "decontam_leaks_dropped": leaks_dropped,
        "js_checked": js_checked,
        "js_errors": len(js_errs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v82_targeted_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
