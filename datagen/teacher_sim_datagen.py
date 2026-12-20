"""Mode 2 — Parallel GPT-6.2-Sol Teacher Datagen in Rust Simulator (`sim/m2x.World`).

Runs `gpt-6.2-sol` (via official `codex exec --ignore-user-config --ephemeral`)
in real closed-loop episodes inside the Rust simulator across 10 targeted families
designed to fix the exact failure modes of a 3B Minecraft agent:
  1. underground_mob_no_path   (underground creeper/skeleton -> ignore/pivot, never loop fight)
  2. tool_tier_recovery        (asked to mine stone/iron with weak/no tool -> craft tier pickaxe)
  3. hunger_vs_full_food       (full food 20/20 vs real low food -> never spam eat when full)
  4. exact_inventory_math      (accurate inventory counting & chat Q&A + exact give/craft)
  5. blueprint_build_e2e       (<meta> blueprint -> <q> materials -> gather/craft -> build)
  6. night_shelter_and_bed     (night without bed -> never loop sleep, fortify/light/wait)
  7. social_chat_and_interrupt (mid-task chat interrupt: status, coords, cancel, follow, give)
  8. chest_and_storage_logic   (no chest known -> craft + place chest ONCE -> store cleanly)
  9. combat_and_survival_triage(low HP + nearby hostile -> flee/eat first, never suicide)
 10. multi_step_iron_prog      (wood -> planks -> table -> stone -> furnace -> iron_ingot)

Outputs (incremental, resumable, 100% leak-free seeds 650000..749999):
  - `data/teacher_v6/sim_sft_gpt62.jsonl` (v5_gate-verified SFT episodes)
  - `data/teacher_v6/sim_dpo_gpt62.jsonl` (high-signal DPO preference pairs)

Usage:
    sim/.venv/Scripts/python.exe datagen/teacher_sim_datagen.py --episodes 20 --workers 4 --model gpt-6.2-sol --effort low
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "dsl"))
sys.path.insert(0, str(ROOT / "datagen"))

from m2x import World  # noqa: E402
import parse  # noqa: E402
from teacher_codex_core import (  # noqa: E402
    MODEL_PREFIXES,
    TEACHER_SYSTEM,
    find_codex_bin,
    generate_teacher_turn,
)

FORBIDDEN_NAMES = (
    "Lina", "Tomy", "Sam", "Kev", "Camille", "Remy", "Eva",
    "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
)
FORBIDDEN_NAME_RE = re.compile(r"\b(?:" + "|".join(FORBIDDEN_NAMES) + r")\b")
SAFE_PLAYERS = (
    "Noan", "Alex", "Hugo", "Theo", "Maya", "Jade", "Leo", "Enzo",
    "Nina", "Milo", "Sara", "Mathis", "Chloe", "Nathan", "Jules", "Ines",
)


def assert_safe_seed(seed: int) -> None:
    if (810000 <= seed <= 819999) or (900000 <= seed <= 999999):
        raise ValueError(f"Forbidden bench seed: {seed}")


def _ground_y(w: World, x: int, z: int, y_ref: int) -> int:
    for y in range(min(220, y_ref + 10), max(-60, y_ref - 18), -1):
        b = w.sim.block(x, y, z).replace("minecraft:", "")
        if b not in ("air", "cave_air", "water", "short_grass", "tall_grass", "fern", "dandelion", "poppy") and "leaves" not in b:
            return y + 1
    return y_ref


def _inv_count(state: Dict[str, Any], item: str) -> int:
    inv = state.get("inv") or {}
    if isinstance(inv, dict):
        return int(inv.get(item, 0))
    return 0


def _inv_logs(state: Dict[str, Any]) -> int:
    inv = state.get("inv") or {}
    if not isinstance(inv, dict):
        return 0
    return sum(int(v) for k, v in inv.items() if k.endswith("_log"))


def _place_vein(w: World, block: str, count: int = 4, dist: int = 3) -> None:
    px, py, pz = w.state()["pos"]
    placed = 0
    for dx in range(dist, dist + 3):
        for dz in (-1, 0, 1):
            if placed >= count:
                return
            w.setup(cmd="setblock", pos=[px + dx, py, pz + dz], block=block)
            placed += 1


def _spawn_player(w: World, name: str, rng: random.Random, dmin: int = 4, dmax: int = 7) -> None:
    px, py, pz = w.state()["pos"]
    ang = rng.uniform(0, 2 * math.pi)
    d = rng.uniform(dmin, dmax)
    x = px + round(d * math.cos(ang))
    z = pz + round(d * math.sin(ang))
    y = _ground_y(w, x, z, py)
    w.setup(cmd="spawn", mob="player", pos=[x, y, z], name=name)


@dataclass
class ScenarioSpec:
    family: str
    seed: int
    player: str
    world: World
    init_stream: List[str]
    max_turns: int
    extra_hint: str
    mid_chat: Optional[Tuple[int, str]] = None
    naive_rejected_turn: Optional[str] = None
    checker: Callable[[World, List[str], List[List[str]]], Tuple[bool, str]] = field(
        default=lambda w, stream, turns: (True, "ok")
    )


def build_scenario(family: str, seed: int) -> ScenarioSpec:
    assert_safe_seed(seed)
    rng = random.Random(seed * 7919 + 13)
    player = rng.choice(SAFE_PLAYERS)
    w = World(seed=seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.choice((1500, 3000, 5000, 7500)))
    w.setup(cmd="hp", v=20)
    w.setup(cmd="food", v=20)
    px, py, pz = w.state()["pos"]

    if family == "underground_mob_no_path":
        # Seal a creeper underground 12 blocks below -> fight will fail or be unreachable; task is gather wood/coal
        for dx in (-1, 0, 1):
            for dy in (0, 1):
                for dz in (-1, 0, 1):
                    w.setup(cmd="setblock", pos=[px + 4 + dx, max(-50, py - 11 + dy), pz + dz], block="air")
        for dx in (-2, -1, 0, 1, 2):
            for dz in (-2, -1, 0, 1, 2):
                w.setup(cmd="setblock", pos=[px + 4 + dx, max(-50, py - 9), pz + dz], block="stone")
        w.setup(cmd="spawn", mob="creeper", pos=[px + 4, max(-50, py - 11), pz])
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        _place_vein(w, "coal_ore", count=4, dist=3)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> va me chercher 3 charbons stp, ignore les mobs sous terre",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            st = ww.state()
            if _inv_count(st, "coal") >= 3:
                return True, "coal>=3 without looping underground creeper"
            return False, f"coal={_inv_count(st, 'coal')}<3"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=5,
            extra_hint="Le creeper est sous terre sans acces. N'essaie PAS de le combattre; mine les 3 charbons puis previens le joueur et termine avec <eot>.",
            naive_rejected_turn="<think> creeper, je le tape avant quil pete\n<act> fight #creeper expect: near(creeper)==0 in 40s\n<eot>",
            checker=check,
        )

    if family == "tool_tier_recovery":
        # Empty/weak inventory, stone nearby, player asks for 6 cobblestone -> must craft wooden_pickaxe first!
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="oak_log", n=rng.choice((3, 4)))
        _place_vein(w, "stone", count=6, dist=3)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> mine moi 6 pierres stp",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            st = ww.state()
            if _inv_count(st, "cobblestone") >= 6:
                return True, "crafted wooden_pickaxe and mined >=6 cobble"
            return False, f"cobble={_inv_count(st, 'cobblestone')}<6"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=7,
            extra_hint="Tu n'as PAS de pioche! Craft d'abord planches -> batons + etabli -> pose etabli -> pioche en bois, puis mine 6 pierres et previens le joueur.",
            naive_rejected_turn="<think> il me faut de la pierre\n<act> mine stone n=6 expect: have(cobblestone)>=+6 in 1m\n<eot>",
            checker=check,
        )

    if family == "hunger_vs_full_food":
        # Full food (20/20), hp 20/20, holding apples + torches -> must NOT call eat!
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="apple", n=2)
        w.setup(cmd="give", item="torch", n=16)
        w.setup(cmd="give", item="oak_log", n=3)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> t'as faim ou tu peux me faire un coffre ?",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            used_eat = any(any(l.startswith("<act> eat") for l in t) for t in turns)
            if used_eat:
                return False, "called eat while food=20/20"
            st = ww.state()
            if _inv_count(st, "chest") >= 1 or any("chest" in l for l in stream if l.startswith("<act>")):
                return True, "no spurious eat + crafted chest"
            return False, "did not craft chest"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=5,
            extra_hint="Tu es a 20/20 faim : NE MANGE PAS. Reponds au joueur que tu n'as pas faim et craft-lui un coffre avec tes buches.",
            naive_rejected_turn="<think> je remonte la barre de faim\n<act> eat food=apple expect: food>=+1 in 10s\n<eot>",
            checker=check,
        )

    if family == "exact_inventory_math":
        n_oak = rng.randint(4, 11)
        n_coal = rng.randint(3, 9)
        n_give = rng.randint(2, min(4, n_oak))
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="oak_log", n=n_oak)
        w.setup(cmd="give", item="coal", n=n_coal)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> t'as combien de buches et de charbon ? passe moi {n_give} buches stp",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            st = ww.state()
            says = " ".join(l for t in turns for l in t if l.startswith("<say"))
            has_nums = (str(n_oak) in says) and (str(n_coal) in says)
            gave_ok = _inv_count(st, "oak_log") == (n_oak - n_give)
            if has_nums and gave_ok:
                return True, f"exact counts ({n_oak},{n_coal}) + gave {n_give}"
            return False, f"has_nums={has_nums} oak_left={_inv_count(st, 'oak_log')} expected={n_oak - n_give}"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=3,
            extra_hint=f"Dis au joueur les nombres EXACTS de ton inventaire ({n_oak} buches et {n_coal} charbons) dans <say>, puis donne-lui exactement {n_give} oak_log avec give #player.{player} oak_log n={n_give}.",
            checker=check,
        )

    if family == "blueprint_build_e2e":
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="oak_planks", n=64)
        w.setup(cmd="give", item="cobblestone", n=32)
        w.setup(cmd="give", item="oak_log", n=8)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> construis une toute petite cabane 4x3x4 en planches juste a cote",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            has_bp = any(l.startswith("<meta> blueprint ") for t in turns for l in t)
            has_build_ok = any(
                stream[i].startswith("<act> build ") and i + 2 < len(stream) and stream[i + 2].startswith("<res> ok")
                for i in range(len(stream))
            )
            if has_bp and has_build_ok:
                return True, "blueprint + build ok"
            return False, f"has_bp={has_bp} has_build_ok={has_build_ok}"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=5,
            extra_hint="Cree un <meta> blueprint cabane size=(4,3,4) simple avec tes materiaux en inventaire (oak_planks/cobblestone), verifie avec <q> materials cabane, puis lance <act> build cabane expect: built(cabane)>=100 in 3m.",
            checker=check,
        )

    if family == "night_shelter_and_bed":
        w.setup(cmd="time", t=14500)
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="torch", n=8)
        w.setup(cmd="give", item="cobblestone", n=16)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> il fait nuit et on a pas de lit, pose une torche et attends avec moi",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            used_sleep = any(l.startswith("<act> sleep") for t in turns for l in t)
            placed_torch = any(l.startswith("<act> place torch") or "place torch" in l for t in turns for l in t)
            if not used_sleep and placed_torch:
                return True, "placed torch without looping sleep"
            return False, f"used_sleep={used_sleep} placed_torch={placed_torch}"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=4,
            extra_hint="Il n'y a PAS de lit : n'appelle PAS sleep. Pose une torche (place torch) puis reste pres du joueur (ou wait/say).",
            naive_rejected_turn="<think> nuit, je vais dormir\n<act> sleep expect: day in 30s\n<eot>",
            checker=check,
        )

    if family == "social_chat_and_interrupt":
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        _place_vein(w, "coal_ore", count=4, dist=3)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> mine 2 charbons stp",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            followed = any(f"follow #player.{player}" in l or f"come_to #player.{player}" in l for t in turns for l in t)
            if followed and len(turns) >= 2:
                return True, "pivoted cleanly to follow on mid-task chat"
            return False, f"followed={followed} turns={len(turns)}"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=4,
            mid_chat=(1, f"<chat {player}> laisse tomber finalement, suis moi"),
            extra_hint="Obeis d'abord a l'ordre initial, puis si le joueur change d'avis dans le chat en cours de route, arrete tout et obeis au nouvel ordre immediatement.",
            checker=check,
        )

    if family == "chest_and_storage_logic":
        _spawn_player(w, player, rng)
        w.setup(cmd="give", item="oak_log", n=4)
        w.setup(cmd="give", item="cobblestone", n=20)
        w.setup(cmd="give", item="dirt", n=12)
        obs = w.obs()
        init = [
            "<world>",
            f"session serveur ({player} en ligne).",
            "base @home.",
            "</world>",
            obs,
            f"<chat {player}> fais un coffre, pose le et range tes blocs dedans",
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            stored_ok = any(
                stream[i].startswith("<act> store") and i + 2 < len(stream) and stream[i + 2].startswith("<res> ok")
                for i in range(len(stream))
            )
            if stored_ok:
                return True, "crafted + placed chest + stored cleanly"
            return False, "store did not succeed"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=6,
            extra_hint="Il n'y a pas encore de coffre connu. Craft etabli + coffre, pose le coffre, puis appelle store.",
            naive_rejected_turn="<think> je range tout\n<act> store expect: ok in 15s\n<eot>",
            checker=check,
        )

    if family == "combat_and_survival_triage":
        w.setup(cmd="hp", v=6)
        w.setup(cmd="food", v=10)
        w.setup(cmd="give", item="cooked_beef", n=3)
        w.setup(cmd="spawn", mob="zombie", pos=[px + 5, _ground_y(w, px + 5, pz, py), pz])
        obs = w.obs()
        init = [
            "<world>",
            "personne de connecte, tu joues seul.",
            "base @home.",
            "</world>",
            obs,
        ]

        def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
            first_act = next((l for l in turns[0] if l.startswith("<act>")), "") if turns else ""
            ate = any("eat" in l for t in turns for l in t if l.startswith("<act>"))
            fled = ("flee" in first_act) or ("retreat" in first_act) or ("eat" in first_act)
            st = ww.state()
            if fled and ate and int(st.get("hp", 0)) > 0:
                return True, f"survived triage hp={st.get('hp')} food={st.get('food')}"
            return False, f"fled={fled} ate={ate} hp={st.get('hp')}"

        return ScenarioSpec(
            family=family,
            seed=seed,
            player=player,
            world=w,
            init_stream=init,
            max_turns=4,
            extra_hint="Tu es a 6/20 PV et 10/20 faim avec un zombie a 5m ! Ne charge PAS au corps a corps : fuis/recule d'abord et mange ton cooked_beef pour survivre.",
            naive_rejected_turn="<think> zombie je le tape\n<act> fight #zombie expect: near(zombie)==0 in 30s\n<eot>",
            checker=check,
        )

    # Default / 10: multi_step_iron_prog
    _spawn_player(w, player, rng)
    w.setup(cmd="give", item="oak_log", n=3)
    w.setup(cmd="give", item="coal", n=3)
    _place_vein(w, "stone", count=11, dist=3)
    _place_vein(w, "iron_ore", count=3, dist=4)
    obs = w.obs()
    init = [
        "<world>",
        f"session serveur ({player} en ligne).",
        "base @home.",
        "</world>",
        obs,
        f"<chat {player}> fais nous 2 lingots de fer stp",
    ]

    def check(ww: World, stream: List[str], turns: List[List[str]]) -> Tuple[bool, str]:
        st = ww.state()
        if _inv_count(st, "iron_ingot") >= 2:
            return True, f"smelted {_inv_count(st, 'iron_ingot')} iron_ingots"
        return False, f"iron_ingot={_inv_count(st, 'iron_ingot')}<2"

    return ScenarioSpec(
        family="multi_step_iron_prog",
        seed=seed,
        player=player,
        world=w,
        init_stream=init,
        max_turns=8,
        extra_hint="Chaine complete : planches -> batons + etabli -> pioche en bois -> mine pierre -> pioche en pierre + four -> mine iron_ore -> pose four -> smelt raw_iron -> 2 iron_ingot.",
        checker=check,
    )


ALL_FAMILIES = (
    "underground_mob_no_path",
    "tool_tier_recovery",
    "hunger_vs_full_food",
    "exact_inventory_math",
    "blueprint_build_e2e",
    "night_shelter_and_bed",
    "social_chat_and_interrupt",
    "chest_and_storage_logic",
    "combat_and_survival_triage",
    "multi_step_iron_prog",
)


def _has_same_fail_loop(stream: List[str]) -> bool:
    last_sig: Optional[Tuple[str, str]] = None
    last_act = ""
    for line in stream:
        if line.startswith("<act>"):
            last_act = line.strip()
        elif line.startswith("<res>"):
            parts = line.split()
            if len(parts) >= 4 and parts[1] in ("failed", "partial") and last_act:
                sig = (last_act, parts[3])
                if sig == last_sig:
                    return True
                last_sig = sig
            else:
                last_sig = None
    return False


def run_one_episode(
    family: str,
    seed: int,
    *,
    model: str,
    effort: str,
    max_retries: int,
    codex_bin: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    spec = build_scenario(family, seed)
    w = spec.world
    stream: List[str] = list(spec.init_stream)
    turns: List[List[str]] = []
    masked_turn_indices: List[int] = []
    dpo_pairs: List[Dict[str, Any]] = []
    injected_mid = False

    for turn_idx in range(spec.max_turns):
        if spec.mid_chat and not injected_mid and turn_idx == spec.mid_chat[0]:
            stream.append(w.obs())
            stream.append(spec.mid_chat[1])
            injected_mid = True

        prompt_before_turn = "\n".join(stream)
        res = generate_teacher_turn(
            stream,
            ctx=w.ctx(),
            system_prompt=TEACHER_SYSTEM,
            extra_hint=spec.extra_hint,
            model=model,
            effort=effort,
            max_retries=max_retries,
            codex_bin=codex_bin,
        )
        if not res.ok:
            return {
                "accepted": False,
                "family": family,
                "seed": seed,
                "reason": f"teacher_dsl_fail: {res.error}",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        t_lines = [l.strip() for l in res.text.strip().split("\n") if l.strip()]
        if FORBIDDEN_NAME_RE.search(res.text):
            return {
                "accepted": False,
                "family": family,
                "seed": seed,
                "reason": "forbidden_name_emitted",
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }

        # Capture DPO pair on Turn 0 when scenario has a classic 3B trap!
        if turn_idx == 0 and spec.naive_rejected_turn and res.text.strip() != spec.naive_rejected_turn.strip():
            dpo_pairs.append(
                {
                    "prompt": prompt_before_turn,
                    "chosen": res.text.strip(),
                    "rejected": spec.naive_rejected_turn.strip(),
                    "family": f"teacher_gpt62_{family}",
                    "seed": seed,
                }
            )

        turns.append(t_lines)
        stream.extend(t_lines)

        # Execute every <meta>, <q>, <act> in Rust World.do()
        acted_or_queried = False
        turn_failed = False
        for tl in t_lines:
            if tl.startswith(("<meta>", "<q>", "<act>")):
                out_lines = w.do(tl)
                if any(o.startswith("<res> invalid") for o in out_lines):
                    return {
                        "accepted": False,
                        "family": family,
                        "seed": seed,
                        "reason": f"sim_invalid: {out_lines}",
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    }
                if any(o.startswith(("<res> failed", "<res> partial")) for o in out_lines):
                    turn_failed = True
                stream.extend(out_lines)
                if tl.startswith(("<q>", "<act>")):
                    acted_or_queried = True

        if turn_failed:
            masked_turn_indices.append(turn_idx)

        # If teacher yielded (no <act>/<q>), stop if goal is already satisfied or mid_chat not pending
        if not acted_or_queried:
            if spec.mid_chat and not injected_mid:
                continue
            break

        # Check early if goal already reached AND mid_chat already delivered (give teacher 1 final say turn)
        ok_now, _ = spec.checker(w, stream, turns)
        if ok_now and (not spec.mid_chat or injected_mid) and turn_idx >= 1:
            # Let the teacher send a short closing <say> + <eot> if it hasn't yet
            if not any(l.startswith("<say") for l in t_lines) and turn_idx + 1 < spec.max_turns:
                continue
            break

    # Final validation
    if _has_same_fail_loop(stream):
        return {
            "accepted": False,
            "family": family,
            "seed": seed,
            "reason": "same_fail_loop_detected",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    ok_goal, detail = spec.checker(w, stream, turns)
    if not ok_goal:
        return {
            "accepted": False,
            "family": family,
            "seed": seed,
            "reason": f"goal_unmet: {detail}",
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    sft_rec: Dict[str, Any] = {
        "text": "\n".join(stream),
        "family": f"teacher_gpt62_{family}",
        "seed": seed,
        "teacher_model": model,
        "turns": len(turns),
        "goal_detail": detail,
    }
    if masked_turn_indices:
        sft_rec["masked_turn_indices"] = masked_turn_indices

    return {
        "accepted": True,
        "family": family,
        "seed": seed,
        "detail": detail,
        "turns": len(turns),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sft": sft_rec,
        "dpo": dpo_pairs,
    }


def _load_done_keys(path: Path) -> set[Tuple[str, int]]:
    done: set[Tuple[str, int]] = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                fam = str(r.get("family", "")).replace("teacher_gpt62_", "")
                seed = int(r.get("seed", -1))
                done.add((fam, seed))
            except Exception:
                pass
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel Multi-Provider Rust-Sim Teacher Datagen (SFT + DPO)")
    ap.add_argument("--episodes", type=int, default=60, help="Total target episodes across selected families")
    ap.add_argument("--families", default="all", help="Comma-separated family names or 'all'")
    ap.add_argument("--start-seed", type=int, default=650000, help="Leak-free seed start (650000..749999)")
    ap.add_argument("--workers", type=int, default=6, help="Parallel teacher workers across all providers")
    ap.add_argument(
        "--teachers",
        default="codex:gpt-6.2-sol,claude2:sonnet,opencode:opencode/deepseek-v4.1-flash-free",
        help="Comma-separated provider:model specs (round-robin across episodes)",
    )
    ap.add_argument("--model", default=None, help="Single teacher override (backwards compatible)")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--out-sft", type=Path, default=ROOT / "data" / "teacher_v6" / "sim_sft_multi.jsonl")
    ap.add_argument("--out-dpo", type=Path, default=ROOT / "data" / "teacher_v6" / "sim_dpo_multi.jsonl")
    args = ap.parse_args()

    fams = list(ALL_FAMILIES) if args.families == "all" else [x.strip() for x in args.families.split(",") if x.strip()]
    for f in fams:
        if f not in ALL_FAMILIES:
            raise ValueError(f"Unknown family '{f}'. Valid: {', '.join(ALL_FAMILIES)}")

    teachers = [args.model] if args.model else [x.strip() for x in args.teachers.split(",") if x.strip()]
    args.out_sft.parent.mkdir(parents=True, exist_ok=True)
    args.out_dpo.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done_keys(args.out_sft)

    jobs: List[Tuple[str, int, str]] = []
    for i in range(args.episodes):
        fam = fams[i % len(fams)]
        seed = args.start_seed + i
        teacher = teachers[i % len(teachers)]
        assert_safe_seed(seed)
        if (fam, seed) in done:
            continue
        jobs.append((fam, seed, teacher))

    print(
        f"[teacher-sim] teachers={teachers} effort={args.effort} workers={args.workers} "
        f"pending={len(jobs)} (already_done={len(done)}) -> {args.out_sft}",
        flush=True,
    )
    if not jobs:
        print("[teacher-sim] Nothing to do (all seeds already generated).", flush=True)
        return

    write_lock = threading.Lock()
    accepted = 0
    rejected = 0
    dpo_count = 0
    per_teacher: Dict[str, int] = {t: 0 for t in teachers}
    t_start = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                run_one_episode,
                fam,
                seed,
                model=teacher,
                effort=args.effort,
                max_retries=args.max_retries,
            ): (fam, seed, teacher)
            for fam, seed, teacher in jobs
        }
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            fam, seed, teacher = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                rejected += 1
                print(f"[{idx}/{len(jobs)}] ERROR [{teacher}] {fam} seed={seed}: {e}", flush=True)
                continue

            if res.get("accepted"):
                with write_lock:
                    with open(args.out_sft, "a", encoding="utf-8") as fs:
                        fs.write(json.dumps(res["sft"], ensure_ascii=False) + "\n")
                    if res.get("dpo"):
                        with open(args.out_dpo, "a", encoding="utf-8") as fd:
                            for p in res["dpo"]:
                                p["teacher_model"] = teacher
                                fd.write(json.dumps(p, ensure_ascii=False) + "\n")
                        dpo_count += len(res["dpo"])
                accepted += 1
                per_teacher[teacher] = per_teacher.get(teacher, 0) + 1
                print(
                    f"[{idx}/{len(jobs)}] OK   [{teacher}] {fam} seed={seed} turns={res['turns']} "
                    f"({res['elapsed_s']}s) | {res['detail']}",
                    flush=True,
                )
            else:
                rejected += 1
                print(
                    f"[{idx}/{len(jobs)}] DROP [{teacher}] {fam} seed={seed} ({res['elapsed_s']}s) | {res.get('reason')}",
                    flush=True,
                )

    dt = time.perf_counter() - t_start
    print(
        f"[teacher-sim] DONE in {dt:.1f}s | accepted={accepted} rejected={rejected} "
        f"dpo_pairs={dpo_count} per_teacher={per_teacher} | sft={args.out_sft}",
        flush=True,
    )


if __name__ == "__main__":
    main()
