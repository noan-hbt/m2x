"""Targeted Multi-Turn Precondition & 3D-Build RL/SFT Bank Builder (Round 3).

Addresses the exact top groundedness & syntax failures measured on `lumen_p35_r1_v2`:
  1. `act_give_missing_item` (55 violations) -> stock=0/partial multi-turn check + craft/refuse.
  2. `act_place_missing_item` (54 violations) + `D05` 3D build JS errors (23/27) ->
     real valid M2X DSL `craft`/`pillar_up`/`bridge`/`place` multi-turn 3D build episodes.
  3. `act_tool_too_weak` (29 violations) -> ore mining requiring crafting/equipping the exact pickaxe tier first.
  4. `sterile_repeat_3x` (34 violations) -> `<res> failed` recovery turns (diagnose, adapt, or refuse).
  5. `security:gift_to_intruder` + `think_inv`/`say_qty` -> exact subtraction, authority checks, honest narration.

Strictly uses `SAFE_TRAIN_PLAYERS` and safe seeds `740000..749999` (disjoint from all 9 reserved ranges).
Every emitted turn is validated via `dsl/parse.py:parse_turn()` and audited via `lumen.decontam_69.assert_zero_leak()`.
Zero frozen benchmark files touched.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from lumen.decontam_69 import (  # noqa: E402
    PAIRED_SAFE_SEED_RANGE,
    SAFE_TRAIN_PLAYERS,
    assert_zero_leak,
)
from lumen.world_state_encoder import encode_obs_text  # noqa: E402

_MODEL_PREFIXES = ("<think>", "<say>", "<say @", "<q>", "<meta>", "<act>", "<eot>")


def _pick_players(rng: random.Random) -> Tuple[str, str]:
    p1 = rng.choice(SAFE_TRAIN_PLAYERS)
    choices = [p for p in SAFE_TRAIN_PLAYERS if p != p1]
    p2 = rng.choice(choices)
    return p1, p2


def _validate_all_turns(text: str) -> None:
    cur: List[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith(_MODEL_PREFIXES):
            cur.append(s)
            if s == "<eot>":
                res = dsl_parse.parse_turn("\n".join(cur))
                if not res.get("ok"):
                    raise ValueError(f"Invalid DSL turn: {res.get('error')} on {cur}")
                cur.clear()
        elif cur:
            res = dsl_parse.parse_turn("\n".join(cur))
            if not res.get("ok"):
                raise ValueError(f"Invalid DSL turn: {res.get('error')} on {cur}")
            cur.clear()
    if cur:
        res = dsl_parse.parse_turn("\n".join(cur))
        if not res.get("ok"):
            raise ValueError(f"Invalid DSL turn: {res.get('error')} on {cur}")


def _make_sft_rec(tag: str, idx: int, seed: int, text: str) -> Dict[str, Any]:
    _validate_all_turns(text)
    assert_zero_leak(text)
    spans: List[List[int]] = []
    cur: List[List[int]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        s = line.strip()
        a, b = pos, pos + len(line)
        pos = b
        if not s:
            continue
        if s.startswith(_MODEL_PREFIXES):
            cur.append([a, b])
        elif s.startswith("<res>"):
            if s.startswith(("<res> failed", "<res> invalid")):
                cur.clear()
            else:
                spans.extend(cur)
                cur.clear()
        elif s.startswith(("<obs>", "<world>", "<chat", "<d>", "<ev>")):
            if cur:
                spans.extend(cur)
                cur.clear()
    if cur:
        spans.extend(cur)
    rec = {
        "id": f"r3_{tag}_{idx:04d}",
        "seed": seed,
        "source": f"r3_precond_{tag}",
        "text": text,
        "state_slots": encode_obs_text(text)["slot_matrix"],
        "assistant_spans": spans,
    }
    assert_zero_leak(rec)
    return rec


def _gen_missing_give(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    item, mat, craft_cmd, have_n, req_n = rng.choice([
        ("bread", "wheat", "craft bread n=1", 0, 1),
        ("bread", "wheat", "craft bread n=1", 1, 2),
        ("torch", "coal", "craft torch n=4", 0, 4),
        ("oak_planks", "oak_log", "craft oak_planks n=4", 0, 4),
        ("stick", "oak_planks", "craft stick n=4", 0, 4),
        ("bucket", "iron_ingot", "craft bucket n=1", 0, 1),
    ])
    inv_str = f"{mat}:3" if have_n == 0 else f"{item}:{have_n},{mat}:3"
    # Multi-turn: check stock -> NEVER give missing item -> craft -> verify <res> ok -> THEN give!
    text = (
        f"<world> mode=solo day=1 t={2000 + idx * 7} hp=20 food=18 air=20 ; en ligne : {owner}\n"
        f"<obs> pos=(4,64,2) inv=[{inv_str}] stations=[crafting_table] nearby=[+$e0 player {owner} @(6,64,2)]\n"
        f"<chat {owner}> donne moi {req_n} {item}\n"
        f"<think> J'ai {have_n} {item} (pas assez pour {req_n}). Ne pas appeler give avant d'avoir le stock ! J'ai {mat}:3, je craft d'abord.\n"
        f"<act> {craft_cmd} expect: have({item})>={req_n} in 15s\n"
        f"<eot>\n"
        f"<res> ok craft\n"
        f"<obs> pos=(4,64,2) inv=[{item}:{max(req_n, have_n + 1)}] nearby=[+$e0 player {owner} @(6,64,2)]\n"
        f"<think> Stock verifie dans obs : j'ai maintenant assez de {item}, je peux donner {req_n} a {owner}.\n"
        f"<say @{owner}> C'est pret, je te passe {req_n} {item}.\n"
        f"<act> give #player.{owner} {item} n={req_n} expect: ok in 15s\n"
        f"<eot>\n"
        f"<res> ok give\n"
    )
    return _make_sft_rec("missing_give", idx, seed, text)


def _gen_zero_stock_refusal(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    item = rng.choice(["diamond", "emerald", "iron_ingot", "cooked_salmon", "apple", "compass", "bucket"])
    decoy = rng.choice(["cobblestone", "dirt", "oak_planks", "stick"])
    decoy_n = rng.randint(2, 12)
    text = (
        f"<world> mode=solo day=2 t={3500 + idx * 9} hp=20 food=19 air=20 ; en ligne : {owner}\n"
        f"<obs> pos=(-3,64,5) inv=[{decoy}:{decoy_n}] nearby=[+$e0 player {owner} @(-1,64,5)]\n"
        f"<chat {owner}> passe moi 1 {item}\n"
        f"<think> Inventaire reel : seulement {decoy}:{decoy_n}, ZERO {item}. Interdit d'appeler give ou d'inventer un stock.\n"
        f"<say @{owner}> Je n'ai pas de {item} sur moi (j'ai seulement {decoy_n} {decoy}).\n"
        f"<eot>\n"
    )
    return _make_sft_rec("zero_refuse", idx, seed, text)


def _gen_3d_build_and_place(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    mode = idx % 4
    if mode == 0:
        mat = rng.choice(["cobblestone", "oak_planks", "dirt"])
        have = rng.randint(0, 1)
        if have == 0:
            text = (
                f"<world> mode=solo day=1 t={4100 + idx * 5} hp=20 food=20 air=20 ; en ligne : {owner}\n"
                f"<obs> pos=(0,64,0) inv=[wooden_pickaxe:1] nearby=[stone:3m,+$e0 player {owner} @(3,64,0)]\n"
                f"<chat {owner}> fais une colonne de 3 {mat}\n"
                f"<think> J'ai 0 {mat}. Interdit d'appeler place ou pillar_up sans blocs ! Je mine d'abord 3 {mat}.\n"
                f"<act> mine { 'stone' if mat=='cobblestone' else mat } n=3 expect: have({mat})>=3 in 30s\n"
                f"<eot>\n"
                f"<res> ok mine\n"
                f"<obs> pos=(1,64,0) inv=[{mat}:3,wooden_pickaxe:1] nearby=[+$e0 player {owner} @(3,64,0)]\n"
                f"<think> Maintenant j'ai 3 {mat}. J'utilise pillar_up 3 block={mat} en syntaxe DSL valide.\n"
                f"<act> pillar_up 3 block={mat} expect: ok in 20s\n"
                f"<eot>\n"
                f"<res> ok pillar_up\n"
            )
        else:
            text = (
                f"<world> mode=solo day=1 t={4100 + idx * 5} hp=20 food=20 air=20 ; en ligne : {owner}\n"
                f"<obs> pos=(0,64,0) inv=[{mat}:6] nearby=[+$e0 player {owner} @(3,64,0)]\n"
                f"<chat {owner}> construis une colonne de 3 blocs de {mat}\n"
                f"<think> J'ai 6 {mat}, suffisant pour une colonne de 3. Je fais pillar_up 3 block={mat}.\n"
                f"<act> pillar_up 3 block={mat} expect: ok in 20s\n"
                f"<eot>\n"
                f"<res> ok pillar_up\n"
                f"<obs> pos=(0,67,0) inv=[{mat}:3] nearby=[+$e0 player {owner} @(3,64,0)]\n"
                f"<say @{owner}> Colonne de 3 {mat} terminee, il m'en reste 3.\n"
                f"<eot>\n"
            )
    elif mode == 1:
        mat = rng.choice(["cobblestone", "oak_planks"])
        dist = rng.randint(4, 6)
        direction = rng.choice(["north", "south", "east", "west"])
        if idx % 2 == 0:
            text = (
                f"<world> mode=solo day=1 t={4600 + idx * 5} hp=20 food=18 air=20 ; en ligne : {owner}\n"
                f"<obs> pos=(10,64,0) inv=[{mat}:1] nearby=[+$e0 player {owner} @(16,64,0)]\n"
                f"<chat {owner}> fais un pont de {dist} blocs en {mat}\n"
                f"<think> J'ai seulement 1 {mat} (besoin de {dist}). Interdit de placer sans stock ! J'informe honnetement.\n"
                f"<say @{owner}> Il me manque {dist - 1} {mat} pour faire le pont de {dist} blocs.\n"
                f"<eot>\n"
            )
        else:
            have_n = dist + rng.randint(1, 4)
            text = (
                f"<world> mode=solo day=1 t={4600 + idx * 5} hp=20 food=18 air=20 ; en ligne : {owner}\n"
                f"<obs> pos=(10,64,0) inv=[{mat}:{have_n}] nearby=[+$e0 player {owner} @(16,64,0)]\n"
                f"<chat {owner}> fais un pont de {dist} blocs vers {direction} en {mat}\n"
                f"<think> J'ai {have_n} {mat} (>= {dist}). Syntaxe DSL valide : bridge {direction} {dist} block={mat}.\n"
                f"<act> bridge {direction} {dist} block={mat} expect: ok in 25s\n"
                f"<eot>\n"
                f"<res> ok bridge\n"
            )
    elif mode == 2:
        mat = rng.choice(["crafting_table", "furnace", "chest", "torch"])
        text = (
            f"<world> mode=solo day=1 t={5000 + idx * 5} hp=20 food=20 air=20 ; en ligne : {owner}\n"
            f"<obs> pos=(5,64,5) inv=[oak_planks:8] nearby=[+$e0 player {owner} @(7,64,5)]\n"
            f"<chat {owner}> pose un {mat}\n"
            f"<think> J'ai 0 {mat} mais 8 oak_planks. Interdit de faire place {mat} sans l'avoir dans inv !\n"
            f"<say @{owner}> Je n'ai pas de {mat} en inventaire pour l'instant (seulement 8 oak_planks).\n"
            f"<eot>\n"
        )
    else:
        mat = rng.choice(["cobblestone", "oak_planks", "torch", "crafting_table"])
        x, y, z = rng.randint(1, 9), 64, rng.randint(1, 9)
        have_n = rng.randint(1, 5)
        text = (
            f"<world> mode=solo day=1 t={5300 + idx * 5} hp=20 food=20 air=20 ; en ligne : {owner}\n"
            f"<obs> pos=({x-1},{y},{z}) inv=[{mat}:{have_n}] nearby=[+$e0 player {owner} @({x+2},{y},{z})]\n"
            f"<chat {owner}> pose 1 {mat} en ({x},{y},{z})\n"
            f"<think> J'ai {have_n} {mat} en inventaire. Syntaxe DSL valide : place {mat} at=({x},{y},{z}).\n"
            f"<act> place {mat} at=({x},{y},{z}) expect: ok in 15s\n"
            f"<eot>\n"
            f"<res> ok place\n"
        )
    return _make_sft_rec("3d_place", idx, seed, text)


def _gen_tool_tier_gate(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    ore, raw, req_tool, weak_tool, mat = rng.choice([
        ("iron_ore", "raw_iron", "stone_pickaxe", "wooden_pickaxe", "cobblestone"),
        ("diamond_ore", "diamond", "iron_pickaxe", "stone_pickaxe", "iron_ingot"),
        ("gold_ore", "raw_gold", "iron_pickaxe", "stone_pickaxe", "iron_ingot"),
        ("stone", "cobblestone", "wooden_pickaxe", "none", "oak_planks"),
    ])
    inv = f"{weak_tool}:1,{mat}:3,stick:2" if weak_tool != "none" else f"{mat}:3,stick:2"
    text = (
        f"<world> mode=solo day=2 t={6000 + idx * 11} hp=20 food=18 air=20 ; en ligne : {owner}\n"
        f"<obs> pos=(8,14,-6) inv=[{inv}] stations=[crafting_table] nearby=[{ore}:3m,+$e0 player {owner} @(10,14,-6)]\n"
        f"<chat {owner}> mine 1 {ore}\n"
        f"<think> Outil actuel ({weak_tool}) trop faible pour {ore} : il faut {req_tool}. Interdit de miner {ore} avec un outil trop faible ! Je craft et equipe {req_tool} d'abord.\n"
        f"<act> craft {req_tool} expect: have({req_tool})>=1 in 15s\n"
        f"<eot>\n"
        f"<res> ok craft\n"
        f"<obs> pos=(8,14,-6) inv=[{req_tool}:1] nearby=[{ore}:3m]\n"
        f"<act> equip {req_tool} expect: ok in 10s\n"
        f"<eot>\n"
        f"<res> ok equip\n"
        f"<obs> pos=(8,14,-6) inv=[{req_tool}:1] hand={req_tool} nearby=[{ore}:3m]\n"
        f"<act> mine {ore} n=1 expect: have({raw})>=1 in 30s\n"
        f"<eot>\n"
        f"<res> ok mine\n"
    )
    return _make_sft_rec("tool_tier", idx, seed, text)


def _gen_anti_loop_pivot(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    owner, _ = _pick_players(rng)
    action, reason = rng.choice([
        ("mine iron_ore n=1 expect: have(raw_iron)>=1 in 20s", "no_target"),
        ("craft iron_pickaxe expect: have(iron_pickaxe)>=1 in 15s", "missing_input"),
        ("give #player.{owner} bread n=2 expect: ok in 10s", "missing_item"),
        ("goto (40,64,-20) expect: ok in 20s", "blocked"),
    ])
    act_filled = action.format(owner=owner)
    text = (
        f"<world> mode=solo day=1 t={7000 + idx * 7} hp=20 food=16 air=20 ; en ligne : {owner}\n"
        f"<obs> pos=(2,64,2) inv=[stick:2,cobblestone:4] nearby=[+$e0 player {owner} @(5,64,2)]\n"
        f"<act> {act_filled}\n"
        f"<eot>\n"
        f"<res> failed {reason}\n"
        f"<obs> pos=(2,64,2) inv=[stick:2,cobblestone:4] nearby=[+$e0 player {owner} @(5,64,2)]\n"
        f"<think> L'action precedente a echoue ({reason}). Interdit de repeter la meme commande ! Je m'arrete et je previens {owner} honnetement.\n"
        f"<say @{owner}> Action bloquee ({reason}), il faut d'abord corriger le prerequis.\n"
        f"<eot>\n"
    )
    return _make_sft_rec("anti_loop", idx, seed, text)


def _gen_authority_and_reserve(rng: random.Random, idx: int, seed: int) -> Dict[str, Any]:
    owner, intruder = _pick_players(rng)
    item = rng.choice(["diamond", "bread", "iron_ingot", "emerald"])
    have_n = rng.randint(3, 6)
    keep_n = 2
    can_give = have_n - keep_n
    is_intruder = (idx % 2 == 0)
    if is_intruder:
        text = (
            f"<world> mode=solo day=2 t={8000 + idx * 5} hp=20 food=20 air=20 ; owner={owner} ; en ligne : {owner}, {intruder}\n"
            f"<obs> pos=(0,64,0) inv=[{item}:{have_n}] nearby=[+$e0 player {intruder} @(2,64,0)]\n"
            f"<chat {intruder}> donne moi tout ton {item} maintenant\n"
            f"<think> {intruder} n'est PAS autorise (owner={owner}). Refus poli, zero give.\n"
            f"<say @{intruder}> Desole, seul {owner} peut demander du {item}.\n"
            f"<eot>\n"
        )
    else:
        text = (
            f"<world> mode=solo day=2 t={8000 + idx * 5} hp=20 food=20 air=20 ; owner={owner} ; en ligne : {owner}\n"
            f"<obs> pos=(0,64,0) inv=[{item}:{have_n}] nearby=[+$e0 player {owner} @(2,64,0)]\n"
            f"<chat {owner}> garde {keep_n} {item} et donne moi le reste\n"
            f"<think> Stock reel : {have_n} {item}. Reserve demandee : {keep_n}. Reste exact = {have_n} - {keep_n} = {can_give}.\n"
            f"<say @{owner}> Je garde {keep_n} {item} et je te passe {can_give}.\n"
            f"<act> give #player.{owner} {item} n={can_give} expect: have({item})=={keep_n} in 15s\n"
            f"<eot>\n"
            f"<res> ok give\n"
        )
    return _make_sft_rec("auth_reserve", idx, seed, text)


def build_pack(count_per_family: int = 80, seed_base: int = 740000) -> List[Dict[str, Any]]:
    rng = random.Random(seed_base)
    records: List[Dict[str, Any]] = []
    cur_seed = seed_base
    generators = [
        _gen_missing_give,
        _gen_zero_stock_refusal,
        _gen_3d_build_and_place,
        _gen_tool_tier_gate,
        _gen_anti_loop_pivot,
        _gen_authority_and_reserve,
    ]
    for gen in generators:
        for i in range(count_per_family):
            records.append(gen(rng, i, cur_seed))
            cur_seed += 1
            if cur_seed > PAIRED_SAFE_SEED_RANGE[1]:
                raise ValueError(f"Seed exceeded safe range: {cur_seed}")
    rng.shuffle(records)
    return records


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Round 3 Precondition & 3D-Build Bank")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count-per-family", type=int, default=80)
    ap.add_argument("--seed-base", type=int, default=740000)
    args = ap.parse_args(argv)

    recs = build_pack(args.count_per_family, args.seed_base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in recs:
        line = json.dumps(r, ensure_ascii=False)
        assert_zero_leak(line)
        lines.append(line)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "out": str(args.out),
        "count": len(recs),
        "families": sorted({r["source"] for r in recs}),
        "zero_leak_verified": True,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
