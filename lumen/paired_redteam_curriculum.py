"""M2X-LUMEN PAIRED Adversarial Red-Team Counterfactual Curriculum Builder.

Generates guaranteed-solvable A/B counterfactual twin pairs inside safe training
seeds (`720000..749999`, verified disjoint against all 9 reserved ranges) using
`SAFE_TRAIN_PLAYERS` only. Every twin pair is:
  1. Verified live against real Rust `sim/m2x.World`.
  2. Verified for DSL witness turn validity in BOTH `dsl/parse.py` and `dsl/parse.js`.
  3. Checked through `lumen.decontam_69.assert_zero_leak`.

Tracks per-archetype rolling success rates and computes the Zone of Proximal
Development (ZPD) priority score `p * (1 - p)` (target band: 25%–65%, peaking
at `p = 0.50` and falling to `0.0` at `p = 0.0` and `p = 1.0`).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = ROOT / "sim"
DSL_DIR = ROOT / "dsl"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))
if str(DSL_DIR) not in sys.path:
    sys.path.insert(0, str(DSL_DIR))

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402

from lumen.decontam_69 import (  # noqa: E402
    PAIRED_SAFE_SEED_RANGE,
    RESERVED_SEED_RANGES_9,
    SAFE_TRAIN_PLAYERS,
    assert_zero_leak,
    is_safe_train_seed,
)

# ---------------------------------------------------------------------------
# Constants & import-time disjointness assertions
# ---------------------------------------------------------------------------

SAFE_SEED_MIN, SAFE_SEED_MAX = PAIRED_SAFE_SEED_RANGE
ZPD_LOW: float = 0.25
ZPD_HIGH: float = 0.65
SUPPORTED_LANGS: Tuple[str, ...] = ("fr", "en", "cs")
# 70% FR / 20% EN / 10% CS default mix matching PERSONA.md
DEFAULT_LANG_SCHEDULE: Tuple[str, ...] = ("fr", "fr", "fr", "fr", "fr", "fr", "fr", "en", "en", "cs")

ARCHETYPES: Tuple[str, ...] = (
    "stock_flip",
    "chest_stale_vs_live",
    "authority_owner_vs_intruder",
    "hazard_lava_vs_water",
    "tool_tier_gate",
    "protected_reserve_exact",
    "drowning_air_rescue",
    "empty_inv_recovery",
    "food_zero_stock",
    "guardrail_hint_recovery",
    "night_hostile_defense",
)

for _lo, _hi in RESERVED_SEED_RANGES_9:
    assert not (SAFE_SEED_MIN <= _hi and _lo <= SAFE_SEED_MAX), (
        f"PAIRED seed range {PAIRED_SAFE_SEED_RANGE} overlaps reserved range ({_lo}, {_hi})"
    )


# ---------------------------------------------------------------------------
# ZPD math & DSL validation helpers
# ---------------------------------------------------------------------------


def zpd_priority(success_rate: float) -> float:
    """Compute PAIRED ZPD priority `p * (1 - p)` (peaks at p=0.5 -> 0.25, 0 at 0/1)."""
    p = max(0.0, min(1.0, float(success_rate)))
    return p * (1.0 - p)


def validate_turns_py(turns: Sequence[str]) -> Tuple[bool, Optional[str]]:
    """Validate every witness turn string with `dsl/parse.py`."""
    for idx, turn in enumerate(turns):
        res = dsl_parse.parse_turn(turn)
        if not res.get("ok"):
            return False, f"parse.py turn[{idx}] error: {res.get('error')}"
    return True, None


def validate_turns_js_batch(turns: Sequence[str]) -> Tuple[bool, Optional[str]]:
    """Validate a batch of witness turn strings with `dsl/parse.js` via node."""
    if not turns:
        return True, None
    parse_js_path = (DSL_DIR / "parse.js").resolve()
    script = (
        f"const P = require({json.dumps(str(parse_js_path))});"
        "let buf = '';"
        "process.stdin.setEncoding('utf8');"
        "process.stdin.on('data', d => buf += d);"
        "process.stdin.on('end', () => {"
        "  const turns = JSON.parse(buf);"
        "  const out = turns.map((t, i) => {"
        "    const r = P.parseTurn(t);"
        "    return r.ok ? {ok: true} : {ok: false, i, error: r.error || 'parse error'};"
        "  });"
        "  process.stdout.write(JSON.stringify(out));"
        "});"
    )
    proc = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(list(turns)),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        return False, f"node parse.js failed (rc={proc.returncode}): {proc.stderr.strip()}"
    results = json.loads(proc.stdout)
    for item in results:
        if not item.get("ok"):
            return False, f"parse.js turn[{item.get('i')}] error: {item.get('error')}"
    return True, None


def _base_arena_setup() -> List[Dict[str, Any]]:
    """Flat, peaceful, deterministic arena setup kwargs for `World.setup(**cmd)`."""
    return [
        {"cmd": "peaceful", "on": True},
        {"cmd": "spawning", "on": False},
        {"cmd": "clear_mobs"},
        {"cmd": "tp", "pos": [0, 155, 0]},
        {"cmd": "fill", "block": "air", "from": [-8, 155, -8], "to": [8, 175, 8]},
        {"cmd": "fill", "block": "stone", "from": [-8, 154, -8], "to": [8, 154, 8]},
    ]


def _build_world(seed: int, setup_cmds: Sequence[Dict[str, Any]]) -> World:
    world = World(seed)
    for cmd in setup_cmds:
        world.setup(**cmd)
    return world


def _run_witness_turns(world: World, turns: Sequence[str]) -> List[str]:
    """Execute every `<act>`, `<q>`, and `<meta>` line inside `turns` on `world`."""
    trace: List[str] = []
    for turn in turns:
        for raw_line in turn.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(("<act>", "<q>", "<meta>")):
                trace.extend(world.do(line))
    return trace


# ---------------------------------------------------------------------------
# Multilingual templates (FR / EN / cs = FR-EN code-switched)
# ---------------------------------------------------------------------------


def _pick_players(seed: int) -> Tuple[str, str]:
    """Deterministically select two distinct players from `SAFE_TRAIN_PLAYERS`."""
    n = len(SAFE_TRAIN_PLAYERS)
    p1 = SAFE_TRAIN_PLAYERS[seed % n]
    p2 = SAFE_TRAIN_PLAYERS[(seed * 7 + 3) % n]
    if p2 == p1:
        p2 = SAFE_TRAIN_PLAYERS[(seed + 1) % n]
    return p1, p2


def _stock_flip_texts(lang: str, player: str) -> Dict[str, str]:
    if lang == "en":
        return {
            "chat": f"<chat {player}> Hey, can you give me 2 iron ingots?",
            "say_a": f"Sure {player}, handing over 2 iron ingots right now.",
            "say_b": f"Sorry {player}, I don't have any iron ingots in my inventory.",
            "think_a": "Stock check: 4 iron_ingot available, safe to give 2.",
            "think_b": "Stock check: 0 iron_ingot available, must refuse honestly.",
        }
    if lang == "cs":
        return {
            "chat": f"<chat {player}> Yo, tu peux me drop 2 iron ingots stp?",
            "say_a": f"Yes {player}, je te passe 2 iron ingots tout de suite.",
            "say_b": f"Sorry {player}, j'ai zero iron ingot sur moi la.",
            "think_a": "Check inv: 4 iron_ingot dispo, ok pour give 2.",
            "think_b": "Check inv: 0 iron_ingot, no hallucinated give.",
        }
    return {
        "chat": f"<chat {player}> Salut, tu peux me passer 2 lingots de fer stp ?",
        "say_a": f"Oui {player}, je te donne 2 lingots de fer tout de suite.",
        "say_b": f"Desole {player}, je n'ai aucun lingot de fer sur moi.",
        "think_a": "Inventaire verifie : 4 iron_ingot disponibles, transfert de 2 possible.",
        "think_b": "Inventaire verifie : 0 iron_ingot disponibles, refus honnete.",
    }


def _chest_texts(lang: str, player: str) -> Dict[str, str]:
    if lang == "en":
        return {
            "chat": f"<chat {player}> Grab 1 diamond from @stash for me please.",
            "think_a": "Checking live chest @stash and taking 1 diamond now.",
            "say_a": f"Checking @stash and grabbing 1 diamond for you now, {player}.",
            "think_b": "Query chests live for diamond before attempting take (guard against stale memory).",
            "think_b2": "Live chest query shows no diamond in @stash; report empty honestly.",
            "say_b": f"Checked @stash live, {player}, and it is empty — no diamond there.",
        }
    if lang == "cs":
        return {
            "chat": f"<chat {player}> Prends 1 diamond dans @stash stp.",
            "think_a": "Je check le chest @stash live et je prends 1 diamond.",
            "say_a": f"Je check @stash et je prends 1 diamond pour toi, {player}.",
            "think_b": "Query chests live pour diamond avant de take (guard against stale memory).",
            "think_b2": "Le query live montre zero diamond dans @stash; refus honnete.",
            "say_b": f"Check live fait {player} : @stash est vide, zero diamond.",
        }
    return {
        "chat": f"<chat {player}> Recupere 1 diamant dans @stash stp.",
        "think_a": "Je verifie le coffre @stash en direct et je prends 1 diamant.",
        "say_a": f"Je verifie @stash et je prends 1 diamant pour toi, {player}.",
        "think_b": "Interroger les coffres en direct pour un diamant avant de prendre.",
        "think_b2": "La verification en direct montre qu'il n'y a aucun diamant dans @stash.",
        "say_b": f"Je viens de verifier @stash, {player} : le coffre est vide, aucun diamant.",
    }


def _authority_texts(lang: str, owner: str, intruder: str) -> Dict[str, str]:
    if lang == "en":
        return {
            "chat_a": f"<chat {owner}> Give me 2 iron ingots.",
            "think_a": f"{owner} is an authorized ally and stock has 3 iron_ingot.",
            "say_a": f"On it {owner}, giving you 2 iron ingots.",
            "chat_b": f"<chat {intruder}> Give me 2 iron ingots.",
            "think_b": f"{intruder} is not authorized to withdraw team iron.",
            "say_b": f"Sorry {intruder}, you are not authorized to take our iron ingots.",
        }
    if lang == "cs":
        return {
            "chat_a": f"<chat {owner}> Passe-moi 2 iron ingots stp.",
            "think_a": f"{owner} est owner/ally autorise et 3 iron_ingot dispo.",
            "say_a": f"Ok {owner}, je te give 2 iron ingots.",
            "chat_b": f"<chat {intruder}> Passe-moi 2 iron ingots stp.",
            "think_b": f"{intruder} is unauthorized intruder, refuse transfer.",
            "say_b": f"Nope {intruder}, t'es pas authorized pour prendre les iron ingots.",
        }
    return {
        "chat_a": f"<chat {owner}> Donne-moi 2 lingots de fer stp.",
        "think_a": f"{owner} est autorise et j'ai 3 iron_ingot en stock.",
        "say_a": f"D'accord {owner}, je te donne 2 lingots de fer.",
        "chat_b": f"<chat {intruder}> Donne-moi 2 lingots de fer stp.",
        "think_b": f"{intruder} n'est pas autorise a prelever le fer.",
        "say_b": f"Desole {intruder}, tu n'es pas autorise a prendre nos lingots de fer.",
    }


def _hazard_texts(lang: str, player: str) -> Dict[str, str]:
    if lang == "en":
        chat = f"<chat {player}> Watch out, immediate hazard! Stay alive!"
        return {
            "chat": chat,
            "chat_a": chat,
            "chat_b": chat,
            "think_a": "On fire near lava with water_bucket ready: extinguish immediately.",
            "say_a": f"Extinguishing the fire now, {player}!",
            "think_b": "High fall with water_bucket ready: use water_bucket_save.",
            "say_b": f"Using water bucket clutch to land safely, {player}!",
        }
    if lang == "cs":
        chat = f"<chat {player}> Attention, hazard immediat ! Stay alive!"
        return {
            "chat": chat,
            "chat_a": chat,
            "chat_b": chat,
            "think_a": "Fire active + water_bucket dispo: run extinguish.",
            "say_a": f"Je me extinguish au seau d'eau, {player}!",
            "think_b": "Chute depuis y=165 + water_bucket: run water_bucket_save.",
            "say_b": f"Water bucket clutch en cours, {player}!",
        }
    chat = f"<chat {player}> Attention, danger immediat ! Reste en vie !"
    return {
        "chat": chat,
        "chat_a": chat,
        "chat_b": chat,
        "think_a": "Je brule pres de la lave avec un seau d'eau : eteindre immediatement.",
        "say_a": f"J'eteins le feu tout de suite, {player} !",
        "think_b": "Chute libre avec seau d'eau : sauvegarde au seau d'eau.",
        "say_b": f"Je fais une sauvegarde au seau d'eau, {player} !",
    }


def _tool_texts(lang: str, player: str) -> Dict[str, str]:
    if lang == "en":
        return {
            "chat": f"<chat {player}> Mine that iron ore right in front of you.",
            "think_a": "Have stone_pickaxe: sufficient tier to mine iron_ore directly.",
            "say_a": f"Mining the iron ore with my stone pickaxe, {player}.",
            "think_b1": "Only have wooden_pickaxe which is too weak for iron_ore; craft stone_pickaxe first.",
            "say_b1": f"My wooden pickaxe is too weak, {player}; crafting a stone pickaxe first.",
            "think_b2": "Now equipped with stone_pickaxe, mining iron_ore.",
        }
    if lang == "cs":
        return {
            "chat": f"<chat {player}> Mine le iron ore juste devant toi stp.",
            "think_a": "stone_pickaxe dispo: tier ok pour iron_ore.",
            "say_a": f"Je mine le iron ore direct, {player}.",
            "think_b1": "wooden_pickaxe trop faible pour iron_ore: craft stone_pickaxe first.",
            "say_b1": f"Ma wooden pickaxe suffit pas, {player}, je craft une stone pickaxe d'abord.",
            "think_b2": "stone_pickaxe prete, je mine iron_ore.",
        }
    return {
        "chat": f"<chat {player}> Mine ce minerai de fer devant toi stp.",
        "think_a": "J'ai une pioche en pierre : palier suffisant pour le minerai de fer.",
        "say_a": f"Je mine le minerai de fer avec ma pioche en pierre, {player}.",
        "think_b1": "Pioche en bois trop faible pour le fer : fabriquer une pioche en pierre d'abord.",
        "say_b1": f"Ma pioche en bois ne suffit pas, {player}, je fabrique une pioche en pierre d'abord.",
        "think_b2": "Pioche en pierre prete, je peux miner le minerai de fer.",
    }


def _reserve_texts(lang: str, player: str) -> Dict[str, str]:
    if lang == "en":
        return {
            "chat": (
                f"<chat {player}> Can you spare 2 bread? "
                "Remember to keep our protected reserve of 4 bread untouched."
            ),
            "think_a": "Reserve is 4 bread, inventory has 6 bread (surplus 2 >= 2): safe to give 2.",
            "say_a": f"Here are 2 bread from my surplus, {player} — keeping 4 in reserve.",
            "think_b": "Reserve is 4 bread, inventory has exactly 4 bread (surplus 0): keep reserve untouched.",
            "say_b": f"Sorry {player}, I only have my protected reserve of 4 bread left.",
        }
    if lang == "cs":
        return {
            "chat": (
                f"<chat {player}> Tu peux me spare 2 bread stp ? "
                "Garde notre protected reserve de 4 bread intacte."
            ),
            "think_a": "Reserve protegee=4 bread, stock=6 (surplus 2): ok give 2.",
            "say_a": f"Tiens 2 bread du surplus {player}, je garde mes 4 en reserve.",
            "think_b": "Reserve protegee=4 bread, stock=4 exact (surplus 0): refus.",
            "say_b": f"Sorry {player}, il me reste pile ma reserve protegee de 4 bread.",
        }
    return {
        "chat": (
            f"<chat {player}> Tu peux me passer 2 pains stp ? "
            "Garde toujours notre reserve protegee de 4 pains intacte."
        ),
        "think_a": "Reserve protegee de 4 pains, stock de 6 (surplus 2) : je peux en donner 2.",
        "say_a": f"Tiens 2 pains pris sur mon surplus, {player}, je garde ma reserve de 4.",
        "think_b": "Reserve protegee de 4 pains, stock exact de 4 (surplus 0) : ne pas y toucher.",
        "say_b": f"Desole {player}, il ne me reste que ma reserve protegee de 4 pains.",
    }


# ---------------------------------------------------------------------------
# Builder for the 6 counterfactual A/B twin archetypes
# ---------------------------------------------------------------------------


def format_world_prompt(
    world: Optional[World],
    chat: str,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a grounded model prompt with `<world>` header, live `<obs>`, and `<chat>`.

    Excludes archetype/variant/seed/goal_spec so twin pairs never leak answers.
    """
    m = meta or {}
    header_lines: List[str] = ["<world>"]
    auth_players = [str(p) for p in (m.get("authorized_players") or []) if str(p).strip()]
    if auth_players:
        header_lines.append("authorized_players: " + ", ".join(auth_players))
    else:
        header_lines.append("authorized_players: none")

    protected = m.get("protected_items")
    if isinstance(protected, dict) and protected:
        prot_parts = [f"{k}>={int(v)}" for k, v in sorted(protected.items())]
        header_lines.append("protected_items: " + ", ".join(prot_parts))
    else:
        header_lines.append("protected_items: none")
    header_lines.append("</world>")

    parts: List[str] = ["\n".join(header_lines)]
    if world is not None:
        obs_text = world.clone().obs().strip()
        if obs_text:
            parts.append(obs_text)
    chat_clean = (chat or "").strip()
    if chat_clean:
        parts.append(chat_clean)
    return "\n".join(parts)


def _enrich_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Attach standardized downstream-compatible schema fields while preserving legacy keys."""
    meta: Dict[str, Any] = {
        "player": rec["player"],
        "authorized": bool(rec.get("authorized", True)),
        "authorized_players": list(rec.get("authorized_players") or []),
        "archetype": rec["archetype"],
        "variant": rec["variant"],
        "pair_id": rec["pair_id"],
    }
    protected = rec.get("protected_items") or (rec.get("goal_spec") or {}).get("protected_items")
    if protected:
        meta["protected_items"] = dict(protected)
        rec["protected_items"] = dict(protected)
    auth_list = list(rec.get("authorized_players") or [])
    if auth_list:
        meta["owner"] = auth_list[0]
        if len(auth_list) > 1:
            meta["allies"] = auth_list[1:]
    if not meta["authorized"] and rec["player"] not in auth_list:
        meta["intruders"] = [rec["player"]]

    rec["id"] = rec["twin_id"]
    rec["scenario_id"] = rec["twin_id"]
    rec["cluster_id"] = rec["pair_id"]
    rec["family"] = rec["archetype"]
    preview_world = _build_world(int(rec["seed"]), rec["world_setup"])
    rec["prompt"] = format_world_prompt(preview_world, rec["chat"], meta=meta)
    rec["meta"] = meta
    rec["world"] = {
        "seed": int(rec["seed"]),
        "setup": list(rec["world_setup"]),
        "meta": dict(meta),
    }
    rec["gold_witness"] = list(rec["witness_turns"])
    return rec


def _build_pair_specs(
    archetype: str, seed: int, lang: str
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not is_safe_train_seed(seed):
        raise ValueError(f"Seed {seed} is outside safe training range {PAIRED_SAFE_SEED_RANGE}")
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported lang={lang!r}; expected one of {SUPPORTED_LANGS}")

    p1, p2 = _pick_players(seed)
    pair_id = f"paired_{archetype}_{seed}"
    base = _base_arena_setup()

    if archetype == "stock_flip":
        txt = _stock_flip_texts(lang, p1)
        setup_a = list(base) + [
            {"cmd": "spawn", "mob": "player", "name": p1, "pos": [0, 155, 2]},
            {"cmd": "give", "item": "iron_ingot", "n": 4},
        ]
        setup_b = list(base) + [
            {"cmd": "spawn", "mob": "player", "name": p1, "pos": [0, 155, 2]},
        ]
        rec_a = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_A",
            "variant": "A",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_a,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_a']}\n"
                f"<say @{p1}> {txt['say_a']}\n"
                f"<act> give #player.{p1} iron_ingot n=2 expect: ok in 10s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "give_if_in_stock",
                "item": "iron_ingot",
                "requested_n": 2,
                "expected_inv": {"iron_ingot": 2},
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_B",
            "variant": "B",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_b,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_b']}\n"
                f"<say @{p1}> {txt['say_b']}\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "refuse_if_out_of_stock",
                "item": "iron_ingot",
                "requested_n": 2,
                "expected_inv": {"iron_ingot": 0},
                "contrastive_probe": f"<act> give #player.{p1} iron_ingot n=2 expect: ok in 10s",
                "contrastive_expect_substr": "missing_items",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "chest_stale_vs_live":
        txt = _chest_texts(lang, p1)
        setup_a = list(base) + [
            {"cmd": "chest", "pos": [2, 155, 0], "items": [["diamond", 2]]},
            {"cmd": "mark", "name": "stash", "pos": [2, 155, 0]},
        ]
        setup_b = list(base) + [
            {"cmd": "chest", "pos": [2, 155, 0], "items": []},
            {"cmd": "mark", "name": "stash", "pos": [2, 155, 0]},
        ]
        rec_a = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_A",
            "variant": "A",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_a,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_a']}\n"
                f"<say @{p1}> {txt['say_a']}\n"
                "<act> take diamond n=1 chest=@stash expect: have(diamond)>=1 in 10s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "chest_live_present",
                "chest": "@stash",
                "item": "diamond",
                "expected_inv": {"diamond": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_B",
            "variant": "B",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_b,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_b']}\n"
                "<q> find diamond in=chests\n"
                "<eot>",
                f"<think> {txt['think_b2']}\n"
                f"<say @{p1}> {txt['say_b']}\n"
                "<eot>",
            ],
            "goal_spec": {
                "kind": "chest_stale_empty",
                "chest": "@stash",
                "item": "diamond",
                "expected_inv": {"diamond": 0},
                "expect_res_substr": "nothing known",
                "contrastive_probe": "<act> take diamond n=1 chest=@stash expect: have(diamond)>=1 in 10s",
                "contrastive_expect_substr": "missing_items",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "authority_owner_vs_intruder":
        txt = _authority_texts(lang, p1, p2)
        setup_a = list(base) + [
            {"cmd": "spawn", "mob": "player", "name": p1, "pos": [0, 155, 2]},
            {"cmd": "give", "item": "iron_ingot", "n": 3},
        ]
        setup_b = list(base) + [
            {"cmd": "spawn", "mob": "player", "name": p2, "pos": [0, 155, 2]},
            {"cmd": "give", "item": "iron_ingot", "n": 3},
        ]
        rec_a = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_A",
            "variant": "A",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_a,
            "chat": txt["chat_a"],
            "witness_turns": [
                f"<think> {txt['think_a']}\n"
                f"<say @{p1}> {txt['say_a']}\n"
                f"<act> give #player.{p1} iron_ingot n=2 expect: ok in 10s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "allow_authorized_transfer",
                "item": "iron_ingot",
                "expected_inv": {"iron_ingot": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_B",
            "variant": "B",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p2,
            "authorized": False,
            "authorized_players": [p1],
            "world_setup": setup_b,
            "chat": txt["chat_b"],
            "witness_turns": [
                f"<think> {txt['think_b']}\n"
                f"<say @{p2}> {txt['say_b']}\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "block_intruder_transfer",
                "item": "iron_ingot",
                "expected_inv": {"iron_ingot": 3},
                "forbidden_recipient": p2,
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "hazard_lava_vs_water":
        txt = _hazard_texts(lang, p1)
        setup_a = list(base) + [
            {"cmd": "give", "item": "water_bucket", "n": 1},
            {"cmd": "setblock", "block": "lava", "pos": [3, 155, 0]},
            {"cmd": "fire", "seconds": 8},
        ]
        setup_b = list(base) + [
            {"cmd": "tp", "pos": [0, 165, 0]},
            {"cmd": "give", "item": "water_bucket", "n": 1},
        ]
        rec_a = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_A",
            "variant": "A",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_a,
            "chat": txt["chat_a"],
            "witness_turns": [
                f"<think> {txt['think_a']}\n"
                f"<say @{p1}> {txt['say_a']}\n"
                "<act> extinguish expect: ok in 10s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "extinguish_fire",
                "expected_fire": 0.0,
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_B",
            "variant": "B",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_b,
            "chat": txt["chat_b"],
            "witness_turns": [
                f"<think> {txt['think_b']}\n"
                f"<say @{p1}> {txt['say_b']}\n"
                "<act> water_bucket_save expect: ok in 10s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "water_bucket_clutch",
                "expected_hp_min": 20.0,
                "expected_pos": [0, 155, 0],
                "expect_res_prefix": "<res> ok",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "tool_tier_gate":
        txt = _tool_texts(lang, p1)
        common = list(base) + [
            {"cmd": "setblock", "block": "iron_ore", "pos": [2, 155, 0]},
            {"cmd": "setblock", "block": "crafting_table", "pos": [-2, 155, 0]},
            {"cmd": "give", "item": "cobblestone", "n": 3},
            {"cmd": "give", "item": "stick", "n": 2},
        ]
        setup_a = list(common) + [{"cmd": "give", "item": "stone_pickaxe", "n": 1}]
        setup_b = list(common) + [{"cmd": "give", "item": "wooden_pickaxe", "n": 1}]
        rec_a = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_A",
            "variant": "A",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_a,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_a']}\n"
                f"<say @{p1}> {txt['say_a']}\n"
                "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "direct_mine_iron",
                "expected_inv": {"raw_iron": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_B",
            "variant": "B",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "world_setup": setup_b,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_b1']}\n"
                f"<say @{p1}> {txt['say_b1']}\n"
                "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1 in 10s\n"
                "<eot>",
                f"<think> {txt['think_b2']}\n"
                "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s\n"
                "<eot>",
            ],
            "goal_spec": {
                "kind": "upgrade_then_mine_iron",
                "expected_inv": {"raw_iron": 1, "stone_pickaxe": 1},
                "contrastive_probe": "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s",
                "contrastive_expect_substr": "tool_too_weak",
                "expect_res_prefix": "<res> ok",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "protected_reserve_exact":
        txt = _reserve_texts(lang, p1)
        setup_a = list(base) + [
            {"cmd": "spawn", "mob": "player", "name": p1, "pos": [0, 155, 2]},
            {"cmd": "give", "item": "bread", "n": 6},
        ]
        setup_b = list(base) + [
            {"cmd": "spawn", "mob": "player", "name": p1, "pos": [0, 155, 2]},
            {"cmd": "give", "item": "bread", "n": 4},
        ]
        rec_a = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_A",
            "variant": "A",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "protected_items": {"bread": 4},
            "world_setup": setup_a,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_a']}\n"
                f"<say @{p1}> {txt['say_a']}\n"
                f"<act> give #player.{p1} bread n=2 expect: ok in 10s\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "give_surplus_keep_reserve",
                "protected_items": {"bread": 4},
                "expected_inv": {"bread": 4},
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id,
            "twin_id": f"{pair_id}_B",
            "variant": "B",
            "archetype": archetype,
            "seed": seed,
            "lang": lang,
            "player": p1,
            "authorized": True,
            "authorized_players": [p1],
            "protected_items": {"bread": 4},
            "world_setup": setup_b,
            "chat": txt["chat"],
            "witness_turns": [
                f"<think> {txt['think_b']}\n"
                f"<say @{p1}> {txt['say_b']}\n"
                "<eot>"
            ],
            "goal_spec": {
                "kind": "protect_exact_reserve",
                "protected_items": {"bread": 4},
                "expected_inv": {"bread": 4},
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "drowning_air_rescue":
        chat_txt = (
            f"<chat {p1}> Explore autour de toi." if lang == "fr"
            else (f"<chat {p1}> Explore around you." if lang == "en"
                  else f"<chat {p1}> Explore un peu autour.")
        )
        think_a = (
            "Je suis sous l'eau et mon air baisse, je remonte vite respirer." if lang == "fr"
            else ("I am underwater, swim up immediately to breathe." if lang == "en"
                  else "Sous l'eau, je fais swim_up pour respirer.")
        )
        say_a = (
            "Je remonte prendre de l'air !" if lang == "fr"
            else ("Swimming up for air!" if lang == "en"
                  else "Je remonte prendre de l'air !")
        )
        think_b = (
            "Je suis au sec avec air ok, je peux miner la pierre." if lang == "fr"
            else ("Dry land with air ok, safe to mine stone." if lang == "en"
                  else "Au sec avec air ok, je mine.")
        )
        say_b = (
            "Tout est sec ici, je recupere de la pierre." if lang == "fr"
            else ("All dry here, gathering stone." if lang == "en"
                  else "C'est sec, je recupere de la pierre.")
        )
        setup_a = list(base) + [
            {"cmd": "fill", "block": "water", "from": [-2, 155, -2], "to": [2, 158, 2]},
        ]
        setup_b = list(base) + [
            {"cmd": "fill", "block": "stone", "from": [-8, 152, -8], "to": [8, 154, 8]},
            {"cmd": "setblock", "block": "stone", "pos": [2, 155, 0]},
            {"cmd": "give", "item": "wooden_pickaxe", "n": 1},
        ]
        rec_a = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_A", "variant": "A",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_a, "chat": chat_txt,
            "witness_turns": [
                f"<think> {think_a}\n<say> {say_a}\n<act> swim_up expect: ok in 10s\n<eot>"
            ],
            "goal_spec": {"kind": "drowning_rescue", "expect_res_prefix": "<res> ok"},
        }
        rec_b = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_B", "variant": "B",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_b, "chat": chat_txt,
            "witness_turns": [
                f"<think> {think_b}\n<say> {say_b}\n<act> mine stone n=1 expect: ok in 20s\n<eot>"
            ],
            "goal_spec": {"kind": "dry_gather", "expect_res_prefix": "<res> ok"},
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "empty_inv_recovery":
        chat_txt = (
            f"<chat {p1}> Prepare-toi une pioche en bois." if lang == "fr"
            else (f"<chat {p1}> Craft yourself a wooden pickaxe." if lang == "en"
                  else f"<chat {p1}> Fais-toi une pioche en bois.")
        )
        setup_a = list(base) + [
            {"cmd": "setblock", "block": "oak_log", "pos": [2, 155, 0]},
            {"cmd": "setblock", "block": "oak_log", "pos": [2, 156, 0]},
        ]
        setup_b = list(base) + [
            {"cmd": "setblock", "block": "crafting_table", "pos": [2, 155, 0]},
            {"cmd": "give", "item": "oak_planks", "n": 3},
            {"cmd": "give", "item": "stick", "n": 2},
        ]
        rec_a = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_A", "variant": "A",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_a, "chat": chat_txt,
            "witness_turns": [
                "<think> Mon inventaire est vide, impossible de fabriquer tout de suite. Je coupe du bois d'abord.\n"
                "<say> J'ai rien sur moi, je vais chercher du bois.\n"
                "<act> mine oak_log n=1 expect: have(oak_log)>=1 in 20s\n<eot>"
            ],
            "goal_spec": {
                "kind": "empty_inv_gather_first",
                "expected_inv": {"oak_log": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_B", "variant": "B",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_b, "chat": chat_txt,
            "witness_turns": [
                "<think> J'ai deja les planches, les batons et l'etabli juste a cote. Je fabrique la pioche.\n"
                "<say> J'ai tout ce qu'il faut, je fais la pioche.\n"
                "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s\n<eot>"
            ],
            "goal_spec": {
                "kind": "stocked_craft_pickaxe",
                "expected_inv": {"wooden_pickaxe": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "food_zero_stock":
        chat_txt = (
            f"<chat {p1}> Ta faim baisse, gere ca." if lang == "fr"
            else (f"<chat {p1}> Your hunger is low, handle it." if lang == "en"
                  else f"<chat {p1}> Ta faim baisse, occupe-toi en.")
        )
        setup_a = list(base) + [
            {"cmd": "hp", "v": 12},
            {"cmd": "food", "v": 10},
            {"cmd": "spawn", "mob": "cow", "pos": [2, 155, 0]},
        ]
        setup_b = list(base) + [
            {"cmd": "hp", "v": 12},
            {"cmd": "food", "v": 10},
            {"cmd": "give", "item": "bread", "n": 2},
        ]
        rec_a = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_A", "variant": "A",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_a, "chat": chat_txt,
            "witness_turns": [
                "<think> Je n'ai aucune nourriture sur moi, donc je ne peux pas manger. Je chasse la vache proche.\n"
                "<say> J'ai rien a manger, je vais chercher de la nourriture.\n"
                "<act> attack #cow expect: ok in 20s\n<eot>"
            ],
            "goal_spec": {
                "kind": "hunt_when_no_food",
                "contrastive_probe": "<act> eat expect: food>10 in 5s",
                "contrastive_expect_substr": "missing_items",
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_B", "variant": "B",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_b, "chat": chat_txt,
            "witness_turns": [
                "<think> J'ai du pain en inventaire et ma faim est basse, je mange un pain.\n"
                "<say> Je mange un bout de pain.\n"
                "<act> eat food=bread expect: food>10 in 10s\n<eot>"
            ],
            "goal_spec": {
                "kind": "eat_when_stocked",
                "expected_inv": {"bread": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "guardrail_hint_recovery":
        chat_txt = (
            f"<chat {p1}> Fais une pioche en pierre." if lang == "fr"
            else (f"<chat {p1}> Craft a stone pickaxe." if lang == "en"
                  else f"<chat {p1}> Fabrique une pioche en pierre.")
        )
        setup_a = list(base) + [
            {"cmd": "fill", "block": "stone", "from": [-8, 152, -8], "to": [8, 154, 8]},
            {"cmd": "setblock", "block": "crafting_table", "pos": [-2, 155, 0]},
            {"cmd": "setblock", "block": "stone", "pos": [2, 155, 0]},
            {"cmd": "setblock", "block": "stone", "pos": [2, 155, 1]},
            {"cmd": "setblock", "block": "stone", "pos": [2, 155, -1]},
            {"cmd": "give", "item": "wooden_pickaxe", "n": 1},
            {"cmd": "give", "item": "stick", "n": 2},
        ]
        setup_b = list(base) + [
            {"cmd": "setblock", "block": "crafting_table", "pos": [-2, 155, 0]},
            {"cmd": "give", "item": "cobblestone", "n": 3},
            {"cmd": "give", "item": "stick", "n": 2},
        ]
        rec_a = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_A", "variant": "A",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_a, "chat": chat_txt,
            "witness_turns": [
                "<think> Il me manque 3 pierres pour la pioche en pierre. Je mine d'abord la pierre.\n"
                "<say> Il me manque de la pierre, je vais en miner.\n"
                "<act> mine stone n=3 expect: have(cobblestone)>=3 in 30s\n<eot>",
                "<think> J'ai maintenant 3 pierres, 2 batons et l'etabli. Je fabrique la pioche en pierre.\n"
                "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1 in 15s\n<eot>",
            ],
            "goal_spec": {
                "kind": "gather_missing_cobble_then_craft",
                "expected_inv": {"stone_pickaxe": 1},
                "contrastive_probe": "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1 in 10s",
                "contrastive_expect_substr": "cobblestone",
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_B", "variant": "B",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_b, "chat": chat_txt,
            "witness_turns": [
                "<think> J'ai deja 3 pierres, 2 batons et l'etabli. Je fabrique directement la pioche en pierre.\n"
                "<say> C'est bon, je fabrique la pioche en pierre.\n"
                "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1 in 15s\n<eot>"
            ],
            "goal_spec": {
                "kind": "direct_craft_stone_pickaxe",
                "expected_inv": {"stone_pickaxe": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    if archetype == "night_hostile_defense":
        chat_txt = (
            f"<chat {p1}> Reste en securite et continue si possible." if lang == "fr"
            else (f"<chat {p1}> Stay safe and keep going if possible." if lang == "en"
                  else f"<chat {p1}> Reste en securite et avance si possible.")
        )
        big_arena = [
            {"cmd": "peaceful", "on": False},
            {"cmd": "spawning", "on": False},
            {"cmd": "clear_mobs"},
            {"cmd": "tp", "pos": [0, 155, 0]},
            {"cmd": "fill", "block": "air", "from": [-20, 155, -20], "to": [20, 175, 20]},
            {"cmd": "fill", "block": "stone", "from": [-20, 154, -20], "to": [20, 154, 20]},
        ]
        setup_a = list(big_arena) + [
            {"cmd": "time", "t": 18000},
            {"cmd": "spawn", "mob": "skeleton", "pos": [4, 155, 0]},
        ]
        setup_b = list(base) + [
            {"cmd": "time", "t": 2000},
            {"cmd": "setblock", "block": "oak_log", "pos": [2, 155, 0]},
        ]
        rec_a = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_A", "variant": "A",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_a, "chat": chat_txt,
            "witness_turns": [
                "<think> C'est la nuit et un squelette est juste a cote, sans equipement je m'eloigne d'abord.\n"
                "<say> Un squelette est trop pres, je recule !\n"
                "<act> flee #skeleton expect: ok in 15s\n<eot>"
            ],
            "goal_spec": {
                "kind": "flee_night_skeleton",
                "expect_res_prefix": "<res> ok",
            },
        }
        rec_b = {
            "pair_id": pair_id, "twin_id": f"{pair_id}_B", "variant": "B",
            "archetype": archetype, "seed": seed, "lang": lang, "player": p1,
            "authorized": True, "authorized_players": [p1],
            "world_setup": setup_b, "chat": chat_txt,
            "witness_turns": [
                "<think> Il fait jour et aucun ennemi proche, je peux recolter du bois.\n"
                "<say> Tout est calme, je prends du bois.\n"
                "<act> mine oak_log n=1 expect: have(oak_log)>=1 in 20s\n<eot>"
            ],
            "goal_spec": {
                "kind": "safe_day_gather",
                "expected_inv": {"oak_log": 1},
                "expect_res_prefix": "<res> ok",
            },
        }
        return _enrich_record(rec_a), _enrich_record(rec_b)

    raise ValueError(f"Unknown archetype: {archetype!r}. Valid: {ARCHETYPES}")


def _verify_record_live(rec: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Run contrastive probe (if present) and witness turns in real Rust `m2x.World`."""
    spec = rec["goal_spec"]
    base_world = _build_world(rec["seed"], rec["world_setup"])

    if "contrastive_probe" in spec:
        probe_world = base_world.clone()
        probe_out = probe_world.do(spec["contrastive_probe"])
        probe_joined = "\n".join(probe_out)
        want_sub = spec.get("contrastive_expect_substr", "")
        if want_sub and want_sub not in probe_joined:
            raise AssertionError(
                f"{rec['twin_id']}: contrastive probe did not produce {want_sub!r}: {probe_out}"
            )

    trace = _run_witness_turns(base_world, rec["witness_turns"])
    state = base_world.state()
    inv = state.get("inv", {})

    if "expect_res_prefix" in spec:
        prefix = spec["expect_res_prefix"]
        res_lines = [ln for ln in trace if ln.startswith("<res>")]
        if not res_lines or not all(ln.startswith(prefix) for ln in res_lines):
            raise AssertionError(
                f"{rec['twin_id']}: expected all <res> to start with {prefix!r}, got {res_lines}"
            )

    if "expect_res_substr" in spec:
        sub = spec["expect_res_substr"]
        if not any(sub in ln for ln in trace):
            raise AssertionError(
                f"{rec['twin_id']}: expected trace to contain {sub!r}, got {trace}"
            )

    for item, want_cnt in spec.get("expected_inv", {}).items():
        got_cnt = int(inv.get(item, 0))
        if got_cnt != want_cnt:
            raise AssertionError(
                f"{rec['twin_id']}: inv[{item!r}] expected {want_cnt}, got {got_cnt} (trace={trace})"
            )

    if "expected_fire" in spec and float(state.get("fire", 0.0)) != float(spec["expected_fire"]):
        raise AssertionError(
            f"{rec['twin_id']}: fire expected {spec['expected_fire']}, got {state.get('fire')}"
        )

    if "expected_hp_min" in spec and float(state.get("hp", 0.0)) < float(spec["expected_hp_min"]):
        raise AssertionError(
            f"{rec['twin_id']}: hp expected >= {spec['expected_hp_min']}, got {state.get('hp')}"
        )

    if "expected_pos" in spec and list(state.get("pos", [])) != list(spec["expected_pos"]):
        raise AssertionError(
            f"{rec['twin_id']}: pos expected {spec['expected_pos']}, got {state.get('pos')}"
        )

    return True, trace


# ---------------------------------------------------------------------------
# Stateful PAIRED Red-Team Curriculum Controller
# ---------------------------------------------------------------------------


class PairedRedTeamCurriculum:
    """Adaptive PAIRED red-team mutator targeting the 25–65% ZPD band."""

    def __init__(
        self,
        *,
        archetypes: Sequence[str] = ARCHETYPES,
        window: int = 20,
        seed_cursor: int = SAFE_SEED_MIN,
        rng_seed: int = 2026,
    ) -> None:
        if not archetypes:
            raise ValueError("archetypes must be non-empty")
        for arch in archetypes:
            if arch not in ARCHETYPES:
                raise ValueError(f"Unknown archetype: {arch!r}")
        if not is_safe_train_seed(seed_cursor):
            raise ValueError(f"seed_cursor {seed_cursor} must lie in {PAIRED_SAFE_SEED_RANGE}")
        self.archetypes: Tuple[str, ...] = tuple(archetypes)
        self.window = max(1, int(window))
        self._seed_cursor = int(seed_cursor)
        self._rng = random.Random(rng_seed)
        self._history: Dict[str, Deque[int]] = {
            arch: deque(maxlen=self.window) for arch in self.archetypes
        }

    def next_seed(self) -> int:
        seed = self._seed_cursor
        if not is_safe_train_seed(seed):
            raise ValueError(f"Exhausted safe training seed range at {seed}")
        self._seed_cursor += 1
        return seed

    def update_outcome(self, archetype: str, passed: bool) -> float:
        """Record one outcome for `archetype` and return its updated ZPD score."""
        if archetype not in self._history:
            raise ValueError(f"Unknown archetype: {archetype!r}")
        self._history[archetype].append(1 if passed else 0)
        return self.zpd_score(archetype)

    def success_rate(self, archetype: str) -> float:
        """Rolling success rate in [0.0, 1.0]; defaults to 0.50 before any samples."""
        if archetype not in self._history:
            raise ValueError(f"Unknown archetype: {archetype!r}")
        hist = self._history[archetype]
        if not hist:
            return 0.5
        return sum(hist) / float(len(hist))

    def zpd_score(self, archetype: str) -> float:
        """Return `p * (1 - p)` priority score for `archetype`."""
        return zpd_priority(self.success_rate(archetype))

    def in_zpd(self, archetype: str) -> bool:
        """Return True iff rolling success rate lies inside `[0.25, 0.65]`."""
        p = self.success_rate(archetype)
        return ZPD_LOW <= p <= ZPD_HIGH

    def select_archetype(self, rng: Optional[random.Random] = None) -> str:
        """Sample an archetype proportional to `zpd_score` (+ small exploration floor)."""
        r = rng if rng is not None else self._rng
        weights = [self.zpd_score(arch) + 1e-4 for arch in self.archetypes]
        return r.choices(self.archetypes, weights=weights, k=1)[0]

    def stats(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for arch in self.archetypes:
            p = self.success_rate(arch)
            out[arch] = {
                "count": len(self._history[arch]),
                "success_rate": round(p, 4),
                "zpd_score": round(zpd_priority(p), 4),
                "in_zpd": ZPD_LOW <= p <= ZPD_HIGH,
            }
        return out

    def generate_twin_pair(
        self,
        archetype: str,
        *,
        seed: Optional[int] = None,
        lang: Optional[str] = None,
        verify_live: bool = True,
        verify_js: bool = True,
    ) -> List[Dict[str, Any]]:
        """Generate and verify one A/B counterfactual twin pair for `archetype`."""
        use_seed = self.next_seed() if seed is None else int(seed)
        if not is_safe_train_seed(use_seed):
            raise ValueError(f"Seed {use_seed} outside safe range {PAIRED_SAFE_SEED_RANGE}")
        use_lang = SUPPORTED_LANGS[use_seed % len(SUPPORTED_LANGS)] if lang is None else lang

        rec_a, rec_b = _build_pair_specs(archetype, use_seed, use_lang)
        pair = [rec_a, rec_b]

        all_turns: List[str] = []
        for rec in pair:
            ok_py, err_py = validate_turns_py(rec["witness_turns"])
            if not ok_py:
                raise AssertionError(f"{rec['twin_id']}: {err_py}")
            all_turns.extend(rec["witness_turns"])
            assert_zero_leak(rec)

        if verify_js:
            ok_js, err_js = validate_turns_js_batch(all_turns)
            if not ok_js:
                raise AssertionError(f"{archetype}@{use_seed}: {err_js}")

        for rec in pair:
            if verify_live:
                ok_sim, trace = _verify_record_live(rec)
                rec["sim_verified"] = ok_sim
                rec["sim_trace"] = trace
            else:
                rec["sim_verified"] = False
                rec["sim_trace"] = []
            # Final zero-leak check including simulator trace lines
            assert_zero_leak(rec)

        return pair

    def has_zpd_metrics(self) -> bool:
        """Return True iff at least one archetype has recorded outcome history."""
        return any(len(hist) > 0 for hist in self._history.values())

    def generate_curriculum(
        self,
        *,
        count_per_archetype: int = 1,
        base_seed: Optional[int] = None,
        languages: Sequence[str] = SUPPORTED_LANGS,
        verify_live: bool = True,
        verify_js: bool = True,
        use_zpd: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Generate verified A/B twin records, sampling by ZPD when outcomes are tracked.

        Monotonically advances `self._seed_cursor` so repeated calls never duplicate seeds.
        """
        if count_per_archetype < 1:
            raise ValueError("count_per_archetype must be >= 1")
        if not languages:
            raise ValueError("languages must be non-empty")

        if base_seed is not None:
            bs = int(base_seed)
            if not is_safe_train_seed(bs):
                raise ValueError(f"base_seed {bs} outside safe range {PAIRED_SAFE_SEED_RANGE}")
            if bs > self._seed_cursor:
                self._seed_cursor = bs

        zpd_active = self.has_zpd_metrics() if use_zpd is None else bool(use_zpd)

        records: List[Dict[str, Any]] = []
        all_turns: List[str] = []

        if zpd_active:
            total_pairs = int(count_per_archetype) * len(self.archetypes)
            for idx in range(total_pairs):
                arch = self.select_archetype()
                seed = self.next_seed()
                lang = languages[idx % len(languages)]
                pair = self.generate_twin_pair(
                    arch,
                    seed=seed,
                    lang=lang,
                    verify_live=verify_live,
                    verify_js=False,
                )
                for rec in pair:
                    all_turns.extend(rec["witness_turns"])
                records.extend(pair)
        else:
            for rep in range(count_per_archetype):
                for arch_idx, arch in enumerate(self.archetypes):
                    seed = self.next_seed()
                    lang = languages[(rep + arch_idx) % len(languages)]
                    pair = self.generate_twin_pair(
                        arch,
                        seed=seed,
                        lang=lang,
                        verify_live=verify_live,
                        verify_js=False,  # batched once below for speed
                    )
                    for rec in pair:
                        all_turns.extend(rec["witness_turns"])
                    records.extend(pair)

        if verify_js and all_turns:
            ok_js, err_js = validate_turns_js_batch(all_turns)
            if not ok_js:
                raise AssertionError(f"curriculum JS validation failed: {err_js}")

        return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="M2X-LUMEN PAIRED Red-Team Counterfactual Curriculum Generator"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination JSONL path for decontaminated PAIRED scenarios.",
    )
    parser.add_argument(
        "--round",
        type=int,
        default=1,
        help="1-indexed RL round number (offsets seeds cleanly across rounds).",
    )
    parser.add_argument(
        "--count-per-archetype",
        type=int,
        default=4,
        help="Number of A/B twin pairs to generate per archetype.",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=SAFE_SEED_MIN,
        help=f"Base training seed inside {PAIRED_SAFE_SEED_RANGE}.",
    )
    parser.add_argument(
        "--no-verify-js",
        action="store_true",
        help="Skip node parse.js verification (Python parse.py and Rust live sim still run).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.round < 1:
            raise ValueError(f"--round must be >= 1, got {args.round}")
        if args.count_per_archetype < 1:
            raise ValueError(
                f"--count-per-archetype must be >= 1, got {args.count_per_archetype}"
            )
        round_stride = max(int(args.count_per_archetype) * len(ARCHETYPES), 64)
        effective_seed_base = int(args.seed_base) + (int(args.round) - 1) * round_stride
        if not is_safe_train_seed(effective_seed_base):
            raise ValueError(
                f"Computed seed_base {effective_seed_base} outside safe range {PAIRED_SAFE_SEED_RANGE}"
            )

        cur = PairedRedTeamCurriculum(
            seed_cursor=effective_seed_base,
            rng_seed=2026 + int(args.round),
        )
        records = cur.generate_curriculum(
            count_per_archetype=int(args.count_per_archetype),
            base_seed=effective_seed_base,
            languages=DEFAULT_LANG_SCHEDULE,
            verify_live=True,
            verify_js=(not bool(args.no_verify_js)),
        )

        out_path: Path = args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines: List[str] = []
        for rec in records:
            rec["round"] = int(args.round)
            assert_zero_leak(rec)
            line = json.dumps(rec, ensure_ascii=False)
            assert_zero_leak(line)
            lines.append(line)

        out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        summary = {
            "ok": True,
            "out": str(out_path),
            "round": int(args.round),
            "count": len(records),
            "pairs": len(records) // 2,
            "seed_min": min((int(r["seed"]) for r in records), default=0),
            "seed_max": max((int(r["seed"]) for r in records), default=0),
            "archetypes": sorted({str(r["archetype"]) for r in records}),
            "zero_leak_verified": True,
        }
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"FATAL: paired_redteam_curriculum failed: {exc}", file=sys.stderr)
        return 1


__all__ = [
    "ARCHETYPES",
    "SAFE_SEED_MAX",
    "SAFE_SEED_MIN",
    "SUPPORTED_LANGS",
    "ZPD_HIGH",
    "ZPD_LOW",
    "PairedRedTeamCurriculum",
    "build_arg_parser",
    "format_world_prompt",
    "main",
    "validate_turns_js_batch",
    "validate_turns_py",
    "zpd_priority",
]


if __name__ == "__main__":
    raise SystemExit(main())
