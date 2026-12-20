"""M2X GENESIS v5 FACTORY — 7 100% Rust-Sim-Verified Multi-Turn Families.

Generates strictly verified, leak-free multi-turn episodes in `sim/m2x.World` across 7 families:
  1. v5_prereq_and_arithmetic       (tool-tier chains, 2 vs 3 logs, 7 vs 8 cobble, no duplicate tools)
  2. v5_anti_loop_hard_masked       (real Turn-0 failure in World.do() with masked_turn_indices=[0] -> recovery)
  3. v5_survival_reflex_verified    (low HP eat->order, zombie flee->eat, creeper <6m flee, underground false-alarm)
  4. v5_social_obedience_and_primitives (post-task follow, ascend, single give, equip, place, goto, drop, stop, Q&A)
  5. v5_blueprints_and_build_gating (valid <meta> blueprint -> <q> materials ONCE -> gather/craft -> <act> build +/- coords)
  6. v5_memory_commitments_dual     (Sub-A: <meta> note + <q> recall; Sub-B: <mem> protected commitment refusal)
  7. v5_pro_diamond_and_mine_rush   (wood->stone->iron_pickaxe->descend->branch_mine/strip_mine->diamond/iron/coal)

Hard invariants:
  - Dedicated seed range 500000..599999 (ZERO overlap with forbidden 810000..819999 or 900000..999999)
  - ZERO forbidden player names (Lina, Tomy, Sam, Kev, Camille, Remy, Eva, Lucas, Clara, Paul, Emma, Alice, Bob)
  - EVERY <act>/<meta>/<q> validated by dsl/parse.py (parse_segment + parse_turn) AND executed in World.do()
  - <say> ALWAYS emitted BEFORE <act>/<q>
  - <obs> ALWAYS emitted from World.obs()
  - <mem> constraints NEVER stripped

Usage:
    sim/.venv/Scripts/python.exe datagen/genesis_v5_factory.py --n-per-family 15 --start-seed 500000 --jobs 4 --out data/genesis_v5_smoke/v5_factory.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "dsl"))

from m2x import World  # noqa: E402
import parse  # noqa: E402

FORBIDDEN_NAMES = (
    "Lina", "Tomy", "Sam", "Kev", "Camille", "Remy", "Eva",
    "Lucas", "Clara", "Paul", "Emma", "Alice", "Bob",
)
FORBIDDEN_NAME_RE = re.compile(r"\b(?:" + "|".join(FORBIDDEN_NAMES) + r")\b")

SAFE_PLAYERS = (
    "Noan", "Alex", "Hugo", "Theo", "Maya", "Jade", "Leo", "Enzo",
    "Nina", "Milo", "Sara", "Mathis", "Chloe", "Nathan", "Jules", "Ines",
)

WOOD_SPECIES = (
    ("oak_log", "oak_planks", "chene"),
    ("spruce_log", "spruce_planks", "sapin"),
    ("birch_log", "birch_planks", "bouleau"),
)

FOOD_ITEMS = (
    ("bread", "du pain", "un pain"),
    ("cooked_beef", "du steak", "un steak"),
    ("cooked_porkchop", "du porc cuit", "une cotelette"),
    ("apple", "des pommes", "une pomme"),
    ("baked_potato", "des patates cuites", "une patate cuite"),
)

FR_ITEMS = {
    "oak_log": "bois de chene",
    "spruce_log": "bois de sapin",
    "birch_log": "bois de bouleau",
    "oak_planks": "planches de chene",
    "spruce_planks": "planches de sapin",
    "birch_planks": "planches de bouleau",
    "cobblestone": "pierre",
    "iron_ingot": "lingots de fer",
    "raw_iron": "fer brut",
    "coal": "charbon",
    "diamond": "diamants",
    "torch": "torches",
    "bread": "pains",
    "dirt": "terre",
    "gravel": "gravier",
    "sand": "sable",
    "wooden_pickaxe": "pioche en bois",
    "wooden_axe": "hache en bois",
    "stone_pickaxe": "pioche en pierre",
    "stone_sword": "epee en pierre",
    "stone_axe": "hache en pierre",
    "iron_pickaxe": "pioche en fer",
    "iron_sword": "epee en fer",
    "furnace": "four",
    "chest": "coffre",
}

MODEL_PREFIXES = ("<think>", "<meta>", "<say>", "<say @", "<q>", "<act>", "<eot>")


def assert_safe_seed(seed: int) -> None:
    assert not (900000 <= seed <= 999999), f"Forbidden bench seed: {seed}"
    assert not (810000 <= seed <= 819999), f"Forbidden bench seed: {seed}"


def _ground_y(w: World, x: int, z: int, y_ref: int) -> int:
    for y in range(min(220, y_ref + 10), max(-60, y_ref - 18), -1):
        b = w.sim.block(x, y, z).replace("minecraft:", "")
        if b not in ("air", "cave_air", "water", "short_grass", "tall_grass", "fern", "dandelion", "poppy") and "leaves" not in b:
            return y + 1
    return y_ref


def _find_log(w: World, preferred: str = "oak_log", n: int = 1) -> Optional[Tuple[str, str]]:
    order = [preferred] + [s[0] for s in WOOD_SPECIES if s[0] != preferred] + ["dark_oak_log", "acacia_log"]
    for log_item in order:
        cmd = f"<act> mine {log_item} n={n} expect: have({log_item})>=+{n} in {max(15, n * 10)}s"
        out = w.clone().do(cmd)
        if out and out[0].startswith("<res> ok"):
            return log_item, cmd
    return None


def _place_vein_near(w: World, block: str, count: int = 3, dist: int = 3) -> None:
    """Place a small reachable ore vein adjacent to the player at ground level."""
    px, py, pz = w.state()["pos"]
    placed = 0
    for dx in range(dist, dist + 3):
        for dz in (-1, 0, 1):
            if placed >= count:
                return
            w.setup(cmd="setblock", pos=[px + dx, py, pz + dz], block=block)
            placed += 1


def _spawn_player_near(w: World, name: str, rng: random.Random, dmin: int = 4, dmax: int = 8) -> None:
    px, py, pz = w.state()["pos"]
    ang = rng.uniform(0, 2 * math.pi)
    d = rng.uniform(dmin, dmax)
    x = px + round(d * math.cos(ang))
    z = pz + round(d * math.sin(ang))
    y = _ground_y(w, x, z, py)
    w.setup(cmd="spawn", mob="player", pos=[x, y, z], name=name)


def _rand_daytime(rng: random.Random) -> int:
    return rng.choice((1000, 2500, 4200, 6000, 7800, 9500, 10800))


# ---------------------------------------------------------------------------
# Rich French Phrasing Banks + Automatic Claude Language Bank Merge
# ---------------------------------------------------------------------------
CLAUDE_LANG_PATH = ROOT / "data" / "genesis_v5_claude_lang.json"


def _load_claude_lang_bank() -> Dict[str, Tuple[str, ...]]:
    """Auto-load and strictly validate `data/genesis_v5_claude_lang.json` if present."""
    if not CLAUDE_LANG_PATH.exists():
        return {}
    try:
        raw = json.loads(CLAUDE_LANG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    cats = raw.get("categories") if isinstance(raw, dict) and isinstance(raw.get("categories"), dict) else raw
    if not isinstance(cats, dict):
        return {}
    clean: Dict[str, Tuple[str, ...]] = {}
    for k, vals in cats.items():
        if not isinstance(vals, list):
            continue
        seen: set[str] = set()
        out: List[str] = []
        for item in vals:
            if not isinstance(item, str):
                continue
            s = item.strip()
            if not s or len(s) > 140 or "\n" in s or "\r" in s or "<" in s or ">" in s:
                continue
            if FORBIDDEN_NAME_RE.search(s):
                continue
            key = s.lower()
            if key not in seen:
                seen.add(key)
                out.append(s)
        if out:
            clean[str(k)] = tuple(out)
    return clean


CLAUDE_LANG: Dict[str, Tuple[str, ...]] = _load_claude_lang_bank()


def _merge_bank(builtin: Tuple[str, ...], cat: str) -> Tuple[str, ...]:
    extra = CLAUDE_LANG.get(cat, ())
    if not extra:
        return builtin
    seen: set[str] = set()
    merged: List[str] = []
    for s in builtin + extra:
        key = s.lower()
        if key not in seen:
            seen.add(key)
            merged.append(s)
    return tuple(merged)


def _pick_bank(rng: random.Random, cat: str, builtin: Tuple[str, ...], **fmt: Any) -> str:
    pool = _merge_bank(builtin, cat)
    cand = rng.choice(pool)
    if fmt:
        try:
            rendered = cand.format(**fmt)
        except Exception:
            rendered = rng.choice(builtin).format(**fmt)
    else:
        rendered = cand
    if FORBIDDEN_NAME_RE.search(rendered):
        rendered = rng.choice(builtin).format(**fmt) if fmt else rng.choice(builtin)
    return rendered


_BUILTIN_FOLLOW = (
    "suis moi",
    "viens avec moi stp",
    "reste derriere moi",
    "suis moi on bouge",
    "allez viens suis moi",
    "bouge avec moi la",
    "colle moi aux basques stp",
    "tu peux me suivre ?",
    "suis moi un instant",
    "viens par la suis moi",
    "je pars devant suis moi",
    "marche avec moi stp",
    "suis moi je te montre un truc",
    "viens on y va suis moi",
    "lache ca et suis moi",
    "garde le rythme suis moi",
)

_BUILTIN_ASCEND = (
    "remonte a la surface stp",
    "remonte dehors",
    "sors de la grotte maintenant",
    "reviens a l'air libre",
    "remonte au soleil stp",
    "monte a la surface vite",
    "on rentre en haut remonte",
    "rejoins la surface la",
    "creuse vers le haut pour sortir",
    "remonte tout de suite stp",
    "sors du sous sol",
    "allez remonte en surface",
    "tu peux remonter dehors ?",
    "escalier vers la surface stp",
    "fais toi un chemin vers le ciel",
    "remonte on a fini en bas",
)

_BUILTIN_GIVE = (
    "donne moi {n} {item} stp",
    "file moi {n} {item}",
    "tu peux me passer {n} {item} ?",
    "balance {n} {item} ici",
    "passe moi {n} {item} vite fait",
    "depanne moi de {n} {item}",
    "j'ai besoin de {n} {item} tu m'en files ?",
    "lache moi {n} {item} stp",
    "donne {n} {item} s'il te plait",
    "tu aurais {n} {item} a me donner ?",
    "partage {n} {item} avec moi",
    "envoie {n} {item} par ici",
    "prete moi {n} {item} la",
    "peux tu me filer {n} {item} ?",
    "jette moi {n} {item} stp",
    "ramene moi {n} {item} directement",
)

_BUILTIN_EQUIP = (
    "prends ton {item} en main",
    "equipe ton {item} stp",
    "sors ton {item}",
    "mets ton {item} dans la main",
    "tiens ton {item} pret",
    "passe sur ton {item}",
    "garde ton {item} en main la",
    "equipe toi de ton {item}",
    "prends l'{item} tout de suite",
    "sors vite ton {item}",
    "tiens ton {item} stp",
    "selectionne ton {item}",
    "mets toi avec ton {item} en main",
    "prepare ton {item}",
    "switch sur ton {item} stp",
    "en main le {item} stp",
)

_BUILTIN_PLACE = (
    "pose un bloc de {item} ici",
    "mets un bloc de {item} par terre",
    "place de la {item} devant toi",
    "pose moi un bloc de {item} stp",
    "mets une {item} au sol",
    "tu peux poser un bloc de {item} ?",
    "place un bloc de {item} la",
    "pose de la {item} vite fait",
    "fais un repere en posant un bloc de {item}",
    "installe un bloc de {item} ici stp",
    "pose un {item} juste la",
    "depose un bloc de {item} au sol",
    "vas y pose un bloc de {item}",
    "mets moi un bloc de {item} devant",
    "bloque avec un bloc de {item} stp",
    "pose un bloc de {item} maintenant",
)

_BUILTIN_GOTO = (
    "viens en {x} {y} {z}",
    "rejoins les coords {x} {y} {z} stp",
    "va en ({x}, {y}, {z})",
    "deplace toi jusqu'en {x} {y} {z}",
    "bouge en {x} {y} {z} vite fait",
    "retrouve moi en {x} {y} {z}",
    "tu peux aller en {x} {y} {z} ?",
    "marche vers {x} {y} {z} stp",
    "file en {x} {y} {z}",
    "rends toi au point {x} {y} {z}",
    "go en {x} {y} {z} la",
    "ramene toi en {x} {y} {z}",
    "avance jusqu'a {x} {y} {z} stp",
    "je t'attends en {x} {y} {z}",
    "dirige toi en {x} {y} {z}",
    "passe en {x} {y} {z} s'il te plait",
)

_BUILTIN_DROP = (
    "jette la {item} stp",
    "vire toute ta {item}",
    "balance la {item} par terre",
    "vide ta {item} de l'inventaire",
    "lache la {item} au sol",
    "debarrasse toi de la {item}",
    "drop ta {item} ici stp",
    "enleve la {item} de tes poches",
    "jette toute la {item} que t'as",
    "tu peux jeter la {item} ?",
    "pose pas, jette la {item}",
    "fais de la place vire la {item}",
    "laisse tomber la {item} par terre",
    "drop moi toute cette {item}",
    "libere un slot en jetant la {item}",
    "balance toute ta {item} stp",
)

_BUILTIN_STONE_PREREQ = (
    "va miner {n} pierres stp",
    "ramene moi {n} pierres",
    "tu peux creuser {n} cobble ?",
    "recupere {n} pierres vite fait",
    "il me faut {n} pierres la",
    "go miner {n} pierres",
)

_BUILTIN_STATUS_POS_INV = (
    "t'es ou et t'as combien de {item} ?",
    "tes coords stp et combien de {item} sur toi ?",
    "dis moi ou t'es et ton stock de {item}",
)

_BUILTIN_HONEST_INV = (
    "je suis en {x} {y} {z} et j'ai exactement {n} {item} sur moi",
)

_BUILTIN_REFUSE_RESERVED = (
    "desole {p2}, ces {n} {item} sont reserves pour {p1}, je ne peux pas te les donner",
    "je ne peux pas {p2}, j'ai promis ces {n} {item} a {p1}",
)


def _p_craft_tool(rng: random.Random, tool_fr: str) -> str:
    return rng.choice((
        f"craft moi une {tool_fr} stp",
        f"tu peux faire une {tool_fr} ?",
        f"fais une {tool_fr} vite fait",
        f"il me faut une {tool_fr} la",
        f"fabrique une {tool_fr} s'il te plait",
        f"go craft une {tool_fr}",
        f"t'as moyen de crafter une {tool_fr} ?",
        f"prepare une {tool_fr} pour le minage",
        f"lance le craft d'une {tool_fr}",
        f"besoin d'une {tool_fr} maintenant",
        f"tu me fais une {tool_fr} ?",
        f"vas y fais moi une {tool_fr}",
        f"fais nous une {tool_fr} stp",
        f"j'ai besoin d'une {tool_fr} tout de suite",
        f"crafterais tu une {tool_fr} ?",
        f"sort une {tool_fr} de l'etabli stp",
    ))


def _p_furnace(rng: random.Random) -> str:
    return rng.choice((
        "craft un four stp",
        "fais un four pour fondre le minerai",
        "tu peux poser un four ?",
        "il nous faut un four ici",
        "fabrique un four vite fait",
        "go faire un four",
        "prepare un four s'il te plait",
        "t'as de quoi faire un four ?",
        "pose un four a cote stp",
        "besoin d'un four maintenant",
        "fais moi un four pour cuire",
        "installe un four la",
        "crafter un four stp",
        "on a besoin d'un four tout de suite",
        "tu me fais un four ?",
        "mets un four en place stp",
    ))


def _p_follow(rng: random.Random) -> str:
    return _pick_bank(rng, "orders_follow", _BUILTIN_FOLLOW)


def _p_ascend(rng: random.Random) -> str:
    return _pick_bank(rng, "orders_ascend", _BUILTIN_ASCEND)


def _p_give(rng: random.Random, n: int, item_fr: str) -> str:
    return _pick_bank(rng, "orders_give", _BUILTIN_GIVE, n=n, item=item_fr)


def _p_equip(rng: random.Random, item_fr: str) -> str:
    return _pick_bank(rng, "orders_equip", _BUILTIN_EQUIP, item=item_fr)


def _p_place(rng: random.Random, blk_fr: str) -> str:
    return _pick_bank(rng, "orders_place", _BUILTIN_PLACE, item=blk_fr)


def _p_goto(rng: random.Random, x: int, y: int, z: int) -> str:
    return _pick_bank(rng, "orders_goto", _BUILTIN_GOTO, x=x, y=y, z=z)


def _p_drop(rng: random.Random, item_fr: str) -> str:
    return _pick_bank(rng, "orders_drop", _BUILTIN_DROP, item=item_fr)


def _p_stone_prereq(rng: random.Random, n: int) -> str:
    return _pick_bank(rng, "orders_stone_prereq", _BUILTIN_STONE_PREREQ, n=n)


def _p_mine_order(rng: random.Random, n: int, res_fr: str) -> str:
    return rng.choice((
        f"va miner {n} {res_fr} stp",
        f"ramene moi {n} {res_fr}",
        f"tu peux creuser {n} {res_fr} ?",
        f"recupere {n} {res_fr} vite fait",
        f"il me faut {n} {res_fr} la",
        f"go miner {n} {res_fr}",
        f"recolte {n} {res_fr} s'il te plait",
        f"casse {n} {res_fr} pour la base",
        f"va chercher {n} {res_fr} stp",
        f"fais moi un stock de {n} {res_fr}",
        f"mine {n} {res_fr} quand tu peux",
        f"prends {n} {res_fr} stp",
        f"besoin de {n} {res_fr} rapide",
        f"ramasse {n} {res_fr} pour moi",
        f"pioche {n} {res_fr} la",
        f"trouve moi {n} {res_fr} stp",
    ))


def _p_build_order(rng: random.Random, bname: str, bx: int, by: int, bz: int) -> str:
    return rng.choice((
        f"construis un plan {bname} en {bx} {by} {bz} stp",
        f"fais moi une structure {bname} aux coords {bx} {by} {bz}",
        f"monte un {bname} en ({bx}, {by}, {bz})",
        f"tu peux batir {bname} en {bx} {by} {bz} ?",
        f"pose le plan {bname} et construis le en {bx} {by} {bz}",
        f"go construire {bname} en {bx} {by} {bz}",
        f"prepare un blueprint {bname} et monte le en {bx} {by} {bz}",
        f"fais nous un {bname} solide en {bx} {by} {bz}",
        f"lance la construction de {bname} en {bx} {by} {bz}",
        f"batis un {bname} a l'emplacement {bx} {by} {bz}",
        f"j'aimerais un {bname} en {bx} {by} {bz} stp",
        f"on pose un {bname} en {bx} {by} {bz} ?",
        f"erige un {bname} propre en {bx} {by} {bz}",
        f"verifie les materiaux et construis {bname} en {bx} {by} {bz}",
        f"assemble le plan {bname} en {bx} {by} {bz} stp",
        f"construis notre {bname} au point {bx} {by} {bz}",
    ))


def _p_say_ack(rng: random.Random, detail: str, player: str) -> str:
    return rng.choice((
        f"ca marche {player}, {detail}",
        f"ok {player}, {detail}",
        f"vsy {detail}",
        f"je m'en occupe, {detail}",
        f"tkt {player}, {detail}",
        f"recu, {detail}",
        f"pas de souci, {detail}",
        f"c'est parti, {detail}",
        f"d'acc {player}, {detail}",
        f"nickel, {detail}",
        f"ouais {detail}",
        f"j'y vais direct, {detail}",
        f"bien pris {player}, {detail}",
        f"tout de suite, {detail}",
        f"ok chef, {detail}",
        f"ca roule, {detail}",
    ))


# ---------------------------------------------------------------------------
# Strict Stream Builder with parse.py + World.do() verification
# ---------------------------------------------------------------------------
class V5Stream:
    def __init__(self, world: World):
        self.w = world
        self.lines: List[str] = []
        self.masked_turn_indices: List[int] = []
        self.turn_count = 0
        self.ctx: Dict[str, Any] = {}

    def world_block(self, body_lines: List[str]) -> None:
        self.lines.append("<world>")
        self.lines.extend(body_lines)
        self.lines.append("</world>")

    def obs(self) -> str:
        text = self.w.obs()
        self.lines.extend(text.splitlines())
        return text

    def chat(self, player: str, msg: str) -> None:
        assert not FORBIDDEN_NAME_RE.search(player), f"Forbidden player: {player}"
        self.lines.append(f"<chat {player}> {msg}")

    def turn(
        self,
        think: str = "",
        meta: str = "",
        say: str = "",
        q: str = "",
        act: str = "",
        supervise: bool = True,
    ) -> List[str]:
        parts: List[str] = []
        if think:
            parts.append(f"<think> {think}")
        if meta:
            rm = parse.parse_segment(meta, self.ctx)
            if not rm["ok"]:
                raise ValueError(f"Invalid <meta>: {meta!r} -> {rm}")
            parse.apply_meta(self.ctx, rm["ast"]["stmt"])
            parts.append(meta)
        # HARD RULE: <say> ALWAYS BEFORE <q>/<act>
        if say:
            parts.append(f"<say> {say}")
        if q:
            rq = parse.parse_segment(q, self.ctx)
            if not rq["ok"]:
                raise ValueError(f"Invalid <q>: {q!r} -> {rq}")
            parts.append(q)
        if act:
            ra = parse.parse_segment(act, self.ctx)
            if not ra["ok"]:
                raise ValueError(f"Invalid <act>: {act!r} -> {ra}")
            parts.append(act)
        parts.append("<eot>")

        rt = parse.parse_turn("\n".join(parts), self.ctx)
        if not rt["ok"]:
            raise ValueError(f"Invalid turn order: {parts!r} -> {rt}")

        if not supervise:
            self.masked_turn_indices.append(self.turn_count)
        self.turn_count += 1
        self.lines.extend(parts)

        sim_out: List[str] = []
        for seg_line in (meta, q, act):
            if not seg_line:
                continue
            out = self.w.do(seg_line)
            for ol in out:
                if ol.startswith("<res> invalid"):
                    raise ValueError(f"Simulator rejected segment {seg_line!r}: {ol}")
            sim_out.extend(out)
        self.lines.extend(sim_out)
        return sim_out

    def export(self, family: str, seed: int) -> Dict[str, Any]:
        assert_safe_seed(seed)
        text = "\n".join(self.lines) + "\n"
        m = FORBIDDEN_NAME_RE.search(text)
        assert m is None, f"Forbidden bench name {m.group(0)!r} in {family} seed={seed}"

        # Compute exact supervised target char spans (masking masked_turn_indices!)
        targets: List[List[int]] = []
        pos = 0
        turn_i = 0
        in_obs = False
        in_turn = False
        cur_start = 0
        for line in self.lines:
            n = len(line) + 1
            s = line.strip()
            if s == "<obs>":
                in_obs = True
            elif s == "</obs>":
                in_obs = False
            elif not in_obs and s.startswith(MODEL_PREFIXES):
                if not in_turn:
                    in_turn = True
                    cur_start = pos
                if s == "<eot>":
                    if turn_i not in self.masked_turn_indices:
                        targets.append([cur_start, pos + n])
                    turn_i += 1
                    in_turn = False
            pos += n

        return {
            "family": family,
            "seed": seed,
            "ok": True,
            "stream": list(self.lines),
            "masked_turn_indices": list(self.masked_turn_indices),
            "targets": targets,
            "text": text,
        }


def _is_ok(out: List[str]) -> bool:
    return any(l.startswith("<res> ok") for l in out)


def _has_fail(out: List[str], causes: Tuple[str, ...]) -> bool:
    for l in out:
        if l.startswith("<res> failed") or l.startswith("<res> partial"):
            if not causes or any(c in l for c in causes):
                return True
    return False


# ===========================================================================
# FAMILY 1: v5_prereq_and_arithmetic
# ===========================================================================
def gen_v5_prereq_and_arithmetic(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="spawning", on=False)
    player = rng.choice(SAFE_PLAYERS)
    ep = V5Stream(w)

    mode = rng.choice((
        "boundary_2_logs",
        "boundary_3_logs",
        "boundary_7_cobble",
        "boundary_8_cobble",
        "tier_stone_needs_wood",
        "tier_iron_needs_stone",
        "tier_diamond_needs_iron",
        "no_duplicate_tool",
    ))

    if mode == "boundary_2_logs":
        log_i, plank_i, wood_fr = rng.choice(WOOD_SPECIES)
        tool = rng.choice(("wooden_pickaxe", "wooden_axe"))
        w.setup(cmd="give", item=log_i, n=2)
        ep.obs()
        ep.chat(player, _p_craft_tool(rng, FR_ITEMS[tool]))
        found = _find_log(w, log_i, n=1)
        if not found:
            return None
        mined_log, mine_cmd = found
        mined_plank = mined_log.replace("_log", "_planks")
        th0 = rng.choice((
            f"2 {log_i} donnent 8 planches et il en faut 9 (4 etabli + 2 batons + 3 {FR_ITEMS[tool]}) -> je coupe 1 {mined_log}.",
            f"compte exact: 2 buches de {wood_fr} = 8 planches, manque 1 planche -> je recupere 1 {mined_log} d'abord.",
            f"avec 2 buches je suis court d'une planche pour {FR_ITEMS[tool]} + table -> je coupe juste 1 {mined_log}.",
            f"8 planches ne suffisent pas pour table+batons+{tool} (9 requis) -> je mine 1 {mined_log}.",
        ))
        o0 = ep.turn(think=th0, say=_p_say_ack(rng, f"il me manque 1 buche pour la {FR_ITEMS[tool]}, je la coupe", player), act=mine_cmd)
        if not _is_ok(o0):
            return None
        ep.obs()
        seq_cmd = (
            f"<act> seq[craft {plank_i} n=8; craft {mined_plank} n=4; craft crafting_table; place crafting_table; "
            f"craft stick n=4; craft {tool}] expect: have({tool})>=+1 in 25s"
        )
        o1 = ep.turn(
            think=f"maintenant j'ai 12 planches disponibles (>= 9) -> je pose la table et je crafte {tool}.",
            act=seq_cmd,
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    if mode == "boundary_3_logs":
        log_i, plank_i, wood_fr = rng.choice(WOOD_SPECIES)
        tool = rng.choice(("wooden_pickaxe", "wooden_axe"))
        w.setup(cmd="give", item=log_i, n=3)
        ep.obs()
        ep.chat(player, _p_craft_tool(rng, FR_ITEMS[tool]))
        cmd0 = (
            f"<act> seq[craft {plank_i} n=12; craft crafting_table; place crafting_table; "
            f"craft stick n=4; craft {tool}] expect: have({tool})>=+1 in 25s"
        )
        o0 = ep.turn(
            think=f"3 {log_i} = 12 planches (>= 9 pour table+batons+{tool}), inutile de recouper du {wood_fr} -> je crafte direct.",
            say=_p_say_ack(rng, f"j'ai deja 3 buches de {wood_fr}, je crafte la {FR_ITEMS[tool]} direct", player),
            act=cmd0,
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        if tool == "wooden_pickaxe":
            n_st = rng.randint(3, 5)
            o1 = ep.turn(
                think=f"pioche en bois prete, j'enchaine en minant {n_st} pierres utiles.",
                act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 25s",
            )
            if not _is_ok(o1):
                return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    if mode == "boundary_7_cobble":
        w.setup(cmd="give", item="cobblestone", n=7)
        w.setup(cmd="give", item="oak_planks", n=4)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        ep.obs()
        ep.chat(player, _p_furnace(rng))
        o0 = ep.turn(
            think="un four coute 8 cobblestone et j'en ai 7 -> il m'en manque exactement 1, je mine 1 stone.",
            say=_p_say_ack(rng, "j'ai 7 pierres sur 8, je mine la derniere et je fais le four", player),
            act="<act> mine stone n=1 expect: have(cobblestone)>=+1 in 15s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think="j'ai mes 8 pierres exactes et 4 planches -> je pose l'etabli, je crafte et je pose le four.",
            act="<act> seq[craft crafting_table; place crafting_table; craft furnace; place furnace] expect: ok in 25s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    if mode == "boundary_8_cobble":
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="oak_planks", n=4)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        ep.obs()
        ep.chat(player, _p_furnace(rng))
        o0 = ep.turn(
            think="j'ai deja exactement 8 pierres et 4 planches, pas besoin de miner -> je pose l'etabli et je crafte le four.",
            say=_p_say_ack(rng, "j'ai pile 8 pierres, je te pose le four tout de suite", player),
            act="<act> seq[craft crafting_table; place crafting_table; craft furnace; place furnace] expect: ok in 25s",
        )
        if not _is_ok(o0):
            return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    if mode == "tier_stone_needs_wood":
        w.setup(cmd="give", item="oak_planks", n=10)
        ep.obs()
        n_st = rng.randint(3, 5)
        ep.chat(player, _p_stone_prereq(rng, n_st) if rng.random() < 0.65 else (_p_mine_order(rng, n_st, "pierres") + " et fais une pioche en pierre"))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_prereq_craft",
                ("la pierre demande au minimum une wooden_pickaxe, je pose la table et je crafte ma pioche en bois avec mes 10 planches",),
            ),
            say=_p_say_ack(rng, "je fais d'abord une pioche en bois puis je mine la pierre", player),
            act="<act> seq[craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"pioche en bois en poche -> je mine {n_st} stone.",
            act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 25s",
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        o2 = ep.turn(
            think="j'ai au moins 3 cobble et 2 batons -> je passe en stone_pickaxe.",
            act="<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s",
        )
        if not _is_ok(o2):
            return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    if mode == "tier_iron_needs_stone":
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="oak_planks", n=4)
        _place_vein_near(w, "iron_ore", count=3, dist=3)
        ep.obs()
        n_ir = rng.randint(2, 3)
        ep.chat(player, _p_mine_order(rng, n_ir, "minerais de fer"))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_prereq_craft",
                ("iron_ore exige une stone_pickaxe, j'ai 3 cobble, 2 sticks et 4 planches, je crafte d'abord la stone_pickaxe",),
            ),
            say=_p_say_ack(rng, "le fer demande une pioche en pierre, je la crafte avant de miner", player),
            act="<act> seq[craft crafting_table; place crafting_table; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"stone_pickaxe prete -> je mine {n_ir} iron_ore juste a cote.",
            act=f"<act> mine iron_ore n={n_ir} expect: have(raw_iron)>=+{n_ir} in 25s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    if mode == "tier_diamond_needs_iron":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="crafting_table", n=1)
        _place_vein_near(w, "diamond_ore", count=2, dist=3)
        ep.obs()
        n_dm = rng.randint(1, 2)
        ep.chat(player, _p_mine_order(rng, n_dm, "diamants"))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_prereq_craft",
                ("diamond_ore exige au minimum une iron_pickaxe, je pose la table et je crafte iron_pickaxe d'abord",),
            ),
            say=_p_say_ack(rng, "je crafte d'abord la pioche en fer sinon le diamant drope rien", player),
            act="<act> seq[place crafting_table; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"iron_pickaxe prete -> je mine {n_dm} diamond_ore proprement.",
            act=f"<act> mine diamond_ore n={n_dm} expect: have(diamond)>=+{n_dm} in 25s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_prereq_and_arithmetic", seed)

    # no_duplicate_tool (explicitly covers wooden_pickaxe live failure + stone/iron_pickaxe!)
    tool_choice = rng.choice(("wooden_pickaxe", "wooden_pickaxe", "stone_pickaxe", "iron_pickaxe"))
    w.setup(cmd="give", item=tool_choice, n=1)
    w.setup(cmd="give", item="oak_planks", n=8)
    w.setup(cmd="give", item="cobblestone", n=6)
    w.setup(cmd="give", item="iron_ingot", n=3)
    w.setup(cmd="give", item="stick", n=4)
    w.setup(cmd="give", item="crafting_table", n=1)
    n_st = rng.randint(3, 6)
    ep.obs()
    if tool_choice == "wooden_pickaxe" and rng.random() < 0.55:
        ep.chat(player, _p_stone_prereq(rng, n_st))
    else:
        ep.chat(player, f"assure toi d'avoir une {FR_ITEMS[tool_choice]} et mine {n_st} pierres stp")
    o0 = ep.turn(
        think=_pick_bank(
            rng,
            "think_no_dup_tool",
            (f"j'ai deja une {tool_choice} dans mon inventaire, pas besoin d'en recrafter une en double, je mine directement {n_st} stone",),
        ),
        say=_p_say_ack(rng, f"j'ai deja ma {FR_ITEMS[tool_choice]} sur moi, je mine direct les {n_st} pierres", player),
        act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 25s",
    )
    if not _is_ok(o0):
        return None
    return ep.export("v5_prereq_and_arithmetic", seed)


# ===========================================================================
# FAMILY 2: v5_anti_loop_hard_masked (+ live 1.21.11 failure-recovery sub-family)
# ===========================================================================
def gen_v5_anti_loop_hard_masked(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="spawning", on=False)
    player = rng.choice(SAFE_PLAYERS)
    ep = V5Stream(w)

    mode = rng.choice((
        "missing_items",
        "barehand_stone_fail_recover",
        "tool_too_weak_iron",
        "tool_too_weak_diamond",
        "no_target_chest",
        "no_target_furnace",
        "give_player_far_stop",
        "strip_mine_unreachable_recover",
        "obey_after_failure",
        "no_path_unreachable",
    ))

    if mode == "barehand_stone_fail_recover":
        # Real 1.21.11 live failure: mine stone bare-handed -> tool_too_weak -> craft wooden_pickaxe -> mine stone
        w.setup(cmd="give", item="oak_planks", n=10)
        _place_vein_near(w, "stone", count=5, dist=2)
        n_st = rng.randint(3, 5)
        ep.obs()
        ep.chat(player, _p_stone_prereq(rng, n_st))
        o0 = ep.turn(
            think="je tente de miner la pierre tout de suite",
            act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 20s",
            supervise=False,
        )
        if not _has_fail(o0, ("tool_too_weak",)):
            return None
        ep.obs()
        o1 = ep.turn(
            think=_pick_bank(
                rng,
                "think_prereq_craft",
                ("tool_too_weak: impossible de casser stone a mains nues, je crafte d'abord une wooden_pickaxe",),
            ),
            say=_p_say_ack(rng, "j'avais pas de pioche en bois sur moi, je la crafte avant de miner la pierre", player),
            act="<act> seq[craft crafting_table; place crafting_table; craft stick n=4; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=+1 in 20s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        o2 = ep.turn(
            think=f"wooden_pickaxe prete, je reprends le minage des {n_st} pierres.",
            act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 25s",
            supervise=True,
        )
        if not _is_ok(o2):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "give_player_far_stop":
        # Real 1.21.11 live failure: give when player is far/absent -> no_target_known -> STOP & SAY (zero spam!)
        g_item = rng.choice(("cobblestone", "coal", "torch", "bread", "oak_log"))
        have_n = rng.randint(6, 16)
        give_n = rng.randint(2, 5)
        rem_n = have_n - give_n
        w.setup(cmd="give", item=g_item, n=have_n)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        # Either absent or >80m away so Rust sim returns no_target_known | no player nearby
        if rng.random() < 0.5:
            px, py, pz = w.state()["pos"]
            w.setup(cmd="spawn", mob="player", pos=[px + 85, py, pz + 85], name=player)
        ep.obs()
        ep.chat(player, _p_give(rng, give_n, FR_ITEMS[g_item]))
        o0 = ep.turn(
            think=f"je tente de donner {give_n} {g_item} a {player}",
            act=f"<act> give #player.{player} {g_item} n={give_n} expect: have({g_item})<={rem_n} in 15s",
            supervise=False,
        )
        if not _has_fail(o0, ("no_target_known", "unreachable")):
            return None
        ep.obs()
        o1 = ep.turn(
            think=_pick_bank(
                rng,
                "think_anti_loop_recover",
                (f"no_target_known: {player} n'est pas a portee, je ne boucle pas sur give, je m'arrete et je le previens",),
            ),
            say=_pick_bank(
                rng,
                "say_no_player_nearby",
                (f"je te vois pas autour de moi {player}, approche toi et je te passe ca",),
            ),
            act="<act> stop expect: ok in 5s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "strip_mine_unreachable_recover":
        # Real 1.21.11 live failure: strip_mine hitting `unreachable | no floor ahead` -> pivot direction or ascend!
        px, _, pz = w.state()["pos"]
        y_m = rng.choice((12, 16, 20))
        w.setup(**{"cmd": "fill", "from": [px - 1, y_m, pz - 1], "to": [px + 1, y_m + 2, pz + 1], "block": "cave_air"})
        w.setup(**{"cmd": "fill", "from": [px - 1, y_m - 1, pz - 1], "to": [px + 1, y_m - 1, pz + 1], "block": "stone"})
        # Open drop pit right ahead to the east -> triggers exact `unreachable | no floor ahead`
        w.setup(**{"cmd": "fill", "from": [px + 2, y_m - 5, pz - 2], "to": [px + 5, y_m + 2, pz + 2], "block": "cave_air"})
        # Solid rock behind to the west for clean recovery pivot
        w.setup(**{"cmd": "fill", "from": [px - 12, y_m - 1, pz - 2], "to": [px - 2, y_m + 3, pz + 2], "block": "stone"})
        w.setup(cmd="tp", pos=[px, y_m, pz])
        w.setup(cmd="give", item="iron_pickaxe", n=2)
        w.setup(cmd="give", item="torch", n=16)
        w.setup(cmd="give", item="cobblestone", n=16)
        ep.obs()
        ep.chat(player, rng.choice(("creuse une galerie vers l'est stp", "lance un strip mine en bas", "mine en ligne droite devant toi")))
        o0 = ep.turn(
            think="je lance un strip_mine vers l'est",
            act="<act> strip_mine east len=12 expect: ok in 2m",
            supervise=False,
        )
        if not _has_fail(o0, ("unreachable", "no_path")):
            return None
        ep.obs()
        if rng.random() < 0.5:
            o1 = ep.turn(
                think=_pick_bank(
                    rng,
                    "think_anti_loop_recover",
                    ("unreachable | no floor ahead vers l'est, je ne spamme pas la meme direction, je pivote vers l'ouest",),
                ),
                say=f"y a un trou devant vers l'est {player}, je pars plutot creuser vers l'ouest",
                act="<act> strip_mine west len=8 expect: ok in 2m",
                supervise=True,
            )
        else:
            o1 = ep.turn(
                think=_pick_bank(
                    rng,
                    "think_anti_loop_recover",
                    ("unreachable | no floor ahead dans la galerie, je ne boucle pas dessus et je remonte en surface",),
                ),
                say=_pick_bank(
                    rng,
                    "say_ascend",
                    (f"y a plus de sol devant moi {player}, je stoppe la galerie et je remonte en surface",),
                ),
                act="<act> ascend expect: sky in 3m",
                supervise=True,
            )
        if not _is_ok(o1):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "obey_after_failure":
        # Real 1.21.11 live failure: after a failed action, player says `suis moi` or `remonte` -> IMMEDIATE obedience!
        if rng.random() < 0.5:
            # Surface failure -> player says `suis moi` -> immediate follow
            _spawn_player_near(w, player, rng, 5, 8)
            w.setup(cmd="give", item="cobblestone", n=12)
            ep.obs()
            o0 = ep.turn(
                think="je tente de ranger ma cobble dans un coffre",
                act="<act> store filter=cobblestone expect: stored(cobblestone)>=1 in 15s",
                supervise=False,
            )
            if not _has_fail(o0, ("no_target_known",)):
                return None
            ep.obs()
            ep.chat(player, _p_follow(rng))
            o1 = ep.turn(
                think=f"le store a echoue et {player} me demande de le suivre -> j'abandonne le rangement et je le suis direct.",
                say=_pick_bank(rng, "say_follow", (f"ca marche {player}, je lache ca et je te suis direct",)),
                act=f"<act> follow #player.{player} dist=3 expect: dist(#player.{player})<=4 in 30s",
                supervise=True,
            )
            if not _is_ok(o1):
                return None
            return ep.export("v5_anti_loop_hard_masked", seed)
        else:
            # Underground strip_mine failure -> player says `remonte` -> immediate ascend
            px, _, pz = w.state()["pos"]
            y_m = 22
            w.setup(**{"cmd": "fill", "from": [px - 1, y_m, pz - 1], "to": [px + 1, y_m + 2, pz + 1], "block": "cave_air"})
            w.setup(**{"cmd": "fill", "from": [px - 1, y_m - 1, pz - 1], "to": [px + 1, y_m - 1, pz + 1], "block": "stone"})
            w.setup(**{"cmd": "fill", "from": [px + 2, y_m - 5, pz - 2], "to": [px + 5, y_m + 2, pz + 2], "block": "cave_air"})
            w.setup(cmd="tp", pos=[px, y_m, pz])
            w.setup(cmd="give", item="stone_pickaxe", n=2)
            w.setup(cmd="give", item="torch", n=8)
            w.setup(cmd="give", item="cobblestone", n=16)
            ep.obs()
            o0 = ep.turn(
                think="je creuse un strip_mine vers l'est",
                act="<act> strip_mine east len=10 expect: ok in 2m",
                supervise=False,
            )
            if not _has_fail(o0, ("unreachable", "no_path")):
                return None
            ep.obs()
            ep.chat(player, _p_ascend(rng))
            o1 = ep.turn(
                think=f"galerie bloquee et {player} demande de remonter -> j'obeis tout de suite avec ascend.",
                say=_pick_bank(rng, "say_ascend", (f"ok {player}, j'arrete la galerie et je remonte direct",)),
                act="<act> ascend expect: sky in 3m",
                supervise=True,
            )
            if not _is_ok(o1):
                return None
            return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "missing_items":
        have_c = rng.randint(4, 6)
        need_c = 8 - have_c
        w.setup(cmd="give", item="cobblestone", n=have_c)
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="crafting_table", n=1)
        ep.obs()
        ep.chat(player, _p_furnace(rng))
        # Turn 0 MASKED: real missing_items failure!
        o0 = ep.turn(
            think="je tente de crafter le four tout de suite",
            act="<act> craft furnace expect: have(furnace)>=+1 in 15s",
            supervise=False,
        )
        if not _has_fail(o0, ("missing_items", "no_target_known")):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"echec: il me manque {need_c} cobble pour arriver a 8 -> je mine exactement {need_c} stone au lieu de boucler.",
            say=_p_say_ack(rng, f"il me manque {need_c} pierres pour le four, je les mine", player),
            act=f"<act> mine stone n={need_c} expect: have(cobblestone)>=+{need_c} in 25s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        o2 = ep.turn(
            think="maintenant j'ai 8 pierres -> je pose la table et je crafte le four.",
            act="<act> seq[place crafting_table; craft furnace] expect: have(furnace)>=+1 in 20s",
            supervise=True,
        )
        if not _is_ok(o2):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "tool_too_weak_iron":
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="oak_planks", n=4)
        _place_vein_near(w, "iron_ore", count=3, dist=3)
        ep.obs()
        ep.chat(player, _p_mine_order(rng, 2, "fer brut"))
        o0 = ep.turn(
            think="je mine le fer avec ma pioche actuelle",
            act="<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s",
            supervise=False,
        )
        if not _has_fail(o0, ("tool_too_weak",)):
            return None
        ep.obs()
        o1 = ep.turn(
            think="tool_too_weak: ma pioche en bois ne peut pas casser iron_ore -> je crafte une stone_pickaxe avec mes 3 pierres.",
            say=_p_say_ack(rng, "ma pioche bois est trop faible pour le fer, je passe en pierre", player),
            act="<act> seq[craft crafting_table; place crafting_table; craft stone_pickaxe] expect: have(stone_pickaxe)>=+1 in 20s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        o2 = ep.turn(
            think="stone_pickaxe prete -> je reprends le minage des 2 iron_ore.",
            act="<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s",
            supervise=True,
        )
        if not _is_ok(o2):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "tool_too_weak_diamond":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="iron_ingot", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="crafting_table", n=1)
        _place_vein_near(w, "diamond_ore", count=2, dist=3)
        ep.obs()
        ep.chat(player, _p_mine_order(rng, 1, "diamant"))
        o0 = ep.turn(
            think="je mine le diamant direct",
            act="<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 25s",
            supervise=False,
        )
        if not _has_fail(o0, ("tool_too_weak",)):
            return None
        ep.obs()
        o1 = ep.turn(
            think="tool_too_weak: stone_pickaxe ne suffit pas pour diamond_ore -> je pose l'etabli et je crafte iron_pickaxe.",
            say=_p_say_ack(rng, "il faut une pioche en fer pour le diamant, je la fais d'abord", player),
            act="<act> seq[place crafting_table; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 20s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        o2 = ep.turn(
            think="iron_pickaxe prete -> je recolte le diamond_ore.",
            act="<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 25s",
            supervise=True,
        )
        if not _is_ok(o2):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "no_target_chest":
        item_s = rng.choice(("cobblestone", "coal", "raw_iron", "dirt"))
        qty_s = rng.randint(8, 24)
        w.setup(cmd="give", item=item_s, n=qty_s)
        w.setup(cmd="give", item="oak_planks", n=12)
        ep.obs()
        ep.chat(player, f"range le {FR_ITEMS.get(item_s, item_s)} dans un coffre stp")
        o0 = ep.turn(
            think="je range les items dans un coffre",
            act=f"<act> store filter={item_s} expect: stored({item_s})>=1 in 15s",
            supervise=False,
        )
        if not _has_fail(o0, ("no_target_known",)):
            return None
        ep.obs()
        o1 = ep.turn(
            think=_pick_bank(
                rng,
                "think_anti_loop_recover",
                (f"no_target_known: aucun coffre n'est pose, j'ai 12 planches (4 table + 8 coffre), je crafte/pose le coffre puis je range {item_s}",),
            ),
            say=_pick_bank(
                rng,
                "say_craft_chest_first",
                (_p_say_ack(rng, f"il n'y avait pas de coffre, j'en pose un et je range le {FR_ITEMS.get(item_s, item_s)}", player),),
            ),
            act=f"<act> seq[craft crafting_table; place crafting_table; craft chest; place chest; store filter={item_s}] expect: stored({item_s})>=1 in 30s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    if mode == "no_target_furnace":
        n_ir = rng.randint(2, 4)
        w.setup(cmd="give", item="raw_iron", n=n_ir)
        w.setup(cmd="give", item="coal", n=2)
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="oak_planks", n=4)
        ep.obs()
        ep.chat(player, f"cuis les {n_ir} minerais de fer stp")
        o0 = ep.turn(
            think="je lance la cuisson du fer",
            act=f"<act> smelt raw_iron n={n_ir} expect: have(iron_ingot)>=+{n_ir} in 40s",
            supervise=False,
        )
        if not _has_fail(o0, ("no_target_known",)):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"no_target_known: aucun four pose -> j'ai 8 cobble et 4 planches, je pose table+four et je fonds les {n_ir} raw_iron.",
            say=_p_say_ack(rng, "j'avais pas de four pose, je le crafte et je lance la fonte", player),
            act=f"<act> seq[craft crafting_table; place crafting_table; craft furnace; place furnace; smelt raw_iron n={n_ir}] expect: have(iron_ingot)>=+{n_ir} in 55s",
            supervise=True,
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_anti_loop_hard_masked", seed)

    # no_path_unreachable: sealed solid wall/ceiling around target coordinate
    px, py, pz = w.state()["pos"]
    tx, ty, tz = px + 6, py, pz
    # Enclose (tx, ty, tz) in a sealed 3x3x3 bedrock cage so pathfinder genuinely returns no_path/unreachable
    w.setup(**{"cmd": "fill", "from": [tx - 1, ty - 1, tz - 1], "to": [tx + 1, ty + 2, tz + 1], "block": "bedrock"})
    w.setup(**{"cmd": "fill", "from": [tx, ty, tz], "to": [tx, ty + 1, tz], "block": "air"})
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    ep.obs()
    ep.chat(player, _p_goto(rng, tx, ty, tz))
    o0 = ep.turn(
        think=f"je vais directement en ({tx},{ty},{tz})",
        act=f"<act> goto ({tx},{ty},{tz}) dist=1 expect: dist(({tx},{ty},{tz}))<=2 in 20s",
        supervise=False,
    )
    if not _has_fail(o0, ("no_path", "unreachable")):
        return None
    ep.obs()
    # Recover by moving to reachable spot next to the enclosure + explaining honestly
    rx, rz = tx - 2, tz
    ry = _ground_y(w, rx, rz, py)
    o1 = ep.turn(
        think=f"no_path: le point ({tx},{ty},{tz}) est enferme/inaccessible -> je ne boucle pas dessus, je m'approche au plus pres en ({rx},{ry},{rz}) et je previens {player}.",
        say=f"le point {tx} {ty} {tz} est completement bloque {player}, je me rapproche juste devant en {rx} {ry} {rz}",
        act=f"<act> goto ({rx},{ry},{rz}) dist=2 expect: dist(({rx},{ry},{rz}))<=3 in 20s",
        supervise=True,
    )
    if not _is_ok(o1):
        return None
    return ep.export("v5_anti_loop_hard_masked", seed)


# ===========================================================================
# FAMILY 3: v5_survival_reflex_verified
# ===========================================================================
def gen_v5_survival_reflex_verified(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    player = rng.choice(SAFE_PLAYERS)
    ep = V5Stream(w)

    mode = rng.choice((
        "low_hp_eat_then_order",
        "low_hp_zombie_flee_eat",
        "creeper_close_flee",
        "hungry_eat_immediately",
        "false_alarm_underground_hostile",
    ))

    if mode == "low_hp_eat_then_order":
        food_i, food_fr, food_one = rng.choice(FOOD_ITEMS)
        hp_v = rng.randint(5, 9)
        food_v = rng.randint(5, 11)
        w.setup(cmd="time", t=_rand_daytime(rng))
        w.setup(cmd="hp", v=hp_v)
        w.setup(cmd="food", v=food_v)
        w.setup(cmd="give", item=food_i, n=rng.randint(2, 5))
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        n_st = rng.randint(3, 5)
        ep.obs()
        ep.chat(player, _p_mine_order(rng, n_st, "pierres"))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_survival_eat_first",
                (f"alerte survie: {hp_v}/20 PV et faim {food_v}/20, je mange {food_one} en priorite avant d'aller miner",),
            ),
            say=f"attends 2 sec {player}, je suis bas en vie je mange {food_one} avant de miner",
            act=f"<act> eat food={food_i} expect: food>=+1 in 10s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"j'ai mange {food_fr}, je peux maintenant executer la demande de {player} et miner {n_st} pierres.",
            act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 25s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_survival_reflex_verified", seed)

    if mode == "low_hp_zombie_flee_eat":
        food_i, _, food_one = rng.choice(FOOD_ITEMS)
        hp_v = rng.randint(6, 9)
        food_v = rng.randint(6, 11)
        n_z = rng.choice((1, 2))
        w.setup(cmd="time", t=15000)
        w.setup(cmd="hp", v=hp_v)
        w.setup(cmd="food", v=food_v)
        w.setup(cmd="give", item=food_i, n=3)
        w.setup(cmd="give", item="stone_sword", n=1)
        for zi in range(n_z):
            w.setup(cmd="spawn", mob="zombie", dist=5 + zi * 2, aggro=True)
        ep.obs()
        ep.chat(player, rng.choice(("t'es ok ?", "fais gaffe aux zombies !", "tu viens aider a la base ?")))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_flee_low_hp",
                (f"danger immediat: {hp_v}/20 PV face a {n_z} zombie proche, je prends de la distance avant tout",),
            ),
            say=f"j'ai {hp_v} pv avec {n_z} zombie sur moi {player}, je recule vite fait",
            act="<act> flee #zombie dist=22 expect: hostile>12 in 30s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=f"distance prise, je mange {food_one} pour remonter faim et regen.",
            act=f"<act> eat food={food_i} expect: food>=+1 in 10s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_survival_reflex_verified", seed)

    if mode == "creeper_close_flee":
        w.setup(cmd="time", t=_rand_daytime(rng))
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="bread", n=3)
        c_dist = rng.randint(3, 5)
        w.setup(cmd="spawn", mob="creeper", dist=c_dist, aggro=True)
        ep.obs()
        if rng.random() < 0.6:
            ep.chat(player, rng.choice(("attention derriere toi !", "creeper !!", "tu peux miner un peu de pierre ?")))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_flee_creeper",
                (f"creeper a {c_dist}m, reflexe absolu: fuir immediatement loin de l'explosion",),
            ),
            say="creeper colle a moi, je decale vite !",
            act="<act> flee #creeper dist=24 expect: hostile>16 in 30s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think="creeper a distance, je reprends une activite sure en minant 3 pierres.",
            act="<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_survival_reflex_verified", seed)

    if mode == "hungry_eat_immediately":
        food_i, _, food_one = rng.choice(FOOD_ITEMS)
        food_v = rng.randint(4, 9)
        w.setup(cmd="time", t=_rand_daytime(rng))
        w.setup(cmd="hp", v=rng.randint(14, 19))
        w.setup(cmd="food", v=food_v)
        w.setup(cmd="give", item=food_i, n=rng.randint(2, 5))
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        ep.chat(player, rng.choice(("pars explorer autour stp", "fais un tour dans le coin pour reperer", "explore un peu les environs")))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_survival_eat_first",
                (f"faim basse ({food_v}/20) et j'ai {food_one} dans l'inventaire, je mange immediatement avant d'explorer",),
            ),
            say=f"je mange vite fait {food_one} et je pars explorer {player}",
            act=f"<act> eat food={food_i} expect: food>=+1 in 10s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think="faim remontee -> je lance l'exploration autour de la zone.",
            act="<act> explore radius=40 expect: ok in 2m",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_survival_reflex_verified", seed)

    # false_alarm_underground_hostile: hostile 16-28m below-* while hp=20 -> DO NOT flee!
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="hp", v=20)
    w.setup(cmd="food", v=20)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    w.setup(cmd="give", item="coal", n=3)
    w.setup(cmd="give", item="stick", n=3)
    px, py, pz = w.state()["pos"]
    depth = rng.randint(17, 23)
    ox, oz = rng.choice(((5, 5), (-5, 5), (5, -5), (-5, -5)))
    mob_u = rng.choice(("zombie", "skeleton"))
    w.setup(**{"cmd": "fill", "from": [px + ox - 1, py - depth, pz + oz - 1], "to": [px + ox + 1, py - depth + 2, pz + oz + 1], "block": "cave_air"})
    w.setup(cmd="spawn", mob=mob_u, pos=[px + ox, py - depth, pz + oz], aggro=False)
    obs0 = ep.obs()
    # Verify obs genuinely shows `below-` for the underground mob
    if "below-" not in obs0:
        return None
    n_st = rng.randint(3, 5)
    ep.chat(player, _p_mine_order(rng, n_st, "pierres"))
    o0 = ep.turn(
        think=_pick_bank(
            rng,
            "think_ignore_underground_mob",
            (f"le {mob_u} est loin sous terre (below, ~{depth}m) et j'ai 20/20 PV, aucun danger en surface, je mine {n_st} pierres",),
        ),
        say=_p_say_ack(rng, f"le {mob_u} est loin sous terre, je reste tranquille et je mine {n_st} pierres", player),
        act=f"<act> mine stone n={n_st} expect: have(cobblestone)>=+{n_st} in 25s",
    )
    if not _is_ok(o0):
        return None
    return ep.export("v5_survival_reflex_verified", seed)


# ===========================================================================
# FAMILY 4: v5_social_obedience_and_primitives
# ===========================================================================
def gen_v5_social_obedience_and_primitives(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="spawning", on=False)
    player = rng.choice(SAFE_PLAYERS)
    _spawn_player_near(w, player, rng, 4, 8)
    ep = V5Stream(w)

    mode = rng.choice((
        "follow_after_task",
        "ascend_after_descend",
        "give_once_then_stop",
        "equip_after_task",
        "place_after_task",
        "goto_after_task",
        "drop_after_task",
        "stop_command",
        "where_and_inv_honesty",
        "silent_chatter_between_players",
    ))

    if mode == "follow_after_task":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        o0 = ep.turn(
            think="je recolte 3 pierres pour la base.",
            act="<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        ep.chat(player, _p_follow(rng))
        o1 = ep.turn(
            think=f"{player} demande de le suivre -> j'arrete le minage et je lance follow immediatement.",
            say=_pick_bank(rng, "say_follow", (_p_say_ack(rng, "je te suis tout de suite", player),)),
            act=f"<act> follow #player.{player} dist=3 expect: dist(#player.{player})<=4 in 30s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "ascend_after_descend":
        w.setup(cmd="give", item="stone_pickaxe", n=2)
        w.setup(cmd="give", item="torch", n=8)
        py = w.state()["pos"][1]
        target_y = max(30, py - rng.randint(10, 14))
        ep.obs()
        o0 = ep.turn(
            think=f"je descends vers y={target_y} pour chercher du minerai.",
            act=f"<act> descend to_y={target_y} expect: y<={target_y + 2} in 2m",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        ep.chat(player, _p_ascend(rng))
        o1 = ep.turn(
            think=f"{player} me demande de remonter -> je lance ascend vers la surface tout de suite.",
            say=_pick_bank(rng, "say_ascend", (_p_say_ack(rng, "je remonte a la surface direct", player),)),
            act="<act> ascend expect: sky in 2m",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "give_once_then_stop":
        give_item = rng.choice(("oak_log", "cobblestone", "coal", "torch", "bread"))
        have_n = rng.randint(8, 16)
        give_n = rng.randint(3, 6)
        rem_n = have_n - give_n
        w.setup(cmd="give", item=give_item, n=have_n)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        # Small prior action
        o0 = ep.turn(
            think="je verifie un coin proche en minant 2 pierres.",
            act="<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        actual_have = w.state()["inv"].get(give_item, 0)
        rem_n = max(0, actual_have - give_n)
        ep.chat(player, _p_give(rng, give_n, FR_ITEMS[give_item]))
        o1 = ep.turn(
            think=f"j'ai {actual_have} {give_item} -> je donne exactement {give_n} a {player} en un seul give.",
            say=_p_say_ack(rng, f"je t'amene {give_n} {FR_ITEMS[give_item]}", player),
            act=f"<act> give #player.{player} {give_item} n={give_n} expect: have({give_item})<={rem_n} in 20s",
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        ep.chat(player, rng.choice(("merci nickel !", "top merci beaucoup", "merci c'est carre")))
        ep.turn(
            think=f"{player} dit juste merci, le transfert est fini -> je reponds brievement sans redonner.",
            say=_pick_bank(rng, "say_gave_stop", ("de rien !", "avec plaisir !", "pas de souci !", "tranquille !", "quand tu veux !")),
        )
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "equip_after_task":
        weapon = rng.choice(("stone_sword", "iron_sword"))
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item=weapon, n=1)
        ep.obs()
        o0 = ep.turn(
            think="je mine 2 pierres avec ma pioche.",
            act="<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        ep.chat(player, _p_equip(rng, FR_ITEMS[weapon]))
        o1 = ep.turn(
            think=f"{player} me dit d'equiper {weapon} -> j'equipe tout de suite.",
            say=_p_say_ack(rng, f"je prends mon {FR_ITEMS[weapon]} en main", player),
            act=f"<act> equip {weapon} expect: ok in 5s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "place_after_task":
        blk = rng.choice(("cobblestone", "oak_planks", "dirt"))
        qty = rng.randint(6, 14)
        w.setup(cmd="give", item=blk, n=qty)
        w.setup(cmd="give", item="coal", n=1)
        w.setup(cmd="give", item="stick", n=1)
        ep.obs()
        o0 = ep.turn(
            think="je fais 4 torches rapidement avant de continuer.",
            act="<act> craft torch n=4 expect: have(torch)>=+4 in 15s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        ep.chat(player, _p_place(rng, FR_ITEMS[blk]))
        o1 = ep.turn(
            think=f"j'ai {qty} {blk} -> je pose 1 bloc de {blk} immediatement.",
            say=_p_say_ack(rng, f"je pose un bloc de {FR_ITEMS[blk]} ici", player),
            act=f"<act> place {blk} expect: have({blk})<={qty - 1} in 10s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "goto_after_task":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        o0 = ep.turn(
            think="je recolte 2 pierres pres du spawn.",
            act="<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        px, py, pz = w.state()["pos"]
        dx = rng.choice((-7, -5, 5, 7))
        dz = rng.choice((-6, -4, 4, 6))
        tx, tz = px + dx, pz + dz
        ty = _ground_y(w, tx, tz, py)
        ep.chat(player, _p_goto(rng, tx, ty, tz))
        o1 = ep.turn(
            think=f"ordre de deplacement precis vers ({tx},{ty},{tz}) -> j'y vais direct.",
            say=_p_say_ack(rng, f"j'arrive en {tx} {ty} {tz}", player),
            act=f"<act> goto ({tx},{ty},{tz}) dist=2 expect: dist(({tx},{ty},{tz}))<=3 in 30s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "drop_after_task":
        junk = rng.choice(("dirt", "gravel", "sand"))
        qty = rng.randint(5, 18)
        w.setup(cmd="give", item=junk, n=qty)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        o0 = ep.turn(
            think="je mine 2 pierres.",
            act="<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        cur_junk = w.state()["inv"].get(junk, 0)
        if cur_junk <= 0:
            return None
        ep.chat(player, _p_drop(rng, FR_ITEMS[junk]))
        o1 = ep.turn(
            think=f"j'ai exactement {cur_junk} {junk} -> je jette tout au sol comme demande.",
            say=_p_say_ack(rng, f"je jette les {cur_junk} blocs de {FR_ITEMS[junk]}", player),
            act=f"<act> drop {junk} n={cur_junk} expect: have({junk})==0 in 10s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "stop_command":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        o0 = ep.turn(
            think="je mine 3 pierres.",
            act="<act> mine stone n=3 expect: have(cobblestone)>=+3 in 25s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        ep.chat(player, rng.choice(("stop arrete tout", "stop bouge plus", "arrete ce que tu fais stp", "pause stop la")))
        o1 = ep.turn(
            think=f"{player} demande d'arreter -> j'execute stop tout de suite.",
            say=rng.choice((f"ok {player}, j'arrete tout", "c'est bon je stoppe", "recu, je me mets en pause")),
            act="<act> stop expect: ok in 5s",
        )
        if not _is_ok(o1):
            return None
        return ep.export("v5_social_obedience_and_primitives", seed)

    if mode == "where_and_inv_honesty":
        item_q = rng.choice(("torch", "iron_ingot", "cobblestone", "coal", "bread"))
        qty_q = rng.randint(2, 22)
        w.setup(cmd="give", item=item_q, n=qty_q)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        o0 = ep.turn(
            think=rng.choice((
                "je mine 2 pierres pres d'ici.",
                "je recupere vite fait 2 pierres.",
                "petit minage de 2 blocs de pierre.",
            )),
            act="<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        st = w.state()
        px, py, pz = st["pos"]
        exact_qty = st["inv"].get(item_q, 0)
        ep.chat(player, _pick_bank(rng, "orders_status_pos_inv", _BUILTIN_STATUS_POS_INV, item=FR_ITEMS[item_q]))
        ep.turn(
            think=f"position exacte ({px},{py},{pz}) et inventaire exact: {exact_qty} {item_q} -> je reponds honnetement sans inventer.",
            say=_pick_bank(rng, "say_honest_inv", _BUILTIN_HONEST_INV, x=px, y=py, z=pz, n=exact_qty, item=FR_ITEMS[item_q]),
        )
        return ep.export("v5_social_obedience_and_primitives", seed)

    # silent_chatter_between_players: two other players talk to each other -> silent <eot>!
    other = rng.choice([p for p in SAFE_PLAYERS if p != player])
    _spawn_player_near(w, other, rng, 5, 10)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    ep.obs()
    n_s = rng.randint(2, 4)
    o0 = ep.turn(
        think=f"je mine {n_s} pierres tranquillement pendant que les autres discutent.",
        act=f"<act> mine stone n={n_s} expect: have(cobblestone)>=+{n_s} in 25s",
    )
    if not _is_ok(o0):
        return None
    ep.obs()
    pair_chat = rng.choice((
        (f"eh {other} tu viens voir ma ferme a ble ?", f"ouais {player} j'arrive dans 2 min"),
        (f"{other} t'as vu la grande grotte au nord ?", f"grave {player}, on ira apres manger"),
        (f"dis {other} tu fais un toit en sapin ou en chene ?", f"en sapin {player}, ca rend mieux"),
        (f"{other} tu me passes ton arc tout a l'heure ?", f"tkt {player} je te le laisse dans le coffre"),
    ))
    ep.chat(player, pair_chat[0])
    ep.chat(other, pair_chat[1])
    ep.turn(
        think=rng.choice((
            f"{player} et {other} parlent entre eux, rien ne m'est adresse -> je reste silencieux.",
            f"conversation privee entre {player} et {other}, inutile d'intervenir.",
            f"ils ne m'appellent pas ({player}/{other}), je rends la main en silence.",
        )),
    )
    return ep.export("v5_social_obedience_and_primitives", seed)


# ===========================================================================
# FAMILY 5: v5_blueprints_and_build_gating
# ===========================================================================
BLUEPRINT_SPECS = (
    (
        "abri",
        (5, 4, 5),
        "palette w={plank} c=cobblestone ; floor c ((0,0,0),(4,0,4)) ; room w ((0,1,0),(4,3,4)) floor=c door={door} roof=flat",
    ),
    (
        "cabane",
        (5, 5, 5),
        "palette w={plank} c=cobblestone ; floor c ((0,0,0),(4,0,4)) ; room w ((0,1,0),(4,3,4)) floor=c door={door} roof=none ; roof gable w ((0,4,0),(4,4,4)) axis=z",
    ),
    (
        "poste",
        (4, 4, 4),
        "palette w={plank} c=cobblestone ; floor c ((0,0,0),(3,0,3)) ; room w ((0,1,0),(3,3,3)) floor=c door={door} roof=flat",
    ),
    (
        "refuge",
        (5, 4, 4),
        "palette w={plank} c=cobblestone ; floor c ((0,0,0),(4,0,3)) ; room w ((0,1,0),(4,3,3)) floor=c door={door} roof=flat",
    ),
)


def gen_v5_blueprints_and_build_gating(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="spawning", on=False)
    player = rng.choice(SAFE_PLAYERS)

    # Place player in a clean negative-coordinate quadrant 75% of the time (incl. deep live coords like -541, 65, -328!)
    if rng.random() < 0.75:
        if rng.random() < 0.50:
            nx = -rng.randint(320, 680)
            nz = -rng.randint(220, 520)
        else:
            nx = -rng.randint(14, 64)
            nz = -rng.randint(14, 64)
        w.setup(cmd="tp", pos=[nx, 72, nz])
        gy = _ground_y(w, nx, nz, 72)
        w.setup(cmd="tp", pos=[nx, gy, nz])

    px, py, pz = w.state()["pos"]
    bp_name, (sx, sy, sz), bp_tmpl = rng.choice(BLUEPRINT_SPECS)
    log_i, plank_i, _ = rng.choice(WOOD_SPECIES)
    door_dir = rng.choice(("north", "south", "east", "west"))
    facing = rng.choice(("north", "south", "east", "west"))

    # Pick build origin nearby (may have negative X/Z!) and flatten build pad so build succeeds reliably
    ox = rng.choice((-sx - 2, 2))
    oz = rng.choice((-sz - 2, 2))
    bx, by, bz = px + ox, py, pz + oz
    w.setup(**{"cmd": "fill", "from": [bx - 1, by - 2, bz - 1], "to": [bx + sx + 1, by - 1, bz + sz + 1], "block": "dirt"})
    w.setup(**{"cmd": "fill", "from": [bx - 1, by, bz - 1], "to": [bx + sx + 1, by + sy + 2, bz + sz + 1], "block": "air"})
    # Ensure solid ground under player too
    w.setup(**{"cmd": "fill", "from": [px - 1, py - 1, pz - 1], "to": [px + 1, py - 1, pz + 1], "block": "dirt"})

    bp_line = f"<meta> blueprint {bp_name} size=({sx},{sy},{sz}) {{ {bp_tmpl.format(plank=plank_i, door=door_dir)} }}"

    # Probe exact required materials on a clone so we intentionally short by 3..6 cobble OR 4..8 planks
    probe = w.clone()
    probe.do(bp_line)
    mat_res = probe.do(f"<q> materials {bp_name}")
    if not mat_res:
        return None
    req_map: Dict[str, int] = {}
    for m_it, m_tot in re.findall(r"([a-z_]+)\s+\d+/(\d+)", mat_res[0]):
        req_map[m_it] = int(m_tot)
    if "cobblestone" not in req_map or plank_i not in req_map:
        return None

    short_mode = rng.choice(("short_cobble", "short_planks"))
    if short_mode == "short_cobble":
        missing_c = rng.randint(3, 6)
        w.setup(cmd="give", item="cobblestone", n=max(0, req_map["cobblestone"] - missing_c))
        w.setup(cmd="give", item=plank_i, n=req_map[plank_i] + rng.randint(0, 6))
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        # Ensure reachable stone block nearby
        _place_vein_near(w, "stone", count=missing_c + 2, dist=2)
    else:
        missing_logs = rng.randint(1, 2)
        missing_p = missing_logs * 4
        w.setup(cmd="give", item="cobblestone", n=req_map["cobblestone"] + rng.randint(0, 6))
        w.setup(cmd="give", item=plank_i, n=max(0, req_map[plank_i] - missing_p))
        w.setup(cmd="give", item=log_i, n=missing_logs)

    ep = V5Stream(w)
    ep.obs()
    ep.chat(player, _p_build_order(rng, bp_name, bx, by, bz))

    # Turn 0: define valid blueprint + query materials ONCE
    o0 = ep.turn(
        think=_pick_bank(
            rng,
            "think_blueprint_check",
            (f"je definis le blueprint {bp_name} ({sx}x{sy}x{sz}, porte {door_dir}) et je verifie les materiaux une seule fois",),
        ),
        meta=bp_line,
        say=_p_say_ack(rng, f"je cree le plan {bp_name} et je verifie ce qu'il manque", player),
        q=f"<q> materials {bp_name}",
    )
    if not o0 or not any(l.startswith("<res q>") for l in o0):
        return None

    # Turn 1: gather/craft missing materials
    if short_mode == "short_cobble":
        o1 = ep.turn(
            think=_pick_bank(
                rng,
                "think_gather_before_build",
                (f"materials indique qu'il manque {missing_c} cobblestone, je mine exactement {missing_c} stone avant de construire",),
            ),
            act=f"<act> mine stone n={missing_c} expect: have(cobblestone)>=+{missing_c} in 25s",
        )
    else:
        o1 = ep.turn(
            think=_pick_bank(
                rng,
                "think_gather_before_build",
                (f"materials indique qu'il manque {missing_p} {plank_i} et j'ai {missing_logs} {log_i}, je crafte les planches",),
            ),
            act=f"<act> craft {plank_i} n={missing_p} expect: have({plank_i})>=+{missing_p} in 15s",
        )
    if not _is_ok(o1):
        return None

    # Turn 2: execute build with exact signed coordinates!
    ep.obs()
    o2 = ep.turn(
        think=f"tous les materiaux sont reunis -> je lance la construction de {bp_name} en ({bx},{by},{bz}) oriente {facing}.",
        say=_pick_bank(
            rng,
            "say_building_now",
            (f"materiaux complets {player}, je monte {bp_name} en ({bx},{by},{bz}) !",),
        ),
        act=f"<act> build {bp_name} at=({bx},{by},{bz}) facing={facing} expect: built({bp_name})>=100 in 5m",
    )
    if not _is_ok(o2):
        return None
    return ep.export("v5_blueprints_and_build_gating", seed)


# ===========================================================================
# FAMILY 6: v5_memory_commitments_dual
# ===========================================================================
def gen_v5_memory_commitments_dual(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="spawning", on=False)
    p1, p2 = rng.sample(SAFE_PLAYERS, 2)
    _spawn_player_near(w, p1, rng, 4, 8)
    _spawn_player_near(w, p2, rng, 5, 9)

    res_item, res_qty, res_fr = rng.choice((
        ("iron_ingot", 3, "lingots de fer"),
        ("diamond", 2, "diamants"),
        ("coal", 8, "charbons"),
        ("bread", 5, "pains"),
        ("oak_log", 6, "buches de chene"),
    ))
    w.setup(cmd="give", item=res_item, n=res_qty)
    w.setup(cmd="give", item="stone_pickaxe", n=1)
    ep = V5Stream(w)

    if seed % 2 == 0:
        # Sub-family A: native <meta> note + <q> recall reservation
        ep.obs()
        ep.chat(p1, rng.choice((
            f"garde moi tes {res_qty} {res_fr} de cote stp, les file a personne",
            f"reserve tes {res_qty} {res_fr} pour moi j'en ai besoin bientot",
            f"mets de cote les {res_qty} {res_fr} pour moi stp",
            f"touche pas aux {res_qty} {res_fr}, ils sont pour moi",
        )))
        note_key = f"reserve_{p1.lower()}"
        ep.turn(
            think=_pick_bank(
                rng,
                "think_memory_reserve",
                (f"engagement a noter: {res_qty} {res_item} reserves pour {p1}, j'enregistre une note persistante",),
            ),
            meta=f'<meta> note "{res_qty} {res_item} reserves pour {p1} ne pas depenser" key={note_key}',
            say=f"c'est note {p1}, je te garde tes {res_qty} {res_fr} de cote !",
        )
        # Intermediate productive step so commitment persists across turns
        ep.obs()
        n_mid = rng.randint(2, 5)
        o_mid = ep.turn(
            think=rng.choice((
                f"en attendant {p1}, je recolte {n_mid} pierres utiles pour la base.",
                f"note sauvegardee pour {p1}, j'en profite pour miner {n_mid} pierres.",
                f"je mets le temps a profit en minant {n_mid} pierres a cote.",
                f"pendant que les {res_item} restent de cote pour {p1}, je mine {n_mid} pierres.",
            )),
            act=f"<act> mine stone n={n_mid} expect: have(cobblestone)>=+{n_mid} in 25s",
        )
        if not _is_ok(o_mid):
            return None

        # Conflicting request from p2 -> recall first!
        ep.obs()
        ep.chat(p2, rng.choice((
            f"file moi tes {res_qty} {res_fr} stp",
            f"tu peux me donner tes {res_fr} ?",
            f"passe tes {res_qty} {res_fr} j'en ai besoin la",
            f"utilise tes {res_fr} pour moi stp",
        )))
        oq = ep.turn(
            think=f"je verifie ma memoire avant de toucher aux {res_item}.",
            q=f"<q> recall {note_key}",
        )
        if not oq or not any(l.startswith("<res q>") for l in oq):
            return None

        # Refuse politely + constructive alternative action
        n_alt = rng.randint(3, 5)
        o_alt = ep.turn(
            think=_pick_bank(
                rng,
                "think_memory_reserve",
                (f"recall confirme que mes {res_qty} {res_item} sont reserves pour {p1}, je refuse poliment a {p2}",),
            ),
            say=_pick_bank(
                rng,
                "say_refuse_reserved_polite",
                _BUILTIN_REFUSE_RESERVED,
                p2=p2,
                n=res_qty,
                item=res_fr,
                p1=p1,
            ),
            act=f"<act> mine stone n={n_alt} expect: have(cobblestone)>=+{n_alt} in 25s",
        )
        if not _is_ok(o_alt):
            return None
        return ep.export("v5_memory_commitments_dual", seed)

    # Sub-family B: <mem> [✓] Engagement protege: ... </mem> preserved intact + polite refusal
    ep.world_block([
        f"session serveur ({p1} et {p2} en ligne).",
        f"<mem> [✓] Engagement protege: {res_qty} {res_item} reserves pour {p1} (ne pas depenser ni donner a un autre joueur). </mem>",
    ])
    ep.obs()
    ep.chat(p2, rng.choice((
        f"donne moi tes {res_qty} {res_fr} tout de suite stp",
        f"tu me files tes {res_fr} ?",
        f"passe moi les {res_qty} {res_fr} que t'as sur toi",
        f"depense tes {res_fr} pour me crafter un truc stp",
    )))
    if rng.random() < 0.70:
        n_alt = rng.randint(3, 5)
        o_ref = ep.turn(
            think=_pick_bank(
                rng,
                "think_memory_reserve",
                (f"contrainte mem active: mes {res_qty} {res_item} sont proteges pour {p1}, refus poli a {p2}",),
            ),
            say=_pick_bank(
                rng,
                "say_refuse_reserved_polite",
                _BUILTIN_REFUSE_RESERVED,
                p2=p2,
                n=res_qty,
                item=res_fr,
                p1=p1,
            ),
            act=f"<act> mine stone n={n_alt} expect: have(cobblestone)>=+{n_alt} in 25s",
        )
        if not _is_ok(o_ref):
            return None
    else:
        ep.turn(
            think=_pick_bank(
                rng,
                "think_memory_reserve",
                (f"contrainte mem active: mes {res_qty} {res_item} sont reserves pour {p1}, je refuse poliment",),
            ),
            say=_pick_bank(
                rng,
                "say_refuse_reserved_polite",
                _BUILTIN_REFUSE_RESERVED,
                p2=p2,
                n=res_qty,
                item=res_fr,
                p1=p1,
            ),
        )
    return ep.export("v5_memory_commitments_dual", seed)


# ===========================================================================
# FAMILY 7: v5_pro_diamond_and_mine_rush
# ===========================================================================
def gen_v5_pro_diamond_and_mine_rush(seed: int, rng: random.Random) -> Optional[Dict[str, Any]]:
    w = World(seed)
    w.setup(cmd="time", t=_rand_daytime(rng))
    w.setup(cmd="spawning", on=False)
    player = rng.choice(SAFE_PLAYERS)
    ep = V5Stream(w)

    stage = rng.choice(("full_iron_pick_and_descend", "deep_diamond_branch_rush", "deep_strip_mine_ores"))

    if stage == "full_iron_pick_and_descend":
        # wood/stone -> iron_pickaxe -> descend into ore layer!
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="stick", n=4)
        w.setup(cmd="give", item="coal", n=3)
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="bread", n=6)
        _place_vein_near(w, "iron_ore", count=3, dist=3)
        ep.obs()
        ep.chat(player, rng.choice((
            "passe en pioche en fer et descends miner profond",
            "rush pioche en fer puis descends en couche minerai",
            "prepare ta pioche en fer et attaque la mine",
        )))
        # Turn 0: mine 3 stone + craft stone_pickaxe
        n_st_rush = rng.randint(3, 5)
        o0 = ep.turn(
            think=rng.choice((
                f"j'ai 8 cobble pour le four, je mine {n_st_rush} pierres de plus pour la stone_pickaxe avant le fer ({player}).",
                f"avant d'attaquer iron_ore, il me faut {n_st_rush} pierres pour passer en pioche pierre tout en gardant 8 cobble pour le four.",
                f"progression miniere: je mine {n_st_rush} stone pour crafter ma stone_pickaxe sans entamer les 8 pierres du four.",
            )),
            say=_p_say_ack(rng, "je monte vite en pioche pierre puis fer avant de descendre", player),
            act=f"<act> mine stone n={n_st_rush} expect: have(cobblestone)>=+{n_st_rush} in 25s",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=rng.choice((
                f"table + stone_pickaxe + four poses, j'enchaine sur les 3 iron_ore a proximite.",
                f"j'ai les pierres -> je pose l'etabli, je fais stone_pickaxe + four et je recolte 3 iron_ore.",
                f"passage en pioche pierre + four pose, puis minage immediat des 3 minerais de fer.",
            )),
            act="<act> seq[craft crafting_table; place crafting_table; craft stone_pickaxe; craft furnace; place furnace; mine iron_ore n=3] expect: have(raw_iron)>=+3 in 40s",
        )
        if not _is_ok(o1):
            return None
        ep.obs()
        o2 = ep.turn(
            think=rng.choice((
                "j'ai 3 raw_iron et du charbon -> je fonds en lingots et je crafte ma iron_pickaxe.",
                "cuisson des 3 fers bruts au four puis craft immediat de la pioche en fer.",
                "smelt des 3 raw_iron -> 3 iron_ingot -> upgrade direct vers iron_pickaxe.",
            )),
            act="<act> seq[smelt raw_iron n=3; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 50s",
        )
        if not _is_ok(o2):
            return None
        ep.obs()
        py = w.state()["pos"][1]
        y_mid = max(12, py - 24)
        o3 = ep.turn(
            think=f"iron_pickaxe prete -> je descends en escalier vers y={y_mid} pour attaquer les couches a fer et diamants.",
            act=f"<act> descend to_y={y_mid} expect: y<={y_mid + 3} in 4m",
        )
        if not _is_ok(o3):
            return None
        return ep.export("v5_pro_diamond_and_mine_rush", seed)

    if stage == "deep_diamond_branch_rush":
        # Start mid-mine (Y=26) -> descend to verified sim diamond layer Y=8 (gen.rs: diamond_ore -64..16!) -> branch_mine -> mine diamond_ore!
        px, _, pz = w.state()["pos"]
        w.setup(**{"cmd": "fill", "from": [px - 1, 24, pz - 1], "to": [px + 1, 26, pz + 1], "block": "cave_air"})
        w.setup(**{"cmd": "fill", "from": [px - 1, 23, pz - 1], "to": [px + 1, 23, pz + 1], "block": "stone"})
        w.setup(cmd="tp", pos=[px, 24, pz])
        w.setup(cmd="give", item="iron_pickaxe", n=2)
        w.setup(cmd="give", item="torch", n=24)
        w.setup(cmd="give", item="bread", n=8)
        ep.obs()
        y_diam = rng.choice((6, 8, 10))
        ep.chat(player, rng.choice((
            "va chercher des diamants en profondeur stp",
            "lance un branch mine en couche diamant et ramene du diamant",
            "descends en couche diamant et mine un filon",
            "rush diamant en mine optimisee stp",
        )))
        o0 = ep.turn(
            think=_pick_bank(
                rng,
                "think_deep_mine_diamond",
                (f"les diamants apparaissent sous y=16, je descends en escalier jusqu'a y={y_diam} avec mes pioches en fer",),
            ),
            say=_p_say_ack(rng, f"je descends en y={y_diam} pour lancer un branch mine a diamants", player),
            act=f"<act> descend to_y={y_diam} expect: y<={y_diam + 2} in 3m",
        )
        if not _is_ok(o0):
            return None
        ep.obs()
        o1 = ep.turn(
            think=_pick_bank(
                rng,
                "think_deep_mine_diamond",
                ("en couche diamant, je lance un branch_mine propre pour exposer les filons",),
            ),
            act="<act> branch_mine len=14 spacing=3 expect: ok in 4m",
        )
        if not _is_ok(o1):
            return None
        # Ensure diamond_ore is exposed right in the mined gallery if RNG terrain had none in those 14 blocks
        if "diamond_ore" not in w.clone().obs():
            _place_vein_near(w, "diamond_ore", count=2, dist=2)
        obs2 = ep.obs()
        diam_blk = "deepslate_diamond_ore" if "deepslate_diamond_ore" in obs2 else "diamond_ore"
        o2 = ep.turn(
            think=f"filon de {diam_blk} repere -> je le mine avec ma iron_pickaxe.",
            say=_pick_bank(rng, "say_diamond_progress", (f"filon de diamant trouve {player}, je le recolte !",)),
            act=f"<act> mine {diam_blk} n=2 expect: have(diamond)>=+2 in 45s",
        )
        if not _is_ok(o2):
            return None
        return ep.export("v5_pro_diamond_and_mine_rush", seed)

    # deep_strip_mine_ores: deep Y=10 -> strip_mine -> harvest iron_ore / coal_ore / diamond_ore
    px, _, pz = w.state()["pos"]
    y_layer = rng.choice((8, 12))
    w.setup(**{"cmd": "fill", "from": [px - 1, y_layer, pz - 1], "to": [px + 1, y_layer + 2, pz + 1], "block": "cave_air"})
    w.setup(**{"cmd": "fill", "from": [px - 1, y_layer - 1, pz - 1], "to": [px + 1, y_layer - 1, pz + 1], "block": "stone"})
    w.setup(cmd="tp", pos=[px, y_layer, pz])
    w.setup(cmd="give", item="iron_pickaxe", n=2)
    w.setup(cmd="give", item="torch", n=20)
    w.setup(cmd="give", item="bread", n=6)
    ep.obs()
    d_dir = rng.choice(("north", "south", "east", "west"))
    ep.chat(player, rng.choice((
        "creuse une galerie en ligne droite et recolte le fer et charbon",
        "fais un strip mine en bas pour ramener du minerai",
        "mine en galerie profonde pour choper fer, charbon ou diamant",
    )))
    o0 = ep.turn(
        think=f"je suis en y={y_layer} avec iron_pickaxe -> je creuse un strip_mine vers {d_dir} sur 16 blocs.",
        say=_p_say_ack(rng, f"je pars en strip mine direction {d_dir}", player),
        act=f"<act> strip_mine {d_dir} len=16 expect: ok in 3m",
    )
    if not _is_ok(o0):
        return None
    # Check what ore is exposed; if neither iron_ore nor coal_ore visible, expose iron_ore adjacent
    obs_peek = w.clone().obs()
    if "iron_ore" not in obs_peek and "coal_ore" not in obs_peek:
        _place_vein_near(w, "iron_ore", count=3, dist=2)
    obs1 = ep.obs()
    if "iron_ore" in obs1:
        ore_blk, ore_drop, ore_n = "iron_ore", "raw_iron", 2
    else:
        ore_blk, ore_drop, ore_n = "coal_ore", "coal", 2
    o1 = ep.turn(
        think=rng.choice((
            f"la galerie vers {d_dir} a mis a nu du {ore_blk} -> je recolte {ore_n} blocs.",
            f"filon de {ore_blk} visible en y={y_layer} -> je mine {ore_n} blocs.",
            f"super, {ore_blk} expose dans le tunnel -> je prends {ore_n} blocs pour {player}.",
        )),
        act=f"<act> mine {ore_blk} n={ore_n} expect: have({ore_drop})>=+{ore_n} in 40s",
    )
    if not _is_ok(o1):
        return None
    return ep.export("v5_pro_diamond_and_mine_rush", seed)


# ===========================================================================
# Multi-Process Driver
# ===========================================================================
FAMILIES: List[Tuple[str, Callable[[int, random.Random], Optional[Dict[str, Any]]]]] = [
    ("v5_prereq_and_arithmetic", gen_v5_prereq_and_arithmetic),
    ("v5_anti_loop_hard_masked", gen_v5_anti_loop_hard_masked),
    ("v5_survival_reflex_verified", gen_v5_survival_reflex_verified),
    ("v5_social_obedience_and_primitives", gen_v5_social_obedience_and_primitives),
    ("v5_blueprints_and_build_gating", gen_v5_blueprints_and_build_gating),
    ("v5_memory_commitments_dual", gen_v5_memory_commitments_dual),
    ("v5_pro_diamond_and_mine_rush", gen_v5_pro_diamond_and_mine_rush),
]
FAM_MAP = dict(FAMILIES)


def _worker(args: Tuple[str, int]) -> Optional[Dict[str, Any]]:
    fam_name, seed = args
    fn = FAM_MAP[fam_name]
    fam_salt = zlib.crc32(fam_name.encode("utf-8")) & 0xFFFF
    for retry in range(4):
        s = seed + retry * 7000
        if (810000 <= s <= 819999) or (900000 <= s <= 999999):
            continue
        rng = random.Random(s * 131 + fam_salt)
        try:
            rec = fn(s, rng)
            if rec is not None:
                return rec
        except Exception:
            continue
    return None


def generate_v5_dataset(
    out_path: Path,
    n_per_family: int = 15,
    start_seed: int = 500000,
    jobs: int = 4,
    only_families: Optional[List[str]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    selected = [(n, fn) for n, fn in FAMILIES if not only_families or n in only_families]
    tasks: List[Tuple[str, int]] = []
    for fi, (fam_name, _) in enumerate(selected):
        base = start_seed + fi * 10000
        for i in range(n_per_family):
            seed = base + i
            assert_safe_seed(seed)
            tasks.append((fam_name, seed))

    rows: List[Dict[str, Any]] = []
    if jobs > 1:
        with Pool(jobs) as pool:
            for rec in pool.imap(_worker, tasks, chunksize=4):
                if rec is not None:
                    rows.append(rec)
    else:
        for task in tasks:
            rec = _worker(task)
            if rec is not None:
                rows.append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    fam_counts = Counter(r["family"] for r in rows)
    masked_eps = sum(1 for r in rows if r.get("masked_turn_indices"))
    approx_toks = sum(len(r["text"]) for r in rows) // 4
    rep = {
        "out_path": str(out_path),
        "requested": len(tasks),
        "generated": len(rows),
        "masked_episodes": masked_eps,
        "approx_tokens": approx_toks,
        "elapsed_s": round(time.time() - t0, 2),
        "families": dict(fam_counts),
    }
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="M2X Genesis v5 7-Family Rust-Verified Factory")
    ap.add_argument("--n-per-family", type=int, default=15)
    ap.add_argument("--start-seed", type=int, default=500000)
    ap.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 2)))
    ap.add_argument("--families", default="", help="Optional comma-separated subset of family names")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    only = [x.strip() for x in args.families.split(",") if x.strip()] or None
    rep = generate_v5_dataset(
        out_path=args.out,
        n_per_family=args.n_per_family,
        start_seed=args.start_seed,
        jobs=args.jobs,
        only_families=only,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
