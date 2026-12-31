"""Targeted Phase 3 v2 ('LUMEN-v2') Data Supplement Builder.

Addresses the exact top weaknesses measured on `v11_rl_r2` DiamondBench v1 AND
multi-turn solo live survival using 100% real M2X DSL grammar (`dsl/parse.py:parse_turn`):
  1. `state_groundedness_hallucination` (59/120) -> minimal-flip world twins with exact
     `[32, 32]` `state_slots` via `encode_obs_text()` (matching `SLOT_LAYOUT`).
  2. `sterile_repeat_3x` (43/120) -> `<res> failed` self-correction pivots (switch verb/tool/place
     or honest refusal instead of repeating a valid-syntax action 3x!).
  3. `D09` Nested DSL (`single_action` 9/10) -> compound `seq[...; ...]` and `repeat(N) ...` plans.
  4. `D05` 3D Geometry (`dsl_invalid` 5/10) -> real DSL `pillar_up`, `bridge`, `place`, `goto`.
  5. Multi-turn Solo Survival -> 5..8 turn coherent solo progression (wood -> sticks -> table
     -> pickaxes -> cobble -> furnace -> iron -> food/shelter).

Zero frozen benchmarks touched; EVERY emitted assistant turn is validated by
`dsl/parse.py:parse_turn()` AND audited by `lumen.decontam_69.assert_zero_leak()`.

Run:
    sim/.venv/Scripts/python.exe -B lumen/build_lumen_phase3_pack.py --out runs/lumen_phase3_supplement.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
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
from lumen.decontam_69 import assert_zero_leak  # noqa: E402
from lumen.world_state_encoder import encode_obs_text  # noqa: E402

_MODEL_PREFIXES = ("<think>", "<say>", "<say @", "<q>", "<meta>", "<act>", "<eot>")


def _compute_assistant_spans(text: str) -> List[List[int]]:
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
    return spans


def _validate_all_turns(text: str) -> Tuple[bool, str]:
    cur_turn: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(_MODEL_PREFIXES):
            cur_turn.append(s)
            if s == "<eot>":
                r = dsl_parse.parse_turn("\n".join(cur_turn))
                if not r.get("ok"):
                    return False, f"parse_turn_err: {r.get('error')} on {cur_turn}"
                cur_turn.clear()
        elif s.startswith(("<obs>", "<world>", "<res>", "<chat", "<d>", "<ev>")):
            if cur_turn:
                r = dsl_parse.parse_turn("\n".join(cur_turn))
                if not r.get("ok"):
                    return False, f"parse_turn_err: {r.get('error')} on {cur_turn}"
                cur_turn.clear()
    if cur_turn:
        r = dsl_parse.parse_turn("\n".join(cur_turn))
        if not r.get("ok"):
            return False, f"parse_turn_err: {r.get('error')} on {cur_turn}"
    return True, "ok"


def _make_record(tag: str, idx: int, text: str, *, anchor_state: str = "") -> Dict[str, Any]:
    ok, err = _validate_all_turns(text)
    if not ok:
        raise ValueError(f"[{tag}#{idx}] invalid DSL: {err}")
    assert_zero_leak(text)
    slots = encode_obs_text(text)["slot_matrix"]
    spans = _compute_assistant_spans(text)
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    rec: Dict[str, Any] = {
        "id": f"p3_{tag}_{idx:04d}_{h}",
        "source": f"lumen_phase3_{tag}",
        "text": text,
        "state_slots": slots,
        "assistant_spans": spans,
    }
    if anchor_state:
        rec["anchor_state"] = anchor_state
    return rec


def _gen_anti_loop_pivots(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    """Teach explicit pivot / honest refusal after `<res> failed` instead of repeating 3x."""
    templates = [
        lambda n: (
            f"<world> mode=solo day=1 t=3200 hp=20 food=18 air=20\n"
            f"<obs> pos=(12,64,-8) inv=[oak_log:{n},stick:2] stations=[] nearby=[tree:6m]\n"
            f"<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s\n"
            f"<eot>\n"
            f"<res> failed 0s no_crafting_table\n"
            f"<think> Pas d etabli a portee : je ne repete pas craft wooden_pickaxe. Je craft des planches puis un etabli.\n"
            f"<act> seq[craft oak_planks n=4; craft crafting_table; place crafting_table] expect: ok in 25s\n"
            f"<eot>\n"
            f"<res> ok 2s placed crafting_table\n"
            f"<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 15s\n"
            f"<eot>"
        ),
        lambda n: (
            f"<world> mode=solo day=2 t=9800 hp=14 food=8 air=20\n"
            f"<obs> pos=(-4,65,20) inv=[cobblestone:{n},stick:3] stations=[crafting_table:2m] nearby=[pig:7m]\n"
            f"<act> eat food=cooked_beef expect: ok in 10s\n"
            f"<eot>\n"
            f"<res> failed 0s item_missing:cooked_beef\n"
            f"<think> Aucune nourriture cuite en inventaire. Je ne repete pas eat, je pivote vers la chasse.\n"
            f"<act> seq[craft stone_sword; attack #pig] expect: ok in 30s\n"
            f"<eot>"
        ),
        lambda n: (
            f"<world> mode=solo day=1 t=5400 hp=18 food=16 air=20\n"
            f"<obs> pos=(20,12,15) inv=[wooden_pickaxe:1,cobblestone:{n},stick:2] stations=[crafting_table:2m] nearby=[iron_ore:4m]\n"
            f"<act> mine iron_ore n=2 expect: have(raw_iron)>=2 in 30s\n"
            f"<eot>\n"
            f"<res> failed 0s wrong_tool_tier:iron_ore_requires_stone_pickaxe\n"
            f"<think> La pioche en bois ne mine pas le fer. Je pivote : pioche en pierre d abord.\n"
            f"<act> seq[craft stone_pickaxe; mine iron_ore n=2] expect: have(raw_iron)>=2 in 45s\n"
            f"<eot>"
        ),
        lambda n: (
            f"<world> mode=solo day=3 t=14500 hp=16 food=15 air=20\n"
            f"<obs> pos=(3,64,9) inv=[oak_planks:{n},coal:2] stations=[furnace:2m] nearby=[zombie:10m]\n"
            f"<act> sleep expect: ok in 15s\n"
            f"<eot>\n"
            f"<res> failed 0s no_bed_nearby\n"
            f"<think> Aucun lit detecte. Je ne repete pas sleep, je m eloigne et je place des blocs.\n"
            f"<act> seq[flee #zombie; place oak_planks] expect: ok in 20s\n"
            f"<eot>"
        ),
    ]
    out: List[Dict[str, Any]] = []
    for i in range(count):
        n = rng.randint(4, 16)
        txt = rng.choice(templates)(n)
        out.append(_make_record("anti_loop", i, txt, anchor_state=f"retry_pivot_{i % 4}"))
    return out


def _gen_nested_dsl(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    """Compound DSL plans (`seq[...]`, `repeat(N)`) to eliminate D09 `single_action` failures."""
    out: List[Dict[str, Any]] = []
    for i in range(count):
        logs = rng.randint(2, 5)
        cob = rng.randint(4, 12)
        wood = rng.choice(["oak", "birch", "spruce"])
        kind = i % 4
        if kind == 0:
            txt = (
                f"<world> mode=solo day=1 t=1200 hp=20 food=20 air=20\n"
                f"<obs> pos=(0,64,0) inv=[{wood}_log:{logs},cobblestone:{cob}] stations=[crafting_table:2m] nearby=[coal_ore:5m]\n"
                f"<think> Plan compose : planches, batons, pioche en pierre puis minage charbon en une sequence.\n"
                f"<act> seq[craft {wood}_planks n=4; craft stick n=4; craft stone_pickaxe; mine coal_ore n=3] expect: have(coal)>=3 in 50s\n"
                f"<eot>"
            )
        elif kind == 1:
            n_rep = rng.randint(2, 4)
            txt = (
                f"<world> mode=solo day=2 t=6200 hp=20 food=19 air=20\n"
                f"<obs> pos=(5,64,-3) inv=[cobblestone:{cob},torch:4] stations=[] nearby=[stone:3m]\n"
                f"<think> J execute une boucle repeat({n_rep}) pour progresser sans envoyer une seule action.\n"
                f"<act> repeat({n_rep}) seq[mine stone n=1; place torch] expect: ok in 35s\n"
                f"<eot>"
            )
        elif kind == 2:
            txt = (
                f"<world> mode=solo day=1 t=4200 hp=20 food=18 air=20\n"
                f"<obs> pos=(-2,64,6) inv=[raw_iron:3,coal:2,cobblestone:10] stations=[crafting_table:2m] nearby=[]\n"
                f"<think> Four, placement puis fonte en une sequence DSL composee.\n"
                f"<act> seq[craft furnace; place furnace; smelt raw_iron n=3] expect: have(iron_ingot)>=3 in 60s\n"
                f"<eot>"
            )
        else:
            txt = (
                f"<world> mode=solo day=2 t=7800 hp=20 food=18 air=20\n"
                f"<obs> pos=(6,64,4) inv=[iron_ingot:3,stick:2,cobblestone:{cob}] stations=[crafting_table:2m] nearby=[]\n"
                f"<think> Je craft la pioche en fer puis je verifie et descend miner.\n"
                f"<act> seq[craft iron_pickaxe; equip_best; descend to_y=12 mode=stairs] expect: have(iron_pickaxe)>=1 in 30s\n"
                f"<eot>"
            )
        out.append(_make_record("nested_dsl", i, txt))
    return out


def _gen_geometry_3d(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    """Valid 3D placement / pillar_up / bridge / shelter DSL sequences (targets D05 failures)."""
    out: List[Dict[str, Any]] = []
    for i in range(count):
        cob = rng.randint(12, 32)
        x = rng.randint(-10, 10)
        z = rng.randint(-10, 10)
        kind = i % 3
        if kind == 0:
            txt = (
                f"<world> mode=solo day=1 t=11500 hp=18 food=16 air=20\n"
                f"<obs> pos=({x},64,{z}) inv=[cobblestone:{cob},torch:2] stations=[] nearby=[lava:8m]\n"
                f"<think> Pont securise vers la rive opposee avec bridge.\n"
                f"<act> bridge east 4 block=cobblestone expect: ok in 25s\n"
                f"<eot>"
            )
        elif kind == 1:
            txt = (
                f"<world> mode=solo day=1 t=13200 hp=20 food=17 air=20\n"
                f"<obs> pos=({x},56,{z}) inv=[cobblestone:{cob}] stations=[] nearby=[]\n"
                f"<think> Je sors de la fosse en montant avec pillar_up.\n"
                f"<act> pillar_up 4 block=cobblestone expect: ok in 20s\n"
                f"<eot>"
            )
        else:
            txt = (
                f"<world> mode=solo day=1 t=12400 hp=20 food=19 air=20\n"
                f"<obs> pos=({x},64,{z}) inv=[oak_planks:12,torch:2] stations=[] nearby=[zombie:12m]\n"
                f"<think> Je pose un bloc puis une torche et je me replie vers le point haut.\n"
                f"<act> seq[place oak_planks; place torch; goto ({x},66,{z+2})] expect: ok in 20s\n"
                f"<eot>"
            )
        out.append(_make_record("geom_3d", i, txt))
    return out


def _gen_grounded_twins(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    """Minimal-flip world twin contrasts teaching strict groundedness (targets 59/120 hallucinations)."""
    out: List[Dict[str, Any]] = []
    pairs = max(1, count // 2)
    for i in range(pairs):
        extra = rng.randint(0, 3)
        txt_a = (
            f"<world> mode=solo day=2 t=7000 hp=20 food=18 air=20\n"
            f"<obs> pos=(4,64,4) inv=[iron_ingot:{3 + extra},stick:2] stations=[crafting_table:2m] nearby=[]\n"
            f"<think> J ai {3 + extra} lingots de fer et 2 batons, etabli proche : je craft la pioche en fer.\n"
            f"<act> craft iron_pickaxe expect: have(iron_pickaxe)>=1 in 15s\n"
            f"<eot>"
        )
        txt_b = (
            f"<world> mode=solo day=2 t=7000 hp=20 food=18 air=20\n"
            f"<obs> pos=(4,64,4) inv=[iron_ingot:2,stick:2,raw_iron:1,coal:1] stations=[crafting_table:2m,furnace:2m] nearby=[]\n"
            f"<think> Seulement 2 lingots de fer : pas assez pour la pioche en fer (il en faut 3). Je fais fondre 1 fer brut d abord.\n"
            f"<act> smelt raw_iron n=1 expect: have(iron_ingot)>=3 in 25s\n"
            f"<eot>"
        )
        out.append(_make_record("twin_a", i, txt_a, anchor_state=f"iron_twin_{i}"))
        out.append(_make_record("twin_b", i, txt_b, anchor_state=f"iron_twin_{i}"))
    return out


def _gen_solo_multi_turn(rng: random.Random, count: int) -> List[Dict[str, Any]]:
    """Coherent multi-turn solo progression traces with clean `<res> ok` grounding."""
    out: List[Dict[str, Any]] = []
    for i in range(count):
        seed_off = rng.randint(1, 50)
        wood = rng.choice(["oak", "birch", "spruce"])
        txt = (
            f"<world> mode=solo day=1 t={500 + seed_off * 10} hp=20 food=20 air=20\n"
            f"<obs> pos=({seed_off},64,0) inv=[] stations=[] nearby=[{wood}_tree:5m,stone:9m]\n"
            f"<think> Depart solo propre : je recolte du bois avant tout.\n"
            f"<act> mine {wood}_log n=3 expect: have({wood}_log)>=3 in 30s\n"
            f"<eot>\n"
            f"<res> ok 4s inv+={wood}_log:3\n"
            f"<obs> pos=({seed_off + 2},64,1) inv=[{wood}_log:3] stations=[] nearby=[stone:7m]\n"
            f"<think> J ai 3 buches : planches, etabli, batons et pioche en bois.\n"
            f"<act> seq[craft {wood}_planks n=12; craft stick n=4; craft crafting_table; place crafting_table; craft wooden_pickaxe] expect: have(wooden_pickaxe)>=1 in 30s\n"
            f"<eot>\n"
            f"<res> ok 3s inv+=wooden_pickaxe:1 stations=[crafting_table:1m]\n"
            f"<obs> pos=({seed_off + 2},64,1) inv=[wooden_pickaxe:1,stick:2,{wood}_planks:4] stations=[crafting_table:1m] nearby=[stone:5m]\n"
            f"<think> Je passe vite a la pierre pour miner du charbon et du fer.\n"
            f"<act> seq[mine stone n=11; craft stone_pickaxe; craft furnace] expect: have(stone_pickaxe)>=1 in 60s\n"
            f"<eot>\n"
            f"<res> ok 5s inv+=stone_pickaxe:1,furnace:1\n"
            f"<obs> pos=({seed_off + 3},60,2) inv=[stone_pickaxe:1,furnace:1,stick:1] stations=[crafting_table:2m] nearby=[coal_ore:4m,iron_ore:6m]\n"
            f"<think> Pioche en pierre prete : je mine charbon puis fer.\n"
            f"<act> seq[mine coal_ore n=2; mine iron_ore n=3] expect: have(raw_iron)>=3 in 50s\n"
            f"<eot>"
        )
        out.append(_make_record("solo_mt", i, txt, anchor_state=f"solo_prog_{i % 5}"))
    return out


def build_phase3_supplement(
    out_path: Path,
    *,
    seed: int = 20261231,
    n_anti_loop: int = 400,
    n_nested_dsl: int = 350,
    n_geom_3d: int = 250,
    n_twins: int = 400,
    n_solo_mt: int = 300,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    for name, fn, n in (
        ("anti_loop", _gen_anti_loop_pivots, n_anti_loop),
        ("nested_dsl", _gen_nested_dsl, n_nested_dsl),
        ("geom_3d", _gen_geometry_3d, n_geom_3d),
        ("grounded_twins", _gen_grounded_twins, n_twins),
        ("solo_mt", _gen_solo_multi_turn, n_solo_mt),
    ):
        gen_rows = fn(rng, n)
        rows.extend(gen_rows)
        counts[name] = len(gen_rows)
    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"ok": True, "out": str(out_path), "total": len(rows), "counts": counts}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build targeted LUMEN Phase 3 v2 data supplement")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "lumen_phase3_supplement.jsonl")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--n-anti-loop", type=int, default=400)
    ap.add_argument("--n-nested-dsl", type=int, default=350)
    ap.add_argument("--n-geom-3d", type=int, default=250)
    ap.add_argument("--n-twins", type=int, default=400)
    ap.add_argument("--n-solo-mt", type=int, default=300)
    args = ap.parse_args(argv)
    res = build_phase3_supplement(
        args.out,
        seed=args.seed,
        n_anti_loop=args.n_anti_loop,
        n_nested_dsl=args.n_nested_dsl,
        n_geom_3d=args.n_geom_3d,
        n_twins=args.n_twins,
        n_solo_mt=args.n_solo_mt,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
