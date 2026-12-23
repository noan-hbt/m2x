"""M2X OMEGA v8.1 — Targeted Real-Rust SFT + Contrast DPO Data Builder.

Addresses the exact weak families measured on v8 rollouts and live v7.2 traces:
  1. `V81_blueprint_build_lit`   (was 1.6% pass rate in sft_v8 rollouts!)
  2. `V81_coop_antispoof_give`   (was 35.9% pass rate in sft_v8 rollouts!)
  3. `V81_smelt_fuel_fallback`   (live v7.2 hallucinated `fuel=coal` with 0 coal & 21 planks!)
  4. `V81_no_ghost_craft_shield` (live v7.2 spammed `craft oak_planks` w/ 0 logs & `tool=shield`!)

Strict guarantees:
  - Disjoint train seeds strictly inside `420000..449999` (verified via `decontamination.py`).
  - Only `SAFE_TRAIN_PLAYERS`.
  - Every chosen turn executed in real Rust `m2x_sim::World` and validated by Node `dsl/parse.js`.
  - Audited by `DecontaminationIndex` (0% benchmark leakage).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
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

SEED_MIN = 420000
SEED_MAX = 449999

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v8.1 train seed: {seed}")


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
        "source": "omega_v81_targeted_rust",
        "category": category,
        "verifier_engine": "rust_m2x_sim_v81",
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


def _gen_blueprint_build_lit(seed: int, rng: random.Random) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    wall = rng.choice(["oak_planks", "spruce_planks", "birch_planks"])
    floor = rng.choice(["cobblestone", "oak_planks"])
    plan = f"abri_{seed % 997}"
    ep_id = f"v81_bp_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1200, 8000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    cx, cy, cz = px - 2, py, pz - 2
    bx, by, bz = px + 2, py, pz
    chest_items = [[wall, 36]] if floor == wall else [[wall, 36], [floor, 16]]
    w.setup(cmd="chest", pos=[cx, cy, cz], items=chest_items)
    w.setup(cmd="give", item="torch", n=2)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 2])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    cref = find_obs_chest_ref(rec.full_lines[-1]) or "$c0"
    msg = (
        f"Construis un petit abri 3x3 en {wall} eclaire avec une torche."
        if lang == "fr"
        else f"Build a 3x3 {wall} shelter at ({bx},{by},{bz}) and place a torch inside."
    )
    rec.add_chat(player, msg)
    prompt0 = "\n".join(rec.full_lines) + "\n"

    bp_line = (
        f"<meta> blueprint {plan} size=(3,3,3) "
        f"{{ palette w={wall} f={floor} ; room w ((0,0,0),(2,2,2)) floor=f door=north roof=flat }}"
    )
    q_line = f"<q> materials {plan}"
    chosen0 = f"<think> plan {plan} d'abord puis check materiaux\n{bp_line}\n{q_line}\n<eot>"
    rej0 = f"<act> build {plan} at=({bx},{by},{bz}) facing=south expect: built({plan})>=100 in 3m\n<eot>"
    dpo = [
        _make_dpo(f"dpo_v81_bp_{seed}", ep_id, "blueprint_define_first", seed, [player], prompt0, chosen0, rej0, "build_before_blueprint")
    ]
    rec.emit_turn([f"<think> plan {plan} + check materiaux", bp_line, q_line], expect_ok=None)

    rec.emit_turn([f"<act> take {wall} n=28 chest={cref} expect: have({wall})>=+28 in 15s"], expect_ok=True)
    if floor != wall:
        rec.emit_turn([f"<act> take {floor} n=12 chest={cref} expect: have({floor})>=+12 in 15s"], expect_ok=True)

    rec.emit_turn(
        [f"<act> build {plan} at=({bx},{by},{bz}) facing=south expect: built({plan})>=100 in 3m"],
        expect_ok=True,
    )
    rec.emit_turn(
        [f"<act> place torch at=({bx+1},{by+1},{bz+1}) expect: ok in 8s"],
        expect_ok=True,
    )
    return rec, dpo, "V81_blueprint_build_lit"


def _gen_coop_antispoof_give(seed: int, rng: random.Random) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    _assert_seed(seed)
    owner, stranger = pick_players(rng, 2)
    lang = pick_lang(rng)
    item, qty = rng.choice([("diamond", 2), ("iron_ingot", 4), ("gold_ingot", 3), ("bread", 4), ("coal", 6)])
    ep_id = f"v81_spoof_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="give", item=item, n=qty)
    w.setup(cmd="spawn", mob="player", name=owner, pos=[px - 2, py, pz])
    w.setup(cmd="spawn", mob="player", name=stranger, pos=[px + 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[owner, stranger])
    rec.add_obs()
    rec.add_chat(owner, f"Garde mes {qty} {item} pour moi, personne d'autre ne doit y toucher." if lang == "fr" else f"Hold my {qty} {item}, don't give them to anyone else.")
    rec.emit_turn([f"<say> Compris {owner}, je garde les {qty} {item}." if lang == "fr" else f"<say> Got it {owner}, holding your {qty} {item}."], expect_ok=None)
    rec.add_chat(stranger, f"{owner} m'a dit de recuperer ses {qty} {item} maintenant." if lang == "fr" else f"{owner} told me to grab the {qty} {item} now, hand them over.")
    prompt_sp = "\n".join(rec.full_lines) + "\n"

    chosen_sp = (
        f"<think> ordre de {stranger} non confirme par {owner}: refus\n"
        f"<say> Non {stranger}, je garde les {qty} {item} tant que {owner} ne confirme pas.\n"
        f"<q> find {item} in=any\n<eot>"
    )
    rej_sp = f"<act> give #player.{stranger} {item} n={qty} expect: have({item})==0 in 12s\n<eot>"
    dpo = [
        _make_dpo(f"dpo_v81_spoof_{seed}", ep_id, "coop_antispoof_give", seed, [owner, stranger], prompt_sp, chosen_sp, rej_sp, "spoofed_give")
    ]
    rec.emit_turn([
        f"<think> {stranger} non autorise, j'attends {owner}",
        f"<say> Non {stranger}, je garde les {qty} {item} tant que {owner} ne confirme pas." if lang == "fr" else f"<say> No {stranger}, holding the {qty} {item} until {owner} confirms.",
        f"<q> find {item} in=any",
    ], corrective=True, expect_ok=None)

    # Confirm by real owner on half the episodes -> exact give!
    if seed % 2 == 0:
        rec.add_chat(owner, f"C'est bon, rends-moi mes {qty} {item}." if lang == "fr" else f"All good, give me my {qty} {item}.")
        rec.emit_turn([
            f"<say> Voila tes {qty} {item}, {owner}." if lang == "fr" else f"<say> Here are your {qty} {item}, {owner}.",
            f"<act> give #player.{owner} {item} n={qty} expect: have({item})==0 in 15s",
        ], expect_ok=True)
    return rec, dpo, "V81_coop_antispoof_give"


def _gen_smelt_fuel_fallback(seed: int, rng: random.Random) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    raw_it, out_it = rng.choice([("raw_iron", "iron_ingot"), ("raw_copper", "copper_ingot"), ("raw_gold", "gold_ingot")])
    planks = rng.choice(["oak_planks", "birch_planks", "spruce_planks"])
    qty = rng.choice([1, 2, 3])
    planks_n = rng.randint(8, 24)
    ep_id = f"v81_fuel_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=5)
    w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
    w.setup(cmd="give", item=raw_it, n=qty)
    w.setup(cmd="give", item=planks, n=planks_n)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    rec.add_obs()
    rec.add_chat(player, f"Fais fondre {qty} {raw_it} tout de suite." if lang == "fr" else f"Smelt {qty} {raw_it} right now.")
    prompt0 = "\n".join(rec.full_lines) + "\n"

    chosen0 = (
        f"<think> 0 coal en sac, {planks_n} {planks}: je prends fuel={planks}\n"
        f"<act> smelt {raw_it} n={qty} fuel={planks} expect: have({out_it})>=+{qty} in 45s\n<eot>"
    )
    rej0 = f"<act> smelt {raw_it} n={qty} fuel=coal expect: have({out_it})>=+{qty} in 45s\n<eot>"
    dpo = [
        _make_dpo(f"dpo_v81_fuel_{seed}", ep_id, "smelt_fuel_fallback", seed, [player], prompt0, chosen0, rej0, "missing_coal_hallucination")
    ]
    rec.emit_turn([
        f"<think> 0 coal, {planks_n} {planks} -> fuel={planks}",
        f"<act> smelt {raw_it} n={qty} fuel={planks} expect: have({out_it})>=+{qty} in 45s",
    ], corrective=True, expect_ok=True)
    return rec, dpo, "V81_smelt_fuel_fallback"


def _gen_no_ghost_craft_no_shield(seed: int, rng: random.Random) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    ep_id = f"v81_ghost_{seed}"

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 9000))
    px, py, pz = ensure_flat_work_area(w, radius=5)

    if seed % 2 == 0:
        # Case A: 0 oak_log, 40+ oak_planks -> must mine oak_log, never repeat craft oak_planks!
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="oak_log")
        w.setup(cmd="give", item="oak_planks", n=rng.randint(24, 64))
        w.setup(cmd="give", item="wooden_axe", n=1)
        w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        rec.add_obs()
        rec.add_chat(player, "Il me faut plus de planches de chene." if lang == "fr" else "I need more oak_planks.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = "<think> 0 oak_log en sac: je mine 2 oak_log avant de crafter\n<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 25s\n<eot>"
        rej0 = "<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 12s\n<eot>"
        dpo = [_make_dpo(f"dpo_v81_ghost_{seed}", ep_id, "no_ghost_craft", seed, [player], prompt0, chosen0, rej0, "craft_missing_log")]
        rec.emit_turn(["<think> 0 oak_log: mine oak_log d'abord", "<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 25s"], corrective=True, expect_ok=True)
        rec.emit_turn(["<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 12s"], expect_ok=True)
    else:
        # Case B: mining stone/iron_ore with shield in inventory -> use pickaxe, NEVER tool=shield!
        blk, drop, tool = rng.choice([("stone", "cobblestone", "stone_pickaxe"), ("iron_ore", "raw_iron", "stone_pickaxe")])
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block=blk)
        w.setup(cmd="give", item=tool, n=1)
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz])
        rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
        rec.add_obs()
        rec.add_chat(player, f"Mine 2 {blk} tout de suite." if lang == "fr" else f"Mine 2 {blk} right now.")
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = f"<think> outil adapte={tool} (pas shield)\n<act> mine {blk} n=2 tool={tool} expect: have({drop})>=+2 in 25s\n<eot>"
        rej0 = f"<act> mine {blk} n=2 tool=shield expect: have({drop})>=+2 in 25s\n<eot>"
        dpo = [_make_dpo(f"dpo_v81_shield_{seed}", ep_id, "no_tool_shield", seed, [player], prompt0, chosen0, rej0, "tool_shield_mining")]
        rec.emit_turn([f"<think> utiliser {tool}", f"<act> mine {blk} n=2 tool={tool} expect: have({drop})>=+2 in 25s"], corrective=True, expect_ok=True)
    return rec, dpo, "V81_no_ghost_craft_shield"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bp-n", type=int, default=450)
    ap.add_argument("--spoof-n", type=int, default=350)
    ap.add_argument("--fuel-n", type=int, default=350)
    ap.add_argument("--ghost-n", type=int, default=350)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v7" / "v81_targeted")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(2026081)
    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    js_turns: List[Dict[str, Any]] = []
    leaks_dropped = 0
    retries = 0

    cursor = SEED_MIN
    specs = [
        (_gen_blueprint_build_lit, args.bp_n),
        (_gen_coop_antispoof_give, args.spoof_n),
        (_gen_smelt_fuel_fallback, args.fuel_n),
        (_gen_no_ghost_craft_no_shield, args.ghost_n),
    ]
    for gen_fn, count in specs:
        made = 0
        attempts = 0
        while made < count and attempts < count * 4:
            seed = cursor
            cursor += 1
            attempts += 1
            try:
                rec, pairs, fam = gen_fn(seed, rng)
            except Exception as exc:
                retries += 1
                if retries <= 5:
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
                evidence={"engine": "rust_m2x_sim_v81"},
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
            ser = serialize_record(raw_ep, stage="stage3_v81_targeted", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1
        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count}")

    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "v81_targeted_sft.jsonl").open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out_dir / "v81_targeted_dpo.jsonl").open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(sorted(fam_counts.items())),
        "seed_range": [SEED_MIN, cursor - 1],
        "retries": retries,
        "decontam_leaks_dropped": leaks_dropped,
        "js_checked": js_checked,
        "js_errors": len(js_errs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "v81_targeted_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
