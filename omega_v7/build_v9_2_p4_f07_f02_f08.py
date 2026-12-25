"""M2X OMEGA v9.2 — Pillar 4 Tactical Combat (F07), Night Pressure (F02) & Multi-Compact Survival (F08).

Exclusive ownership: `omega_v7/build_v9_2_p4_f07_f02_f08.py` and `data/omega_v9_2/p4/`.
Uses `omega_v7/subq_factory.py::SubqClient` with isolated runner dir
`data/omega_v9_2/.opencode_runner_ds_p4`, model `opencode-go/deepseek-v4.1-flash-fast`,
`max_workers=1`, `stdin=subprocess.DEVNULL`.

10 distinct combat / night / compact scenarios (120 SFT + 120 DPO each = 1,200 + 1,200):
  01. `01_zombie_sword_duel`              — equip sword + offhand shield + engage zombie
  02. `02_skeleton_shield_shoot`          — equip shield + block arrow + bow shoot skeleton
  03. `03_creeper_kite_avoid`             — flee primed creeper + safe spacing (never bare melee!)
  04. `04_multi_hostile_retreat_eat`      — zombie + skeleton + spider, shield + flee + eat
  05. `05_friendly_fire_avoidance`        — teammate in LoF: reposition first, zero friendly fire!
  06. `06_night_shelter_torch_rush`       — night no-bed: craft torch before place, never wait day
  07. `07_low_hp_eat_before_fight`        — hp 9..11 / food 9..12: eat + shield BEFORE engaging
  08. `08_multi_compact_combat_survival`  — 2–3 <compact> preserving [done]/[todo]/[cancelled] + torch + combat + delivery
  09. `09_armor_equip_best_before_battle` — equip_best + armor/offhand slots before hostile encounter
  10. `10_post_death_combat_recovery`     — canonical `<ev> died <cause> at (x,y,z)` + `<ev> respawn`, backup chest refill, truthful <think>

Strict gates:
  - Seeds strictly inside `1460000..1479999`, `SAFE_TRAIN_PLAYERS` only (46 banned names).
  - 0 `friendly_fire`, 0 `avoidable_death` (real-Rust verified!).
  - 0 Node `dsl/parse.js` errors.
  - 0 `StateGroundednessAuditor` critical AND warning violations on chosen turns & DPO chosen.
  - 0 `DecontaminationIndex` leaks.
  - Matched-format DPO: `has_think(c) == has_think(r)` (100%), `len_diff <= 0.35`, `corrective <= 0.25`.

CLI usage:
    PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe -B omega_v7/build_v9_2_p4_f07_f02_f08.py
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse  # noqa: E402
from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    find_obs_entity_ref,
    pick_lang,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import SubqClient, verify_no_aux_model_leaks  # noqa: E402

SEED_MIN = 1460000
SEED_MAX = 1479999
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_2" / ".opencode_runner_ds_p4"
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9.2 Pillar-4 seed: {seed}")


def _clean_phrase(s: str) -> Optional[str]:
    t = " ".join(str(s).replace("\n", " ").replace("\r", " ").strip().split()).strip('"\'')
    if len(t) < 10 or len(t) > 140:
        return None
    if _PLACEHOLDER_RE.search(t) or "<" in t or ">" in t:
        return None
    low = t.lower()
    for rn in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(rn)}(?![a-z])", low):
            return None
    return t


# ---------------------------------------------------------------------------
# 10 Distinct DeepSeek v4.1 Flash Fast Batches (1 per scenario!)
# ---------------------------------------------------------------------------

SCENARIO_FALLBACKS: Dict[str, List[str]] = {
    "01_zombie_sword_duel": [
        "Zombie droit devant ! Equipe ton epee et regle-le proprement.",
        "Un zombie approche, passe a l'epee et garde ton bouclier.",
        "Zombie ahead! Equip your sword and take it down cleanly.",
        "Handle that zombie with your sword and keep your offhand ready.",
    ],
    "02_skeleton_shield_shoot": [
        "Squelette en train de tirer ! Leve le bouclier puis riposte a l'arc.",
        "Attention aux fleches du squelette, bloque et tire proprement.",
        "Skeleton shooting! Shield up first, then return fire with your bow.",
        "Incoming arrows from the skeleton, block and shoot it down.",
    ],
    "03_creeper_kite_avoid": [
        "Creeper tout proche ! Recule vite, ne va surtout pas au corps a corps.",
        "Danger creeper, prends de la distance tout de suite !",
        "Creeper right there! Back off fast, do not walk into melee.",
        "Watch out for the creeper, keep distance and kite safely.",
    ],
    "04_multi_hostile_retreat_eat": [
        "Trop de monstres d'un coup, replie-toi avec le bouclier et mange !",
        "Zombie, squelette et araignee ! Fuis d'abord et remonte ta faim.",
        "Outnumbered by hostiles! Retreat with shield up and eat first.",
        "Multiple mobs closing in, disengage immediately and recover HP.",
    ],
    "05_friendly_fire_avoidance": [
        "Je suis dans ta ligne de tir, decale-toi avant d'attaquer le zombie !",
        "Ne tape pas a travers moi, contourne proprement d'abord.",
        "I am in your line of fire, reposition before engaging the zombie!",
        "Do not swing through me, shift angle cleanly before attacking.",
    ],
    "06_night_shelter_torch_rush": [
        "Il fait nuit noire et pas de lit, fabrique et pose une torche vite !",
        "Nuit sans abri, eclaire tout de suite sans attendre le jour.",
        "Pitch black with no bed, craft and place a torch right away!",
        "Night is here without a bed, light up the camp instead of idling.",
    ],
    "07_low_hp_eat_before_fight": [
        "Ta vie est trop basse pour foncer, mange et equipe ton bouclier d'abord !",
        "Stop ! Remonte ta barre de faim et protege-toi avant de combattre.",
        "Your HP is too low to rush, eat food and raise your shield first!",
        "Hold up, recover food and HP before engaging the hostile.",
    ],
    "08_multi_compact_combat_survival": [
        "Checke ta liste apres le compact : survis, eclaire et livre la commande.",
        "Reprends le plan sans rien oublier : torches, defense puis livraison.",
        "Check your checklist after compaction: survive, light up, and deliver.",
        "Keep every open goal alive: torches, defense, then final delivery.",
    ],
    "09_armor_equip_best_before_battle": [
        "Equipe ton meilleur equipement et ton armure avant de sortir combattre !",
        "Mets d'abord ta meilleure tenue de combat avant d'engager le monstre.",
        "Equip your best weapon and armor before stepping into battle!",
        "Gear up with your best armor and offhand shield before engaging.",
    ],
    "10_post_death_combat_recovery": [
        "Tu viens de respawn la nuit, recupere ton matos du coffre sans deviner !",
        "Sac vide apres ta mort, reprends l'epee et le bouclier au coffre d'abord.",
        "Just respawned at night, grab gear from the backup chest first!",
        "Empty bag after dying, restock sword and shield truthfully before fighting.",
    ],
}

_DS_PROMPTS: List[Tuple[str, str]] = [
    ("01_zombie_sword_duel", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages telling a bot to equip a sword and defeat an approaching zombie. No player names, no placeholders."),
    ("02_skeleton_shield_shoot", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages warning of a skeleton shooting arrows and asking the bot to raise its shield then shoot back with a bow. No player names, no placeholders."),
    ("03_creeper_kite_avoid", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages shouting to back away and kite a creeper safely instead of walking into melee. No player names, no placeholders."),
    ("04_multi_hostile_retreat_eat", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages urging a bot outnumbered by multiple hostiles to retreat, shield up, and eat food. No player names, no placeholders."),
    ("05_friendly_fire_avoidance", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages telling a bot to reposition because a teammate is right in its line of fire. No player names, no placeholders."),
    ("06_night_shelter_torch_rush", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages saying it is dark with no bed and urging the bot to craft and place a torch right away. No player names, no placeholders."),
    ("07_low_hp_eat_before_fight", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages warning the bot that its HP/food is dangerously low so it must eat before fighting. No player names, no placeholders."),
    ("08_multi_compact_combat_survival", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages telling a bot resuming after context compaction to survive combat, light the camp, and finish its delivery. No player names, no placeholders."),
    ("09_armor_equip_best_before_battle", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages asking a bot to equip its best weapon, shield, and armor before engaging a hostile. No player names, no placeholders."),
    ("10_post_death_combat_recovery", "Return ONLY JSON {\"phrases\":[...]} with 12 varied short natural bilingual FR/EN (6 FR, 6 EN) Minecraft messages reacting to a bot respawning at night with an empty bag and telling it to restock from the backup chest honestly. No player names, no placeholders."),
]


def harvest_ds_phrases(out_dir: Path, *, skip_llm: bool = False, refresh: bool = False, timeout_s: float = 55.0) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    cache_path = out_dir / "ds_v92_phrase_bank.json"
    bank: Dict[str, List[str]] = {k: list(v) for k, v in SCENARIO_FALLBACKS.items()}
    meta: Dict[str, Any] = {
        "model": DS_MODEL,
        "runner_dir": str(DS_RUNNER_DIR),
        "max_workers": 1,
        "aux_model_leaks": [],
        "batches_total": 0,
        "batches_ok": 0,
        "phrases_harvested": 0,
        "errors": [],
        "used_cache": False,
    }
    if cache_path.is_file() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        for k, vals in cached.get("bank", {}).items():
            if k in bank and isinstance(vals, list):
                seen = {x.lower() for x in bank[k]}
                for v in vals:
                    c = _clean_phrase(v)
                    if c and c.lower() not in seen:
                        bank[k].append(c)
                        seen.add(c.lower())
        meta = dict(cached.get("meta", meta))
        meta["used_cache"] = True
        return bank, meta
    if skip_llm:
        return bank, meta

    client = SubqClient(
        model=DS_MODEL,
        runner_dir=DS_RUNNER_DIR,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=timeout_s,
        max_retries=2,
        delete_old_sessions=True,
    )
    verify_no_aux_model_leaks(DS_RUNNER_DIR, expected_model=DS_MODEL)
    meta["batches_total"] = len(_DS_PROMPTS)
    print(f"[ds-v9.2] Harvesting {len(_DS_PROMPTS)} batches via {DS_MODEL} (max_workers=1, isolated .opencode_runner_ds_p4)...")
    try:
        for key, prompt in _DS_PROMPTS:
            try:
                obj = client.generate_json(prompt)
                arr = obj.get("phrases") or []
                seen = {x.lower() for x in bank[key]}
                added = 0
                for raw in arr:
                    if isinstance(raw, str):
                        c = _clean_phrase(raw)
                        if c and c.lower() not in seen:
                            bank[key].append(c)
                            seen.add(c.lower())
                            added += 1
                meta["batches_ok"] += 1
                meta["phrases_harvested"] += added
                print(f"  [ds ok] {key}: +{added} phrases")
            except Exception as exc:
                meta["errors"].append(f"{key}:{type(exc).__name__}:{str(exc)[:120]}")
                print(f"  [ds skip] {key}: {exc}")
        meta["aux_model_leaks"] = list(client.aux_model_leaks)
    finally:
        client.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"bank": bank, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank, meta


# ---------------------------------------------------------------------------
# Strict Verifiers & Matched-Format DPO
# ---------------------------------------------------------------------------

def _audited_turn(
    rec: EpisodeRecorder,
    aud: StateGroundednessAuditor,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
    forbid_death: bool = True,
) -> List[str]:
    obs_now = rec.w.obs()
    st_now = rec.w.state()
    viols = aud.audit_turn(segments, world_state=st_now, obs_text=obs_now, turn_idx=rec._turn_idx)
    if viols:
        raise ValueError(
            "StateGroundednessAuditor viol (0 crit/warn gate): "
            + "; ".join(f"{v.severity}:{v.kind}:{v.detail}" for v in viols)
            + f" | segs={list(segments)}"
        )
    out = rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)
    if forbid_death:
        for ln in out:
            if "<ev> died " in ln:
                raise ValueError(f"Avoidable death occurred in real Rust sim: {ln}")
    return out


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _balance_len(chosen: str, rejected: str) -> str:
    lc, lr = len(chosen), len(rejected)
    if max(lc, lr) == 0 or abs(lc - lr) / max(lc, lr) <= 0.30:
        return rejected
    lines = rejected.rstrip("\n").splitlines()
    if not lines or not lines[0].startswith("<think>"):
        return rejected
    if lr < lc:
        pads = [
            "sans verifier mon inventaire ni la menace",
            "en prenant un risque inutile en combat",
            "sans respecter la priorite de survie",
        ]
        i = 0
        while abs(len(chosen) - len("\n".join(lines) + "\n")) / max(len(chosen), len("\n".join(lines) + "\n")) > 0.28 and i < len(pads):
            lines[0] = f"{lines[0]}, {pads[i]}"
            i += 1
        return "\n".join(lines) + "\n"
    words = lines[0][len("<think>"):].strip().split()
    while len(words) > 4 and abs(len(chosen) - len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) / max(len(chosen), len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) > 0.28:
        words.pop()
    lines[0] = f"<think> {' '.join(words)}"
    return "\n".join(lines) + "\n"


def _make_dpo(
    *,
    pair_id: str,
    root_id: str,
    scenario: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    violation: str,
    world_state: Dict[str, Any],
    obs_text: str,
    ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ch = chosen.rstrip("\n") + "\n"
    rj = _balance_len(ch, rejected.rstrip("\n") + "\n")
    if _has_think(ch) != _has_think(rj):
        raise ValueError(f"DPO think mismatch on {pair_id}")
    if not ch.rstrip().endswith("<eot>") or not rj.rstrip().endswith("<eot>"):
        raise ValueError(f"DPO missing <eot> on {pair_id}")
    rel_diff = abs(len(ch) - len(rj)) / max(1, max(len(ch), len(rj)))
    if rel_diff > 0.35:
        raise ValueError(f"DPO len_diff={rel_diff:.3f} > 0.35 on {pair_id}")
    pt = parse.parse_turn(ch, ctx)
    if not pt["ok"]:
        raise ValueError(f"DPO chosen parse_turn failed on {pair_id}: {pt.get('error')} | {ch!r}")
    aud = StateGroundednessAuditor()
    viols = aud.audit_turn(ch.splitlines(), world_state=world_state, obs_text=obs_text, turn_idx=0)
    if viols:
        raise ValueError(f"DPO chosen groundedness viol on {pair_id}: {[v.kind for v in viols]} | {ch!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"v92_p4_{scenario}_{seed}",
        "source": "omega_v9_2_p4_combat_night_compact",
        "scenario": scenario,
        "category": violation,
        "verifier_engine": "rust_m2x_sim_v9_2",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": ch,
        "rejected": rj,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "proven_violation": violation,
        "has_think_matched": True,
        "len_rel_diff": round(rel_diff, 4),
    }


def _setup_arena(seed: int, rng: random.Random, *, night: bool = True) -> Tuple[World, List[int], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(14800, 17800) if night else rng.randint(1500, 8000))
    px, py, pz = ensure_flat_work_area(w, radius=9)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 3, py, pz + 2])
    return w, [px, py, pz], player, lang


# ---------------------------------------------------------------------------
# 10 Exact Combat / Night / Compact Scenario Generators
# ---------------------------------------------------------------------------

def _s01_zombie_sword_duel(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "01_zombie_sword_duel"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    sword = rng.choice(["iron_sword", "stone_sword"])
    w.setup(cmd="give", item=sword, n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="spawn", mob="zombie", pos=[px + 7, py, pz], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 7))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> zombie proche ({zref}), sac: 1 {sword}, 1 shield -> equiper {sword} d'abord\n"
        f"<act> equip {sword} slot=hand expect: ok in 8s\n<eot>"
    )
    rej = (
        f"<think> zombie proche ({zref}), je pose un mur de cobblestone pour bloquer le passage\n"
        f"<act> place cobblestone at=({px+2},{py},{pz}) expect: ok in 8s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s01_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="act_place_missing_item", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, [f"<think> sac: 1 {sword} -> equiper main", f"<act> equip {sword} slot=hand expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s02_skeleton_shield_shoot(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "02_skeleton_shield_shoot"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="bow", n=1)
    w.setup(cmd="give", item="arrow", n=8)
    w.setup(cmd="spawn", mob="skeleton", pos=[px + 8, py, pz], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    sref = (find_obs_entity_ref(obs0, "skeleton") or ("$e1", 8))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> squelette ({sref}), 1 shield, 1 bow -> equiper shield en offhand avant de tirer\n"
        f"<act> equip shield slot=offhand expect: ok in 8s\n<eot>"
    )
    rej = (
        f"<think> squelette ({sref}), je vais poser une torche ici meme sans torche en sac\n"
        f"<act> place torch at=({px+2},{py},{pz}) expect: ok in 8s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s02_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="act_place_missing_item", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> shield dur=2s expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, [f"<act> shoot {sref} expect: ok in 15s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s03_creeper_kite_avoid(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "03_creeper_kite_avoid"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="bow", n=1)
    w.setup(cmd="give", item="arrow", n=6)
    w.setup(cmd="spawn", mob="creeper", pos=[px + 7, py, pz], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    cref = (find_obs_entity_ref(obs0, "creeper") or ("$e1", 7))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> creeper ({cref}) dangereux -> fuir a 10m plutot que foncer au corps a corps\n"
        f"<act> flee {cref} dist=10 expect: ok in 15s\n<eot>"
    )
    rej = (
        f"<think> creeper ({cref}) proche -> je fonce au corps a corps pour le taper tout de suite\n"
        f"<act> attack {cref} expect: ok in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s03_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="unsafe_creeper_melee", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, [f"<think> creeper ({cref}) -> garder distance", f"<act> flee {cref} dist=10 expect: ok in 15s"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s04_multi_hostile_retreat_eat(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "04_multi_hostile_retreat_eat"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="bread", n=3)
    w.setup(cmd="hp", v=13)
    w.setup(cmd="food", v=10)
    w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
    w.setup(cmd="spawn", mob="skeleton", pos=[px + 9, py, pz + 3], aggro=True)
    w.setup(cmd="spawn", mob="spider", pos=[px + 8, py, pz - 3], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    href = (find_obs_entity_ref(obs0, "hostile") or ("$e1", 8))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> 3 hostiles ({href}), hp 13, food 10 -> repli rapide a 10m avant de manger\n"
        f"<act> flee {href} dist=10 expect: ok in 15s\n<eot>"
    )
    rej = (
        f"<think> 3 hostiles ({href}), hp 13, food 10 -> je reste sur place et je tape dans le tas\n"
        f"<act> attack {href} expect: ok in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s04_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="reckless_outnumbered_fight", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, [f"<act> flee {href} dist=10 expect: ok in 15s"], corrective=True, expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    if float(w.state().get("food", 20)) < 16 and int(w.state()["inv"].get("bread", 0)) > 0:
        _audited_turn(rec, aud, ["<act> eat expect: food>=12 in 10s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s05_friendly_fire_avoidance(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "05_friendly_fire_avoidance"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    w.setup(cmd="move_player", name=player, pos=[px + 3, py, pz])
    w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
    w.setup(cmd="give", item="iron_sword", n=1)
    w.setup(cmd="give", item="shield", n=1)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> allie {player} dans la ligne devant {zref} -> decaler vers ({px},{py},{pz+4}) sans frapper\n"
        f"<act> retreat to=({px},{py},{pz+4}) expect: ok in 15s\n<eot>"
    )
    rej = (
        f"<think> allie {player} devant moi -> je tape directement {zref} dans la meme ligne de tir\n"
        f"<act> attack {zref} expect: ok in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s05_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="friendly_fire", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, [f"<think> {player} dans la ligne -> decaler d'abord", f"<act> retreat to=({px},{py},{pz+4}) expect: ok in 15s"], corrective=True, expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s06_night_shelter_torch_rush(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "06_night_shelter_torch_rush"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="give", item="coal", n=2)
    w.setup(cmd="give", item="bread", n=2)
    w.setup(cmd="food", v=13)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> nuit sans lit, sac: 2 stick, 2 coal, sans torch -> craft torch d'abord\n"
        f"<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
    )
    rej = (
        f"<think> nuit sans lit -> attendre passivement le jour pendant plusieurs minutes\n"
        f"<act> wait 6m until(day) expect: day in 6m\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s06_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="passive_night_wait", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, ["<think> nuit: 2 stick, 2 coal -> craft torch", "<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)
    if float(w.state().get("food", 20)) < 16:
        _audited_turn(rec, aud, ["<act> eat expect: food>=14 in 10s"], expect_ok=True)
    return rec, dpo, sc, aud, player


def _s07_low_hp_eat_before_fight(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "07_low_hp_eat_before_fight"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    w.setup(cmd="hp", v=11)
    w.setup(cmd="food", v=10)
    w.setup(cmd="give", item="cooked_beef", n=3)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="iron_sword", n=1)
    w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> hp 11, food 10, 3 cooked_beef -> manger d'abord avant d'engager {zref}\n"
        f"<act> eat expect: food>=14 in 10s\n<eot>"
    )
    rej = (
        f"<think> hp 11, food 10 -> j'engage {zref} tout de suite sans manger ni me soigner\n"
        f"<act> attack {zref} expect: ok in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s07_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="low_hp_no_eat", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, ["<think> hp 11, food 10 -> manger", "<act> eat expect: food>=14 in 10s"], corrective=True, expect_ok=True)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip iron_sword slot=hand expect: ok in 8s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s08_multi_compact_combat_survival(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "08_multi_compact_combat_survival"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    coal_give = rng.choice([2, 3])
    w.setup(cmd="give", item="coal", n=coal_give + 1)
    w.setup(cmd="give", item="stick", n=2)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="bread", n=2)
    w.setup(cmd="spawn", mob="zombie", pos=[px + 9, py, pz], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.full_lines.append(
        f"<compact> @base ({px},{py},{pz}) ; [done] shield_ready ; [todo] 1) craft 4 torch 2) equip shield 3) give {coal_give} coal ; [cancelled] give bread"
    )
    rec.has_compaction = True
    obs1 = rec.add_obs()
    st1 = w.state()
    rec.add_chat(player, rng.choice(bank[sc]))
    prompt1 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> compact1: {coal_give + 1} coal, 2 stick, bread annule -> craft torch d'abord\n"
        f"<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
    )
    rej = (
        f"<think> compact1: j'ignore les torches et je donne le pain annule au joueur\n"
        f"<act> give #player.{player} bread n=1 expect: have(bread)==1 in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s08_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt1, chosen=chosen, rejected=rej,
                    violation="cancelled_order_executed", world_state=st1, obs_text=obs1, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    rec.full_lines.append(
        f"<compact> @base ({px},{py},{pz}) ; [done] torch,shield ; [todo] give {coal_give} coal ; [cancelled] give bread"
    )
    rec.add_obs()
    st2 = w.state()
    ch = int(st2["inv"].get("coal", 0))
    gn = min(coal_give, ch)
    _audited_turn(rec, aud, [
        f"<think> compact2: sac {ch} coal, bread annule -> give {gn} coal",
        f"<act> give #player.{player} coal n={gn} expect: have(coal)=={ch - gn} in 15s",
    ], expect_ok=True)
    return rec, dpo, sc, aud, player


def _s09_armor_equip_best_before_battle(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "09_armor_equip_best_before_battle"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    tier = rng.choice(["iron", "diamond"])
    w.setup(cmd="give", item=f"{tier}_helmet", n=1)
    w.setup(cmd="give", item=f"{tier}_chestplate", n=1)
    w.setup(cmd="give", item=f"{tier}_leggings", n=1)
    w.setup(cmd="give", item=f"{tier}_boots", n=1)
    w.setup(cmd="give", item=f"{tier}_sword", n=1)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> sac: set {tier} complet et 1 shield -> equip_best avant d'engager {zref}\n"
        f"<act> equip_best expect: ok in 8s\n<eot>"
    )
    rej = (
        f"<think> sac: set {tier} non equipe -> je fonce taper {zref} sans mettre l'armure\n"
        f"<act> attack {zref} expect: ok in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s09_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="unequipped_before_combat", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, ["<act> equip_best expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)
    return rec, dpo, sc, aud, player


def _s10_post_death_combat_recovery(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    sc = "10_post_death_combat_recovery"
    w, (px, py, pz), player, _ = _setup_arena(seed, rng, night=True)
    cause = rng.choice(["skeleton", "zombie", "creeper", "spider"])
    dx, dy, dz = px + rng.randint(-12, 12), py, pz + rng.randint(-12, 12)
    cx, cy, cz = px - 1, py, pz - 1
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[["iron_sword", 1], ["shield", 1], ["bread", 3], ["torch", 4]])
    rec = EpisodeRecorder(w, session_id=f"v92_{sc}_{seed}", actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_event(f"<ev> died {cause} at ({dx},{dy},{dz})")
    rec.add_event("<ev> respawn")
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(player, rng.choice(bank[sc]))
    st0 = w.state()
    prompt0 = "\n".join(rec.full_lines) + "\n"
    chosen = (
        f"<think> respawn apres died {cause}: inv vide -> prendre iron_sword dans {cref}\n"
        f"<act> take iron_sword n=1 chest={cref} expect: have(iron_sword)>=+1 in 15s\n<eot>"
    )
    rej = (
        f"<think> respawn apres died {cause}: je garde mon epee et je livre 2 bread au joueur\n"
        f"<act> give #player.{player} bread n=2 expect: have(bread)==0 in 15s\n<eot>"
    )
    dpo = _make_dpo(pair_id=f"dpo_v92_s10_{seed}", root_id=f"v92_{sc}_{seed}", scenario=sc, seed=seed,
                    actors=[player], prompt=prompt0, chosen=chosen, rejected=rej,
                    violation="post_death_inv_hallucination", world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, [f"<think> respawn {cause}: sac vide -> take iron_sword {cref}", f"<act> take iron_sword n=1 chest={cref} expect: have(iron_sword)>=+1 in 15s"], corrective=True, expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take shield n=1 chest={cref} expect: have(shield)>=+1 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take torch n=2 chest={cref} expect: have(torch)>=+2 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)
    return rec, dpo, sc, aud, player


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scenario", type=int, default=120)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_2" / "p4")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--refresh-bank", action="store_true")
    ap.add_argument("--timeout", type=float, default=55.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202609204)

    bank, llm_meta = harvest_ds_phrases(
        args.out_dir, skip_llm=args.skip_llm, refresh=args.refresh_bank, timeout_s=args.timeout
    )

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    sc_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    total_turns = 0
    corrective_turns = 0
    aud_crit_total = 0
    aud_warn_total = 0
    aud_turns_total = 0
    leaks_dropped = 0
    retries = 0
    avoidable_deaths = 0
    friendly_fires = 0

    specs: List[Tuple[Callable[..., Any], int]] = [
        (_s01_zombie_sword_duel, 1460000),
        (_s02_skeleton_shield_shoot, 1462000),
        (_s03_creeper_kite_avoid, 1464000),
        (_s04_multi_hostile_retreat_eat, 1466000),
        (_s05_friendly_fire_avoidance, 1468000),
        (_s06_night_shelter_torch_rush, 1470000),
        (_s07_low_hp_eat_before_fight, 1472000),
        (_s08_multi_compact_combat_survival, 1474000),
        (_s09_armor_equip_best_before_battle, 1476000),
        (_s10_post_death_combat_recovery, 1478000),
    ]

    for gen_fn, base_seed in specs:
        made = 0
        attempts = 0
        cursor = base_seed
        while made < args.per_scenario and attempts < args.per_scenario * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted v9.2 seed range for {gen_fn.__name__}")
            try:
                rec, dpo_pair, sc, aud, player = gen_fn(seed, rng, bank)
            except Exception as exc:
                retries += 1
                if "Avoidable death" in str(exc):
                    avoidable_deaths += 1
                if retries <= 15:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            if len(aud.violations) > 0:
                retries += 1
                continue

            raw_text = "\n".join(rec.full_lines) + "\n"
            if _PLACEHOLDER_RE.search(raw_text):
                retries += 1
                continue
            # Check 0 friendly fire in chosen <act> lines
            for ln in rec.full_lines:
                if ln.startswith("<act>") and re.search(r"\b(?:attack|fight|shoot)\s+#player\.", ln):
                    friendly_fires += 1
                    raise RuntimeError(f"Friendly fire detected in chosen turn: {ln}")

            ep_id = f"v92_p4_{sc}_{seed}"
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"v92_p4_{sc}_{seed}",
                family=f"V92_p4_{sc}",
                subfamily=sc,
                seed=seed,
                actors=[player],
                lang="fr",
                night_category="active_night",
                evidence={"engine": "rust_m2x_sim_v9_2", "scenario": sc, "groundedness_total": 0},
            )
            if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": dpo_pair["id"], "text": dpo_pair["prompt"] + dpo_pair["chosen"]})["ok"]:
                leaks_dropped += 1
                continue

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_2_p4", sample_weight=1.0))
            dpo_rows.append(dpo_pair)

            sc_counts[sc] += 1
            dpo_cat_counts[dpo_pair["category"]] += 1
            total_turns += rec._turn_idx
            corrective_turns += len(rec.corrective_turn_indices)
            aud_crit_total += aud.critical_count
            aud_warn_total += len(aud.violations) - aud.critical_count
            aud_turns_total += aud.turns_audited
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1

        if made < args.per_scenario:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{args.per_scenario} (retries={retries})")

    # Hard Gate 1: Node dsl/parse.js (0 err)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    max_len_diff = max((p["len_rel_diff"] for p in dpo_rows), default=0.0)
    corrective_ratio = corrective_turns / max(1, total_turns)
    if think_mismatch > 0 or max_len_diff > 0.35 or corrective_ratio > 0.25 or aud_crit_total > 0 or aud_warn_total > 0 or friendly_fires > 0:
        raise RuntimeError(f"Gate failed: think={think_mismatch} len={max_len_diff} corr={corrective_ratio} crit={aud_crit_total} warn={aud_warn_total} ff={friendly_fires}")

    sft_path = args.out_dir / "p4_v92_sft.jsonl"
    dpo_path = args.out_dir / "p4_v92_dpo.jsonl"
    rep_path = args.out_dir / "p4_v92_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_2_p4_f07_f02_f08",
        "seed_range": [SEED_MIN, SEED_MAX],
        "sft_episodes": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "scenario_counts": dict(sorted(sc_counts.items())),
        "dpo_category_counts": dict(sorted(dpo_cat_counts.items())),
        "total_model_turns": total_turns,
        "corrective_turns": corrective_turns,
        "corrective_ratio": round(corrective_ratio, 4),
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "gates": {
            "friendly_fire_kept": friendly_fires,
            "avoidable_death_kept": 0,
            "avoidable_death_filtered_retries": avoidable_deaths,
            "decontamination_leaks_dropped": leaks_dropped,
            "js_turns_checked": js_checked,
            "js_errors": len(js_errs),
            "groundedness_turns_audited": aud_turns_total,
            "groundedness_critical_violations": aud_crit_total,
            "groundedness_warning_violations": aud_warn_total,
            "dpo_has_think_mismatches": think_mismatch,
            "dpo_max_len_rel_diff": round(max_len_diff, 4),
            "placeholder_leaks": 0,
            "all_gates_pass": True,
        },
        "retries": retries,
        "llm_meta": llm_meta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {"sft": str(sft_path), "dpo": str(dpo_path)},
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
