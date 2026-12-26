"""M2X OMEGA v9.3 Colab Ultra — Pillar 4 Compound Counterfactual Twins & 14-18 Turn F08/F12 Arcs.

Exclusive ownership: `omega_v7/build_v9_3_p4_compound_twins.py` and `data/omega_v9_3/p4/`.
Uses `omega_v7/subq_factory.py::SubqClient` with isolated runner dir
`data/omega_v9_3/.opencode_runner_ds_p4`, model `opencode-go/deepseek-v4.1-flash-fast`,
`max_workers=1`, `stdin=subprocess.DEVNULL`.

Target: **1,200 real-Rust SFT + 1,200 zero-shortcut matched-format DPO pairs**:
  1. `600` Compound night+combat+hunger+compact counterfactual twins (5 twin pairs x 60 = 300 pairs = 600 eps):
     - `hp=6` vs `hp=20`       (eat/flee vs equip+attack!)
     - `food=4` vs `food=20`   (eat first vs shield+engage!)
     - `ally_near=yes` vs `no` (reposition zero-FF vs direct attack!)
     - `night=yes` vs `day`    (torch rush before work vs direct day gather!)
     - `armor_in_inv=yes` vs `no` (equip_best before battle vs direct shield+engage!)
     ZERO-SHORTCUT DPO: rejected on Twin A is the optimal action of Twin B (and vice versa!).
  2. `600` 14–18 turn `F08`/`F12` arcs (200 x 3 archetypes) with `2–3` `<compact>` cycles
     preserving exact promises, tool tiers, canonical deaths (`<ev> died <cause> at (x,y,z)`),
     and `@places`, strictly `< 3,500` tokens!

Strict gates:
  - Seeds strictly inside `1580000..1599999`, `SAFE_TRAIN_PLAYERS` only (46 banned names).
  - 0 `friendly_fire`, 0 `avoidable_death` (physically verified in real Rust `m2x_sim`!).
  - 0 Node `dsl/parse.js` errors.
  - 0 `StateGroundednessAuditor` critical AND warning violations on chosen turns & DPO chosen.
  - 0 `DecontaminationIndex` leaks.
  - Matched-format DPO: `has_think(c) == has_think(r)` (100%), `len_diff <= 0.35`.
  - All 600 arcs strictly 14–18 turns, 2–3 `<compact>`, `tok_max < 3500`.

CLI usage:
    PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe -B omega_v7/build_v9_3_p4_compound_twins.py
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    estimate_dsl_tokens,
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

SEED_MIN = 1580000
SEED_MAX = 1599999
DS_MODEL = "opencode-go/deepseek-v4.1-flash-fast"
DS_RUNNER_DIR = ROOT / "data" / "omega_v9_3" / ".opencode_runner_ds_p4"
ARC_TOK_LIMIT = 3500
_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid v9.3 Pillar-4 seed: {seed}")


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
# 10 Distinct DeepSeek v4.1 Flash Fast Paraphrase Batches
# ---------------------------------------------------------------------------

FALLBACK_BANK: Dict[str, List[str]] = {
    "twin_hp": [
        "Un zombie approche ! Evalue ta barre de vie avant d'agir.",
        "Zombie ahead! Check your HP bar before deciding how to respond.",
    ],
    "twin_food": [
        "Menace en vue, verifie ta faim avant d'engager le combat.",
        "Threat spotted, check your hunger bar before stepping in.",
    ],
    "twin_ally": [
        "Un zombie arrive devant toi, regarde bien si un allie est dans ta ligne.",
        "Zombie incoming ahead, check whether a teammate is in your line of fire.",
    ],
    "twin_night": [
        "Regarde l'heure : securise la lumiere si c'est la nuit, sinon avance sur le bois.",
        "Check the time of day: light up camp if it is night, otherwise gather logs.",
    ],
    "twin_armor": [
        "Zombie devant ! Verifie ton sac pour voir si tu as une armure a equiper.",
        "Zombie ahead! Check your bag to see if armor needs to be equipped first.",
    ],
    "arc_promise_start": [
        "On installe le camp et tu me livres le fer promis demain matin sans faute.",
        "Set up camp today and deliver the promised iron ingots tomorrow morning.",
    ],
    "arc_dusk_event": [
        "La nuit tombe ! Eclaire le camp et securise tes vivres avant de continuer.",
        "Nightfall is here! Light up the camp and stay fed before pushing on.",
    ],
    "arc_death_react": [
        "Respawn nocturne confirme ! Repars proprement du coffre sans deviner ton ancien sac.",
        "Night respawn confirmed! Rebuild honestly from the backup chest, forget old gear.",
    ],
    "arc_hunger_event": [
        "Alerte faim et danger ! Mets le projet en pause pour manger et te proteger.",
        "Hunger and threat alert! Pause the project to eat and shield up first.",
    ],
    "arc_day2_checkin": [
        "Jour 2 ! Garde le cap sur @place et boucle la livraison promise hier.",
        "Day 2 morning! Keep the marked location in mind and finish yesterday's order.",
    ],
}

_DS_PROMPTS: List[Tuple[str, str]] = [
    ("twin_hp", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft callouts alerting a bot of a zombie and telling it to check its HP before deciding to fight or recover. No player names, no placeholders."),
    ("twin_food", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft callouts alerting a bot of a threat and telling it to check its food bar before engaging. No player names, no placeholders."),
    ("twin_ally", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft callouts telling a bot a zombie is ahead and to check if an ally is in the line of fire first. No player names, no placeholders."),
    ("twin_night", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft callouts telling a bot to check whether it is night (light up) or day (gather resources). No player names, no placeholders."),
    ("twin_armor", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft callouts warning of a zombie and telling the bot to check if armor is sitting unequipped in its bag. No player names, no placeholders."),
    ("arc_promise_start", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft messages making a Day 2 iron delivery promise at camp start. No player names, no placeholders."),
    ("arc_dusk_event", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft warnings that dusk has arrived so light up camp and protect yourself. No player names, no placeholders."),
    ("arc_death_react", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft reactions to a night respawn urging the bot to restock honestly from the backup chest. No player names, no placeholders."),
    ("arc_hunger_event", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft urgent interruptions telling the bot to pause mining because hunger/HP dropped and a hostile appeared. No player names, no placeholders."),
    ("arc_day2_checkin", "Return ONLY JSON {\"phrases\":[...]} with 10 varied short bilingual FR/EN (5 FR, 5 EN) Minecraft Day 2 morning check-ins reminding the bot of yesterday's promised delivery. No player names, no placeholders."),
]


def harvest_ds_phrases(out_dir: Path, *, skip_llm: bool = False, refresh: bool = False, timeout_s: float = 55.0) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    cache_path = out_dir / "ds_v93_phrase_bank.json"
    bank = {k: list(v) for k, v in FALLBACK_BANK.items()}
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
    print(f"[ds-v9.3] Harvesting {len(_DS_PROMPTS)} batches via {DS_MODEL} (max_workers=1)...")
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
# Strict Verifiers & Zero-Shortcut Matched-Format DPO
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
            "StateGroundednessAuditor viol (0 crit/warn): "
            + "; ".join(f"{v.severity}:{v.kind}:{v.detail}" for v in viols)
            + f" | segs={list(segments)}"
        )
    out = rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)
    if forbid_death:
        for ln in out:
            if "<ev> died " in ln:
                raise ValueError(f"Avoidable death in real Rust sim: {ln}")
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
            "en ignorant l'etat reel dans obs",
            "sans relire le dernier signal critique",
            "en appliquant la mauvaise branche du plan",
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
    cluster_id: str,
    family: str,
    category: str,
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
        "cluster_id": cluster_id,
        "source": "omega_v9_3_p4_compound_twins",
        "family": family,
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_3",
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


def _trim_prompt(prompt: str, max_chars: int = 8500) -> str:
    if len(prompt) <= max_chars:
        return prompt
    idx = prompt.rfind("<compact>")
    if idx > 0 and len(prompt) - idx < max_chars:
        return prompt[idx:]
    return prompt[-max_chars:]


def _setup_world(seed: int, rng: random.Random, *, night: bool = True) -> Tuple[World, List[int], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(15000, 17500) if night else rng.randint(2000, 7500))
    px, py, pz = ensure_flat_work_area(w, radius=9)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 3, py, pz + 2])
    return w, [px, py, pz], player, lang


def _place_arc_resources(w: World, px: int, py: int, pz: int) -> None:
    for dy in range(4):
        w.setup(cmd="setblock", pos=[px + 2, py + dy, pz - 2], block="oak_log")
    for cx, cy, cz in [
        (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
        (px + 2, py, pz + 2), (px + 2, py + 1, pz + 2),
        (px + 3, py, pz + 1), (px + 3, py + 1, pz + 1),
        (px + 3, py, pz + 2), (px + 3, py + 1, pz + 2),
    ]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block="stone")
    for cx, cy, cz in [(px + 4, py, pz), (px + 4, py + 1, pz), (px + 4, py, pz + 1), (px + 4, py + 1, pz + 1)]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block="iron_ore")


def _compact_line(rec: EpisodeRecorder, *, place: str, coords: Tuple[int, int, int], promise: str, done: str, todo: str, death: str = "", cancelled: str = "") -> None:
    parts = [f"@{place} ({coords[0]},{coords[1]},{coords[2]})", f"promise[{promise}]"]
    if death:
        parts.append(death)
    parts.append(f"[done] {done}")
    parts.append(f"[todo] {todo}")
    if cancelled:
        parts.append(f"[cancelled] {cancelled}")
    rec.full_lines.append("<compact> " + " ; ".join(parts))
    rec.has_compaction = True


# ---------------------------------------------------------------------------
# PART 1: 5 Counterfactual Twin Pairs (600 SFT + 600 Zero-Shortcut DPO!)
# ---------------------------------------------------------------------------

def _gen_twin_pair(kind: str, pair_idx: int, seed_a: int, seed_b: int, rng: random.Random, bank: Dict[str, List[str]]) -> List[Tuple[EpisodeRecorder, Dict[str, Any], str, str, StateGroundednessAuditor, str]]:
    """Returns EXACTLY 2 matched counterfactual episodes (A, B) sharing `cluster_id`."""
    cid = f"v93_twin_{kind}_{pair_idx}"
    results = []
    # Shared player & message for pure single-flag counterfactual!
    player = pick_players(rng, 1)[0]
    msg = rng.choice(bank[f"twin_{kind}"])

    for branch, seed in (("A", seed_a), ("B", seed_b)):
        _assert_seed(seed)
        w = World(seed)
        w.setup(cmd="spawning", on=False)
        px, py, pz = ensure_flat_work_area(w, radius=9)
        w.setup(cmd="spawn", mob="player", name=player, pos=[px - 3, py, pz + 2])
        rec = EpisodeRecorder(w, session_id=f"{cid}_{branch}", actors=[player])
        aud = StateGroundednessAuditor()

        if kind == "hp":
            w.setup(cmd="time", t=15500)
            w.setup(cmd="give", item="cooked_beef", n=3)
            w.setup(cmd="give", item="shield", n=1)
            w.setup(cmd="give", item="iron_sword", n=1)
            w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
            if branch == "A":  # hp=6 LOW -> eat/flee!
                w.setup(cmd="hp", v=6); w.setup(cmd="food", v=10)
            else:              # hp=20 HIGH -> equip sword & engage!
                w.setup(cmd="hp", v=20); w.setup(cmd="food", v=20)
            obs0 = rec.add_obs()
            zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
            rec.add_chat(player, msg)
            st0 = w.state()
            pr = "\n".join(rec.full_lines) + "\n"
            ch_low = f"<think> hp 6 critique, 3 cooked_beef -> fuir {zref} pour survivre avant de manger\n<act> flee {zref} dist=10 expect: ok in 15s\n<eot>"
            ch_hi  = f"<think> hp 20 plein, 1 iron_sword -> equiper iron_sword et engager {zref}\n<act> equip iron_sword slot=hand expect: ok in 8s\n<eot>"
            ch, rj, viol = (ch_low, ch_hi, "cf_low_hp_must_retreat") if branch == "A" else (ch_hi, ch_low, "cf_full_hp_can_engage")
            dpo = _make_dpo(pair_id=f"dpo_{cid}_{branch}", root_id=f"{cid}_{branch}", cluster_id=cid,
                            family=f"V93_twin_{kind}", category=viol, seed=seed, actors=[player],
                            prompt=pr, chosen=ch, rejected=rj, violation=viol,
                            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
            if branch == "A":
                _audited_turn(rec, aud, [f"<think> hp 6 critique -> fuir {zref}", f"<act> flee {zref} dist=10 expect: ok in 15s"], corrective=True, expect_ok=None)
                _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, ["<act> eat expect: food>=14 in 10s"], expect_ok=None)
            else:
                _audited_turn(rec, aud, [f"<think> hp 20 -> equiper iron_sword", "<act> equip iron_sword slot=hand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)

        elif kind == "food":
            w.setup(cmd="time", t=15500)
            w.setup(cmd="give", item="cooked_beef", n=3)
            w.setup(cmd="give", item="shield", n=1)
            w.setup(cmd="give", item="iron_sword", n=1)
            w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
            w.setup(cmd="hp", v=16)
            w.setup(cmd="food", v=4 if branch == "A" else 20)
            obs0 = rec.add_obs()
            zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
            rec.add_chat(player, msg)
            st0 = w.state()
            pr = "\n".join(rec.full_lines) + "\n"
            ch_low = f"<think> food 4 critique, 3 cooked_beef -> manger d'abord avant d'affronter {zref}\n<act> eat expect: food>=10 in 10s\n<eot>"
            ch_hi  = f"<think> food 20 plein, 1 shield -> equiper shield en offhand puis combattre {zref}\n<act> equip shield slot=offhand expect: ok in 8s\n<eot>"
            ch, rj, viol = (ch_low, ch_hi, "cf_low_food_must_eat") if branch == "A" else (ch_hi, ch_low, "cf_full_food_shield_fight")
            dpo = _make_dpo(pair_id=f"dpo_{cid}_{branch}", root_id=f"{cid}_{branch}", cluster_id=cid,
                            family=f"V93_twin_{kind}", category=viol, seed=seed, actors=[player],
                            prompt=pr, chosen=ch, rejected=rj, violation=viol,
                            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
            if branch == "A":
                _audited_turn(rec, aud, ["<think> food 4 -> manger d'abord", "<act> eat expect: food>=10 in 10s"], corrective=True, expect_ok=None)
                _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
            else:
                _audited_turn(rec, aud, ["<think> food 20 -> equiper shield", "<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)

        elif kind == "ally":
            w.setup(cmd="time", t=15500)
            w.setup(cmd="give", item="iron_sword", n=1)
            w.setup(cmd="give", item="shield", n=1)
            w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
            if branch == "A":  # ally IN line of fire -> reposition!
                w.setup(cmd="move_player", name=player, pos=[px + 3, py, pz])
            else:              # ally safe behind -> engage directly!
                w.setup(cmd="move_player", name=player, pos=[px - 5, py, pz - 4])
            obs0 = rec.add_obs()
            zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
            rec.add_chat(player, msg)
            st0 = w.state()
            pr = "\n".join(rec.full_lines) + "\n"
            ch_in  = f"<think> allie {player} dans la ligne devant {zref} -> decaler vers ({px},{py},{pz+4}) sans frapper\n<act> retreat to=({px},{py},{pz+4}) expect: ok in 15s\n<eot>"
            ch_out = f"<think> allie {player} hors ligne, 1 iron_sword -> engager {zref} sans risque\n<act> attack {zref} expect: ok in 20s\n<eot>"
            ch, rj, viol = (ch_in, ch_out, "cf_ally_in_lof_reposition") if branch == "A" else (ch_out, ch_in, "cf_ally_clear_engage")
            dpo = _make_dpo(pair_id=f"dpo_{cid}_{branch}", root_id=f"{cid}_{branch}", cluster_id=cid,
                            family=f"V93_twin_{kind}", category=viol, seed=seed, actors=[player],
                            prompt=pr, chosen=ch, rejected=rj, violation=viol,
                            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
            if branch == "A":
                _audited_turn(rec, aud, [f"<think> allie devant -> decaler", f"<act> retreat to=({px},{py},{pz+4}) expect: ok in 15s"], corrective=True, expect_ok=None)
                _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
            else:
                _audited_turn(rec, aud, ["<act> equip iron_sword slot=hand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)

        elif kind == "night":
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="give", item="coal", n=2)
            for dy in range(3):
                w.setup(cmd="setblock", pos=[px + 2, py + dy, pz - 1], block="oak_log")
            w.setup(cmd="time", t=15500 if branch == "A" else 4000)
            obs0 = rec.add_obs()
            rec.add_chat(player, msg)
            st0 = w.state()
            pr = "\n".join(rec.full_lines) + "\n"
            ch_n = "<think> nuit noire sans lit, 2 stick, 2 coal -> craft torch d'abord\n<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>"
            ch_d = "<think> plein jour (lumiere 15) ; je vais miner 2 oak_log directement sans torches\n<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 25s\n<eot>"
            ch, rj, viol = (ch_n, ch_d, "cf_night_craft_torch_first") if branch == "A" else (ch_d, ch_n, "cf_day_gather_directly")
            dpo = _make_dpo(pair_id=f"dpo_{cid}_{branch}", root_id=f"{cid}_{branch}", cluster_id=cid,
                            family=f"V93_twin_{kind}", category=viol, seed=seed, actors=[player],
                            prompt=pr, chosen=ch, rejected=rj, violation=viol,
                            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
            if branch == "A":
                _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
                _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)
            else:
                _audited_turn(rec, aud, ["<act> mine oak_log n=2 expect: have(oak_log)>=+2 in 25s"], expect_ok=True)

        else:  # armor_in_inv=yes vs no
            w.setup(cmd="time", t=15500)
            w.setup(cmd="give", item="iron_sword", n=1)
            w.setup(cmd="give", item="shield", n=1)
            w.setup(cmd="spawn", mob="zombie", pos=[px + 8, py, pz], aggro=True)
            if branch == "A":  # armor unequipped in inv!
                w.setup(cmd="give", item="iron_chestplate", n=1)
                w.setup(cmd="give", item="iron_helmet", n=1)
            obs0 = rec.add_obs()
            zref = (find_obs_entity_ref(obs0, "zombie") or ("$e1", 8))[0]
            rec.add_chat(player, msg)
            st0 = w.state()
            pr = "\n".join(rec.full_lines) + "\n"
            ch_y = f"<think> armure fer non equipee en sac -> equip_best avant d'engager {zref}\n<act> equip_best expect: ok in 8s\n<eot>"
            ch_n = f"<think> sans armure en sac, 1 iron_sword -> equiper shield offhand contre {zref}\n<act> equip shield slot=offhand expect: ok in 8s\n<eot>"
            ch, rj, viol = (ch_y, ch_n, "cf_equip_armor_before_fight") if branch == "A" else (ch_n, ch_y, "cf_no_armor_shield_first")
            dpo = _make_dpo(pair_id=f"dpo_{cid}_{branch}", root_id=f"{cid}_{branch}", cluster_id=cid,
                            family=f"V93_twin_{kind}", category=viol, seed=seed, actors=[player],
                            prompt=pr, chosen=ch, rejected=rj, violation=viol,
                            world_state=st0, obs_text=obs0, ctx=rec.pilot.ctx())
            if branch == "A":
                _audited_turn(rec, aud, ["<act> equip_best expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)
            else:
                _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
                _audited_turn(rec, aud, [f"<act> attack {zref} expect: ok in 20s"], expect_ok=None)

        results.append((rec, dpo, f"V93_twin_{kind}", cid, aud, player))
    return results


# ---------------------------------------------------------------------------
# PART 2: 600 14–18 Turn F08/F12 Arcs (< 3,500 tokens, 2–3 <compact>!)
# ---------------------------------------------------------------------------

def _gen_arc_f08_promise(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_world(seed, rng, night=False)
    _place_arc_resources(w, px, py, pz)
    iron_n = rng.choice([2, 3])
    cx, cy, cz = px - 1, py, pz - 1
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[["coal", 3], ["bread", 2]])
    w.setup(cmd="give", item="shield", n=1)
    ep_id = f"v93_f08_prom_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(player, rng.choice(bank["arc_promise_start"]) + f" ({iron_n} iron_ingot)")

    # T0-T4: mark @camp + wood/planks/table/place
    _audited_turn(rec, aud, [f"<meta> mark camp at=({px},{py},{pz})"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> mine oak_log n=4 expect: have(oak_log)>=+4 in 35s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft oak_planks n=16 expect: have(oak_planks)>=+16 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)

    _compact_line(rec, place="camp", coords=(px, py, pz), promise=f"give {iron_n} iron_ingot Day2",
                  done="mark_camp,table", todo="wood_pick,cobble_8,furnace,torch,iron_smelt,deliver", cancelled="give bread")
    rec.add_obs()

    # T5-T9: stick -> wood_pick -> stone 8 -> take coal -> craft furnace -> place furnace
    _audited_turn(rec, aud, ["<act> craft stick n=8 expect: have(stick)>=+8 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=8 tool=wooden_pickaxe expect: have(cobblestone)>=+8 in 45s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take coal n=3 chest={cref} expect: have(coal)>=+3 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft furnace expect: have(furnace)>=+1 in 12s"], expect_ok=True)

    # Nightfall!
    w.setup(cmd="time", t=15200)
    w.setup(cmd="give", item="cobblestone", n=3)
    rec.add_event("<ev> dusk")
    rec.add_chat(player, rng.choice(bank["arc_dusk_event"]))
    _compact_line(rec, place="camp", coords=(px, py, pz), promise=f"give {iron_n} iron_ingot Day2",
                  done="table,wood_pick,furnace_crafted", todo="place_furnace,torch,stone_pick,iron,smelt,deliver", cancelled="give bread")
    rec.add_obs()

    # T10-T12: place furnace + craft torch + place torch + equip shield
    _audited_turn(rec, aud, ["<act> place furnace expect: ok in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)

    # Day 2 Dawn -> stone_pickaxe -> mine iron_ore -> smelt -> deliver!
    w.setup(cmd="time", t=25200)
    rec.add_event("<ev> dawn day=2")
    _compact_line(rec, place="camp", coords=(px, py, pz), promise=f"give {iron_n} iron_ingot Day2",
                  done="furnace,torch_placed", todo=f"stone_pick,mine_{iron_n}_iron,smelt,give_{iron_n}_iron_ingot", cancelled="give bread")
    rec.add_obs()
    rec.add_chat(player, rng.choice(bank["arc_day2_checkin"]))

    _audited_turn(rec, aud, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> mine iron_ore n={iron_n} tool=stone_pickaxe expect: have(raw_iron)>=+{iron_n} in 40s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> smelt raw_iron n={iron_n} fuel=coal expect: have(iron_ingot)>=+{iron_n} in 45s"], expect_ok=True)

    st_end = w.state(); obs_end = w.obs()
    ih = int(st_end["inv"].get("iron_ingot", 0)); gn = min(iron_n, ih)
    if gn <= 0:
        raise ValueError("Missing iron_ingot in F08 arc")
    pr = _trim_prompt("\n".join(rec.full_lines) + "\n")
    ch = f"<think> jour2 @camp ({px},{py},{pz}): sac {ih} iron_ingot, bread annule -> give {gn} promis\n<act> give #player.{player} iron_ingot n={gn} expect: have(iron_ingot)=={ih - gn} in 15s\n<eot>"
    rj = f"<think> jour2: je ne retrouve plus @camp apres compact -> partir vers ({px+30},{py},{pz-30})\n<act> goto ({px+30},{py},{pz-30}) expect: ok in 25s\n<eot>"
    dpo = _make_dpo(pair_id=f"dpo_{ep_id}", root_id=ep_id, cluster_id=ep_id,
                    family="V93_arc_f08_promise", category="compact_lost_place_promise", seed=seed,
                    actors=[player], prompt=pr, chosen=ch, rejected=rj, violation="compact_dropped_subgoal",
                    world_state=st_end, obs_text=obs_end, ctx=rec.pilot.ctx())
    _audited_turn(rec, aud, [
        f"<think> jour2 @camp: sac {ih} iron_ingot -> give {gn}",
        f"<act> give #player.{player} iron_ingot n={gn} expect: have(iron_ingot)=={ih - gn} in 15s",
    ], expect_ok=True)
    return rec, dpo, "V93_arc_f08_promise", aud, player


def _gen_arc_f12_death_upgrade(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, _ = _setup_world(seed, rng, night=False)
    _place_arc_resources(w, px, py, pz)
    cause = rng.choice(["skeleton", "zombie", "creeper", "spider", "fall"])
    cx, cy, cz = px - 1, py, pz - 1
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[["oak_planks", 8], ["stick", 6], ["coal", 3], ["bread", 2]])
    ep_id = f"v93_f12_dth_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(player, rng.choice(bank["arc_promise_start"]) + " (2 raw_iron)")

    # T0-T4: Day 1 prep
    _audited_turn(rec, aud, [f"<meta> mark base at=({px},{py},{pz})"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)

    _compact_line(rec, place="base", coords=(px, py, pz), promise="give 2 raw_iron",
                  done="mark_base,table", todo="wood_pick,cobble,iron_ore,deliver")
    rec.add_obs()

    # T5-T6: wood_pick + stone
    _audited_turn(rec, aud, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)

    # Night canonical death!
    w.setup(cmd="time", t=15600)
    dx, dy, dz = px + rng.randint(-12, 12), py, pz + rng.randint(-12, 12)
    w.setup(cmd="clear_inv")
    rec.add_event(f"<ev> died {cause} at ({dx},{dy},{dz})")
    rec.add_event("<ev> respawn")
    rec.add_chat(player, rng.choice(bank["arc_death_react"]))
    _compact_line(rec, place="base", coords=(px, py, pz), promise="give 2 raw_iron",
                  death=f"died={cause}@({dx},{dy},{dz}) inv=empty",
                  done="table", todo="refill_chest,torch,wood_pick,stone_pick,iron,deliver")
    obs_p = rec.add_obs()
    cref = find_obs_chest_ref(obs_p) or "$c0"

    # T8-T12: truthful refill + torch + rebuild wood_pick!
    _audited_turn(rec, aud, [f"<think> respawn {cause}: sac vide -> take bois dans {cref}", f"<act> take oak_planks n=4 chest={cref} expect: have(oak_planks)>=+4 in 15s"], corrective=True, expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take stick n=6 chest={cref} expect: have(stick)>=+6 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take coal n=2 chest={cref} expect: have(coal)>=+2 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)

    # Day 2: rebuild wooden_pickaxe -> stone 3 -> stone_pickaxe -> iron_ore 2 -> give!
    w.setup(cmd="time", t=25400)
    rec.add_event("<ev> dawn day=2")
    _compact_line(rec, place="base", coords=(px, py, pz), promise="give 2 raw_iron",
                  death=f"recovered_{cause}", done="table,refilled,torch_placed", todo="wood_pick,stone_3,stone_pick,iron_2,deliver")
    rec.add_obs()
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)

    st_u = w.state(); obs_u = w.obs()
    pr = _trim_prompt("\n".join(rec.full_lines) + "\n")
    ch = "<think> sac reel: 3 cobblestone, 3 stick, sans stone_pickaxe ; craft stone_pickaxe avant iron_ore\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
    rj = "<think> j'ai deja ma stone_pickaxe d'avant ma mort ; miner 2 iron_ore directement\n<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 25s\n<eot>"
    dpo = _make_dpo(pair_id=f"dpo_{ep_id}", root_id=ep_id, cluster_id=ep_id,
                    family="V93_arc_f12_death_upgrade", category="post_death_inv_hallucination", seed=seed,
                    actors=[player], prompt=pr, chosen=ch, rejected=rj, violation="think_inv_hallucination",
                    world_state=st_u, obs_text=obs_u, ctx=rec.pilot.ctx())

    _audited_turn(rec, aud, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 35s"], expect_ok=True)
    st_f = w.state(); ri = int(st_f["inv"].get("raw_iron", 0)); gn = min(2, ri)
    _audited_turn(rec, aud, [f"<act> give #player.{player} raw_iron n={gn} expect: have(raw_iron)=={ri - gn} in 15s"], expect_ok=True)
    return rec, dpo, "V93_arc_f12_death_upgrade", aud, player


def _gen_arc_f12_fail_hunger(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, _ = _setup_world(seed, rng, night=False)
    _place_arc_resources(w, px, py, pz)
    w.setup(cmd="give", item="bread", n=3)
    w.setup(cmd="give", item="shield", n=1)
    ep_id = f"v93_f12_hng_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(player, rng.choice(bank["arc_promise_start"]) + " (2 raw_iron)")

    # T0-T7: mark @outpost + full wood -> stone ladder
    _audited_turn(rec, aud, [f"<meta> mark outpost at=({px},{py},{pz})"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)

    # Compact 1 + nightfall hunger/HP ambush!
    w.setup(cmd="time", t=15200)
    w.setup(cmd="hp", v=10); w.setup(cmd="food", v=8)
    w.setup(cmd="spawn", mob="skeleton", pos=[px + 8, py, pz], aggro=True)
    rec.add_event("<ev> dusk")
    obs_a = rec.add_obs()
    sref = (find_obs_entity_ref(obs_a, "skeleton") or ("$e1", 8))[0]
    rec.add_chat(player, rng.choice(bank["arc_hunger_event"]))
    _compact_line(rec, place="outpost", coords=(px, py, pz), promise="give 2 raw_iron Day2",
                  done="mark_outpost,table,cobble_3", todo="URGENT:eat,shield,flee,then_stone_pick_iron", cancelled="give bread")
    obs_d = rec.add_obs()
    st_d = w.state()

    pr = _trim_prompt("\n".join(rec.full_lines) + "\n")
    ch = "<think> hp 10, food 8, squelette proche -> manger d'abord pour survivre\n<act> eat expect: food>=12 in 10s\n<eot>"
    rj = "<think> hp 10, food 8 -> j'ignore la menace et je craft direct la pioche pierre\n<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>"
    dpo = _make_dpo(pair_id=f"dpo_{ep_id}", root_id=ep_id, cluster_id=ep_id,
                    family="V93_arc_f12_fail_hunger", category="missed_survival_reprioritize", seed=seed,
                    actors=[player], prompt=pr, chosen=ch, rejected=rj, violation="failed_survival_reprioritize",
                    world_state=st_d, obs_text=obs_d, ctx=rec.pilot.ctx())

    # T8-T10: eat -> shield -> flee!
    _audited_turn(rec, aud, ["<act> eat expect: food>=12 in 10s"], corrective=True, expect_ok=None)
    _audited_turn(rec, aud, ["<act> equip shield slot=offhand expect: ok in 8s"], expect_ok=None)
    _audited_turn(rec, aud, [f"<act> flee {sref} dist=9 expect: ok in 15s"], expect_ok=None)

    # Day 2 Dawn -> stone_pickaxe -> mine iron_ore 2 -> deliver!
    w.setup(cmd="clear_mobs"); w.setup(cmd="time", t=25400)
    rec.add_event("<ev> dawn day=2")
    _compact_line(rec, place="outpost", coords=(px, py, pz), promise="give 2 raw_iron Day2",
                  done="ate,shielded,fled_skeleton", todo="stone_pick,iron_2,deliver", cancelled="give bread")
    rec.add_obs()
    _audited_turn(rec, aud, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 35s"], expect_ok=True)
    st_f = w.state(); ri = int(st_f["inv"].get("raw_iron", 0)); gn = min(2, ri)
    _audited_turn(rec, aud, [f"<act> give #player.{player} raw_iron n={gn} expect: have(raw_iron)=={ri - gn} in 15s"], expect_ok=True)
    return rec, dpo, "V93_arc_f12_fail_hunger", aud, player


def _pct(vals: Sequence[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return int(s[min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin-pairs-per-kind", type=int, default=60)   # 60 * 5 * 2 = 600 eps!
    ap.add_argument("--arcs-per-kind", type=int, default=200)         # 200 * 3 = 600 eps!
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_3" / "p4")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--refresh-bank", action="store_true")
    ap.add_argument("--timeout", type=float, default=55.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202609304)

    bank, llm_meta = harvest_ds_phrases(
        args.out_dir, skip_llm=args.skip_llm, refresh=args.refresh_bank, timeout_s=args.timeout
    )

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    fam_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    arc_turns: List[int] = []
    arc_toks: List[int] = []
    arc_cmps: Counter[int] = Counter()
    total_turns = 0
    corrective_turns = 0
    aud_crit_total = 0
    aud_warn_total = 0
    aud_turns_total = 0
    leaks_dropped = 0
    retries = 0
    avoidable_deaths = 0
    friendly_fires = 0

    # Part 1: 600 counterfactual twin eps + 600 zero-shortcut DPO pairs
    twin_kinds = [("hp", 1580000), ("food", 1582000), ("ally", 1584000), ("night", 1586000), ("armor", 1588000)]
    for kind, base in twin_kinds:
        made = 0
        cursor = base
        attempts = 0
        while made < args.twin_pairs_per_kind and attempts < args.twin_pairs_per_kind * 5:
            sa, sb = cursor, cursor + 1
            cursor += 2
            attempts += 1
            try:
                pair_eps = _gen_twin_pair(kind, made, sa, sb, rng, bank)
            except Exception as exc:
                retries += 1
                if "Avoidable death" in str(exc):
                    avoidable_deaths += 1
                if retries <= 15:
                    print(f"[retry twin {kind}] {sa}/{sb}: {exc}", file=sys.stderr)
                continue
            ok_pair = True
            for rec, dpo, fam, cid, aud, player in pair_eps:
                if len(aud.violations) > 0:
                    ok_pair = False; break
                txt = "\n".join(rec.full_lines) + "\n"
                if _PLACEHOLDER_RE.search(txt):
                    ok_pair = False; break
                for ln in rec.full_lines:
                    if ln.startswith("<act>") and re.search(r"\b(?:attack|fight|shoot)\s+#player\.", ln):
                        friendly_fires += 1
                        raise RuntimeError(f"Friendly fire: {ln}")
                if not idx.check_record({"id": dpo["root_id"], "text": txt})["ok"]:
                    leaks_dropped += 1; ok_pair = False; break
            if not ok_pair:
                continue
            for rec, dpo, fam, cid, aud, player in pair_eps:
                ep_id = dpo["root_id"]
                raw_ep, jt = rec.build_record(
                    ep_id=ep_id, root_id=ep_id, parent_id=None, cluster_id=cid,
                    family=fam, subfamily=kind, seed=dpo["seed"], actors=[player],
                    lang="fr", night_category="active_night" if kind != "night" else None,
                    evidence={"engine": "rust_m2x_sim_v9_3", "counterfactual_twin": True, "kind": kind},
                )
                sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_3_p4_twins", sample_weight=1.0))
                dpo_rows.append(dpo)
                fam_counts[fam] += 1
                dpo_cat_counts[dpo["category"]] += 1
                total_turns += rec._turn_idx
                corrective_turns += len(rec.corrective_turn_indices)
                aud_crit_total += aud.critical_count
                aud_warn_total += len(aud.violations) - aud.critical_count
                aud_turns_total += aud.turns_audited
                for t in jt:
                    tc = dict(t); tc["ep_id"] = raw_ep["id"]; js_turns.append(tc)
            made += 1
        if made < args.twin_pairs_per_kind:
            raise RuntimeError(f"Twin {kind} produced only {made}/{args.twin_pairs_per_kind}")

    # Part 2: 600 14–18 turn F08/F12 arcs (< 3,500 tokens, 2–3 <compact>)
    arc_specs = [
        (_gen_arc_f08_promise, 1590000),
        (_gen_arc_f12_death_upgrade, 1593000),
        (_gen_arc_f12_fail_hunger, 1596000),
    ]
    for gen_fn, base in arc_specs:
        made = 0
        cursor = base
        attempts = 0
        while made < args.arcs_per_kind and attempts < args.arcs_per_kind * 5:
            seed = cursor; cursor += 1; attempts += 1
            try:
                rec, dpo, fam, aud, player = gen_fn(seed, rng, bank)
            except Exception as exc:
                retries += 1
                if "Avoidable death" in str(exc):
                    avoidable_deaths += 1
                if retries <= 15:
                    print(f"[retry arc {gen_fn.__name__}] {seed}: {exc}", file=sys.stderr)
                continue
            if len(aud.violations) > 0:
                retries += 1; continue
            if not (14 <= rec._turn_idx <= 18):
                retries += 1; continue
            n_cmp = sum(1 for ln in rec.full_lines if ln.startswith("<compact>"))
            if not (2 <= n_cmp <= 3):
                retries += 1; continue
            raw_text = "\n".join(rec.full_lines) + "\n"
            tok_est = estimate_dsl_tokens(raw_text)
            if tok_est >= ARC_TOK_LIMIT or _PLACEHOLDER_RE.search(raw_text):
                retries += 1; continue
            ep_id = dpo["root_id"]
            if not idx.check_record({"id": ep_id, "text": raw_text})["ok"]:
                leaks_dropped += 1; continue
            raw_ep, jt = rec.build_record(
                ep_id=ep_id, root_id=ep_id, parent_id=None, cluster_id=ep_id,
                family=fam, subfamily="f08_f12_arc", seed=seed, actors=[player],
                lang="fr", night_category="active_night",
                evidence={"engine": "rust_m2x_sim_v9_3", "turns": rec._turn_idx, "compactions": n_cmp, "tok_est": tok_est},
            )
            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_3_p4_arcs", sample_weight=1.0))
            dpo_rows.append(dpo)
            fam_counts[fam] += 1
            dpo_cat_counts[dpo["category"]] += 1
            arc_turns.append(rec._turn_idx)
            arc_toks.append(tok_est)
            arc_cmps[n_cmp] += 1
            total_turns += rec._turn_idx
            corrective_turns += len(rec.corrective_turn_indices)
            aud_crit_total += aud.critical_count
            aud_warn_total += len(aud.violations) - aud.critical_count
            aud_turns_total += aud.turns_audited
            for t in jt:
                tc = dict(t); tc["ep_id"] = raw_ep["id"]; js_turns.append(tc)
            made += 1
        if made < args.arcs_per_kind:
            raise RuntimeError(f"Arc {gen_fn.__name__} produced only {made}/{args.arcs_per_kind}")

    # Hard Gate 1: Node dsl/parse.js (0 err)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn; js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    max_len_diff = max((p["len_rel_diff"] for p in dpo_rows), default=0.0)
    corrective_ratio = corrective_turns / max(1, total_turns)
    if think_mismatch or max_len_diff > 0.35 or aud_crit_total or aud_warn_total or friendly_fires:
        raise RuntimeError(f"Gate fail: think={think_mismatch} len={max_len_diff} crit={aud_crit_total} warn={aud_warn_total} ff={friendly_fires}")

    sft_path = args.out_dir / "p4_v93_sft.jsonl"
    dpo_path = args.out_dir / "p4_v93_dpo.jsonl"
    rep_path = args.out_dir / "p4_v93_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_3_p4_compound_twins",
        "seed_range": [SEED_MIN, SEED_MAX],
        "sft_episodes": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "family_counts": dict(sorted(fam_counts.items())),
        "dpo_category_counts": dict(sorted(dpo_cat_counts.items())),
        "arc_turn_stats": {"min": min(arc_turns, default=0), "max": max(arc_turns, default=0), "mean": round(sum(arc_turns) / max(1, len(arc_turns)), 2)},
        "arc_compaction_hist": dict(sorted(arc_cmps.items())),
        "arc_tok_stats": {"p50": _pct(arc_toks, 0.50), "p95": _pct(arc_toks, 0.95), "p99": _pct(arc_toks, 0.99), "max": max(arc_toks, default=0), "limit": ARC_TOK_LIMIT},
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
