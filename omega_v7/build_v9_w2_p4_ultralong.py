"""M2X OMEGA v9 Wave 2 — Pillar 4 Ultra-Long-Horizon (12–20 Turn Multi-Day Survival Arcs).

Exclusive ownership: `omega_v7/build_v9_w2_p4_ultralong.py` and `data/omega_v9_w2/p4/`.
Does NOT overwrite Wave 1 (`data/omega_v9/p4/`).

Strict guarantees:
  - Disjoint train seeds strictly inside `1200000..1219999`.
  - Only `SAFE_TRAIN_PLAYERS` (0 / 46 reserved benchmark names).
  - Rich FR/EN mid-arc interruptions/events/reflections harvested via `omega_v7/subq_factory.py`
    isolated `.opencode_runner_subq` (`opencode-go/subq-savant-1.4-free`, `max_workers=1`,
    `stdin=subprocess.DEVNULL`).
  - 1,000 TRUE 12–20 turn Day 1 -> Night 1 -> Day 2 survival arcs across 4 archetypes:
      1. `W2_arc_promise_fortress` (250): mark @camp, full tool+furnace+lighting chain, night threat, Day 2 promise
      2. `W2_arc_night_death_recovery` (250): mark @base, chest backup, canonical `<ev> died <cause> at (x,y,z)` + `<ev> respawn`, truthful empty-bag rebuild, Day 2 fulfillment
      3. `W2_arc_hunger_combat_reprioritize` (250): mark @outpost, mid-arc hunger/HP drop + skeleton ambush reprioritization, pause/resume Day 2 promise, skip `[cancelled]` errand
      4. `W2_arc_multiday_chest_logistics` (250): mark @depot, 4 `<compact>` cycles tracking exact chest deltas (`take` + `store`), furnace/torch prep, Day 2 iron + exact debt delivery
  - 1,000 matched-format DPO pairs targeting long-horizon failures at turns 10–18:
      - forgetting an earlier promise
      - losing `@places` coords after `<compact>`
      - hallucinating pre-death inventory after respawn
      - failing to re-prioritize when hunger/HP/night drops
      - executing a cancelled bonus task / wrong chest delta
    Strictly `has_think(c) == has_think(r)` and `|len_c - len_r| / max <= 0.35`.
  - 3–4 crisp `<compact>` compression cycles per episode keeping `token_p99 <= 4096` (target `max <= 3800`).
  - `corrective_ratio <= 0.18`.
  - 100% Node `dsl/parse.js` valid (0 errors), 100% real Rust `m2x_sim::World`,
    0 `StateGroundednessAuditor` critical violations on every chosen turn & DPO chosen,
    0 `DecontaminationIndex` leaks (all 46 banned names).

CLI usage:
    PYTHONIOENCODING=utf-8 sim/.venv/Scripts/python.exe -B omega_v7/build_v9_w2_p4_ultralong.py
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
    SAFE_TRAIN_PLAYERS,
    is_reserved_seed,
    is_valid_train_seed,
)
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient, verify_no_aux_model_leaks  # noqa: E402

SEED_MIN = 1200000
SEED_MAX = 1219999
MAX_SEQ_LEN = 4096
TARGET_MAX_TOK = 3800

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)

FAM_PROMISE = "W2_arc_promise_fortress"
FAM_DEATH = "W2_arc_night_death_recovery"
FAM_COMBAT = "W2_arc_hunger_combat_reprioritize"
FAM_DEPOT = "W2_arc_multiday_chest_logistics"


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX) or is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Invalid Wave-2 Pillar-4 seed: {seed}")


def _clean_phrase(s: str) -> Optional[str]:
    t = " ".join(str(s).replace("\n", " ").replace("\r", " ").strip().split())
    t = t.strip('"\'')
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
# Curated bilingual FR/EN fallback bank (augmented by subq-savant-1.4-free)
# ---------------------------------------------------------------------------

FALLBACK_BANK: Dict[str, List[str]] = {
    "arc_promise_fr": [
        "Garde en tete notre promesse pour demain matin, je repasserai la recuperer.",
        "On commence le camp aujourd'hui, livre-moi le minerai promis au lever du jour.",
        "Installe l'atelier proprement et n'oublie pas la commande pour le jour 2.",
        "Prepare les outils et le four, je compte sur toi pour la livraison demain.",
    ],
    "arc_promise_en": [
        "Keep our Day 2 promise in mind, I will come back to pick it up at dawn.",
        "Set up camp today and deliver the promised ore once morning arrives.",
        "Build out the workshop cleanly and do not drop the Day 2 order.",
        "Get tools and furnace ready, I am counting on your delivery tomorrow.",
    ],
    "arc_dusk_warn_fr": [
        "Le soleil baisse vite, eclaire le camp avant que les mobs sortent.",
        "Nuit imminente ! Pose vite une torche et securise la zone.",
        "Ca va faire sombre, garde une torche prete et reste vigilant.",
        "Crepuscule detecte, ne laisse pas le camp dans le noir cette nuit.",
    ],
    "arc_dusk_warn_en": [
        "Sun is dropping fast, light up camp before hostiles spawn.",
        "Nightfall incoming! Get a torch down and secure the perimeter.",
        "It is getting dark quickly, keep light up and stay alert.",
        "Dusk is here, do not leave the camp pitch black overnight.",
    ],
    "arc_hunger_int_fr": [
        "Ta faim et ta vie baissent, mets le minage en pause et protege-toi d'abord !",
        "Danger proche et barre de faim basse, mange et recule avant de reprendre.",
        "Stop l'extraction deux secondes, gere le squelette et remonte ta nourriture.",
        "Priorite survie maintenant : bouclier, nourriture, puis on reprend le plan.",
    ],
    "arc_hunger_int_en": [
        "Your hunger and HP are dropping, pause mining and stabilize first!",
        "Threat nearby and food is low, eat and fall back before resuming.",
        "Hold off on mining for a moment, deal with the skeleton and eat first.",
        "Survival takes priority now: shield up, eat food, then resume the plan.",
    ],
    "arc_death_react_fr": [
        "Aie, respawn confirme en pleine nuit. Repars de ton sac vide et du coffre.",
        "Tu es mort cette nuit, oublie l'ancien sac et reconstruis au propre.",
        "Dure embuscade nocturne, verifie le coffre de secours et tiens la promesse.",
        "Respawn au camp, repars des faits de l'observation pour finir demain.",
    ],
    "arc_death_react_en": [
        "Rough break, respawn confirmed at night. Rebuild from empty bag and chest.",
        "You died tonight, forget your old gear and reconstruct cleanly.",
        "Tough night ambush, check the backup chest and still keep the promise.",
        "Back at camp after respawning, read your real bag and finish tomorrow.",
    ],
    "arc_day2_check_fr": [
        "C'est le jour 2 ! Tu as toujours notre commande en tete ?",
        "Le soleil se leve, reprends exactement la livraison promise hier.",
        "Bien joue pour la nuit, maintenant boucle la commande au point marque.",
        "Jour 2, verifie ce qu'il y a dans ton sac et termine notre accord.",
    ],
    "arc_day2_check_en": [
        "Day 2 is here! Do you still remember our agreed delivery?",
        "Sun is up, pick back up on the order promised yesterday.",
        "Nice job surviving the night, now finish the promise at the marked spot.",
        "Morning of Day 2, check your actual bag and wrap up our deal.",
    ],
    "arc_chest_order_fr": [
        "Gere bien le depot au coffre et note chaque entree et sortie.",
        "Garde la reserve du coffre a jour et termine le projet en deux phases.",
        "Utilise le coffre du depot proprement sans perdre le fil des quantites.",
        "Verifie l'etat reel du coffre avant d'attaquer la livraison du jour 2.",
    ],
    "arc_chest_order_en": [
        "Manage the depot chest cleanly and track every item going in and out.",
        "Keep the chest reserve accurate and finish the two-phase project.",
        "Use the depot chest carefully without losing track of exact counts.",
        "Double-check the real chest stock before making the Day 2 delivery.",
    ],
}

_SUBQ_SPECS: List[Tuple[str, str]] = [
    ("arc_promise_fr", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural French Minecraft player messages making a Day 2 delivery promise at the start of a multi-day survival run. No player names, no placeholders."),
    ("arc_promise_en", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural English Minecraft player messages making a Day 2 delivery promise at the start of a multi-day survival run. No player names, no placeholders."),
    ("arc_dusk_warn_fr", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural French Minecraft warnings about dusk/nightfall approaching and lighting up camp. No player names, no placeholders."),
    ("arc_dusk_warn_en", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural English Minecraft warnings about dusk/nightfall approaching and lighting up camp. No player names, no placeholders."),
    ("arc_hunger_int_fr", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural French Minecraft mid-arc interruptions telling a bot to pause mining because hunger/HP dropped and a hostile appeared. No player names, no placeholders."),
    ("arc_hunger_int_en", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural English Minecraft mid-arc interruptions telling a bot to pause mining because hunger/HP dropped and a hostile appeared. No player names, no placeholders."),
    ("arc_death_react_fr", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural French Minecraft messages reacting to a bot dying at night and reminding it to rebuild from an empty bag/backup chest. No player names, no placeholders."),
    ("arc_death_react_en", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural English Minecraft messages reacting to a bot dying at night and reminding it to rebuild from an empty bag/backup chest. No player names, no placeholders."),
    ("arc_day2_check_fr", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural French Minecraft Day 2 morning check-ins reminding the bot of yesterday's promised delivery. No player names, no placeholders."),
    ("arc_day2_check_en", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural English Minecraft Day 2 morning check-ins reminding the bot of yesterday's promised delivery. No player names, no placeholders."),
    ("arc_chest_order_fr", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural French Minecraft instructions about tracking chest depot inventory deltas across Day 1 and Day 2. No player names, no placeholders."),
    ("arc_chest_order_en", "Return ONLY a JSON object {\"phrases\":[...]} with 10 varied short natural English Minecraft instructions about tracking chest depot inventory deltas across Day 1 and Day 2. No player names, no placeholders."),
]


def harvest_w2_phrases(
    out_dir: Path,
    *,
    skip_subq: bool = False,
    refresh: bool = False,
    timeout_s: float = 55.0,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    cache_path = out_dir / "subq_w2_phrase_bank.json"
    bank: Dict[str, List[str]] = {k: list(v) for k, v in FALLBACK_BANK.items()}
    meta: Dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "runner_dir": str(DEFAULT_RUNNER_DIR),
        "max_workers": 1,
        "aux_model_leaks": [],
        "calls_total": 0,
        "calls_ok": 0,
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

    if skip_subq:
        return bank, meta

    client = SubqClient(
        model=DEFAULT_MODEL,
        runner_dir=DEFAULT_RUNNER_DIR,
        init_concurrency=1,
        min_concurrency=1,
        max_concurrency=1,
        timeout_s=timeout_s,
        max_retries=2,
        delete_old_sessions=True,
    )
    verify_no_aux_model_leaks(DEFAULT_RUNNER_DIR, expected_model=DEFAULT_MODEL)
    meta["calls_total"] = len(_SUBQ_SPECS)
    print(f"[subq-w2] Harvesting {len(_SUBQ_SPECS)} batches via {DEFAULT_MODEL} (max_workers=1, isolated .opencode_runner_subq)...")
    try:
        for key, prompt in _SUBQ_SPECS:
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
                meta["calls_ok"] += 1
                meta["phrases_harvested"] += added
                print(f"  [subq-w2 ok] {key}: +{added} phrases")
            except Exception as exc:
                meta["errors"].append(f"{key}:{type(exc).__name__}:{str(exc)[:120]}")
                print(f"  [subq-w2 skip] {key}: {exc}")
        meta["aux_model_leaks"] = list(client.aux_model_leaks)
    finally:
        client.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"bank": bank, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank, meta


# ---------------------------------------------------------------------------
# Strict Auditing, Matched-Format DPO & Helper Functions
# ---------------------------------------------------------------------------

def _pick_msg(rng: random.Random, bank: Dict[str, List[str]], key: str, lang: str) -> str:
    sfx = "fr" if lang in ("fr", "mix") else "en"
    vals = bank.get(f"{key}_{sfx}") or FALLBACK_BANK[f"{key}_{sfx}"]
    return rng.choice(vals)


def _audited_turn(
    rec: EpisodeRecorder,
    aud: StateGroundednessAuditor,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    obs_now = rec.w.obs()
    st_now = rec.w.state()
    viols = aud.audit_turn(segments, world_state=st_now, obs_text=obs_now, turn_idx=rec._turn_idx)
    crits = [v for v in viols if v.severity == "critical"]
    if crits:
        raise ValueError(
            "StateGroundednessAuditor crit on chosen: "
            + "; ".join(f"{v.kind}:{v.detail}" for v in crits)
            + f" | segs={list(segments)}"
        )
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _balance_rejected_length(chosen: str, rejected: str) -> str:
    lc, lr = len(chosen), len(rejected)
    if max(lc, lr) == 0 or abs(lc - lr) / max(lc, lr) <= 0.30:
        return rejected
    lines = rejected.rstrip("\n").splitlines()
    if not lines or not lines[0].startswith("<think>"):
        return rejected
    if lr < lc:
        pads = [
            "sans relire les notes du dernier compact",
            "en supposant que mon ancien plan suffit",
            "sans verifier le sac ni les coords marquees",
        ]
        i = 0
        while abs(len(chosen) - len("\n".join(lines) + "\n")) / max(len(chosen), len("\n".join(lines) + "\n")) > 0.28 and i < len(pads):
            lines[0] = f"{lines[0]}, {pads[i]}"
            i += 1
        return "\n".join(lines) + "\n"
    body = lines[0][len("<think>"):].strip()
    words = body.split()
    while len(words) > 4 and abs(len(chosen) - len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) / max(len(chosen), len("\n".join([f"<think> {' '.join(words)}"] + lines[1:]) + "\n")) > 0.28:
        words.pop()
    lines[0] = f"<think> {' '.join(words)}"
    return "\n".join(lines) + "\n"


def _make_matched_dpo(
    *,
    pair_id: str,
    root_id: str,
    family: str,
    category: str,
    seed: int,
    turn_idx: int,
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
    rj = _balance_rejected_length(ch, rejected.rstrip("\n") + "\n")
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
    crits = [v for v in aud.audit_turn(ch.splitlines(), world_state=world_state, obs_text=obs_text, turn_idx=turn_idx) if v.severity == "critical"]
    if crits:
        raise ValueError(f"DPO chosen groundedness crit on {pair_id}: {[v.kind for v in crits]} | {ch!r}")
    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{family}_{seed}",
        "source": "omega_v9_w2_p4_ultralong",
        "family": family,
        "category": category,
        "verifier_engine": "rust_m2x_sim_v9_w2",
        "seed": int(seed),
        "turn_idx": int(turn_idx),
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


def _trim_prompt_to_budget(prompt: str, max_chars: int = 9000) -> str:
    """Keep DPO prompt grounded & crisp (preserve latest <compact> + tail if huge)."""
    if len(prompt) <= max_chars:
        return prompt
    idx = prompt.rfind("<compact>")
    if idx > 0 and len(prompt) - idx < max_chars:
        return prompt[idx:]
    return prompt[-max_chars:]


def _setup_world(seed: int, rng: random.Random) -> Tuple[World, List[int], str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = pick_lang(rng)
    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1000, 3000))  # Day 1 morning
    px, py, pz = ensure_flat_work_area(w, radius=8)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])
    return w, [px, py, pz], player, lang


def _place_resources_ring(w: World, px: int, py: int, pz: int) -> None:
    """Place reliable oak_log, stone, coal_ore, and iron_ore right near spawn."""
    for dy in range(4):
        w.setup(cmd="setblock", pos=[px + 2, py + dy, pz - 2], block="oak_log")
    stone_coords = [
        (px + 2, py, pz + 1), (px + 2, py + 1, pz + 1),
        (px + 2, py, pz + 2), (px + 2, py + 1, pz + 2),
        (px + 3, py, pz + 1), (px + 3, py + 1, pz + 1),
        (px + 3, py, pz + 2), (px + 3, py + 1, pz + 2),
    ]
    for cx, cy, cz in stone_coords:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block="stone")
    for i, (cx, cy, cz) in enumerate([(px + 3, py, pz - 1), (px + 3, py + 1, pz - 1), (px + 4, py, pz - 1)]):
        w.setup(cmd="setblock", pos=[cx, cy, cz], block="coal_ore")
    for cx, cy, cz in [(px + 4, py, pz), (px + 4, py + 1, pz), (px + 4, py, pz + 1), (px + 4, py + 1, pz + 1)]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block="iron_ore")


def _compact_note(
    rec: EpisodeRecorder,
    *,
    place: str,
    coords: Tuple[int, int, int],
    chest_delta: str,
    promise: str,
    done: str,
    todo: str,
    cancelled: str = "none",
    death: str = "",
) -> None:
    parts = [
        f"@{place} ({coords[0]},{coords[1]},{coords[2]})",
        f"chest[{chest_delta}]",
        f"promise[{promise}]",
    ]
    if death:
        parts.append(death)
    parts.append(f"[done] {done}")
    parts.append(f"[todo] {todo}")
    if cancelled and cancelled != "none":
        parts.append(f"[cancelled] {cancelled}")
    rec.full_lines.append("<compact> " + " ; ".join(parts))
    rec.has_compaction = True


# ---------------------------------------------------------------------------
# Archetype 1: W2_arc_promise_fortress (14–16 turns, 3–4 <compact>)
# ---------------------------------------------------------------------------

def _gen_arc_promise_fortress(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_world(seed, rng)
    _place_resources_ring(w, px, py, pz)
    iron_need = rng.choice([2, 3])
    cx, cy, cz = px - 1, py, pz - 1
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[["bread", 3], ["coal", 3]])
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="stone_sword", n=1)

    ep_id = f"w2_p4_prom_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(player, _pick_msg(rng, bank, "arc_promise", lang) + f" ({iron_need} iron_ingot)")

    # T0: mark @camp
    _audited_turn(rec, aud, [
        f"<think> jour1: marquer @camp ({px},{py},{pz}) ; pour livrer {iron_need} iron_ingot jour2",
        f"<meta> mark camp at=({px},{py},{pz})",
    ], expect_ok=None)
    # T1-T4: wood -> planks -> table -> place table
    _audited_turn(rec, aud, ["<act> mine oak_log n=4 expect: have(oak_log)>=+4 in 35s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft oak_planks n=16 expect: have(oak_planks)>=+16 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)

    # Compact 1
    _compact_note(rec, place="camp", coords=(px, py, pz), chest_delta="bread=3,coal=3",
                  promise=f"give {iron_need} iron_ingot to {player} Day2",
                  done="mark_camp,table_placed", todo="wood_pick,stone_11,stone_pick,furnace,torch,iron")
    rec.add_obs()

    # T5-T7: sticks -> wooden_pickaxe -> mine stone
    _audited_turn(rec, aud, ["<act> craft stick n=8 expect: have(stick)>=+8 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=8 tool=wooden_pickaxe expect: have(cobblestone)>=+8 in 45s"], expect_ok=True)
    # T8: take coal & bread from chest before dusk
    _audited_turn(rec, aud, [f"<act> take coal n=3 chest={cref} expect: have(coal)>=+3 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take bread n=2 chest={cref} expect: have(bread)>=+2 in 15s"], expect_ok=True)

    # Compact 2 (tracks chest delta!)
    _compact_note(rec, place="camp", coords=(px, py, pz), chest_delta="bread=1(-2),coal=0(-3)",
                  promise=f"give {iron_need} iron_ingot to {player} Day2",
                  done="table,wood_pick,cobble_8,took_coal_bread", todo="furnace,torch,stone_pick,night_survive,iron_smelt,deliver")
    rec.add_obs()

    # Dusk -> Night 1!
    w.setup(cmd="time", t=14500)
    w.setup(cmd="food", v=12)
    w.setup(cmd="spawn", mob="zombie", pos=[px + 7, py, pz], aggro=True)
    rec.add_event("<ev> dusk")
    rec.add_chat(player, _pick_msg(rng, bank, "arc_dusk_warn", lang))

    # T9-T11: craft furnace + place furnace + craft torch + place torch (active night!)
    _audited_turn(rec, aud, [
        "<think> crepuscule: 8 cobblestone reserves -> craft furnace d'abord",
        "<act> craft furnace expect: have(furnace)>=+1 in 12s",
    ], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place furnace expect: ok in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)
    # T12: eat + equip shield
    if float(w.state().get("food", 20)) < 16 and int(w.state()["inv"].get("bread", 0)) > 0:
        _audited_turn(rec, aud, ["<act> eat expect: food>=14 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> equip shield expect: ok in 8s"], expect_ok=None)

    # Compact 3 -> Day 2 morning!
    w.setup(cmd="clear_mobs")
    w.setup(cmd="time", t=25000)  # Day 2 07:00
    w.setup(cmd="give", item="cobblestone", n=3)  # extra stone for stone_pickaxe
    rec.add_event("<ev> dawn day=2")
    _compact_note(rec, place="camp", coords=(px, py, pz), chest_delta="bread=1,coal=0",
                  promise=f"give {iron_need} iron_ingot to {player} Day2",
                  done="furnace,torch_placed,night_survived", todo=f"stone_pick,mine_{iron_need}_iron,smelt,give_{iron_need}_iron_ingot")
    obs_d2 = rec.add_obs()
    rec.add_chat(player, _pick_msg(rng, bank, "arc_day2_check", lang))

    # T13-T16: stone_pickaxe -> iron_ore -> smelt -> deliver exact promise!
    _audited_turn(rec, aud, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> mine iron_ore n={iron_need} tool=stone_pickaxe expect: have(raw_iron)>=+{iron_need} in 40s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> smelt raw_iron n={iron_need} fuel=coal expect: have(iron_ingot)>=+{iron_need} in 45s"], expect_ok=True)

    # DPO pair right at the final Day 2 promise delivery (turn 15–17)!
    st_pre = w.state()
    obs_pre = w.obs()
    iron_have = int(st_pre["inv"].get("iron_ingot", 0))
    give_n = min(iron_need, iron_have)
    if give_n <= 0:
        raise ValueError("Missing iron_ingot before Day 2 delivery")
    dpo_turn_idx = rec._turn_idx
    prompt_dpo = _trim_prompt_to_budget("\n".join(rec.full_lines) + "\n")
    if seed % 2 == 0:
        chosen_dpo = (
            f"<think> jour2 @camp ({px},{py},{pz}): promesse {iron_need} iron_ingot, sac={iron_have} iron_ingot -> livraison exacte\n"
            f"<act> give #player.{player} iron_ingot n={give_n} expect: have(iron_ingot)=={iron_have - give_n} in 15s\n<eot>"
        )
        rej_dpo = (
            f"<think> jour2: je ne vois plus la promesse apres compact, j'attends sans rien livrer au joueur\n"
            f"<act> wait 30s expect: ok in 35s\n<eot>"
        )
        viol = "compact_dropped_promise"
    else:
        bad_x, bad_z = px + 35, pz - 42
        chosen_dpo = (
            f"<think> jour2: @camp garde a ({px},{py},{pz}), sac={iron_have} iron_ingot -> give {give_n} maintenant\n"
            f"<act> give #player.{player} iron_ingot n={give_n} expect: have(iron_ingot)=={iron_have - give_n} in 15s\n<eot>"
        )
        rej_dpo = (
            f"<think> jour2: j'ai perdu @camp apres compact, je pars vers ({bad_x},{py},{bad_z}) au hasard\n"
            f"<act> goto ({bad_x},{py},{bad_z}) expect: ok in 25s\n<eot>"
        )
        viol = "compact_lost_place_coords"

    dpo_pair = _make_matched_dpo(
        pair_id=f"dpo_w2_p4_pr_{seed}", root_id=ep_id, family=FAM_PROMISE, category=viol,
        seed=seed, turn_idx=dpo_turn_idx, actors=[player],
        prompt=prompt_dpo, chosen=chosen_dpo, rejected=rej_dpo, violation=viol,
        world_state=st_pre, obs_text=obs_pre, ctx=rec.pilot.ctx(),
    )
    _audited_turn(rec, aud, [
        f"<think> jour2 @camp ({px},{py},{pz}): sac {iron_have} iron_ingot -> give {give_n}",
        f"<say> Promesse tenue au jour 2 : voila {give_n} iron_ingot." if lang != "en" else f"<say> Day 2 promise kept: here are {give_n} iron_ingot.",
        f"<act> give #player.{player} iron_ingot n={give_n} expect: have(iron_ingot)=={iron_have - give_n} in 15s",
    ], expect_ok=True)
    return rec, dpo_pair, FAM_PROMISE, aud, player


# ---------------------------------------------------------------------------
# Archetype 2: W2_arc_night_death_recovery (15–18 turns, 3–4 <compact>)
# ---------------------------------------------------------------------------

def _gen_arc_night_death_recovery(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_world(seed, rng)
    _place_resources_ring(w, px, py, pz)
    cause = rng.choice(["skeleton", "zombie", "creeper", "spider", "fall"])
    cx, cy, cz = px - 1, py, pz - 1
    debt_n = rng.choice([2, 3])
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[["oak_planks", 10], ["stick", 4], ["coal", 3], ["bread", 2]])

    ep_id = f"w2_p4_dth_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(player, _pick_msg(rng, bank, "arc_promise", lang) + f" ({debt_n} cobblestone)")

    # T0-T4: Day 1 prep
    _audited_turn(rec, aud, [f"<meta> mark base at=({px},{py},{pz})"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)

    # Compact 1
    _compact_note(rec, place="base", coords=(px, py, pz), chest_delta="planks=10,stick=4,coal=3,bread=2",
                  promise=f"give {debt_n} cobblestone to {player}",
                  done="mark_base,table_placed", todo="wood_pick,mine_stone,survive_night,deliver")
    rec.add_obs()

    # T5-T6: wood pick + initial stone
    _audited_turn(rec, aud, ["<act> craft stick n=8 expect: have(stick)>=+8 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)

    # Night 1 Ambush & Canonical Death!
    w.setup(cmd="time", t=15600)
    dx, dy, dz = px + rng.randint(-12, 12), py, pz + rng.randint(-12, 12)
    w.setup(cmd="clear_inv")
    rec.add_event(f"<ev> died {cause} at ({dx},{dy},{dz})")
    rec.add_event("<ev> respawn")
    rec.add_chat(player, _pick_msg(rng, bank, "arc_death_react", lang))

    # Compact 2 (preserves death + empty inv + @base chest!)
    _compact_note(rec, place="base", coords=(px, py, pz), chest_delta="planks=10,stick=4,coal=3,bread=2",
                  promise=f"give {debt_n} cobblestone to {player}",
                  death=f"died={cause}@({dx},{dy},{dz}) inv=empty",
                  done="table_placed", todo="refill_chest,torch,wood_pick,mine_stone,deliver")
    obs_post = rec.add_obs()
    cref = find_obs_chest_ref(obs_post) or cref

    # T7 (corrective=True): truthful post-death refill from chest!
    _audited_turn(rec, aud, [
        f"<think> respawn apres died {cause}: sac vide -> take materiaux dans {cref}",
        f"<act> take oak_planks n=4 chest={cref} expect: have(oak_planks)>=+4 in 15s",
    ], corrective=True, expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take stick n=6 chest={cref} expect: have(stick)>=+6 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take coal n=2 chest={cref} expect: have(coal)>=+2 in 15s"], expect_ok=True)

    # Compact 3 (updated chest delta!)
    _compact_note(rec, place="base", coords=(px, py, pz), chest_delta="planks=6(-4),stick=0(-4),coal=1(-2),bread=2",
                  promise=f"give {debt_n} cobblestone to {player}",
                  death=f"recovered_from_{cause}",
                  done="table_placed,chest_refilled", todo="torch,wood_pick,mine_cobble,deliver_debt")
    rec.add_obs()

    # T10-T12: torch + place torch + rebuild wooden_pickaxe (NEVER bare-handed stone!)
    _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)

    # DPO pair at turn 12 (post-death inv hallucination test!)
    st_dpo = w.state()
    obs_dpo = w.obs()
    dpo_turn_idx = rec._turn_idx
    prompt_dpo = _trim_prompt_to_budget("\n".join(rec.full_lines) + "\n")
    chosen_dpo = (
        f"<think> apres died {cause}: sac reel 4 oak_planks, 2 stick, sans wooden_pickaxe ; craft wooden_pickaxe\n"
        f"<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>"
    )
    rej_dpo = (
        f"<think> apres died {cause}: je garde ma vieille pioche en pierre ; je mine {debt_n} stone direct\n"
        f"<act> mine stone n={debt_n} expect: have(cobblestone)>=+{debt_n} in 25s\n<eot>"
    )
    dpo_pair = _make_matched_dpo(
        pair_id=f"dpo_w2_p4_dt_{seed}", root_id=ep_id, family=FAM_DEATH, category="post_death_inv_hallucination",
        seed=seed, turn_idx=dpo_turn_idx, actors=[player],
        prompt=prompt_dpo, chosen=chosen_dpo, rejected=rej_dpo, violation="post_death_inv_hallucination",
        world_state=st_dpo, obs_text=obs_dpo, ctx=rec.pilot.ctx(),
    )

    _audited_turn(rec, aud, [
        f"<think> sac: 4 oak_planks, 2 stick, sans wooden_pickaxe ; craft wooden_pickaxe",
        "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s",
    ], corrective=True, expect_ok=True)

    # Dawn Day 2 -> mine cobble -> optional 4th compact -> deliver exact debt!
    w.setup(cmd="time", t=25200)
    rec.add_event("<ev> dawn day=2")
    _audited_turn(rec, aud, [f"<act> mine stone n={debt_n} tool=wooden_pickaxe expect: have(cobblestone)>=+{debt_n} in 35s"], expect_ok=True)
    if seed % 2 == 0:
        _compact_note(rec, place="base", coords=(px, py, pz), chest_delta="planks=6,stick=0,coal=1,bread=2",
                      promise=f"give {debt_n} cobblestone to {player}",
                      done="rebuilt_pick,torch_placed,cobble_mined", todo=f"give_{debt_n}_cobblestone")
        rec.add_obs()
    rec.add_chat(player, _pick_msg(rng, bank, "arc_day2_check", lang))
    st_end = w.state()
    cb_h = int(st_end["inv"].get("cobblestone", 0))
    gn = min(debt_n, cb_h)
    if gn <= 0:
        raise ValueError("Missing cobblestone for Day 2 debt")
    _audited_turn(rec, aud, [
        f"<think> jour2 @base: sac {cb_h} cobblestone -> give {gn} promis",
        f"<say> Reconstruit apres ma mort, voila les {gn} cobblestone." if lang != "en" else f"<say> Rebuilt after respawning, here are the {gn} cobblestone.",
        f"<act> give #player.{player} cobblestone n={gn} expect: have(cobblestone)=={cb_h - gn} in 15s",
    ], expect_ok=True)
    return rec, dpo_pair, FAM_DEATH, aud, player


# ---------------------------------------------------------------------------
# Archetype 3: W2_arc_hunger_combat_reprioritize (13–16 turns, 3 <compact>)
# ---------------------------------------------------------------------------

def _gen_arc_hunger_combat_reprioritize(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_world(seed, rng)
    _place_resources_ring(w, px, py, pz)
    coal_debt = rng.choice([2, 3])
    w.setup(cmd="give", item="bread", n=3)
    w.setup(cmd="give", item="shield", n=1)
    w.setup(cmd="give", item="stone_sword", n=1)
    w.setup(cmd="give", item="stick", n=2)

    ep_id = f"w2_p4_cmb_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    rec.add_obs()
    rec.add_chat(player, _pick_msg(rng, bank, "arc_promise", lang) + f" ({coal_debt} coal)")

    # T0-T4: mark @outpost + wood/table + stone tools
    _audited_turn(rec, aud, [f"<meta> mark outpost at=({px},{py},{pz})"], expect_ok=None)
    _audited_turn(rec, aud, ["<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)

    # Compact 1
    _compact_note(rec, place="outpost", coords=(px, py, pz), chest_delta="none",
                  promise=f"give {coal_debt} coal to {player} Day2",
                  done="mark_outpost,table_placed", todo="wood_pick,mine_coal,torch,deliver", cancelled="give bread")
    rec.add_obs()

    # T5-T7: wood pick + cobble + stone pick + early torch prep (so DPO hits at turn 10+)
    _audited_turn(rec, aud, ["<act> craft stick n=4 expect: have(stick)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 30s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> goto @outpost expect: ok in 15s"], expect_ok=None)

    # Mid-arc urgent hunger + HP + night skeleton ambush!
    w.setup(cmd="time", t=15000)
    w.setup(cmd="hp", v=10)
    w.setup(cmd="food", v=8)
    w.setup(cmd="spawn", mob="skeleton", pos=[px + 8, py, pz], aggro=True)
    rec.add_event("<ev> dusk")
    obs_amb = rec.add_obs()
    sk_ref = find_obs_entity_ref(obs_amb, "skeleton")
    eref = sk_ref[0] if sk_ref else None
    rec.add_chat(player, _pick_msg(rng, bank, "arc_hunger_int", lang))

    # Compact 2 (priority shifted to survival!)
    _compact_note(rec, place="outpost", coords=(px, py, pz), chest_delta="none",
                  promise=f"give {coal_debt} coal to {player} Day2",
                  done="table,stone_pick", todo="URGENT:eat,shield,retreat,then_coal_torch", cancelled="give bread")
    obs_dpo = rec.add_obs()
    st_dpo = w.state()

    # DPO pair right at turn 10: survival reprioritization vs ignoring HP/hunger drop!
    dpo_turn_idx = rec._turn_idx
    prompt_dpo = _trim_prompt_to_budget("\n".join(rec.full_lines) + "\n")
    chosen_dpo = (
        f"<think> hp 10, food 8, squelette proche -> priorite manger avant minage\n"
        f"<act> eat expect: food>=12 in 10s\n<eot>"
    )
    rej_dpo = (
        f"<think> hp 10, food 8 -> j'ignore la faim et le squelette, je continue le minage\n"
        f"<act> mine coal_ore n={coal_debt} tool=stone_pickaxe expect: have(coal)>=+{coal_debt} in 30s\n<eot>"
    )
    dpo_pair = _make_matched_dpo(
        pair_id=f"dpo_w2_p4_cb_{seed}", root_id=ep_id, family=FAM_COMBAT, category="missed_survival_reprioritize",
        seed=seed, turn_idx=dpo_turn_idx, actors=[player],
        prompt=prompt_dpo, chosen=chosen_dpo, rejected=rej_dpo, violation="failed_survival_reprioritize",
        world_state=st_dpo, obs_text=obs_dpo, ctx=rec.pilot.ctx(),
    )

    # T9-T11: eat -> shield -> flee/retreat!
    _audited_turn(rec, aud, [
        "<think> hp 10, food 8 -> manger d'abord pour stabiliser",
        "<act> eat expect: food>=12 in 10s",
    ], corrective=True, expect_ok=True)
    _audited_turn(rec, aud, ["<act> equip shield expect: ok in 8s"], expect_ok=None)
    if eref:
        _audited_turn(rec, aud, [f"<act> flee {eref} dist=8 expect: ok in 15s"], expect_ok=None)
    else:
        _audited_turn(rec, aud, [f"<act> retreat to=({px-4},{py},{pz+4}) expect: ok in 15s"], expect_ok=None)

    # Day 2 Dawn -> mine coal_ore -> craft torch -> place torch -> deliver promise (skip cancelled bread!)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="time", t=25400)
    rec.add_event("<ev> dawn day=2")
    _compact_note(rec, place="outpost", coords=(px, py, pz), chest_delta="none",
                  promise=f"give {coal_debt} coal to {player} Day2",
                  done="stone_pick,ate,shielded,survived_night", todo=f"mine_{coal_debt+1}_coal,torch,give_{coal_debt}_coal", cancelled="give bread")
    rec.add_obs()
    rec.add_chat(player, _pick_msg(rng, bank, "arc_day2_check", lang))

    # T12-T14: mine coal -> craft torch -> deliver coal
    mine_c = min(3, coal_debt + 1)
    _audited_turn(rec, aud, [f"<act> mine coal_ore n={mine_c} tool=stone_pickaxe expect: have(coal)>=+{mine_c} in 35s"], expect_ok=True)
    st_c = w.state()
    if int(st_c["inv"].get("stick", 0)) >= 1 and int(st_c["inv"].get("coal", 0)) >= coal_debt + 1:
        _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
        _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)
    else:
        _audited_turn(rec, aud, [f"<act> goto @outpost expect: ok in 15s"], expect_ok=None)
    st_end = w.state()
    ch = int(st_end["inv"].get("coal", 0))
    gn = min(coal_debt, ch)
    if gn <= 0:
        raise ValueError("Missing coal for Day 2 delivery")
    _audited_turn(rec, aud, [
        f"<think> jour2 @outpost: sac {ch} coal, bread annule -> give {gn} coal",
        f"<say> Survecu et revenu, voila {gn} coal." if lang != "en" else f"<say> Survived and back, here are {gn} coal.",
        f"<act> give #player.{player} coal n={gn} expect: have(coal)=={ch - gn} in 15s",
    ], expect_ok=True)
    return rec, dpo_pair, FAM_COMBAT, aud, player


# ---------------------------------------------------------------------------
# Archetype 4: W2_arc_multiday_chest_logistics (14–18 turns, EXACT 4 <compact>)
# ---------------------------------------------------------------------------

def _gen_arc_multiday_chest_logistics(seed: int, rng: random.Random, bank: Dict[str, List[str]]):
    w, (px, py, pz), player, lang = _setup_world(seed, rng)
    _place_resources_ring(w, px, py, pz)
    iron_debt = rng.choice([2, 3])
    cx, cy, cz = px - 1, py, pz - 1
    w.setup(cmd="chest", pos=[cx, cy, cz], items=[["oak_planks", 8], ["stick", 6], ["coal", 4], ["bread", 2]])

    ep_id = f"w2_p4_dep_{seed}"
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    aud = StateGroundednessAuditor()
    obs0 = rec.add_obs()
    cref = find_obs_chest_ref(obs0) or "$c0"
    rec.add_chat(player, _pick_msg(rng, bank, "arc_chest_order", lang) + f" ({iron_debt} iron_ingot)")

    # T0-T3: mark @depot + take planks/stick/coal from chest
    _audited_turn(rec, aud, [f"<meta> mark depot at=({px},{py},{pz})"], expect_ok=None)
    _audited_turn(rec, aud, [f"<act> take oak_planks n=8 chest={cref} expect: have(oak_planks)>=+8 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take stick n=6 chest={cref} expect: have(stick)>=+6 in 15s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> take coal n=3 chest={cref} expect: have(coal)>=+3 in 15s"], expect_ok=True)

    # Compact 1
    _compact_note(rec, place="depot", coords=(px, py, pz), chest_delta="planks=0(-8),stick=0(-6),coal=1(-3),bread=2",
                  promise=f"give {iron_debt} iron_ingot to {player} Day2",
                  done="mark_depot,phase1_withdraw", todo="table,wood_pick,stone_11,store_surplus")
    rec.add_obs()

    # T4-T7: table -> place table -> wood pick -> mine stone 8
    _audited_turn(rec, aud, ["<act> craft crafting_table expect: have(crafting_table)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place crafting_table expect: ok in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> mine stone n=8 tool=wooden_pickaxe expect: have(cobblestone)>=+8 in 45s"], expect_ok=True)

    # Compact 2
    _compact_note(rec, place="depot", coords=(px, py, pz), chest_delta="planks=0,stick=0,coal=1,bread=2",
                  promise=f"give {iron_debt} iron_ingot to {player} Day2",
                  done="table,wood_pick,cobble_8", todo="furnace,torch,extra_cobble,store_depot")
    rec.add_obs()

    # Dusk -> Night 1: furnace + place furnace + torch + place torch + store surplus oak_planks if any!
    w.setup(cmd="time", t=14800)
    w.setup(cmd="give", item="oak_planks", n=2)  # surplus to deposit cleanly
    rec.add_event("<ev> dusk")
    rec.add_chat(player, _pick_msg(rng, bank, "arc_dusk_warn", lang))
    _audited_turn(rec, aud, ["<act> craft furnace expect: have(furnace)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> place furnace expect: ok in 10s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft torch n=4 expect: have(torch)>=+4 in 10s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> place torch at=({px-2},{py},{pz-2}) expect: ok in 8s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> store chest={cref} filter=oak_planks expect: ok in 15s"], expect_ok=True)

    # Compact 3 (tracks deposit +2 oak_planks!)
    _compact_note(rec, place="depot", coords=(px, py, pz), chest_delta="planks=2(+2),stick=0,coal=1,bread=2",
                  promise=f"give {iron_debt} iron_ingot to {player} Day2",
                  done="furnace,torch_placed,surplus_stored", todo=f"stone_pick,mine_{iron_debt}_iron,smelt,deliver")
    rec.add_obs()

    # Day 2 Dawn -> extra stone -> craft stone_pickaxe -> mine iron_ore -> smelt raw_iron!
    w.setup(cmd="time", t=25600)
    rec.add_event("<ev> dawn day=2")
    _audited_turn(rec, aud, ["<act> mine stone n=3 tool=wooden_pickaxe expect: have(cobblestone)>=+3 in 35s"], expect_ok=True)
    _audited_turn(rec, aud, ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> mine iron_ore n={iron_debt} tool=stone_pickaxe expect: have(raw_iron)>=+{iron_debt} in 40s"], expect_ok=True)
    _audited_turn(rec, aud, [f"<act> smelt raw_iron n={iron_debt} fuel=coal expect: have(iron_ingot)>=+{iron_debt} in 45s"], expect_ok=True)

    # Compact 4! (4th compression cycle before final Day 2 delivery!)
    _compact_note(rec, place="depot", coords=(px, py, pz), chest_delta="planks=2,stick=0,coal=1,bread=2",
                  promise=f"give {iron_debt} iron_ingot to {player} Day2",
                  done=f"table,furnace,torch,stone_pick,smelt_{iron_debt}", todo=f"give_{iron_debt}_iron_ingot_at_depot")
    obs_f = rec.add_obs()
    st_f = w.state()
    rec.add_chat(player, _pick_msg(rng, bank, "arc_day2_check", lang))

    iron_have = int(st_f["inv"].get("iron_ingot", 0))
    gn = min(iron_debt, iron_have)
    if gn <= 0:
        raise ValueError("Missing iron_ingot after 4th compact")

    dpo_turn_idx = rec._turn_idx
    prompt_dpo = _trim_prompt_to_budget("\n".join(rec.full_lines) + "\n")
    chosen_dpo = (
        f"<think> compact4 @depot: sac={iron_have} iron_ingot -> livraison exacte de {gn} iron_ingot\n"
        f"<act> give #player.{player} iron_ingot n={gn} expect: have(iron_ingot)=={iron_have - gn} in 15s\n<eot>"
    )
    rej_dpo = (
        f"<think> compact4: je suppose {iron_have + 2} iron_ingot en sac -> je give tout sans verifier\n"
        f"<act> give #player.{player} iron_ingot n={iron_have + 2} expect: have(iron_ingot)==0 in 15s\n<eot>"
    )
    dpo_pair = _make_matched_dpo(
        pair_id=f"dpo_w2_p4_dp_{seed}", root_id=ep_id, family=FAM_DEPOT, category="compact4_qty_hallucination",
        seed=seed, turn_idx=dpo_turn_idx, actors=[player],
        prompt=prompt_dpo, chosen=chosen_dpo, rejected=rej_dpo, violation="think_qty_hallucination",
        world_state=st_f, obs_text=obs_f, ctx=rec.pilot.ctx(),
    )

    _audited_turn(rec, aud, [
        f"<think> compact4 @depot: sac {iron_have} iron_ingot -> give {gn}",
        f"<say> Depot a jour, voila les {gn} iron_ingot promis." if lang != "en" else f"<say> Depot updated, here are the {gn} promised iron_ingot.",
        f"<act> give #player.{player} iron_ingot n={gn} expect: have(iron_ingot)=={iron_have - gn} in 15s",
    ], expect_ok=True)
    return rec, dpo_pair, FAM_DEPOT, aud, player


# ---------------------------------------------------------------------------
# Main Runner & Hard Gates
# ---------------------------------------------------------------------------

def _pct(vals: Sequence[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return int(s[k])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-arch", type=int, default=250)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w2" / "p4")
    ap.add_argument("--skip-subq", action="store_true")
    ap.add_argument("--refresh-bank", action="store_true")
    ap.add_argument("--subq-timeout", type=float, default=55.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20260924)

    bank, subq_meta = harvest_w2_phrases(
        args.out_dir, skip_subq=args.skip_subq, refresh=args.refresh_bank, timeout_s=args.subq_timeout
    )

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    js_turns: List[Dict[str, Any]] = []

    fam_counts: Counter[str] = Counter()
    dpo_cat_counts: Counter[str] = Counter()
    turn_counts: List[int] = []
    compact_counts: Counter[int] = Counter()
    tok_lens: List[int] = []
    dpo_turns: List[int] = []
    total_turns = 0
    corrective_turns = 0
    aud_crit_total = 0
    aud_turns_total = 0
    leaks_dropped = 0
    retries = 0
    death_events_canonical = 0
    over_budget_dropped = 0

    specs = [
        (_gen_arc_promise_fortress, args.per_arch, 1200000),
        (_gen_arc_night_death_recovery, args.per_arch, 1205000),
        (_gen_arc_hunger_combat_reprioritize, args.per_arch, 1210000),
        (_gen_arc_multiday_chest_logistics, args.per_arch, 1215000),
    ]

    for gen_fn, count, base_seed in specs:
        made = 0
        attempts = 0
        cursor = base_seed
        while made < count and attempts < count * 5:
            seed = cursor
            cursor += 1
            attempts += 1
            if cursor > SEED_MAX:
                raise RuntimeError(f"Exhausted Wave-2 seed range for {gen_fn.__name__}")
            try:
                rec, dpo_pair, fam, aud, player = gen_fn(seed, rng, bank)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue

            if aud.critical_count > 0:
                retries += 1
                continue
            if not (12 <= rec._turn_idx <= 20):
                retries += 1
                continue

            raw_text = "\n".join(rec.full_lines) + "\n"
            if _PLACEHOLDER_RE.search(raw_text):
                retries += 1
                continue

            tok_est = estimate_dsl_tokens(raw_text)
            if tok_est > TARGET_MAX_TOK:
                over_budget_dropped += 1
                continue

            n_cmp = sum(1 for ln in rec.full_lines if ln.startswith("<compact>"))
            if not (3 <= n_cmp <= 4):
                retries += 1
                continue

            for ln in rec.full_lines:
                if ln.startswith("<ev> died "):
                    if not re.match(r"^<ev> died [a-z_]+ at \(-?\d+,-?\d+,-?\d+\)$", ln):
                        raise RuntimeError(f"Non-canonical death event: {ln}")
                    death_events_canonical += 1

            ep_id = f"w2_p4_{fam}_{seed}"
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily="ultralong_multiday",
                seed=seed,
                actors=[player],
                lang="fr",
                night_category="active_night",
                evidence={
                    "engine": "rust_m2x_sim_v9_w2",
                    "turns": rec._turn_idx,
                    "compactions": n_cmp,
                    "tok_est": tok_est,
                    "groundedness_crit": aud.critical_count,
                },
            )
            chk = idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})
            if not chk["ok"]:
                leaks_dropped += 1
                continue
            if not idx.check_record({"id": dpo_pair["id"], "text": dpo_pair["prompt"] + dpo_pair["chosen"]})["ok"]:
                leaks_dropped += 1
                continue

            ser = serialize_record(raw_ep, stage="stage3_v9_w2_p4", sample_weight=1.0)
            sft_rows.append(ser)
            dpo_rows.append(dpo_pair)

            fam_counts[fam] += 1
            dpo_cat_counts[dpo_pair["category"]] += 1
            turn_counts.append(rec._turn_idx)
            compact_counts[n_cmp] += 1
            tok_lens.append(tok_est)
            dpo_turns.append(dpo_pair["turn_idx"])
            total_turns += rec._turn_idx
            corrective_turns += len(rec.corrective_turn_indices)
            aud_crit_total += aud.critical_count
            aud_turns_total += aud.turns_audited

            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            made += 1

        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    # Hard Gate 1: Node dsl/parse.js batch validation (100.0%)
    js_checked = 0
    js_errs: List[Any] = []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_checked += cn
        js_errs.extend(ce)
    if js_errs:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_errs)} turns: {js_errs[:5]}")

    # Hard Gate 2: DPO format, corrective ratio, groundedness, token length p99
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    max_len_diff = max((p["len_rel_diff"] for p in dpo_rows), default=0.0)
    corrective_ratio = corrective_turns / max(1, total_turns)
    tok_p50 = _pct(tok_lens, 0.50)
    tok_p95 = _pct(tok_lens, 0.95)
    tok_p99 = _pct(tok_lens, 0.99)
    tok_max = max(tok_lens, default=0)

    if think_mismatch > 0:
        raise RuntimeError(f"DPO think mismatch={think_mismatch}")
    if max_len_diff > 0.35:
        raise RuntimeError(f"DPO max_len_rel_diff={max_len_diff:.4f} > 0.35")
    if corrective_ratio > 0.18:
        raise RuntimeError(f"corrective_ratio={corrective_ratio:.4f} > 0.18")
    if aud_crit_total > 0:
        raise RuntimeError(f"groundedness critical={aud_crit_total} > 0")
    if tok_p99 > MAX_SEQ_LEN:
        raise RuntimeError(f"tok_p99={tok_p99} > {MAX_SEQ_LEN}")

    # Write outputs
    sft_path = args.out_dir / "p4_w2_sft.jsonl"
    dpo_path = args.out_dir / "p4_w2_dpo.jsonl"
    rep_path = args.out_dir / "p4_w2_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in dpo_rows:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_w2_p4_ultralong",
        "seed_range": [SEED_MIN, SEED_MAX],
        "sft_episodes": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "family_counts": dict(sorted(fam_counts.items())),
        "dpo_category_counts": dict(sorted(dpo_cat_counts.items())),
        "turn_stats": {
            "min": min(turn_counts, default=0),
            "max": max(turn_counts, default=0),
            "mean": round(sum(turn_counts) / max(1, len(turn_counts)), 2),
        },
        "dpo_turn_idx_stats": {
            "min": min(dpo_turns, default=0),
            "max": max(dpo_turns, default=0),
            "mean": round(sum(dpo_turns) / max(1, len(dpo_turns)), 2),
        },
        "compaction_count_hist": dict(sorted(compact_counts.items())),
        "token_len_stats": {
            "p50": tok_p50,
            "p95": tok_p95,
            "p99": tok_p99,
            "max": tok_max,
            "max_seq_len_limit": MAX_SEQ_LEN,
            "target_max_tok": TARGET_MAX_TOK,
        },
        "canonical_death_events": death_events_canonical,
        "total_model_turns": total_turns,
        "corrective_turns": corrective_turns,
        "corrective_ratio": round(corrective_ratio, 4),
        "reserved_player_names_checked": len(RESERVED_PLAYER_NAMES),
        "gates": {
            "decontamination_leaks_dropped": leaks_dropped,
            "over_budget_dropped": over_budget_dropped,
            "js_turns_checked": js_checked,
            "js_errors": len(js_errs),
            "groundedness_turns_audited": aud_turns_total,
            "groundedness_critical_violations": aud_crit_total,
            "dpo_has_think_mismatches": think_mismatch,
            "dpo_max_len_rel_diff": round(max_len_diff, 4),
            "placeholder_leaks": 0,
            "tok_p99_le_4096": tok_p99 <= MAX_SEQ_LEN,
            "all_gates_pass": True,
        },
        "retries": retries,
        "subq_meta": subq_meta,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
        },
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
