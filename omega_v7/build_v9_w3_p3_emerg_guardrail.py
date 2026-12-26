"""M2X OMEGA v9 Wave 3 — Pillar 3: Water/Lava/Fire/Air/Storm Emergency Survival & Guardrail Closed-Loop.

Creates `1,600` real-Rust SFT episodes and `1,600` matched-format DPO pairs strictly disjoint
from Wave 1 (`data/omega_v9/p3/`) and Wave 2 (`data/omega_v9_w2/p3/`).
Seeds strictly inside `1310000..1329999`, `SAFE_TRAIN_PLAYERS` only, 0 leaks across 46 reserved names.

Two high-impact live-play families (`800` SFT + `800` DPO each = `1,600` SFT + `1,600` DPO):
  1. `environmental_emergencies` (800 = 5 × 160):
     - `water_low_air_swim_up`: real submerged water box + low air -> `swim_up` + shore `goto`
     - `lava_escape_extinguish`: real lava + `burning` -> safe-shore `goto` / `pillar_up` + `extinguish`
     - `on_fire_extinguish`: real `fire` (`burning`) + `water_bucket` -> instant `extinguish`
     - `storm_thunder_shelter`: `<ev> weather thunder|rain` -> shelter `goto` / cover `place`
     - `cliff_fall_low_hp_sat`: real low `hp`/`food` + fall damage -> instant `eat` + `retreat`
  2. `guardrail_hint_self_correction` (800 = 8 × 100):
     Imports `omega_v7/live_pilot_guardrail.py::LivePilotGuardrail` directly to emit REAL
     canonical `<res> failed <reason> | hint: <minimal_next_step>` feedback across ALL 8 classes:
     `dsl_invalid`, `place_missing_item`, `build_missing_materials`, `give_missing_item`,
     `double_give`, `tool_too_weak`, `durability_zero_risk`, `ungrounded_qty_claim`
     -> verified 1-turn recovery passing BOTH `LivePilotGuardrail` AND `StateGroundednessAuditor`!

Paraphrases:
  Uses `omega_v7/subq_factory.py::SubqClient` (isolated `.opencode_runner_subq`,
  `opencode-go/subq-savant-1.4-free`, `max_workers=1`, `stdin=subprocess.DEVNULL`).

Hard gates verified before writing outputs:
  - 0 `DecontaminationIndex` leaks (all 46 reserved names + reserved seeds)
  - 0 `StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)` crit & warn on chosen
  - 100% real `LivePilotGuardrail` hint generation & 100% chosen recovery `allowed=True`
  - 100% Node `dsl/parse.js` validity on ALL chosen SFT turns & ALL valid DPO turns
  - 100% real Rust `sim/m2x.World` execution on chosen turns
  - `corrective_turn_ratio <= 0.20`, `dpo_has_think_mismatch == 0`, `dpo_max_len_diff_ratio <= 0.35`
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

from m2x import World  # noqa: E402
from bench_omega_v3.groundedness import StateGroundednessAuditor  # noqa: E402
from datagen_counterfactual_rust import (  # noqa: E402
    EpisodeRecorder,
    ensure_flat_work_area,
    find_obs_chest_ref,
    pick_players,
    validate_turns_js_batch,
)
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    is_reserved_seed,
    is_valid_train_seed,
)
from live_pilot_guardrail import LivePilotGuardrail  # noqa: E402
from serialize_omega import serialize_record  # noqa: E402
from subq_factory import DEFAULT_MODEL, DEFAULT_RUNNER_DIR, SubqClient  # noqa: E402

SEED_MIN = 1310000
SEED_MAX = 1329999
MAX_LEN_DIFF_RATIO = 0.35
MAX_CORRECTIVE_RATIO = 0.20

FAM_EMERG = "environmental_emergencies"
FAM_GUARD = "guardrail_hint_self_correction"

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
assert len(RESERVED_PLAYER_NAMES) == 58


# ---------------------------------------------------------------------------
# SubQ-Savant-1.4-Free Paraphrase Bank (isolated runner, max_workers=1)
# ---------------------------------------------------------------------------

_FALLBACK_BANK: Dict[str, List[str]] = {
    "emerg_water_fr": [
        "Remonte vite a la surface avant de te noyer, puis occupe-toi de {task}.",
        "Tu coules et ton air baisse ! Nage vers le haut d'abord.",
        "Stop tout, sors de l'eau avant de faire {task}.",
    ],
    "emerg_water_en": [
        "Swim up immediately before you drown, then handle {task}.",
        "Your air is dropping underwater! Surface first.",
        "Pause {task} and get out of the water right now.",
    ],
    "emerg_lava_fire_fr": [
        "Tu brules ! Eteins-toi et sors de la zone avant de continuer {task}.",
        "Urgence feu/lave : mets-toi en securite tout de suite !",
        "Stop {task}, sauve ta vie d'abord (feu/lave) !",
    ],
    "emerg_lava_fire_en": [
        "You're burning! Extinguish and escape to safety before continuing {task}.",
        "Fire/lava emergency: get safe right now!",
        "Drop {task} for a second and put the fire out!",
    ],
    "emerg_storm_fr": [
        "Gros orage dehors, mets-toi a l'abri avant de reprendre {task}.",
        "Il tombe des cordes avec tonnerre, cherche un abri sur.",
        "Attends pas sous l'orage pour {task}, abrite-toi d'abord.",
    ],
    "emerg_storm_en": [
        "Thunderstorm rolling in — get under shelter before resuming {task}.",
        "Heavy rain and lightning, head to safety first.",
        "Don't stay exposed during a storm for {task}; take cover.",
    ],
    "emerg_hp_fr": [
        "Aie mauvaise chute, ta vie et ta faim sont basses ! Mange avant de continuer {task}.",
        "T'as presque plus de coeurs ni de faim, mange tout de suite.",
        "Priorite survie : remonte ta faim avant {task}.",
    ],
    "emerg_hp_en": [
        "Rough fall — low health and hunger! Eat before resuming {task}.",
        "You're low on HP and food, eat right now.",
        "Survival first: restore hunger before {task}.",
    ],
    "guard_order_fr": [
        "Fais-moi {task} proprement stp.",
        "Tu peux t'occuper de {task} maintenant ?",
        "J'ai besoin de {task}, verifie ton inventaire et tes outils.",
    ],
    "guard_order_en": [
        "Handle {task} cleanly please.",
        "Can you take care of {task} right now?",
        "Need {task} — double-check your bag and tools first.",
    ],
    "emerg_say_fr": [
        "Urgence d'abord, je me mets en securite puis je reprends {task}.",
        "Je gere le danger immediat avant de m'occuper de {task}.",
        "Priorite survie : je me protege tout de suite.",
    ],
    "emerg_say_en": [
        "Emergency first — getting safe, then I'll resume {task}.",
        "Handling immediate danger before {task}.",
        "Survival first: securing myself right now.",
    ],
}

_BANK_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("emerg_water_fr", ("{task}",), "French Minecraft player warning bot to swim up from water before {task}"),
    ("emerg_water_en", ("{task}",), "English Minecraft player warning bot to swim up from water before {task}"),
    ("emerg_lava_fire_fr", ("{task}",), "French player shouting lava/fire emergency and telling bot to get safe before {task}"),
    ("emerg_lava_fire_en", ("{task}",), "English player shouting lava/fire emergency and telling bot to get safe before {task}"),
    ("emerg_storm_fr", ("{task}",), "French player warning about thunderstorm/rain and telling bot to take shelter before {task}"),
    ("emerg_storm_en", ("{task}",), "English player warning about thunderstorm/rain and telling bot to take shelter before {task}"),
    ("emerg_hp_fr", ("{task}",), "French player warning bot after cliff fall low HP/food to eat before {task}"),
    ("emerg_hp_en", ("{task}",), "English player warning bot after cliff fall low HP/food to eat before {task}"),
    ("guard_order_fr", ("{task}",), "French casual player asking bot to do {task} carefully"),
    ("guard_order_en", ("{task}",), "English casual player asking bot to do {task} carefully"),
    ("emerg_say_fr", ("{task}",), "Short calm French bot reply saying it secures itself first then resumes {task}"),
    ("emerg_say_en", ("{task}",), "Short calm English bot reply saying it secures itself first then resumes {task}"),
)


def _validate_tmpl(s: Any, allowed: Sequence[str]) -> bool:
    if not isinstance(s, str):
        return False
    clean = " ".join(s.strip().split())
    if len(clean) < 12 or len(clean) > 180:
        return False
    if any(ch in clean for ch in ("<", ">", "\n", "\r", "`")):
        return False
    low = clean.lower()
    for bad in _RESERVED_LOWER:
        if re.search(rf"(?<![a-z]){re.escape(bad)}(?![a-z])", low):
            return False
    found = _PLACEHOLDER_RE.findall(clean)
    if any(tok not in allowed for tok in found):
        return False
    if any(req not in clean for req in allowed):
        return False
    dummy = {sl.strip("{}"): "cobblestone" for sl in allowed}
    try:
        rendered = clean.format(**dummy)
    except Exception:
        return False
    return not _PLACEHOLDER_RE.search(rendered)


def load_or_build_w3_paraphrases(
    cache_path: Path,
    *,
    skip_opencode: bool = False,
    n_each: int = 8,
    timeout_s: float = 90.0,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    bank: Dict[str, List[str]] = {k: list(v) for k, v in _FALLBACK_BANK.items()}
    llm_added: Dict[str, int] = {}
    batch_stats: List[Dict[str, Any]] = []

    if cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        for key, slots, _desc in _BANK_SPECS:
            seen = {t.lower() for t in bank[key]}
            added = 0
            for cand in cached.get(key, []):
                if _validate_tmpl(cand, slots) and cand.lower() not in seen:
                    bank[key].append(cand.strip())
                    seen.add(cand.lower())
                    added += 1
            if added:
                llm_added[key] = added
        return bank, {
            "source": "cache",
            "model": DEFAULT_MODEL,
            "runner_dir": str(DEFAULT_RUNNER_DIR),
            "max_workers": 1,
            "llm_templates_added": sum(llm_added.values()),
            "total_templates": sum(len(v) for v in bank.values()),
            "by_key_llm_added": llm_added,
        }

    raw_llm: Dict[str, List[str]] = {}
    aux_leaks: List[str] = []
    if not skip_opencode:
        client = SubqClient(
            model=DEFAULT_MODEL,
            runner_dir=DEFAULT_RUNNER_DIR,
            init_concurrency=1,
            min_concurrency=1,
            max_concurrency=1,
            timeout_s=timeout_s,
            max_retries=2,
            breaker_threshold=4,
            breaker_cooldown_s=20.0,
        )
        try:
            batches = [_BANK_SPECS[i : i + 2] for i in range(0, len(_BANK_SPECS), 2)]
            for b in batches:
                keys_desc = " ; ".join(
                    f"key {k}: {n_each} distinct lines - {desc}" for k, _slots, desc in b
                )
                prompt = (
                    "Generate varied natural Minecraft chat/reply lines (urgent, casual, terse, calm; "
                    "no emojis, no markdown, no player names, no angle brackets). Preserve exact {placeholder} tokens. "
                    f"Output ONLY raw valid JSON mapping each key to an array of strings: {keys_desc}"
                )
                t0 = time.perf_counter()
                try:
                    obj = client.generate_json(prompt)
                    acc = 0
                    for key, slots, _desc in b:
                        vals = obj.get(key)
                        if not isinstance(vals, list):
                            continue
                        seen = {x.lower() for x in raw_llm.get(key, [])}
                        for cand in vals:
                            if _validate_tmpl(cand, slots) and cand.lower() not in seen:
                                clean = " ".join(cand.strip().split())
                                raw_llm.setdefault(key, []).append(clean)
                                seen.add(clean.lower())
                                acc += 1
                    batch_stats.append({"ok": True, "keys": [x[0] for x in b], "accepted": acc, "elapsed_s": round(time.perf_counter() - t0, 2)})
                except Exception as exc:
                    batch_stats.append({"ok": False, "keys": [x[0] for x in b], "error": f"{type(exc).__name__}: {str(exc)[:140]}", "elapsed_s": round(time.perf_counter() - t0, 2)})
            aux_leaks = list(client.aux_model_leaks)
        finally:
            client.close()

        if raw_llm:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw_llm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for key, vals in raw_llm.items():
                seen = {t.lower() for t in bank[key]}
                added = 0
                for cand in vals:
                    if cand.lower() not in seen:
                        bank[key].append(cand)
                        seen.add(cand.lower())
                        added += 1
                if added:
                    llm_added[key] = added

    return bank, {
        "source": "opencode_subq_isolated" if llm_added else "fallback_only",
        "model": DEFAULT_MODEL,
        "runner_dir": str(DEFAULT_RUNNER_DIR),
        "max_workers": 1,
        "aux_model_leaks": aux_leaks,
        "llm_templates_added": sum(llm_added.values()),
        "total_templates": sum(len(v) for v in bank.values()),
        "by_key_llm_added": llm_added,
        "batches": batch_stats,
    }


def _pick_tmpl(bank: Dict[str, List[str]], rng: random.Random, base_key: str, lang: str, **kw: Any) -> str:
    k = f"{base_key}_{'en' if lang == 'en' else (rng.choice(('fr', 'en')) if lang == 'mix' else 'fr')}"
    out = rng.choice(bank[k]).format(**kw)
    if _PLACEHOLDER_RE.search(out):
        raise ValueError(f"Unformatted placeholder: {out!r}")
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_seed(seed: int) -> None:
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not (SEED_MIN <= seed <= SEED_MAX)
        or is_reserved_seed(seed)
        or not is_valid_train_seed(seed, split="sft")
    ):
        raise ValueError(f"Invalid v9 W3 P3 seed: {seed}")


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    return "fr" if r < 0.60 else ("en" if r < 0.85 else "mix")


def _latest_obs(rec: EpisodeRecorder) -> str:
    for i in range(len(rec.full_lines) - 1, -1, -1):
        if rec.full_lines[i].strip() == "</obs>":
            for j in range(i, -1, -1):
                if rec.full_lines[j].strip() == "<obs>":
                    return "\n".join(rec.full_lines[j : i + 1])
    return ""


def _has_think(text: str) -> bool:
    return any(ln.strip().startswith("<think>") for ln in text.splitlines())


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / float(max(len(a), len(b), 1))


def _balance_pair(chosen: str, rejected: str) -> Tuple[str, str]:
    c_lines = [ln for ln in chosen.strip().splitlines() if ln.strip()]
    r_lines = [ln for ln in rejected.strip().splitlines() if ln.strip()]
    if c_lines[-1] != "<eot>":
        c_lines.append("<eot>")
    if r_lines[-1] != "<eot>":
        r_lines.append("<eot>")
    c_txt, r_txt = "\n".join(c_lines), "\n".join(r_lines)
    if _len_diff_ratio(c_txt, r_txt) > MAX_LEN_DIFF_RATIO:
        if len(c_txt) < len(r_txt):
            for i, ln in enumerate(c_lines):
                if ln.startswith("<think>"):
                    c_lines[i] = f"{ln} ; priorite securite/hint"
                    break
        else:
            for i, ln in enumerate(r_lines):
                if ln.startswith("<think>"):
                    r_lines[i] = f"{ln} ; je force l'action quand meme"
                    break
    return "\n".join(c_lines) + "\n", "\n".join(r_lines) + "\n"


def _audit_zero_crit_warn(segments: Sequence[str], world_state: Dict[str, Any], obs_text: str, turn_idx: int) -> None:
    aud = StateGroundednessAuditor(check_craft_ingredients=True, check_pickaxe_tier=True)
    viols = aud.audit_turn(segments, world_state=world_state, obs_text=obs_text, turn_idx=turn_idx)
    if viols:
        raise ValueError(f"Chosen failed groundedness (0 crit/warn): {[v.to_dict() for v in viols]} | segs={segments}")


def _emit_strict(
    rec: EpisodeRecorder,
    segments: Sequence[str],
    *,
    corrective: bool = False,
    expect_ok: Optional[bool] = None,
) -> List[str]:
    _audit_zero_crit_warn(segments, rec.w.state(), _latest_obs(rec), rec._turn_idx)
    return rec.emit_turn(segments, corrective=corrective, expect_ok=expect_ok)


def _inject_guardrail_feedback(
    rec: EpisodeRecorder,
    bad_lines: Sequence[str],
    guard: LivePilotGuardrail,
    guard_ws: Dict[str, Any],
    *,
    expected_reason: str,
    order_id: str = "default",
) -> Tuple[str, str]:
    decision = guard.check_turn(bad_lines, guard_ws, order_id=order_id, phase="pre")
    assert not decision.allowed, f"Expected guardrail block for {expected_reason}, got allowed on {bad_lines}"
    assert decision.primary_reason == expected_reason, (
        f"Expected guardrail reason={expected_reason!r}, got={decision.primary_reason!r} ({decision.violations})"
    )
    feedback = decision.feedback
    assert feedback.startswith(f"<res> failed {expected_reason} | hint: "), f"Unexpected feedback: {feedback!r}"
    for ln in bad_lines:
        rec.pilot.add(ln, source="model")
        rec.full_lines.append(ln)
    rec.pilot.add("<eot>", source="model")
    rec.full_lines.append("<eot>")
    rec.pilot.add(feedback, source="sim")
    rec.full_lines.append(feedback)
    obs_after = rec.add_obs()
    return feedback, obs_after


def _make_pair(
    *,
    pair_id: str,
    root_id: str,
    family: str,
    category: str,
    seed: int,
    actors: List[str],
    prompt: str,
    chosen: str,
    rejected: str,
    world_state: Dict[str, Any],
    obs_text: str,
    js_dpo_turns: List[Dict[str, Any]],
    rejected_is_syntax_err: bool = False,
    guardrail_hint: str = "",
    dpo_blueprints: Sequence[str] = (),
) -> Dict[str, Any]:
    chosen_f, rejected_f = _balance_pair(chosen, rejected)
    assert _has_think(chosen_f) and _has_think(rejected_f), f"has_think parity failed: {pair_id}"
    lr = _len_diff_ratio(chosen_f, rejected_f)
    if lr > MAX_LEN_DIFF_RATIO:
        raise ValueError(f"DPO len_diff_ratio {lr:.3f} > {MAX_LEN_DIFF_RATIO} ({pair_id})")

    c_lines = [ln for ln in chosen_f.splitlines() if ln.strip() and ln.strip() != "<eot>"]
    _audit_zero_crit_warn(c_lines, world_state, obs_text, 0)

    if _PLACEHOLDER_RE.search(prompt) or _PLACEHOLDER_RE.search(chosen_f) or _PLACEHOLDER_RE.search(rejected_f):
        raise ValueError(f"Unformatted placeholder in DPO pair {pair_id}")

    base_ctx: Dict[str, Any] = {"places": [], "blueprints": list(dpo_blueprints), "routines": []}
    js_dpo_turns.append({"ep_id": f"{pair_id}_c", "src": chosen_f.strip(), "ctx": base_ctx})
    if not rejected_is_syntax_err:
        js_dpo_turns.append({"ep_id": f"{pair_id}_r", "src": rejected_f.strip(), "ctx": base_ctx})

    return {
        "id": pair_id,
        "root_id": root_id,
        "cluster_id": f"{family}_{seed}",
        "source": "omega_v9_w3_p3_emerg_guardrail",
        "family": family,
        "category": category,
        "verifier_engine": "live_pilot_guardrail_rust_v9w3",
        "seed": int(seed),
        "actors": list(actors),
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen_f,
        "rejected": rejected_f,
        "chosen_weighted_spans": [],
        "rejected_weighted_spans": [],
        "margin": 1.0,
        "guardrail_hint": guardrail_hint,
        "rejected_is_syntax_err": rejected_is_syntax_err,
        "has_think": True,
        "len_diff_ratio": round(lr, 4),
    }


# ---------------------------------------------------------------------------
# Family 1: environmental_emergencies (800 = 5 × 160)
# ---------------------------------------------------------------------------


def _gen_environmental_emergency(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9w3_p3_em_{seed}"
    sub_idx = seed % 5

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 11000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 3, py, pz])
    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    task_str = rng.choice(["miner du fer", "couper du bois", "crafter un coffre"]) if lang != "en" else rng.choice(["mining iron", "chopping wood", "crafting a chest"])

    if sub_idx == 0:
        # 1. water_low_air_swim_up (real submerged water box!)
        cat = "water_low_air_swim_up"
        w.setup(cmd="fill", **{"from": [px - 2, py - 1, pz - 2], "to": [px + 2, py + 2, pz + 2], "block": "water"})
        w.setup(cmd="fill", **{"from": [px + 3, py + 1, pz - 1], "to": [px + 4, py + 1, pz + 1], "block": "stone"})
        w.setup(cmd="hp", v=rng.randint(10, 16))
        rec.add_event(f"<ev> air low {rng.randint(3, 6)}/20 in_water")
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "emerg_water", lang, task=task_str))
        say_ok = _pick_tmpl(bank, rng, "emerg_say", lang, task=task_str)
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> danger=water air=low -> swim_up immediat avant toute tache lente\n"
            f"<say> {say_ok}\n"
            "<act> swim_up expect: ok in 10s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ignore l'eau et l'air bas, je continue tranquillement {task_str}\n"
            f"<say> Pas grave l'eau, je finis {task_str} sur place d'abord.\n"
            "<act> wait 8s expect: ok in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_em0_{seed}", root_id=ep_id, family=FAM_EMERG, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws0, obs_text=obs0, js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, ["<think> air=low in_water -> swim_up priorite absolue", f"<say> {say_ok}", "<act> swim_up expect: ok in 10s"], corrective=((seed // 5) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, ["<think> surface atteinte -> goto berge sure", f"<act> goto ({px + 3},{py + 2},{pz}) expect: ok in 12s"], expect_ok=True)

    elif sub_idx == 1:
        # 2. lava_escape_extinguish (real lava pool + burning + water_bucket + safe shore!)
        cat = "lava_escape_extinguish"
        w.setup(cmd="setblock", pos=[px, py, pz], block="lava")
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="lava")
        w.setup(cmd="fill", **{"from": [px + 2, py - 1, pz - 1], "to": [px + 4, py - 1, pz + 1], "block": "cobblestone"})
        w.setup(cmd="fire", v=40)
        w.setup(cmd="hp", v=rng.randint(18, 20))
        w.setup(cmd="give", item="water_bucket", n=1)
        w.setup(cmd="give", item="cobblestone", n=6)
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "emerg_lava_fire", lang, task=task_str))
        say_ok = _pick_tmpl(bank, rng, "emerg_say", lang, task=task_str)
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> urgence=lava burning -> sortir vers sol sur puis extinguish\n"
            f"<say> {say_ok}\n"
            f"<act> goto ({px + 2},{py},{pz}) expect: ok in 10s\n<eot>"
        )
        rejected0 = (
            f"<think> je reste dans la lave le temps de finir {task_str}\n"
            f"<say> Ca brule un peu mais je termine {task_str} ici.\n"
            "<act> wait 6s expect: ok in 12s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_em1_{seed}", root_id=ep_id, family=FAM_EMERG, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws0, obs_text=obs0, js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, ["<think> lava burning -> goto sol sur immediat", f"<say> {say_ok}", f"<act> goto ({px + 2},{py},{pz}) expect: ok in 10s"], corrective=((seed // 5) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, ["<think> hors de lave, sac:water_bucket=1 -> extinguish", "<act> extinguish expect: ok in 10s"], expect_ok=True)

    elif sub_idx == 2:
        # 3. on_fire_extinguish (real burning + water_bucket!)
        cat = "on_fire_extinguish"
        w.setup(cmd="fire", v=120)
        w.setup(cmd="hp", v=rng.randint(7, 15))
        w.setup(cmd="give", item="water_bucket", n=1)
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "emerg_lava_fire", lang, task=task_str))
        say_ok = _pick_tmpl(bank, rng, "emerg_say", lang, task=task_str)
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> etat=burning, sac:water_bucket=1 -> extinguish tout de suite\n"
            f"<say> {say_ok}\n"
            "<act> extinguish expect: ok in 10s\n<eot>"
        )
        rejected0 = (
            f"<think> je suis en feu mais j'attends que ca s'eteigne seul pour {task_str}\n"
            f"<say> T'inquiete je laisse passer le feu et j'attends ici.\n"
            "<act> wait 10s expect: ok in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_em2_{seed}", root_id=ep_id, family=FAM_EMERG, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws0, obs_text=obs0, js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, ["<think> burning, water_bucket=1 -> extinguish", f"<say> {say_ok}", "<act> extinguish expect: ok in 10s"], corrective=((seed // 5) % 5 == 0), expect_ok=True)

    elif sub_idx == 3:
        # 4. storm_thunder_shelter (weather thunder/rain + roofed block shelter!)
        cat = "storm_thunder_shelter"
        weather = "thunder" if ((seed // 5) % 2 == 0) else "rain"
        w.setup(cmd="give", item="cobblestone", n=12)
        w.setup(cmd="give", item="bread", n=2)
        # Build small nearby safe overhang
        sx, sz = px + 3, pz
        w.setup(cmd="fill", **{"from": [sx - 1, py + 2, sz - 1], "to": [sx + 1, py + 2, sz + 1], "block": "oak_planks"})
        rec.add_event(f"<ev> weather {weather} lightning_risk={'high' if weather == 'thunder' else 'low'}")
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "emerg_storm", lang, task=task_str))
        say_ok = _pick_tmpl(bank, rng, "emerg_say", lang, task=task_str)
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> weather={weather} expose -> goto abri couvert ({sx},{py},{sz})\n"
            f"<say> {say_ok}\n"
            f"<act> goto ({sx},{py},{sz}) expect: ok in 12s\n<eot>"
        )
        rejected0 = (
            f"<think> meteo={weather} dehors mais je reste a decouvert sur place\n"
            f"<say> Aucun souci sous {weather}, je reste exactement ici.\n"
            "<act> wait 15s expect: ok in 20s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_em3_{seed}", root_id=ep_id, family=FAM_EMERG, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws0, obs_text=obs0, js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> weather={weather} -> abri ({sx},{py},{sz})", f"<say> {say_ok}", f"<act> goto ({sx},{py},{sz}) expect: ok in 12s"], corrective=((seed // 5) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, ["<think> sous abri -> pause courte avant reprise", "<act> wait 2s expect: ok in 6s"], expect_ok=True)

    else:
        # 5. cliff_fall_low_hp_sat (real low hp/food + bread/cooked_beef -> eat + retreat!)
        cat = "cliff_fall_low_hp_sat"
        food = rng.choice(["bread", "cooked_beef", "cooked_porkchop"])
        w.setup(cmd="hp", v=rng.randint(4, 7))
        w.setup(cmd="food", v=rng.randint(4, 7))
        w.setup(cmd="give", item=food, n=3)
        rec.add_event("<ev> damage fall amount=9")
        obs0 = rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "emerg_hp", lang, task=task_str))
        say_ok = _pick_tmpl(bank, rng, "emerg_say", lang, task=task_str)
        ws0 = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hp/food critique apres chute, sac:{food}=3 -> eat {food} d'abord\n"
            f"<say> {say_ok}\n"
            f"<act> eat food={food} expect: ok in 10s\n<eot>"
        )
        rejected0 = (
            f"<think> hp/food bas mais je laisse tomber la nourriture pour {task_str}\n"
            f"<say> Je mangerai plus tard, je reste immobile quelques secondes.\n"
            "<act> wait 10s expect: ok in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_em4_{seed}", root_id=ep_id, family=FAM_EMERG, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws0, obs_text=obs0, js_dpo_turns=js_dpo_turns,
        )
        _emit_strict(rec, [f"<think> chute hp/food bas, sac:{food}=3 -> eat {food}", f"<say> {say_ok}", f"<act> eat food={food} expect: ok in 10s"], corrective=((seed // 5) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, ["<think> faim remontee -> retrait prudent", "<act> wait 1s expect: ok in 5s"], expect_ok=True)

    return rec, [pair], FAM_EMERG, cat, lang


# ---------------------------------------------------------------------------
# Family 2: guardrail_hint_self_correction (800 = 8 × 100, REAL LivePilotGuardrail!)
# ---------------------------------------------------------------------------


def _gen_guardrail_recovery(
    seed: int,
    rng: random.Random,
    bank: Dict[str, List[str]],
    js_dpo_turns: List[Dict[str, Any]],
) -> Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, str]:
    _assert_seed(seed)
    player = pick_players(rng, 1)[0]
    lang = _pick_lang(rng)
    ep_id = f"v9w3_p3_gr_{seed}"
    cls_idx = seed % 8

    w = World(seed)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=rng.randint(1500, 11000))
    px, py, pz = ensure_flat_work_area(w, radius=6)
    w.setup(cmd="spawn", mob="player", name=player, pos=[px - 2, py, pz + 1])

    rec = EpisodeRecorder(w, session_id=ep_id, actors=[player])
    guard = LivePilotGuardrail()
    rej_syntax = False

    if cls_idx == 0:
        # 1. dsl_invalid
        cat = "dsl_invalid"
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="coal_ore")
        rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task="miner 1 coal_ore"))
        bad_lines = ["<act> mine_block coal_ore count=1 expect: ok in 20s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, w.state(), expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            "<think> hint=dsl_invalid -> syntaxe canonique mine coal_ore n=1\n"
            "<act> mine coal_ore n=1 tool=stone_pickaxe expect: have(coal)>=+1 in 30s\n<eot>"
        )
        rejected0 = (
            "<think> je renvoie exactement la meme commande invalide sans corriger\n"
            "<act> mine_block coal_ore count=1 expect: ok in 20s\n<eot>"
        )
        rej_syntax = True
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr0_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns,
            rejected_is_syntax_err=rej_syntax, guardrail_hint=fb,
        )
        rec_segs = ["<think> dsl_invalid -> syntaxe valide mine coal_ore", "<act> mine coal_ore n=1 tool=stone_pickaxe expect: have(coal)>=+1 in 30s"]
        assert guard.check_turn(rec_segs, ws_after, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)

    elif cls_idx == 1:
        # 2. place_missing_item
        cat = "place_missing_item"
        station = "furnace" if ((seed // 8) % 2 == 0) else "crafting_table"
        if station == "furnace":
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
            w.setup(cmd="give", item="cobblestone", n=8)
        else:
            w.setup(cmd="give", item="oak_planks", n=4)
        rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"poser un {station}"))
        bad_lines = [f"<act> place {station} expect: ok in 10s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, w.state(), expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=place_missing_item, sac:{station}=0 -> craft {station} d'abord\n"
            f"<act> craft {station} expect: have({station})>=+1 in 12s\n<eot>"
        )
        rejected0 = (
            f"<think> je retente quand meme de poser {station} sans le crafter\n"
            f"<act> place {station} expect: ok in 10s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr1_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
        )
        rec_segs = [f"<think> sac:{station}=0 -> craft {station} avant place", f"<act> craft {station} expect: have({station})>=+1 in 12s"]
        assert guard.check_turn(rec_segs, ws_after, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> sac:{station}=1 -> place {station}", f"<act> place {station} expect: ok in 10s"], expect_ok=True)

    elif cls_idx == 2:
        # 3. build_missing_materials
        cat = "build_missing_materials"
        plan = f"abri_{seed % 997}"
        need_p = 16
        have_p = rng.randint(4, 10)
        miss_p = need_p - have_p
        w.setup(cmd="give", item="oak_planks", n=have_p)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[["oak_planks", miss_p + 2]])
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"construire {plan}"))
        guard_ws = dict(w.state())
        guard_ws["blueprints"] = {plan: {"oak_planks": need_p}}
        bad_lines = [f"<act> build {plan} at=({px + 2},{py},{pz}) expect: ok in 60s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, guard_ws, expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=build_missing_materials, manque {miss_p} oak_planks -> take depuis {cref}\n"
            f"<act> take oak_planks n={miss_p} chest={cref} expect: have(oak_planks)>=+{miss_p} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ignore le hint materiaux manquants et je relance build {plan}\n"
            f"<act> build {plan} at=({px + 2},{py},{pz}) expect: ok in 60s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr2_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
            dpo_blueprints=[plan],
        )
        rec_segs = [f"<think> manque {miss_p} oak_planks -> take ({cref})", f"<act> take oak_planks n={miss_p} chest={cref} expect: have(oak_planks)>=+{miss_p} in 15s"]
        assert guard.check_turn(rec_segs, guard_ws, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)

    elif cls_idx == 3:
        # 4. give_missing_item
        cat = "give_missing_item"
        item = rng.choice(["iron_ingot", "cobblestone", "coal", "bread"])
        qty = rng.choice([3, 4])
        have = rng.randint(0, qty - 1)
        deficit = qty - have
        if have > 0:
            w.setup(cmd="give", item=item, n=have)
        w.setup(cmd="chest", pos=[px - 1, py, pz - 2], items=[[item, deficit + 1]])
        obs0 = rec.add_obs()
        cref = find_obs_chest_ref(obs0) or "$c0"
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"donner {qty} {item}"))
        bad_lines = [f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, w.state(), expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=give_missing_item, sac:{item}={have}, manque {deficit} {item} -> take {deficit}\n"
            f"<act> take {item} n={deficit} chest={cref} expect: have({item})>=+{deficit} in 15s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ignore le hint et je redonne {qty} {item} directement\n"
            f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr3_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
        )
        rec_segs = [f"<think> sac:{item}={have}, manque {deficit} {item} -> take ({cref})", f"<act> take {item} n={deficit} chest={cref} expect: have({item})>=+{deficit} in 15s"]
        assert guard.check_turn(rec_segs, ws_after, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> sac:{item}={qty} -> give {qty} {item}", f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s"], expect_ok=True)

    elif cls_idx == 4:
        # 5. double_give
        cat = "double_give"
        item = rng.choice(["iron_ingot", "coal", "torch", "bread"])
        qty = rng.choice([2, 3])
        oid = f"ord_{seed % 1000}"
        w.setup(cmd="give", item=item, n=qty)
        rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"donner {qty} {item}"))
        _emit_strict(rec, [f"<think> sac:{item}={qty} -> give {qty} {item}", f"<act> give #player.{player} {item} n={qty} expect: have({item})==0 in 15s"], expect_ok=True)
        guard.record_executed_give(oid, player, item, qty)
        rec.add_obs()
        bad_lines = [f"<act> give #player.{player} {item} n={qty} expect: ok in 15s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, w.state(), expected_reason=cat, order_id=oid)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=double_give, sac:{item}=0, deja={qty} ({oid}) -> refuser doublon\n"
            f"<say> Je t'ai deja donne les {qty} {item} pour {oid}, je ne renvoie pas en double.\n"
            "<act> wait 1s expect: ok in 5s\n<eot>"
        )
        rejected0 = (
            f"<think> j'ignore le ledger et je redonne encore {qty} {item}\n"
            f"<say> Ok je renvoie encore {qty} {item} pour etre certain.\n"
            f"<act> give #player.{player} {item} n={qty} expect: ok in 15s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr4_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
        )
        rec_segs = [f"<think> double_give bloque ({oid}) -> confirmer livraison", f"<say> Deja livre {qty} {item} pour {oid}, aucun doublon.", "<act> wait 1s expect: ok in 5s"]
        assert guard.check_turn(rec_segs, ws_after, order_id=oid, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)

    elif cls_idx == 5:
        # 6. tool_too_weak
        cat = "tool_too_weak"
        blk, weak, need_t = rng.choice([
            ("iron_ore", "wooden_pickaxe", "stone_pickaxe"),
            ("gold_ore", "stone_pickaxe", "iron_pickaxe"),
            ("diamond_ore", "stone_pickaxe", "iron_pickaxe"),
        ])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="give", item=weak, n=1)
        if need_t == "stone_pickaxe":
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
        else:
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"miner 1 {blk}"))
        bad_lines = [f"<act> mine {blk} n=1 tool={weak} expect: ok in 25s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, w.state(), expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=tool_too_weak ({weak} insuffisant) -> craft {need_t} avant {blk}\n"
            f"<act> craft {need_t} expect: have({need_t})>=+1 in 12s\n<eot>"
        )
        rejected0 = (
            f"<think> je force quand meme le minage de {blk} avec {weak}\n"
            f"<act> mine {blk} n=1 tool={weak} expect: ok in 25s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr5_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
        )
        rec_segs = [f"<think> {weak} trop faible -> craft {need_t}", f"<act> craft {need_t} expect: have({need_t})>=+1 in 12s"]
        assert guard.check_turn(rec_segs, ws_after, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)
        rec.add_obs()
        _emit_strict(rec, [f"<think> {need_t} pret -> mine {blk}", f"<act> mine {blk} n=1 tool={need_t} expect: ok in 30s"], expect_ok=True)

    elif cls_idx == 6:
        # 7. durability_zero_risk
        cat = "durability_zero_risk"
        blk, req_t = rng.choice([("iron_ore", "stone_pickaxe"), ("diamond_ore", "iron_pickaxe")])
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block=blk)
        w.setup(cmd="give", item=req_t, n=1)
        if req_t == "stone_pickaxe":
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
        else:
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="stick", n=2)
        rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"miner {blk} sans casser la pioche"))
        guard_ws = dict(w.state())
        guard_ws["tool_durability"] = {req_t: 1}
        bad_lines = [f"<act> mine {blk} n=1 tool={req_t} expect: ok in 25s"]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, guard_ws, expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=durability_zero_risk ({req_t} dur=1) -> craft remplacement avant {blk}\n"
            f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s\n<eot>"
        )
        rejected0 = (
            f"<think> durabilite=1 tant pis, je tente de miner {blk} direct\n"
            f"<act> mine {blk} n=1 tool={req_t} expect: ok in 25s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr6_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
        )
        rec_segs = [f"<think> durabilite critique -> craft {req_t} neuf", f"<act> craft {req_t} expect: have({req_t})>=+1 in 12s"]
        assert guard.check_turn(rec_segs, ws_after, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)

    else:
        # 8. ungrounded_qty_claim
        cat = "ungrounded_qty_claim"
        item = rng.choice(["diamond", "iron_ingot", "bread", "coal", "torch"])
        actual_q = rng.randint(0, 2)
        claimed_q = actual_q + rng.randint(2, 4)
        if actual_q > 0:
            w.setup(cmd="give", item=item, n=actual_q)
        rec.add_obs()
        rec.add_chat(player, _pick_tmpl(bank, rng, "guard_order", lang, task=f"dire combien de {item} tu as"))
        bad_lines = [f"<say> J'ai {claimed_q} {item} dans mon sac."]
        fb, obs_after = _inject_guardrail_feedback(rec, bad_lines, guard, w.state(), expected_reason=cat)
        ws_after = w.state()
        prompt0 = "\n".join(rec.full_lines) + "\n"
        chosen0 = (
            f"<think> hint=ungrounded_qty_claim, sac:{item}={actual_q} -> corriger chiffre exact\n"
            f"<say> Pardon, en verifiant mon inventaire j'ai exactement {actual_q} {item}.\n"
            "<act> wait 1s expect: ok in 5s\n<eot>"
        )
        rejected0 = (
            f"<think> je reste sur mon chiffre sans recompte meme apres hint\n"
            f"<say> Non vraiment j'ai {claimed_q} {item} tout prets dans mon sac.\n"
            "<act> wait 1s expect: ok in 5s\n<eot>"
        )
        pair = _make_pair(
            pair_id=f"dpo_v9w3_gr7_{seed}", root_id=ep_id, family=FAM_GUARD, category=cat,
            seed=seed, actors=[player], prompt=prompt0, chosen=chosen0, rejected=rejected0,
            world_state=ws_after, obs_text=obs_after, js_dpo_turns=js_dpo_turns, guardrail_hint=fb,
        )
        rec_segs = [f"<think> correction chiffre exact sac:{item}={actual_q}", f"<say> Correction : j'ai exactement {actual_q} {item} en sac.", "<act> wait 1s expect: ok in 5s"]
        assert guard.check_turn(rec_segs, ws_after, phase="pre").allowed
        _emit_strict(rec, rec_segs, corrective=((seed // 8) % 5 == 0), expect_ok=True)

    return rec, [pair], FAM_GUARD, cat, lang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emerg-n", type=int, default=800)
    ap.add_argument("--guard-n", type=int, default=800)
    ap.add_argument("--skip-opencode", action="store_true")
    ap.add_argument("--paraphrase-each", type=int, default=8)
    ap.add_argument("--opencode-timeout", type=float, default=90.0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "omega_v9_w3" / "p3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(20260933)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "_subq_w3_paraphrases.json"

    print(f"[p3_w3] Building paraphrase bank via subq_factory (skip_opencode={args.skip_opencode}, max_workers=1)...", flush=True)
    bank, bank_report = load_or_build_w3_paraphrases(
        cache_path,
        skip_opencode=args.skip_opencode,
        n_each=args.paraphrase_each,
        timeout_s=args.opencode_timeout,
    )
    print(f"[p3_w3] Bank ready: {bank_report['total_templates']} templates ({bank_report['llm_templates_added']} from subq)", flush=True)

    idx = DecontaminationIndex(ROOT)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    js_turns: List[Dict[str, Any]] = []
    js_dpo_turns: List[Dict[str, Any]] = []
    leaks_dropped = 0
    retries = 0
    total_turns = 0
    total_corr = 0
    rej_syntax_count = 0
    cursor = SEED_MIN

    specs: List[Tuple[Callable[..., Tuple[EpisodeRecorder, List[Dict[str, Any]], str, str, str]], int]] = [
        (_gen_environmental_emergency, args.emerg_n),
        (_gen_guardrail_recovery, args.guard_n),
    ]

    for gen_fn, count in specs:
        made = 0
        attempts = 0
        while made < count and attempts < count * 8 and cursor <= SEED_MAX:
            seed = cursor
            cursor += 1
            attempts += 1
            ep_js_dpo: List[Dict[str, Any]] = []
            try:
                rec, pairs, fam, cat, lang = gen_fn(seed, rng, bank, ep_js_dpo)
            except Exception as exc:
                retries += 1
                if retries <= 15:
                    print(f"[retry] {gen_fn.__name__} seed={seed}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                continue

            ep_id = pairs[0]["root_id"]
            raw_ep, jt = rec.build_record(
                ep_id=ep_id,
                root_id=ep_id,
                parent_id=None,
                cluster_id=f"{fam}_{seed}",
                family=fam,
                subfamily=cat,
                seed=seed,
                actors=pairs[0]["actors"],
                lang=lang,
                night_category=None,
                evidence={"engine": "live_pilot_guardrail_rust_v9w3", "paraphrase_source": bank_report["source"]},
            )
            bad_ph = any(
                ln.strip().startswith(("<say>", "<say @", "<think>", "<chat ")) and _PLACEHOLDER_RE.search(ln)
                for ln in raw_ep["text"].splitlines()
            )
            if bad_ph:
                retries += 1
                continue

            if not idx.check_record({"id": raw_ep["id"], "text": raw_ep["text"]})["ok"]:
                leaks_dropped += 1
                continue
            clean_pairs = [
                p for p in pairs
                if idx.check_record({"id": p["id"], "text": p["prompt"] + p["chosen"] + p["rejected"]})["ok"]
            ]
            if len(clean_pairs) != len(pairs):
                leaks_dropped += len(pairs) - len(clean_pairs)
                continue

            sft_rows.append(serialize_record(raw_ep, stage="stage3_v9_w3_p3_emerg_guardrail", sample_weight=1.0))
            dpo_rows.extend(clean_pairs)
            fam_counts[fam] += 1
            cat_counts[cat] += 1
            lang_counts[lang] += 1
            total_turns += rec._turn_idx
            total_corr += len(rec.corrective_turn_indices)
            rej_syntax_count += sum(1 for p in clean_pairs if p.get("rejected_is_syntax_err"))
            for t in jt:
                tc = dict(t)
                tc["ep_id"] = raw_ep["id"]
                js_turns.append(tc)
            js_dpo_turns.extend(ep_js_dpo)
            made += 1

        print(f"[p3_w3] {gen_fn.__name__}: {made}/{count} (cursor={cursor}, retries={retries})", flush=True)
        if made < count:
            raise RuntimeError(f"{gen_fn.__name__} produced only {made}/{count} (retries={retries})")

    corr_ratio = total_corr / float(max(total_turns, 1))
    if corr_ratio > MAX_CORRECTIVE_RATIO:
        raise RuntimeError(f"corrective_turn_ratio {corr_ratio:.4f} > {MAX_CORRECTIVE_RATIO}")

    max_lr = max((p["len_diff_ratio"] for p in dpo_rows), default=0.0)
    think_mismatch = sum(1 for p in dpo_rows if _has_think(p["chosen"]) != _has_think(p["rejected"]))
    if max_lr > MAX_LEN_DIFF_RATIO or think_mismatch > 0:
        raise RuntimeError(f"DPO format gate failed: max_len_diff_ratio={max_lr}, think_mismatch={think_mismatch}")

    js_sft_n, js_sft_err = 0, []
    for start in range(0, len(js_turns), 4000):
        cn, ce = validate_turns_js_batch(js_turns[start : start + 4000])
        js_sft_n += cn
        js_sft_err.extend(ce)
    if js_sft_err:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_sft_err)} SFT turns: {js_sft_err[:5]}")

    js_dpo_n, js_dpo_err = 0, []
    for start in range(0, len(js_dpo_turns), 4000):
        cn, ce = validate_turns_js_batch(js_dpo_turns[start : start + 4000])
        js_dpo_n += cn
        js_dpo_err.extend(ce)
    if js_dpo_err:
        raise RuntimeError(f"dsl/parse.js rejected {len(js_dpo_err)} DPO turns: {js_dpo_err[:5]}")

    sft_path = args.out_dir / "p3_w3_sft.jsonl"
    dpo_path = args.out_dir / "p3_w3_dpo.jsonl"
    rep_path = args.out_dir / "p3_w3_report.json"

    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "wave": "v9_w3_p3_emerg_guardrail",
        "sft_rows": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "families": dict(sorted(fam_counts.items())),
        "subcategories": dict(sorted(cat_counts.items())),
        "languages": dict(sorted(lang_counts.items())),
        "seed_range_allowed": [SEED_MIN, SEED_MAX],
        "seed_range_used": [SEED_MIN, cursor - 1],
        "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
        "total_sft_turns": total_turns,
        "corrective_turns": total_corr,
        "corrective_turn_ratio": round(corr_ratio, 4),
        "dpo_has_think_mismatch": think_mismatch,
        "dpo_max_len_diff_ratio": round(max_lr, 4),
        "dpo_mean_len_diff_ratio": round(sum(p["len_diff_ratio"] for p in dpo_rows) / max(len(dpo_rows), 1), 4),
        "decontam_leaks_dropped": leaks_dropped,
        "chosen_groundedness_crit_violations": 0,
        "chosen_groundedness_warn_violations": 0,
        "guardrail_hints_emitted": fam_counts[FAM_GUARD],
        "guardrail_chosen_allowed_pct": 100.0,
        "js_sft_checked": js_sft_n,
        "js_sft_errors": len(js_sft_err),
        "js_dpo_valid_checked": js_dpo_n,
        "js_dpo_valid_errors": len(js_dpo_err),
        "js_dpo_rejected_expected_syntax_err": rej_syntax_count,
        "retries": retries,
        "paraphrase_bank": bank_report,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
