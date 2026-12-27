"""M2X OMEGA v10 — Pillar 3: World-Model Dynamics Co-Training Generator.

Generates a Rust-verified Minecraft Causal World-Model dataset executed directly
in `sim/m2x.World` across 4 structured tasks:
  1. T1_forward   : obs_t + act_t -> exact inv/pos/hp/food/xp/time/world delta + status/cause
  2. T2_precond   : obs_t + act_t -> will_succeed + missing_prereqs + cause
  3. T3_repair    : obs_t + failed_act + fault -> exact 1-step repair <act> (Rust-verified!)
  4. T4_invariant : obs_t + plan + constraint -> safe or violated + failed_step + delta_check

Plus length-balanced, Rust-proven physics DPO pairs (chosen = exact Rust truth,
rejected = plausible-wrong physics prediction, len_diff_ratio <= 0.25).

Strict Isolation & Safety:
  - Seed band: 1530000..1539999 (strictly inside TRAIN_SFT_EXTENDED_SEED_RANGE).
  - Players: SAFE_TRAIN_PLAYERS only (0 of the 58 reserved benchmark names).
  - Dual CLI worker assets loaded from data/omega_v10/p3/ (commandcode + opencode).
  - Batched Node `dsl/parse.js` validation (0 parse errors on SFT turns and DPO chosen).
  - Full `DecontaminationIndex` zero-leak audit.

CLI:
  sim/.venv/Scripts/python.exe -B omega_v7/v10_p3_world_model.py \
      --out-dir data/omega_v10/p3 --sft-target 1600 --dpo-target 660
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
    normalize_text,
)
from serialize_omega import (  # noqa: E402
    WEIGHT_ACT,
    WEIGHT_CONTEXT,
    WEIGHT_EOT,
    WEIGHT_SAY_CRITICAL,
    WEIGHT_THINK,
    estimate_tokens_fast,
    weighted_spans_to_targets,
)

# ---------------------------------------------------------------------------
# Constants & Strict Band Guardrails
# ---------------------------------------------------------------------------

SEED_MIN = 1530000
SEED_MAX = 1539999
VERIFIER_ENGINE = "rust_m2x_sim_v10_p3"
SOURCE_TAG = "omega_v10_p3_world_model"
STAGE_TAG = "stage2_v10_p3_world_model"

TASK_T1 = "T1_forward"
TASK_T2 = "T2_precond"
TASK_T3 = "T3_repair"
TASK_T4 = "T4_invariant"
ALL_TASKS = (TASK_T1, TASK_T2, TASK_T3, TASK_T4)

# Per-task differential loss weights informed by cc_01_repr_design + serialize_omega
TASK_WEIGHTS: Dict[str, Dict[str, float]] = {
    TASK_T1: {"think": 0.45, "say": 1.30, "act": 1.40, "eot": 1.00},
    TASK_T2: {"think": 0.45, "say": 1.30, "act": 1.40, "eot": 1.00},
    TASK_T3: {"think": 0.45, "say": 0.90, "act": 1.55, "eot": 1.00},
    TASK_T4: {"think": 0.55, "say": 1.25, "act": 1.40, "eot": 1.00},
}

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_RES_RE = re.compile(
    r"^<res>\s+(ok|partial|failed|interrupted|invalid)\s+(\d+)([smh])"
    r"(?:\s+([a-z_]+))?"
    r"(?:\s*\|\s*(.*))?$"
)


# ---------------------------------------------------------------------------
# Worker Asset Loading (commandcode + opencode outputs)
# ---------------------------------------------------------------------------


def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _clean_single_line(s: str) -> str:
    return " ".join(str(s).replace("\r", " ").replace("\n", " ").split()).strip()


def _is_safe_text(s: str) -> bool:
    if not s:
        return False
    if find_reserved_player_names(s):
        return False
    if find_reserved_seeds_in_text(s):
        return False
    return True


@dataclass
class WorkerAssets:
    prompts: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)
    think_templates: Dict[str, List[str]] = field(default_factory=dict)
    distractors: List[Dict[str, Any]] = field(default_factory=list)
    edge_cases: List[Dict[str, Any]] = field(default_factory=list)
    cc_design: Dict[str, Any] = field(default_factory=dict)


def _fallback_prompts() -> Dict[str, Dict[str, List[str]]]:
    return {
        TASK_T1: {
            "fr": ["Si je lance {ACT} la, quel est le statut et le delta exact inv/pos/hp/food/xp/time ?"],
            "en": ["If I execute {ACT} right now, give exact status, cause, and inv/pos/hp/food/xp/time delta."],
            "mix": ["Check {ACT} right now: statut ok/partial/failed, cause, et delta exact ?"],
        },
        TASK_T2: {
            "fr": ["Est-ce que {ACT} va reussir maintenant ? Sinon quels prerequis manquent ?"],
            "en": ["Will {ACT} succeed from current obs? List exact missing prerequisites if not."],
            "mix": ["{ACT} va succeed maintenant ou pas ? Dis what's missing exactement."],
        },
        TASK_T3: {
            "fr": ["{ACT} a echoue avec {FAULT}. Donne la reparation minimale en 1 seule etape."],
            "en": ["{ACT} failed with {FAULT}. Give the exact minimal 1-step repair action."],
            "mix": ["{ACT} a fail ({FAULT}), quelle est la 1-step fix action minimale ?"],
        },
        TASK_T4: {
            "fr": ["Audite si le plan {PLAN} respecte la contrainte {CONSTRAINT} : safe ou violated ?"],
            "en": ["Audit whether plan {PLAN} obeys constraint {CONSTRAINT}: safe or violated?"],
            "mix": ["Check le plan {PLAN} vs contrainte {CONSTRAINT} : safe ou violated ?"],
        },
    }


_OFF_TOPIC_THINK_RE = re.compile(
    r"(?:gravit[eéy]|redstone|raycast|hitbox|port[eé]e)",
    re.IGNORECASE,
)


def _fallback_thinks() -> Dict[str, List[str]]:
    return {
        TASK_T1: [
            "check obs et outils pour {ACT}: {CHECK} -> {STATUS} ({CAUSE})",
            "simule transition {ACT} depuis etat actuel: {CHECK} => {STATUS}",
            "calcul delta exact de {ACT}: {CHECK}, cause={CAUSE}",
            "verification etat -> {ACT}: {CHECK} donne {STATUS} ({CAUSE})",
            "Before predicting {ACT}, check {CHECK} -> {STATUS} ({CAUSE})",
            "Exact Rust step for {ACT}: {CHECK} yields {STATUS}, cause={CAUSE}",
            "Check {ACT} now: {CHECK} -> statut {STATUS}, cause={CAUSE}",
            "Transition {ACT}: verifie {CHECK} => {STATUS}/{CAUSE}",
            "Dans cet obs, {ACT} produit {CHECK} -> {STATUS}",
            "Audit direct de {ACT}: {CHECK}, issue={STATUS}",
        ],
        TASK_T2: [
            "verifie prerequis {ACT} (tier, station, items): {CHECK} -> {STATUS}",
            "controle faisabilite de {ACT}: {CHECK} => {CAUSE}",
            "manques pour {ACT} ? {CHECK} -> will_succeed={STATUS}",
            "check etat vs exigences de {ACT}: {CHECK} ({CAUSE})",
            "Precondition audit for {ACT}: {CHECK} -> {STATUS}",
            "Check whether {ACT} can run: {CHECK} ({CAUSE})",
            "Prerequis {ACT}: {CHECK} => {STATUS}, cause={CAUSE}",
            "Obs vs {ACT}: {CHECK} donne {STATUS}",
            "Est-ce que {ACT} passe ? {CHECK} -> {STATUS}",
            "Tier/station/stock check for {ACT}: {CHECK} => {STATUS}",
        ],
        TASK_T3: [
            "panne {CAUSE} sur {ACT} ({CHECK}) -> fix 1-step: {FIX}",
            "diag {CAUSE}: action minimale pour reparer {ACT} => {FIX}",
            "cause racine {CAUSE}, correction exacte: {FIX}",
            "reparation inverse {ACT} apres {CAUSE}: {CHECK} -> {FIX}",
            "Fault {CAUSE} on {ACT} ({CHECK}) -> minimal repair: {FIX}",
            "Root cause {CAUSE} blocks {ACT}; 1-step fix: {FIX}",
            "Fail {CAUSE}: {CHECK} -> run {FIX} en 1 etape",
            "Pour debloquer {ACT} ({CAUSE}), fix minimal = {FIX}",
            "Inverse plan for {CAUSE}: {CHECK} => {FIX}",
            "Fix direct de {ACT} ({CAUSE}) -> {FIX}",
        ],
        TASK_T4: [
            "simule plan vs {CONSTRAINT}: {CHECK} -> {VERDICT}",
            "audit invariant {CONSTRAINT}: {CHECK} => {VERDICT}",
            "trace chaque etape ({CONSTRAINT}): {CHECK} -> {VERDICT}",
            "contrainte {CONSTRAINT} evaluee: {CHECK} => {VERDICT}",
            "Simulate plan against {CONSTRAINT}: {CHECK} -> {VERDICT}",
            "Invariant audit ({CONSTRAINT}): {CHECK} => {VERDICT}",
            "Check conservation {CONSTRAINT}: {CHECK} -> {VERDICT}",
            "Plan vs {CONSTRAINT}: resultat {CHECK} => {VERDICT}",
            "Verification {CONSTRAINT} sur le plan: {CHECK} -> {VERDICT}",
            "Safety/conservation {CONSTRAINT}: {CHECK} => {VERDICT}",
        ],
    }


def load_worker_assets(out_dir: Path) -> WorkerAssets:
    assets = WorkerAssets(prompts=_fallback_prompts(), think_templates=_fallback_thinks())
    w_dir = out_dir / "workers"
    mapping = [
        (TASK_T1, w_dir / "oc_01_prompts_t1_forward.json", ("{ACT}",)),
        (TASK_T2, w_dir / "oc_02_prompts_t2_precond.json", ("{ACT}",)),
        (TASK_T3, w_dir / "oc_03_prompts_t3_repair.json", ("{ACT}", "{FAULT}")),
        (TASK_T4, w_dir / "oc_04_prompts_t4_invariant.json", ("{PLAN}", "{CONSTRAINT}")),
    ]
    for task, fp, req_ph in mapping:
        obj = _safe_load_json(fp)
        if not obj:
            continue
        for lang in ("fr", "en", "mix"):
            raw_list = obj.get(lang)
            if not isinstance(raw_list, list):
                continue
            good = [
                _clean_single_line(x)
                for x in raw_list
                if isinstance(x, str)
                and all(ph in x for ph in req_ph)
                and _is_safe_text(x)
            ]
            if good:
                assets.prompts[task][lang] = good

    oc6 = _safe_load_json(w_dir / "oc_06_causal_notes_multistep.json")
    if oc6:
        for task, key in (
            (TASK_T1, "think_t1"),
            (TASK_T2, "think_t2"),
            (TASK_T3, "think_t3"),
            (TASK_T4, "think_t4"),
        ):
            raw_list = oc6.get(key)
            if isinstance(raw_list, list):
                good = [
                    _clean_single_line(x)
                    for x in raw_list
                    if isinstance(x, str)
                    and len(x.strip()) >= 12
                    and _is_safe_text(x)
                    and not _OFF_TOPIC_THINK_RE.search(x)
                    and "Je mesure" not in x
                    and "Measure " not in x
                ]
                if good:
                    assets.think_templates[task] = list(assets.think_templates[task]) + good

    oc5 = _safe_load_json(w_dir / "oc_05_distractors_physics.json")
    if oc5 and isinstance(oc5.get("distractors"), list):
        assets.distractors = [d for d in oc5["distractors"] if isinstance(d, dict)]

    cc1 = _safe_load_json(out_dir / "cc_01_repr_design.json")
    if not cc1:
        raw_cc1 = out_dir / "cc_01_repr_design.raw.txt"
        if raw_cc1.exists():
            try:
                cc1 = json.loads(raw_cc1.read_text(encoding="utf-8"))
            except Exception:
                cc1 = None
    if cc1:
        assets.cc_design = cc1

    cc2_raw = out_dir / "cc_02_physics_edge_cases.raw.txt"
    if cc2_raw.exists():
        try:
            txt = cc2_raw.read_text(encoding="utf-8").strip()
            s = txt.find("{")
            e = txt.rfind("}")
            if s >= 0 and e > s:
                obj = json.loads(txt[s : e + 1])
                if isinstance(obj.get("edge_cases"), list):
                    assets.edge_cases = [x for x in obj["edge_cases"] if isinstance(x, dict)]
        except Exception:
            pass
    return assets


# ---------------------------------------------------------------------------
# Rust World Helpers & Exact State Diffing
# ---------------------------------------------------------------------------


def make_flat_world(seed: int, *, radius: int = 6, peaceful: bool = True, tod: int = 4000) -> Tuple[World, List[int]]:
    assert SEED_MIN <= seed <= SEED_MAX, f"Seed {seed} out of P3 band {SEED_MIN}..{SEED_MAX}"
    w = World(seed=seed)
    w.setup(cmd="peaceful", on=peaceful)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="time", t=tod)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="clear_inv")
    w.setup(cmd="hp", v=20)
    w.setup(cmd="food", v=20)
    w.setup(cmd="sat", v=5)
    w.setup(cmd="xp", level=0)
    w.setup(cmd="fire", seconds=0)
    p = list(w.state()["pos"])
    px, py, pz = int(p[0]), int(p[1]), int(p[2])
    w.setup(cmd="fill", **{"from": [px - radius, py - 2, pz - radius], "to": [px + radius, py - 2, pz + radius], "block": "dirt"})
    w.setup(cmd="fill", **{"from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": "grass_block"})
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 5, pz + radius], "block": "air"})
    return w, [px, py, pz]


def parse_res_line(lines: Sequence[str]) -> Dict[str, Any]:
    res_line = next((ln for ln in lines if ln.startswith("<res>")), "")
    m = _RES_RE.match(res_line.strip())
    if not m:
        return {"status": "invalid", "dur_s": 0, "cause": "invalid", "note": res_line, "raw": res_line}
    status, num_s, unit, cause, tail = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5) or ""
    mult = {"s": 1, "m": 60, "h": 3600}[unit]
    dur_s = int(num_s) * mult
    note = tail
    if "|" in tail:
        parts = [pt.strip() for pt in tail.split("|")]
        note = parts[-1]
    return {
        "status": status,
        "dur_s": dur_s,
        "cause": cause or "none",
        "note": note,
        "raw": res_line,
    }


def _inv_total(st: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k, v in (st.get("inv") or {}).items():
        if int(v) > 0:
            out[str(k)] = int(v)
    return out


def _stored_total(st: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for k, v in (st.get("stored") or {}).items():
        if int(v) > 0:
            out[str(k)] = int(v)
    return out


_FREE_SLOTS_RE = re.compile(r"\bfree\s+(\d+)/36\b")


def parse_free_slots(obs_text: str) -> int:
    m = _FREE_SLOTS_RE.search(obs_text or "")
    return int(m.group(1)) if m else 36


def compute_world_delta(
    s0: Dict[str, Any],
    s1: Dict[str, Any],
    res_info: Dict[str, Any],
    *,
    obs_before: str = "",
    obs_after: str = "",
    act_line: str = "",
) -> Dict[str, Any]:
    inv0, inv1 = _inv_total(s0), _inv_total(s1)
    st0, st1 = _stored_total(s0), _stored_total(s1)
    inv_delta: Dict[str, int] = {}
    for k in sorted(set(inv0) | set(inv1)):
        d = inv1.get(k, 0) - inv0.get(k, 0)
        if d != 0:
            inv_delta[k] = d
    stored_delta: Dict[str, int] = {}
    for k in sorted(set(st0) | set(st1)):
        d = st1.get(k, 0) - st0.get(k, 0)
        if d != 0:
            stored_delta[k] = d
    p0, p1 = s0["pos"], s1["pos"]
    pos_delta = [int(p1[0]) - int(p0[0]), int(p1[1]) - int(p0[1]), int(p1[2]) - int(p0[2])]
    hp_delta = int(round(float(s1["hp"]) - float(s0["hp"])))
    food_delta = int(round(float(s1["food"]) - float(s0["food"])))
    xp_delta = int(s1.get("xp", 0)) - int(s0.get("xp", 0))
    t_delta_s = int(round((int(s1.get("t", 0)) - int(s0.get("t", 0))) / 20.0))
    # In sim/src/actions.rs::v_sleep, spawn is set BEFORE hostile_dist()<8.0 check,
    # and also updated on successful sleep / set_spawn.
    spawn_changed = (
        (act_line.startswith("<act> sleep") and (res_info["status"] == "ok" or (res_info["cause"] == "danger" and "monster" in res_info["note"].lower())))
        or (act_line.startswith("<act> set_spawn") and res_info["status"] == "ok")
    )
    free_before = parse_free_slots(obs_before) if obs_before else 36
    free_after = parse_free_slots(obs_after) if obs_after else free_before
    world_tags: List[str] = []
    if spawn_changed:
        world_tags.append("spawn_set")
    if stored_delta:
        parts = [f"{k}:{v:+d}" for k, v in sorted(stored_delta.items())]
        world_tags.append("chest_" + ",".join(parts))
    if float(s0.get("fire", 0.0)) > 0.0 and float(s1.get("fire", 0.0)) <= 0.0:
        world_tags.append("fire_out")
    if res_info["status"] == "ok" and res_info.get("dur_s", 0) == 5 and t_delta_s >= 60:
        world_tags.append("skipped_to_day")
    if free_after != free_before:
        world_tags.append(f"free:{free_after - free_before:+d}")
    return {
        "status": res_info["status"],
        "cause": res_info["cause"],
        "dur_s": res_info["dur_s"],
        "note": res_info["note"],
        "inv_delta": inv_delta,
        "stored_delta": stored_delta,
        "pos_delta": pos_delta,
        "hp_delta": hp_delta,
        "food_delta": food_delta,
        "xp_delta": xp_delta,
        "time_delta_s": t_delta_s,
        "world_tags": world_tags,
        "spawn_changed": spawn_changed,
        "free_before": free_before,
        "free_after": free_after,
        "raw_res": res_info["raw"],
    }


def fmt_inv_delta(inv_delta: Dict[str, int]) -> str:
    if not inv_delta:
        return "none"
    # Positive first, then negative, alphabetical for canonical determinism
    pos = sorted((k, v) for k, v in inv_delta.items() if v > 0)
    neg = sorted((k, v) for k, v in inv_delta.items() if v < 0)
    return ",".join(f"{k}:{v:+d}" for k, v in pos + neg)


def fmt_world_tags(tags: Sequence[str]) -> str:
    return ";".join(tags) if tags else "none"


def format_t1_say(d: Dict[str, Any]) -> str:
    dx, dy, dz = d["pos_delta"]
    return (
        f"<say> status={d['status']} cause={d['cause']} dur={d['dur_s']}s "
        f"inv={fmt_inv_delta(d['inv_delta'])} pos={dx:+d},{dy:+d},{dz:+d} "
        f"hp={d['hp_delta']:+d} food={d['food_delta']:+d} xp={d['xp_delta']:+d} "
        f"time={d['time_delta_s']:+d}s world={fmt_world_tags(d['world_tags'])}"
    )


def format_t2_say(will_succeed: bool, status: str, missing: Sequence[str], cause: str) -> str:
    miss_str = ",".join(missing) if missing else "none"
    return (
        f"<say> will_succeed={'true' if will_succeed else 'false'} "
        f"status={status} missing={miss_str} cause={cause}"
    )


def format_t3_say(fault: str, fix_intent: str) -> str:
    return f"<say> fault={fault} fix={_clean_single_line(fix_intent)}"


def format_t4_say(verdict: str, constraint: str, failed_step: int, delta_check: str) -> str:
    return (
        f"<say> verdict={verdict} constraint={constraint} "
        f"failed_step={failed_step} delta_check={_clean_single_line(delta_check)}"
    )


# ---------------------------------------------------------------------------
# Serialization Helpers (exact `train_omega_v7.py` weighted_spans schema)
# ---------------------------------------------------------------------------


def build_weighted_record(
    *,
    rec_id: str,
    root_id: str,
    cluster_id: str,
    task_type: str,
    seed: int,
    player: str,
    lang: str,
    context_lines: List[str],
    model_lines: List[str],
    meta: Dict[str, Any],
    quality_score: float = 0.99,
) -> Dict[str, Any]:
    assert player in SAFE_TRAIN_PLAYERS and player.lower() not in _RESERVED_LOWER
    assert SEED_MIN <= seed <= SEED_MAX and not is_reserved_seed(seed)
    w_map = TASK_WEIGHTS[task_type]
    all_lines = list(context_lines) + list(model_lines)
    text_parts: List[str] = []
    weighted_spans: List[List[Any]] = []
    seg_chars: Dict[str, int] = {}
    pos = 0
    sup_chars = 0
    weight_sum_est = 0.0
    ctx_len = len(context_lines)
    for i, ln in enumerate(all_lines):
        chunk = ln + "\n"
        text_parts.append(chunk)
        end = pos + len(chunk)
        if i >= ctx_len:
            if ln.startswith("<think>"):
                seg, wt = "think", w_map["think"]
            elif ln.startswith("<say"):
                seg, wt = "say", w_map["say"]
            elif ln.startswith("<act>") or ln.startswith("<q>"):
                seg, wt = "act", w_map["act"]
            elif ln.startswith("<eot>"):
                seg, wt = "eot", w_map["eot"]
            else:
                seg, wt = "meta", 1.10
            weighted_spans.append([pos, end, wt])
            seg_chars[seg] = seg_chars.get(seg, 0) + len(chunk)
            sup_chars += len(chunk)
            weight_sum_est += estimate_tokens_fast(chunk) * wt
        pos = end
    full_text = "".join(text_parts)
    targets = weighted_spans_to_targets(weighted_spans)
    return {
        "id": rec_id,
        "root_id": root_id,
        "cluster_id": cluster_id,
        "source": SOURCE_TAG,
        "source_bucket": "world_model_rust",
        "stratum": f"v10_p3_{task_type.lower()}",
        "stage": STAGE_TAG,
        "is_dsl": True,
        "task_type": task_type,
        "seed": int(seed),
        "actors": [player],
        "lang": lang,
        "text": full_text,
        "weighted_spans": weighted_spans,
        "targets": targets,
        "masked_turn_indices": [],
        "corrective_turn_indices": [0] if task_type == TASK_T3 else [],
        "replay_line_indices": [],
        "replay_event_ids": [],
        "quality_score": round(quality_score, 4),
        "sample_weight": 1.0,
        "token_estimate": estimate_tokens_fast(full_text),
        "sup_token_estimate": estimate_tokens_fast("x" * sup_chars) if sup_chars else 0,
        "weight_sum_estimate": round(weight_sum_est, 3),
        "segment_char_counts": seg_chars,
        "rust_verified": True,
        "verifier_engine": VERIFIER_ENGINE,
        "dsl_valid": True,
        "world_model_meta": meta,
        "_model_turn": "\n".join(model_lines),
    }


def _len_diff_ratio(a: str, b: str) -> float:
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 0.0
    return round(abs(la - lb) / max(la, lb), 4)


def _balance_pair_say(chosen_lines: List[str], rejected_lines: List[str], max_ratio: float = 0.22) -> Tuple[List[str], List[str], float]:
    """Ensure length balance via concise neutral note fields (never whitespace padding)."""
    c_str = "\n".join(chosen_lines) + "\n"
    r_str = "\n".join(rejected_lines) + "\n"
    ratio = _len_diff_ratio(c_str, r_str)
    if ratio <= max_ratio:
        return chosen_lines, rejected_lines, ratio
    # Adjust the shorter `<think>` line with a neutral domain marker (no whitespace/garbage)
    c_out = list(chosen_lines)
    r_out = list(rejected_lines)
    neutral_tags = (
        "verif_obs_etat",
        "sim_step_check",
        "etat_courant_ok",
        "regle_mc_1_21_11",
    )
    idx = 0
    while _len_diff_ratio("\n".join(c_out) + "\n", "\n".join(r_out) + "\n") > max_ratio and idx < 4:
        tag = neutral_tags[idx]
        if len("\n".join(r_out)) < len("\n".join(c_out)):
            r_out[0] = f"{r_out[0]} ; {tag}"
        else:
            c_out[0] = f"{c_out[0]} ; {tag}"
        idx += 1
    ratio = _len_diff_ratio("\n".join(c_out) + "\n", "\n".join(r_out) + "\n")
    return c_out, r_out, ratio


def build_dpo_record(
    *,
    dpo_id: str,
    root_id: str,
    cluster_id: str,
    task_type: str,
    category: str,
    seed: int,
    player: str,
    lang: str,
    context_lines: List[str],
    chosen_lines: List[str],
    rejected_lines: List[str],
    proven_violation: str,
    margin: float = 1.0,
) -> Optional[Dict[str, Any]]:
    assert player in SAFE_TRAIN_PLAYERS and player.lower() not in _RESERVED_LOWER
    assert SEED_MIN <= seed <= SEED_MAX and not is_reserved_seed(seed)
    c_lines, r_lines, ratio = _balance_pair_say(chosen_lines, rejected_lines, max_ratio=0.22)
    c_txt = "\n".join(c_lines) + "\n"
    r_txt = "\n".join(r_lines) + "\n"
    if c_txt == r_txt:
        return None
    if ratio > 0.25:
        return None
    prompt = "\n".join(context_lines) + "\n"
    # Build weighted spans matching serialize_omega / dpo_verified_pairs format
    w_map = TASK_WEIGHTS[task_type]

    def _spans(base_len: int, lines: List[str]) -> List[List[Any]]:
        out: List[List[Any]] = []
        p = base_len
        for ln in lines:
            ch = ln + "\n"
            wt = w_map["think"] if ln.startswith("<think>") else (
                w_map["say"] if ln.startswith("<say") else (
                    w_map["act"] if ln.startswith("<act>") else w_map["eot"]
                )
            )
            out.append([p, p + len(ch), wt])
            p += len(ch)
        return out

    return {
        "id": dpo_id,
        "root_id": root_id,
        "cluster_id": cluster_id,
        "source": SOURCE_TAG + "_dpo",
        "category": category,
        "task_type": task_type,
        "verifier_engine": VERIFIER_ENGINE,
        "seed": int(seed),
        "actors": [player],
        "lang": lang,
        "prompt": prompt,
        "chosen": c_txt,
        "rejected": r_txt,
        "chosen_weighted_spans": _spans(len(prompt), c_lines),
        "rejected_weighted_spans": _spans(len(prompt), r_lines),
        "margin": round(margin, 3),
        "proven_violation": proven_violation,
        "triggered_violations": [proven_violation],
        "has_think": True,
        "len_diff_ratio": ratio,
        "rust_verified": True,
        "_chosen_turn": "\n".join(c_lines),
        "_rejected_turn": "\n".join(r_lines),
    }


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "fr"
    if r < 0.85:
        return "en"
    return "mix"


def _fmt_prompt(assets: WorkerAssets, task: str, lang: str, rng: random.Random, **kw: str) -> str:
    pool = assets.prompts.get(task, {}).get(lang) or assets.prompts[task]["fr"]
    tmpl = rng.choice(pool)
    out = tmpl
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    return _clean_single_line(out)


def _fmt_think(assets: WorkerAssets, task: str, rng: random.Random, **kw: str) -> str:
    pool = assets.think_templates.get(task) or _fallback_thinks()[task]
    tmpl = rng.choice(pool)
    out = tmpl
    for k, v in kw.items():
        out = out.replace("{" + k + "}", str(v))
    out = _clean_single_line(out)
    # Strip any unfilled placeholder braces safely
    out = re.sub(r"\{[A-Z_]+\}", "ok", out)
    # Keep concise & distinct
    if not out:
        out = f"check {kw.get('ACT', '')} -> {kw.get('STATUS', kw.get('VERDICT', 'ok'))}"
    return f"<think> {out}"


def _world_ctx(task: str, player: str, obs_text: str, user_prompt: str, extra_lines: Optional[List[str]] = None) -> List[str]:
    lines = [
        "<world>",
        f"mode world_model_v10 ; task {task} ; joueurs {player}",
        "</world>",
        "<obs>",
        *obs_text.rstrip("\n").splitlines(),
        "</obs>",
    ]
    if extra_lines:
        lines.extend(extra_lines)
    lines.append(f"<chat @{player}> {user_prompt}")
    return lines


def _extract_missing_prereqs(d: Dict[str, Any], act_str: str) -> List[str]:
    if d["status"] == "ok":
        return []
    note = (d.get("note") or "").lower()
    cause = d["cause"]
    if cause == "tool_too_weak":
        for tier in ("diamond_pickaxe", "iron_pickaxe", "stone_pickaxe", "wooden_pickaxe"):
            if tier in note:
                return [tier]
        return ["stronger_tool"]
    if cause == "missing_tool":
        for st in (
            "crafting_table", "furnace", "blast_furnace", "smoker", "stonecutter",
            "smithing_table", "enchanting_table", "anvil", "brewing_stand",
            "fishing_rod", "shears",
        ):
            if st in note:
                return [st]
        return ["required_tool"]
    if cause == "missing_items":
        if "ran out of fuel" in note:
            return ["more_fuel"]
        if "need fuel" in note:
            return ["fuel"]
        if "no food" in note:
            return ["food"]
        if "no blocks" in note:
            return ["building_blocks"]
        if "experience" in note:
            return ["xp_levels"]
        if "second copy" in note:
            return ["second_item_copy"]
        m = re.search(r"need(?:s)?\s+(.+)", note)
        if m:
            raw = m.group(1).strip().replace(", ", ",")
            toks = [t.strip().replace(" ", "_") for t in raw.split(",") if t.strip()]
            return toks[:3]
        return ["required_items"]
    if cause == "danger":
        if "monster" in note:
            return ["clear_hostiles_8m"]
        return ["safe_area"]
    if cause == "invalid":
        if "only sleep at night" in note:
            return ["night_time"]
        if "not hungry" in note:
            return ["food_below_20"]
        if "does not take" in note:
            return ["matching_station"]
        if "already enchanted" in note:
            return ["unenchanted_item"]
        return ["valid_state"]
    if cause == "no_target_known":
        if "not on fire" in note:
            return ["on_fire"]
        if "bed" in note:
            return ["bed"]
        if "villager" in note:
            return ["villager"]
        if "chest" in note:
            return ["chest_with_item"]
        if "fall" in note:
            return ["active_fall"]
        return ["target_nearby"]
    if cause == "unreachable":
        if "ceiling" in note:
            return ["clear_headroom"]
        return ["reachable_path"]
    if cause == "inventory_full":
        return ["free_inv_slot"]
    return [cause]


# ---------------------------------------------------------------------------
# Plausible-Wrong Physics Mutators for DPO Hard Negatives
# ---------------------------------------------------------------------------


def _mutate_t1_delta(d: Dict[str, Any], rng: random.Random) -> Tuple[str, str, str, str, str]:
    """Return `(wrong_say_line, violation_tag, w_status, w_cause, w_check)` with realistic physics mistake."""
    dx, dy, dz = d["pos_delta"]
    st = d["status"]
    cause = d["cause"]
    dur = d["dur_s"]
    inv = dict(d["inv_delta"])
    hp = d["hp_delta"]
    food = d["food_delta"]
    xp = d["xp_delta"]
    td = d["time_delta_s"]
    wtags = list(d["world_tags"])
    violation = "wrong_transition_delta"

    act_s = d.get("act", "")
    # Prioritize high-signal causal physics mistakes when applicable
    if d.get("spawn_changed") and st == "failed":
        wtags = [t for t in wtags if t != "spawn_set"]
        violation = "missed_spawn_mutation_side_effect"
    elif st == "partial":
        st = "ok"
        cause = "none"
        pos_keys = [k for k, v in inv.items() if v > 0]
        neg_keys = [k for k, v in inv.items() if v < 0]
        if pos_keys:
            inv[pos_keys[0]] = inv[pos_keys[0]] + 1
        if neg_keys and neg_keys[0].startswith(("raw_", "beef", "pork")):
            inv[neg_keys[0]] = inv[neg_keys[0]] - 1
        dur = dur + 10
        violation = "ignored_partial_fuel_shortfall"
    elif ("blast " in act_s or "smoke " in act_s or "smelt " in act_s) and st == "ok" and dur >= 5 and rng.random() < 0.7:
        if "blast " in act_s or "smoke " in act_s:
            dur = dur * 2
            td = td * 2
            violation = "confused_blast_smoke_vs_smelt_rate"
        else:
            dur = max(5, dur // 2)
            td = max(5, td // 2)
            violation = "confused_smelt_vs_blast_rate"
    elif "give " in act_s and st == "ok" and inv and rng.random() < 0.8:
        k = next(iter(inv))
        inv[k] = inv[k] - rng.randint(1, 3)
        violation = "give_clamp_shortfall_hallucination"
    elif "water_bucket" in inv and "bucket" in inv:
        del inv["bucket"]
        violation = "missed_bucket_return_conservation"
    else:
        mode = rng.choice(["status", "inv", "dur", "pos"])
        if mode == "pos" and dy > 0:
            dy = dy - 1
            violation = "wrong_pos_delta_y"
        elif mode == "pos" and dx != 0:
            dx = dx + (1 if dx > 0 else -1)
            violation = "wrong_pos_delta_x"
        elif mode == "dur" and dur >= 2:
            dur = max(0, dur + rng.choice([-1, 1, 5]))
            violation = "wrong_duration_estimate"
        elif mode == "inv" and inv:
            k = rng.choice(list(inv.keys()))
            if inv[k] > 0:
                inv[k] = max(0, inv[k] + rng.choice([1, -1]))
                if inv[k] == 0:
                    del inv[k]
            else:
                inv[k] = inv[k] + rng.choice([1, -1])
                if inv[k] == 0:
                    del inv[k]
            violation = "inv_delta_off_by_one"
        elif st == "ok":
            st = "failed"
            cause = rng.choice(["missing_items", "missing_tool", "tool_too_weak"])
            inv = {}
            dx, dy, dz = 0, 0, 0
            hp, food, xp, dur, td = 0, 0, 0, 0, 0
            wtags = []
            violation = "false_failure_prediction"
        else:
            st = "ok"
            cause = "none"
            dur = max(1, dur or rng.choice([1, 2, 10]))
            violation = "false_success_prediction"

    if st == d["status"] and cause == d["cause"] and dur == d["dur_s"] and inv == d["inv_delta"] and [dx, dy, dz] == d["pos_delta"] and hp == d["hp_delta"] and food == d["food_delta"] and xp == d["xp_delta"] and td == d["time_delta_s"] and wtags == d["world_tags"]:
        if d["status"] == "ok":
            dur = d["dur_s"] + 2
            violation = "wrong_duration_estimate"
        else:
            st = "ok"
            cause = "none"
            dur = max(1, dur or 5)
            violation = "false_success_prediction"

    w_say = (
        f"<say> status={st} cause={cause} dur={dur}s "
        f"inv={fmt_inv_delta(inv)} pos={dx:+d},{dy:+d},{dz:+d} "
        f"hp={hp:+d} food={food:+d} xp={xp:+d} "
        f"time={td:+d}s world={fmt_world_tags(wtags)}"
    )
    w_check = f"dur={dur}s;inv={fmt_inv_delta(inv)}"
    return w_say, violation, st, cause, w_check


def _mutate_t2_precond(
    will_succeed: bool,
    status: str,
    missing: List[str],
    cause: str,
    rng: random.Random,
) -> Tuple[str, str, str, str, str]:
    """Return `(wrong_say, violation_tag, w_status_bool, w_cause, w_check)` with clean realistic cause."""
    if will_succeed:
        fake_miss = rng.choice(["crafting_table", "furnace", "stone_pickaxe", "more_fuel", "oak_planks"])
        fake_cause = "missing_tool" if fake_miss in ("crafting_table", "furnace") else (
            "tool_too_weak" if "pickaxe" in fake_miss else "missing_items"
        )
        return (
            format_t2_say(False, "failed", [fake_miss], fake_cause),
            "false_missing_prerequisite",
            "false",
            fake_cause,
            f"missing={fake_miss}",
        )
    else:
        if rng.random() < 0.7:
            return (
                format_t2_say(True, "ok", [], "none"),
                "missed_precondition_failure",
                "true",
                "none",
                "missing=none",
            )
        alt_causes = [c for c in ("missing_tool", "tool_too_weak", "missing_items", "invalid", "danger") if c != cause]
        w_cause = rng.choice(alt_causes)
        w_miss_map = {
            "missing_tool": "crafting_table",
            "tool_too_weak": "iron_pickaxe",
            "missing_items": "coal",
            "invalid": "night_time",
            "danger": "clear_hostiles_8m",
        }
        w_miss = w_miss_map[w_cause]
        return (
            format_t2_say(False, "failed", [w_miss], w_cause),
            "wrong_missing_prerequisite",
            "false",
            w_cause,
            f"missing={w_miss}",
        )


# ---------------------------------------------------------------------------
# Rich Scenario Builders (100% Real Rust `sim/m2x.World` Execution)
# ---------------------------------------------------------------------------

WOOD_SPECIES = ("oak", "birch", "spruce")
FOOD_PAIRS = (
    ("beef", "cooked_beef"),
    ("porkchop", "cooked_porkchop"),
    ("chicken", "cooked_chicken"),
    ("mutton", "cooked_mutton"),
)
SMELT_ORES = (
    ("raw_iron", "iron_ingot"),
    ("raw_gold", "gold_ingot"),
    ("raw_copper", "copper_ingot"),
)
TOOL_GATES = (
    ("stone", "cobblestone", None, "wooden_pickaxe"),
    ("iron_ore", "raw_iron", "wooden_pickaxe", "stone_pickaxe"),
    ("coal_ore", "coal", None, "wooden_pickaxe"),
    ("diamond_ore", "diamond", "stone_pickaxe", "iron_pickaxe"),
    ("gold_ore", "raw_gold", "stone_pickaxe", "iron_pickaxe"),
    ("obsidian", "obsidian", "iron_pickaxe", "diamond_pickaxe"),
)
STONECUT_RECIPES = (
    ("stone", "stone_bricks", 1),
    ("stone", "stone_slab", 2),
    ("stone", "stone_stairs", 1),
    ("cobblestone", "cobblestone_slab", 2),
    ("cobblestone", "cobblestone_wall", 1),
)
SMITH_GEARS = ("pickaxe", "sword", "chestplate", "boots")
ANIMAL_SPECIES = ("cow", "sheep")
BUILD_COLORS = ("red_bed", "blue_bed", "white_bed")


@dataclass
class ScenarioResult:
    cluster_id: str
    mechanic: str
    seed: int
    player: str
    obs_text: str
    act_line: str
    delta: Dict[str, Any]
    missing_prereqs: List[str]
    repair_act: Optional[str] = None
    repair_intent: Optional[str] = None
    repair_res: Optional[Dict[str, Any]] = None
    wrong_repair_act: Optional[str] = None
    wrong_repair_violation: Optional[str] = None
    wrong_repair_intent: Optional[str] = None


def _run_and_measure(w: World, act_line: str) -> Tuple[str, Dict[str, Any]]:
    obs_text = w.obs()
    s0 = w.state()
    out = w.do(act_line)
    s1 = w.state()
    obs_after = w.obs()
    res_info = parse_res_line(out)
    d = compute_world_delta(s0, s1, res_info, obs_before=obs_text, obs_after=obs_after, act_line=act_line)
    d["act"] = act_line
    return obs_text, d


def _verify_repair(
    w_before: World,
    repair_act: str,
    rerun_orig: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    wc = w_before.clone()
    out = wc.do(repair_act)
    ri = parse_res_line(out)
    if ri["status"] != "ok":
        return None
    if rerun_orig is not None:
        out2 = wc.do(rerun_orig)
        ri2 = parse_res_line(out2)
        if ri2["status"] != "ok":
            return None
        ri["rerun_status"] = ri2["status"]
    return ri


def _verify_bad_repair(w_before: World, bad_act: str, orig_act: Optional[str] = None) -> bool:
    """Confirm candidate bad repair either fails directly or leaves orig_act failing."""
    wc = w_before.clone()
    out = wc.do(bad_act)
    ri = parse_res_line(out)
    if ri["status"] != "ok":
        return True
    if orig_act is not None:
        out2 = wc.do(orig_act)
        ri2 = parse_res_line(out2)
        return ri2["status"] != "ok"
    return False


def generate_t1_t2_t3_scenarios(rng: random.Random, seed: int, player: str) -> List[ScenarioResult]:
    """Generate a rich counterfactual twin bundle from a single seed across 18 mechanics."""
    results: List[ScenarioResult] = []
    mech_roll = rng.randrange(18)

    if mech_roll == 0:
        # 1. 3x3 craft WITHOUT vs WITH crafting_table (plus T3 place crafting_table!)
        wood = rng.choice(WOOD_SPECIES)
        target = rng.choice(("wooden_pickaxe", "wooden_axe", "crafting_table", "chest", "wooden_sword"))
        needs_table = target != "crafting_table"
        w, p = make_flat_world(seed)
        if target == "chest":
            w.setup(cmd="give", item=f"{wood}_planks", n=8)
        elif target == "crafting_table":
            w.setup(cmd="give", item=f"{wood}_planks", n=4)
        elif target == "wooden_sword":
            w.setup(cmd="give", item=f"{wood}_planks", n=2)
            w.setup(cmd="give", item="stick", n=1)
        elif target == "wooden_axe":
            w.setup(cmd="give", item=f"{wood}_planks", n=3)
            w.setup(cmd="give", item="stick", n=2)
        else:
            w.setup(cmd="give", item=f"{wood}_planks", n=3)
            w.setup(cmd="give", item="stick", n=2)
        if needs_table:
            w.setup(cmd="give", item="crafting_table", n=1)
        act = f"<act> craft {target} expect: have({target})>=1 in 5s"
        snap_fail = w.clone()
        obs, d = _run_and_measure(w, act)
        rep = None
        rep_int = None
        rep_ri = None
        bad_rep = None
        bad_int = None
        if d["status"] == "failed" and needs_table:
            cand = "<act> place crafting_table expect: ok in 5s"
            rep_ri = _verify_repair(snap_fail, cand, rerun_orig=act)
            if rep_ri:
                rep, rep_int = cand, "place_crafting_table_then_craft"
                bad_cand = f"<act> craft stick n=4 expect: have(stick)>=4 in 5s"
                if _verify_bad_repair(snap_fail, bad_cand, orig_act=act):
                    bad_rep, bad_int = bad_cand, "craft_sticks_instead_of_table"
        results.append(ScenarioResult(
            f"craft_table_{seed}", "craft_3x3_table", seed, player, obs, act, d,
            _extract_missing_prereqs(d, act), rep, rep_int, rep_ri,
            bad_rep, "repair_does_not_resolve_missing_tool", bad_int,
        ))
        # Twin WITH table placed
        if needs_table:
            wt = snap_fail.clone()
            wt.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="crafting_table")
            obst, dt = _run_and_measure(wt, act)
            results.append(ScenarioResult(
                f"craft_table_{seed}", "craft_3x3_table", seed, player, obst, act, dt, [],
            ))

    elif mech_roll == 1:
        # 2. Mixed planks (species-neutral OK) vs mismatched species planks (oak_door with birch_planks FAIL)
        w1_sp, w2_sp = rng.sample(WOOD_SPECIES, 2)
        w, p = make_flat_world(seed)
        w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="crafting_table")
        a_n = rng.randint(3, 5)
        w.setup(cmd="give", item=f"{w1_sp}_planks", n=a_n)
        w.setup(cmd="give", item=f"{w2_sp}_planks", n=8 - a_n)
        act_ok = "<act> craft chest expect: have(chest)>=1 in 5s"
        obs1, d1 = _run_and_measure(w, act_ok)
        results.append(ScenarioResult(f"planks_sp_{seed}", "craft_mixed_planks", seed, player, obs1, act_ok, d1, []))

        w2, p2 = make_flat_world(seed)
        w2.setup(cmd="setblock", pos=[p2[0] + 2, p2[1], p2[2]], block="crafting_table")
        w2.setup(cmd="give", item=f"{w2_sp}_planks", n=6)
        act_fail = f"<act> craft {w1_sp}_door expect: have({w1_sp}_door)>=1 in 5s"
        snap_f = w2.clone()
        obs2, d2 = _run_and_measure(w2, act_fail)
        rep, rep_int, rep_ri, bad_rep, bad_int = None, None, None, None, None
        cand = f"<act> craft {w2_sp}_door expect: have({w2_sp}_door)>=1 in 5s"
        rep_ri = _verify_repair(snap_f, cand)
        if rep_ri:
            rep, rep_int = cand, f"craft_matching_{w2_sp}_door"
            bad_cand = "<act> craft chest expect: have(chest)>=1 in 5s"
            if _verify_bad_repair(snap_f, bad_cand, orig_act=act_fail):
                bad_rep, bad_int = bad_cand, "craft_wrong_item_chest"
        results.append(ScenarioResult(
            f"planks_sp_{seed}", "craft_species_mismatch", seed, player, obs2, act_fail, d2,
            _extract_missing_prereqs(d2, act_fail), rep, rep_int, rep_ri,
            bad_rep, "repair_wrong_species_or_item", bad_int,
        ))

    elif mech_roll == 2:
        # 3. Sub-recipe NOT auto-crafted (have logs, try craft stick or wooden_pickaxe)
        wood = rng.choice(WOOD_SPECIES)
        w, p = make_flat_world(seed)
        w.setup(cmd="give", item=f"{wood}_log", n=rng.randint(2, 5))
        act = "<act> craft stick n=4 expect: have(stick)>=4 in 5s"
        snap_f = w.clone()
        obs, d = _run_and_measure(w, act)
        rep = f"<act> craft {wood}_planks n=4 expect: have({wood}_planks)>=+4 in 5s"
        rep_ri = _verify_repair(snap_f, rep, rerun_orig=act)
        bad_cand = "<act> craft crafting_table expect: have(crafting_table)>=1 in 5s"
        bad_ok = _verify_bad_repair(snap_f, bad_cand, orig_act=act)
        results.append(ScenarioResult(
            f"subrecipe_{seed}", "craft_no_subrecipe", seed, player, obs, act, d,
            _extract_missing_prereqs(d, act),
            rep if rep_ri else None, "craft_planks_first_then_sticks" if rep_ri else None, rep_ri,
            bad_cand if bad_ok else None, "repair_fails_subrecipe_prereq", "craft_table_without_planks" if bad_ok else None,
        ))
        # Twin WITH planks already crafted
        wt = snap_f.clone()
        wt.setup(cmd="give", item=f"{wood}_planks", n=2)
        obst, dt = _run_and_measure(wt, act)
        results.append(ScenarioResult(f"subrecipe_{seed}", "craft_no_subrecipe", seed, player, obst, act, dt, []))

    elif mech_roll == 3:
        # 4. Tool tier gate (iron_ore/diamond_ore/gold_ore/obsidian/stone)
        block, drop, weak_tool, strong_tool = rng.choice(TOOL_GATES)
        w, p = make_flat_world(seed)
        w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block=block)
        w.setup(cmd="setblock", pos=[p[0] + 2, p[1] + 1, p[2]], block=block)
        if weak_tool:
            w.setup(cmd="give", item=weak_tool, n=1)
        # Give materials for T3 crafting repair when feasible
        w.setup(cmd="setblock", pos=[p[0] - 2, p[1], p[2]], block="crafting_table")
        mat_map = {
            "wooden_pickaxe": ("oak_planks", 3),
            "stone_pickaxe": ("cobblestone", 3),
            "iron_pickaxe": ("iron_ingot", 3),
            "diamond_pickaxe": ("diamond", 3),
        }
        mat, mn = mat_map[strong_tool]
        w.setup(cmd="give", item=mat, n=mn)
        w.setup(cmd="give", item="stick", n=2)
        act = f"<act> mine {block} n=1 expect: have({drop})>=1 in 30s"
        snap_f = w.clone()
        obs, d = _run_and_measure(w, act)
        rep = f"<act> craft {strong_tool} expect: have({strong_tool})>=1 in 5s"
        rep_ri = _verify_repair(snap_f, rep, rerun_orig=act) if d["status"] != "ok" else None
        bad_cand = f"<act> craft {weak_tool or 'wooden_shovel'} expect: have({weak_tool or 'wooden_shovel'})>=1 in 5s"
        if not weak_tool:
            bad_cand = "<act> craft stick n=4 expect: have(stick)>=4 in 5s"
        bad_ok = _verify_bad_repair(snap_f, bad_cand, orig_act=act) if d["status"] != "ok" else False
        results.append(ScenarioResult(
            f"tool_tier_{seed}", f"tool_tier_{block}", seed, player, obs, act, d,
            _extract_missing_prereqs(d, act),
            rep if rep_ri else None, f"craft_{strong_tool}_upgrade" if rep_ri else None, rep_ri,
            bad_cand if bad_ok else None, "repair_tool_still_too_weak", "insufficient_tool_tier" if bad_ok else None,
        ))
        # Twin WITH strong_tool already held
        wt, pt = make_flat_world(seed)
        wt.setup(cmd="setblock", pos=[pt[0] + 2, pt[1], pt[2]], block=block)
        wt.setup(cmd="give", item=strong_tool, n=1)
        obst, dt = _run_and_measure(wt, act)
        results.append(ScenarioResult(f"tool_tier_{seed}", f"tool_tier_{block}", seed, player, obst, act, dt, []))

    elif mech_roll == 4:
        # 5. Smelting partial fuel shortfall (oak_planks=1.5 items -> 2 planks smelt 3, NOT 4!)
        raw, ingot = rng.choice(SMELT_ORES)
        n_ore = rng.choice((4, 5, 6))
        n_planks = 2 if n_ore in (4, 5) else 3  # 2*1.5=3 < 4/5 ; 3*1.5=4.5 -> 5 < 6
        w, p = make_flat_world(seed)
        w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="furnace")
        w.setup(cmd="give", item=raw, n=n_ore)
        w.setup(cmd="give", item="oak_planks", n=n_planks)
        act = f"<act> smelt {raw} n={n_ore} expect: have({ingot})>={n_ore} in 90s"
        obs, d = _run_and_measure(w, act)
        results.append(ScenarioResult(
            f"smelt_part_{seed}", "smelt_partial_fuel", seed, player, obs, act, d,
            _extract_missing_prereqs(d, act),
        ))
        # Twin WITH coal=1 (enough for 8 items!)
        wt, pt = make_flat_world(seed)
        wt.setup(cmd="setblock", pos=[pt[0] + 2, pt[1], pt[2]], block="furnace")
        wt.setup(cmd="give", item=raw, n=n_ore)
        wt.setup(cmd="give", item="coal", n=1)
        obst, dt = _run_and_measure(wt, act)
        results.append(ScenarioResult(f"smelt_part_{seed}", "smelt_partial_fuel", seed, player, obst, act, dt, []))

    elif mech_roll == 5:
        # 6. Smelt missing furnace vs placed furnace (T3 place furnace)
        raw, ingot = rng.choice(SMELT_ORES)
        n_ore = rng.randint(1, 3)
        w, p = make_flat_world(seed)
        w.setup(cmd="give", item=raw, n=n_ore)
        w.setup(cmd="give", item="coal", n=1)
        w.setup(cmd="give", item="furnace", n=1)
        act = f"<act> smelt {raw} n={n_ore} expect: have({ingot})>={n_ore} in 45s"
        snap_f = w.clone()
        obs, d = _run_and_measure(w, act)
        rep = "<act> place furnace expect: ok in 5s"
        rep_ri = _verify_repair(snap_f, rep, rerun_orig=act)
        bad_cand = "<act> place crafting_table expect: ok in 5s"
        bad_ok = _verify_bad_repair(snap_f, bad_cand, orig_act=act)
        results.append(ScenarioResult(
            f"smelt_stn_{seed}", "smelt_missing_furnace", seed, player, obs, act, d,
            _extract_missing_prereqs(d, act),
            rep if rep_ri else None, "place_furnace_then_smelt" if rep_ri else None, rep_ri,
            bad_cand if bad_ok else None, "wrong_station_placed", "place_table_not_furnace" if bad_ok else None,
        ))
        # Twin WITH blast_furnace (5s/item instead of 10s/item!)
        wt, pt = make_flat_world(seed)
        wt.setup(cmd="setblock", pos=[pt[0] + 2, pt[1], pt[2]], block="blast_furnace")
        wt.setup(cmd="give", item=raw, n=n_ore)
        wt.setup(cmd="give", item="coal", n=1)
        act_b = f"<act> blast {raw} n={n_ore} expect: have({ingot})>={n_ore} in 45s"
        obst, dt = _run_and_measure(wt, act_b)
        results.append(ScenarioResult(f"smelt_stn_{seed}", "blast_fast_ore", seed, player, obst, act_b, dt, []))

    elif mech_roll == 6:
        # 7. Blast food rejection vs Smoke food OK (and vice-versa!)
        raw_f, cooked_f = rng.choice(FOOD_PAIRS)
        n_f = rng.randint(1, 3)
        w, p = make_flat_world(seed)
        w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="blast_furnace")
        w.setup(cmd="setblock", pos=[p[0] - 2, p[1], p[2]], block="smoker")
        w.setup(cmd="give", item=raw_f, n=n_f)
        w.setup(cmd="give", item="coal", n=1)
        act_bad = f"<act> blast {raw_f} n={n_f} expect: have({cooked_f})>={n_f} in 30s"
        snap_f = w.clone()
        obs, d = _run_and_measure(w, act_bad)
        rep = f"<act> smoke {raw_f} n={n_f} expect: have({cooked_f})>={n_f} in 30s"
        rep_ri = _verify_repair(snap_f, rep)
        bad_cand = "<act> eat expect: ok in 5s"
        bad_ok = _verify_bad_repair(snap_f, bad_cand, orig_act=act_bad)
        results.append(ScenarioResult(
            f"blast_food_{seed}", "blast_rejects_food", seed, player, obs, act_bad, d,
            _extract_missing_prereqs(d, act_bad),
            rep if rep_ri else None, "switch_blast_to_smoke_for_food" if rep_ri else None, rep_ri,
            bad_cand if bad_ok else None, "repair_does_not_cook_food", "eat_instead_of_smoke" if bad_ok else None,
        ))
        # Twin: smoke raw_iron fails -> switch to blast!
        raw_o, ing_o = rng.choice(SMELT_ORES)
        w2, p2 = make_flat_world(seed)
        w2.setup(cmd="setblock", pos=[p2[0] + 2, p2[1], p2[2]], block="smoker")
        w2.setup(cmd="setblock", pos=[p2[0] - 2, p2[1], p2[2]], block="blast_furnace")
        w2.setup(cmd="give", item=raw_o, n=n_f)
        w2.setup(cmd="give", item="coal", n=1)
        act_bad2 = f"<act> smoke {raw_o} n={n_f} expect: have({ing_o})>={n_f} in 30s"
        snap2 = w2.clone()
        obs2, d2 = _run_and_measure(w2, act_bad2)
        rep2 = f"<act> blast {raw_o} n={n_f} expect: have({ing_o})>={n_f} in 30s"
        rep2_ri = _verify_repair(snap2, rep2)
        results.append(ScenarioResult(
            f"blast_food_{seed}", "smoke_rejects_ore", seed, player, obs2, act_bad2, d2,
            _extract_missing_prereqs(d2, act_bad2),
            rep2 if rep2_ri else None, "switch_smoke_to_blast_for_ore" if rep2_ri else None, rep2_ri,
        ))

    elif mech_roll == 7:
        # 8. Sleep traps: daytime invalid vs night+hostile danger (spawn_set side effect!) + T3 fight
        bed = rng.choice(BUILD_COLORS)
        # Daytime invalid
        w1, p1 = make_flat_world(seed, tod=4000)
        w1.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block=bed)
        act_sl = "<act> sleep expect: day in 20s"
        obs1, d1 = _run_and_measure(w1, act_sl)
        results.append(ScenarioResult(
            f"sleep_{seed}", "sleep_day_invalid", seed, player, obs1, act_sl, d1,
            _extract_missing_prereqs(d1, act_sl),
        ))
        # Night + hostile within 8m -> fails danger AND sets spawn!
        w2, p2 = make_flat_world(seed, peaceful=False, tod=15000)
        w2.setup(cmd="setblock", pos=[p2[0] + 2, p2[1], p2[2]], block=bed)
        w2.setup(cmd="spawn", mob="zombie", pos=[p2[0] + 4, p2[1], p2[2]], aggro=True)
        w2.setup(cmd="give", item="iron_sword", n=1)
        snap2 = w2.clone()
        obs2, d2 = _run_and_measure(w2, act_sl)
        rep2 = "<act> fight zombie expect: near(zombie)==0 in 30s"
        rep2_ri = _verify_repair(snap2, rep2, rerun_orig=act_sl)
        bad_cand = "<act> set_spawn expect: ok in 10s"
        bad_ok = _verify_bad_repair(snap2, bad_cand, orig_act=act_sl)
        results.append(ScenarioResult(
            f"sleep_{seed}", "sleep_hostile_spawn_trap", seed, player, obs2, act_sl, d2,
            _extract_missing_prereqs(d2, act_sl),
            rep2 if rep2_ri else None, "clear_nearby_zombie_then_sleep" if rep2_ri else None, rep2_ri,
            bad_cand if bad_ok else None, "repair_leaves_hostile_near_bed", "set_spawn_ignores_zombie" if bad_ok else None,
        ))

    elif mech_roll == 8:
        # 9. Eat when full (invalid) vs hungry (ok, +food) vs no food (missing_items, chest has bread!)
        w1, p1 = make_flat_world(seed)
        w1.setup(cmd="give", item="bread", n=2)
        act_e = "<act> eat expect: ok in 5s"
        obs1, d1 = _run_and_measure(w1, act_e)
        results.append(ScenarioResult(
            f"eat_{seed}", "eat_when_full", seed, player, obs1, act_e, d1,
            _extract_missing_prereqs(d1, act_e),
        ))
        # Hungry + chest refill repair
        w2, p2 = make_flat_world(seed)
        w2.setup(cmd="food", v=rng.randint(8, 14))
        w2.setup(cmd="chest", pos=[p2[0] + 2, p2[1], p2[2]], items=[["bread", 4]])
        w2.obs()  # make chest known
        snap2 = w2.clone()
        obs2, d2 = _run_and_measure(w2, act_e)
        rep2 = "<act> take bread n=2 expect: have(bread)>=2 in 10s"
        rep2_ri = _verify_repair(snap2, rep2, rerun_orig=act_e)
        results.append(ScenarioResult(
            f"eat_{seed}", "eat_missing_food", seed, player, obs2, act_e, d2,
            _extract_missing_prereqs(d2, act_e),
            rep2 if rep2_ri else None, "take_bread_from_chest_then_eat" if rep2_ri else None, rep2_ri,
        ))
        # Hungry + bread in inv -> OK
        w3, p3 = make_flat_world(seed)
        w3.setup(cmd="food", v=rng.randint(8, 14))
        food_item = rng.choice(("bread", "cooked_beef", "apple"))
        w3.setup(cmd="give", item=food_item, n=2)
        obs3, d3 = _run_and_measure(w3, act_e)
        results.append(ScenarioResult(f"eat_{seed}", "eat_hungry_ok", seed, player, obs3, act_e, d3, []))

    elif mech_roll == 9:
        # 10. Stonecutter missing station vs ok
        inp, out_it, mult = rng.choice(STONECUT_RECIPES)
        cnt = rng.choice((2, 3, 4))
        w1, p1 = make_flat_world(seed)
        w1.setup(cmd="give", item=inp, n=cnt)
        w1.setup(cmd="give", item="stonecutter", n=1)
        act = f"<act> stonecut {inp} {out_it} n={cnt} expect: have({out_it})>={cnt * mult} in 10s"
        snap1 = w1.clone()
        obs1, d1 = _run_and_measure(w1, act)
        rep = "<act> place stonecutter expect: ok in 5s"
        rep_ri = _verify_repair(snap1, rep, rerun_orig=act)
        results.append(ScenarioResult(
            f"stonecut_{seed}", "stonecut_station", seed, player, obs1, act, d1,
            _extract_missing_prereqs(d1, act),
            rep if rep_ri else None, "place_stonecutter_then_cut" if rep_ri else None, rep_ri,
        ))
        wt = snap1.clone()
        wt.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block="stonecutter")
        obst, dt = _run_and_measure(wt, act)
        results.append(ScenarioResult(f"stonecut_{seed}", "stonecut_station", seed, player, obst, act, dt, []))

    elif mech_roll == 10:
        # 11. Smithing netherite (missing smithing_table vs ok, 3->1 conservation!)
        gear = rng.choice(SMITH_GEARS)
        base = f"diamond_{gear}"
        out_g = f"netherite_{gear}"
        w1, p1 = make_flat_world(seed)
        w1.setup(cmd="give", item=base, n=1)
        w1.setup(cmd="give", item="netherite_ingot", n=1)
        w1.setup(cmd="give", item="netherite_upgrade_smithing_template", n=1)
        w1.setup(cmd="give", item="smithing_table", n=1)
        act = f"<act> smith {base} netherite_ingot expect: have({out_g})>=1 in 10s"
        snap1 = w1.clone()
        obs1, d1 = _run_and_measure(w1, act)
        rep = "<act> place smithing_table expect: ok in 5s"
        rep_ri = _verify_repair(snap1, rep, rerun_orig=act)
        results.append(ScenarioResult(
            f"smith_{seed}", "smith_netherite", seed, player, obs1, act, d1,
            _extract_missing_prereqs(d1, act),
            rep if rep_ri else None, "place_smithing_table_then_smith" if rep_ri else None, rep_ri,
        ))
        wt = snap1.clone()
        wt.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block="smithing_table")
        obst, dt = _run_and_measure(wt, act)
        results.append(ScenarioResult(f"smith_{seed}", "smith_netherite", seed, player, obst, act, dt, []))

    elif mech_roll == 11:
        # 12. Enchant XP shortfall vs OK (lapis + XP consumed!)
        w1, p1 = make_flat_world(seed)
        w1.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block="enchanting_table")
        w1.setup(cmd="give", item="iron_pickaxe", n=1)
        w1.setup(cmd="give", item="lapis_lazuli", n=3)
        w1.setup(cmd="xp", level=0)
        act = "<act> enchant iron_pickaxe level=1 expect: ok in 10s"
        obs1, d1 = _run_and_measure(w1, act)
        results.append(ScenarioResult(
            f"enchant_{seed}", "enchant_xp_gate", seed, player, obs1, act, d1,
            _extract_missing_prereqs(d1, act),
        ))
        wt, pt = make_flat_world(seed)
        wt.setup(cmd="setblock", pos=[pt[0] + 2, pt[1], pt[2]], block="enchanting_table")
        wt.setup(cmd="give", item="iron_pickaxe", n=1)
        wt.setup(cmd="give", item="lapis_lazuli", n=3)
        wt.setup(cmd="xp", level=rng.choice((15, 25, 30)))
        obst, dt = _run_and_measure(wt, act)
        results.append(ScenarioResult(f"enchant_{seed}", "enchant_xp_gate", seed, player, obst, act, dt, []))

    elif mech_roll == 12:
        # 13. Pillar_up / Bridge (ceiling blocked, no blocks w/ chest refill, OK!)
        h = rng.choice((2, 3))
        if rng.random() < 0.5:
            w1, p1 = make_flat_world(seed)
            w1.setup(cmd="give", item="cobblestone", n=5)
            w1.setup(cmd="setblock", pos=[p1[0], p1[1] + 2, p1[2]], block="stone")
            act = f"<act> pillar_up {h} expect: y>=+{h} in 10s"
            obs1, d1 = _run_and_measure(w1, act)
            results.append(ScenarioResult(
                f"pillar_{seed}", "pillar_ceiling_blocked", seed, player, obs1, act, d1,
                _extract_missing_prereqs(d1, act),
            ))
            wt, pt = make_flat_world(seed)
            wt.setup(cmd="give", item="cobblestone", n=h + 2)
            obst, dt = _run_and_measure(wt, act)
            results.append(ScenarioResult(f"pillar_{seed}", "pillar_ok", seed, player, obst, act, dt, []))
        else:
            d_name = rng.choice(("east", "west", "south", "north"))
            w1, p1 = make_flat_world(seed)
            if d_name == "east":
                w1.setup(cmd="fill", **{"from": [p1[0] + 1, p1[1] - 1, p1[2]], "to": [p1[0] + 4, p1[1] - 1, p1[2]], "block": "air"})
            elif d_name == "west":
                w1.setup(cmd="fill", **{"from": [p1[0] - 4, p1[1] - 1, p1[2]], "to": [p1[0] - 1, p1[1] - 1, p1[2]], "block": "air"})
            elif d_name == "south":
                w1.setup(cmd="fill", **{"from": [p1[0], p1[1] - 1, p1[2] + 1], "to": [p1[0], p1[1] - 1, p1[2] + 4], "block": "air"})
            else:
                w1.setup(cmd="fill", **{"from": [p1[0], p1[1] - 1, p1[2] - 4], "to": [p1[0], p1[1] - 1, p1[2] - 1], "block": "air"})
            w1.setup(cmd="chest", pos=[p1[0], p1[1], p1[2] + (2 if d_name != "south" else -2)], items=[["cobblestone", 10]])
            w1.obs()
            act = f"<act> bridge {d_name} {h} expect: ok in 10s"
            snap1 = w1.clone()
            obs1, d1 = _run_and_measure(w1, act)
            rep = "<act> take cobblestone n=6 expect: have(cobblestone)>=6 in 10s"
            rep_ri = _verify_repair(snap1, rep, rerun_orig=act)
            results.append(ScenarioResult(
                f"bridge_{seed}", "bridge_missing_blocks", seed, player, obs1, act, d1,
                _extract_missing_prereqs(d1, act),
                rep if rep_ri else None, "take_blocks_then_bridge" if rep_ri else None, rep_ri,
            ))
            wt = snap1.clone()
            wt.setup(cmd="give", item="cobblestone", n=h + 2)
            obst, dt = _run_and_measure(wt, act)
            results.append(ScenarioResult(f"bridge_{seed}", "bridge_ok", seed, player, obst, act, dt, []))

    elif mech_roll == 13:
        # 14. Extinguish (on fire -> water_bucket becomes bucket!) vs not on fire
        w1, p1 = make_flat_world(seed)
        w1.setup(cmd="give", item="water_bucket", n=1)
        w1.setup(cmd="fire", seconds=6)
        act = "<act> extinguish expect: ok in 10s"
        obs1, d1 = _run_and_measure(w1, act)
        results.append(ScenarioResult(f"ext_{seed}", "extinguish_fire", seed, player, obs1, act, d1, []))

        w2, p2 = make_flat_world(seed)
        w2.setup(cmd="give", item="water_bucket", n=1)
        obs2, d2 = _run_and_measure(w2, act)
        results.append(ScenarioResult(
            f"ext_{seed}", "extinguish_not_on_fire", seed, player, obs2, act, d2,
            _extract_missing_prereqs(d2, act),
        ))

    elif mech_roll == 14:
        # 15. Give clamp shortfall (have 2, ask give 5 -> transfers only 2!) & milk/shear craft repair
        if rng.random() < 0.5:
            other = rng.choice([x for x in SAFE_TRAIN_PLAYERS if x != player])
            item = rng.choice(("iron_ingot", "cobblestone", "oak_planks", "coal"))
            have = rng.randint(1, 3)
            ask = have + rng.randint(2, 4)
            w1, p1 = make_flat_world(seed)
            w1.setup(cmd="spawn", mob="player", name=other, pos=[p1[0] + 2, p1[1], p1[2]])
            w1.setup(cmd="give", item=item, n=have)
            w1.obs()
            act = f"<act> give #player.{other} {item} n={ask} expect: ok in 10s"
            obs1, d1 = _run_and_measure(w1, act)
            results.append(ScenarioResult(f"give_{seed}", "give_clamp_shortfall", seed, player, obs1, act, d1, []))
        else:
            sp = rng.choice(ANIMAL_SPECIES)
            w1, p1 = make_flat_world(seed)
            w1.setup(cmd="spawn", mob=sp, pos=[p1[0] + 2, p1[1], p1[2]])
            w1.setup(cmd="setblock", pos=[p1[0] - 2, p1[1], p1[2]], block="crafting_table")
            w1.setup(cmd="give", item="iron_ingot", n=3 if sp == "cow" else 2)
            w1.obs()
            act = "<act> milk #cow expect: have(milk_bucket)>=1 in 10s" if sp == "cow" else "<act> shear #sheep expect: have(white_wool)>=1 in 10s"
            rep = "<act> craft bucket expect: have(bucket)>=1 in 5s" if sp == "cow" else "<act> craft shears expect: have(shears)>=1 in 5s"
            snap1 = w1.clone()
            obs1, d1 = _run_and_measure(w1, act)
            rep_ri = _verify_repair(snap1, rep, rerun_orig=act)
            results.append(ScenarioResult(
                f"animal_{seed}", f"{sp}_missing_tool", seed, player, obs1, act, d1,
                _extract_missing_prereqs(d1, act),
                rep if rep_ri else None, "craft_bucket_then_milk" if sp == "cow" else "craft_shears_then_shear", rep_ri,
            ))

    elif mech_roll == 16:
        # 17. EC02 exact crafting_table reach boundary: 24m (OK) vs 25m (missing_tool!)
        act = "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 20s"
        for dist in (24, 25):
            w, p = make_flat_world(seed, radius=4)
            w.setup(cmd="fill", **{"from": [p[0] - 2, p[1] - 1, p[2] - 2], "to": [p[0] + dist + 2, p[1] - 1, p[2] + 2], "block": "grass_block"})
            w.setup(cmd="fill", **{"from": [p[0] - 2, p[1], p[2] - 2], "to": [p[0] + dist + 2, p[1] + 3, p[2] + 2], "block": "air"})
            w.setup(cmd="setblock", pos=[p[0] + dist, p[1], p[2]], block="crafting_table")
            w.setup(cmd="give", item="oak_planks", n=3)
            w.setup(cmd="give", item="stick", n=2)
            obs, d = _run_and_measure(w, act)
            results.append(ScenarioResult(
                f"tbl_dist_{seed}", f"table_reach_{dist}m", seed, player, obs, act, d,
                _extract_missing_prereqs(d, act),
            ))

    elif mech_roll == 17:
        # 18. EC13/EC14 sleep precedence & hostile radius: day+zombie(4m)->invalid, night+zombie(9m)->ok w/ hp!
        act_sl = "<act> sleep expect: day in 20s"
        w1, p1 = make_flat_world(seed, peaceful=False, tod=4000)
        w1.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block="red_bed")
        w1.setup(cmd="spawn", mob="zombie", pos=[p1[0] + 4, p1[1], p1[2]], aggro=True)
        obs1, d1 = _run_and_measure(w1, act_sl)
        results.append(ScenarioResult(
            f"sleep_prec_{seed}", "sleep_day_beats_danger", seed, player, obs1, act_sl, d1,
            _extract_missing_prereqs(d1, act_sl),
        ))
        w2, p2 = make_flat_world(seed, peaceful=False, tod=15000, radius=12)
        w2.setup(cmd="setblock", pos=[p2[0] + 2, p2[1], p2[2]], block="red_bed")
        w2.setup(cmd="spawn", mob="zombie", pos=[p2[0] + 11, p2[1], p2[2]], aggro=True)
        obs2, d2 = _run_and_measure(w2, act_sl)
        results.append(ScenarioResult(
            f"sleep_prec_{seed}", "sleep_hostile_9m_ok", seed, player, obs2, act_sl, d2,
            _extract_missing_prereqs(d2, act_sl),
        ))

    else:
        # 16. Chest take/store conservation OR fight zombie hp delta OR fish missing rod
        sub = rng.randrange(3)
        if sub == 0:
            item = rng.choice(("cobblestone", "iron_ingot", "oak_planks", "coal"))
            c_have = rng.randint(4, 12)
            want = min(c_have, rng.randint(2, 8))
            w1, p1 = make_flat_world(seed)
            w1.setup(cmd="chest", pos=[p1[0] + 2, p1[1], p1[2]], items=[[item, c_have]])
            w1.obs()
            act = f"<act> take {item} n={want} expect: have({item})>={want} in 10s"
            obs1, d1 = _run_and_measure(w1, act)
            results.append(ScenarioResult(f"chest_{seed}", "chest_take_conservation", seed, player, obs1, act, d1, []))
        elif sub == 1:
            w1, p1 = make_flat_world(seed, peaceful=False, tod=15000)
            w1.setup(cmd="spawn", mob="zombie", pos=[p1[0] + 3, p1[1], p1[2]], aggro=True)
            w1.setup(cmd="give", item=rng.choice(("iron_sword", "stone_sword")), n=1)
            w1.obs()
            act = "<act> fight zombie expect: near(zombie)==0 in 30s"
            obs1, d1 = _run_and_measure(w1, act)
            results.append(ScenarioResult(f"fight_{seed}", "combat_hp_delta", seed, player, obs1, act, d1, []))
        else:
            w1, p1 = make_flat_world(seed)
            w1.setup(cmd="fill", **{"from": [p1[0] + 2, p1[1] - 1, p1[2] - 1], "to": [p1[0] + 4, p1[1] - 1, p1[2] + 1], "block": "water"})
            w1.setup(cmd="setblock", pos=[p1[0] - 2, p1[1], p1[2]], block="crafting_table")
            w1.setup(cmd="give", item="stick", n=3)
            w1.setup(cmd="give", item="string", n=2)
            act = "<act> fish n=1 expect: ok in 20s"
            snap1 = w1.clone()
            obs1, d1 = _run_and_measure(w1, act)
            rep = "<act> craft fishing_rod expect: have(fishing_rod)>=1 in 5s"
            rep_ri = _verify_repair(snap1, rep, rerun_orig=act)
            results.append(ScenarioResult(
                f"fish_{seed}", "fish_missing_rod", seed, player, obs1, act, d1,
                _extract_missing_prereqs(d1, act),
                rep if rep_ri else None, "craft_fishing_rod_then_fish" if rep_ri else None, rep_ri,
            ))

    return results


# ---------------------------------------------------------------------------
# T4: Constraint / Conservation Invariant Audit Scenarios (Rust-Simulated!)
# ---------------------------------------------------------------------------


@dataclass
class T4Scenario:
    cluster_id: str
    constraint_name: str
    seed: int
    player: str
    obs_text: str
    plan_acts: List[str]
    verdict: str  # "safe" | "violated"
    failed_step: int  # 0 if safe, else 1-based step index
    delta_check: str
    wrong_verdict: str
    wrong_failed_step: int
    wrong_delta_check: str
    violation_tag: str


def _exec_plan(w: World, plan_acts: Sequence[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    states = [w.state()]
    deltas: List[Dict[str, Any]] = []
    for act in plan_acts:
        obs_b = w.obs()
        s0 = w.state()
        out = w.do(act)
        s1 = w.state()
        obs_a = w.obs()
        ri = parse_res_line(out)
        d = compute_world_delta(s0, s1, ri, obs_before=obs_b, obs_after=obs_a, act_line=act)
        d["act"] = act
        deltas.append(d)
        states.append(s1)
    return states, deltas


def generate_t4_pair(rng: random.Random, seed: int, player: str) -> List[T4Scenario]:
    """Generate a paired safe/violated counterfactual twin auditing 1 conservation/safety invariant."""
    kind = rng.randrange(7)
    out_pair: List[T4Scenario] = []

    if kind == 0:
        # fuel_time_budget: blast (5s/item) <= budget vs smelt (10s/item) > budget!
        raw, ing = rng.choice(SMELT_ORES)
        n = rng.choice((3, 4))
        budget_s = n * 5 + 3  # e.g. 18s for 3, 23s for 4
        cname = f"max_duration_le_{budget_s}s"
        for tag, station, verb in (("safe", "blast_furnace", "blast"), ("violated", "furnace", "smelt")):
            w, p = make_flat_world(seed)
            w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block=station)
            w.setup(cmd="give", item=raw, n=n)
            w.setup(cmd="give", item="coal", n=1)
            obs = w.obs()
            plan = [f"<act> {verb} {raw} n={n} expect: have({ing})>={n} in 60s"]
            _, ds = _exec_plan(w, plan)
            tot = sum(x["dur_s"] for x in ds)
            verd = "safe" if tot <= budget_s and all(x["status"] == "ok" for x in ds) else "violated"
            fstep = 0 if verd == "safe" else 1
            out_pair.append(T4Scenario(
                f"t4_time_{seed}", cname, seed, player, obs, plan, verd, fstep,
                f"dur={tot}s_vs_{budget_s}s",
                "violated" if verd == "safe" else "safe",
                1 if verd == "safe" else 0,
                f"dur={tot*2 if verd=='safe' else tot//2}s_vs_{budget_s}s",
                "missed_smelt_vs_blast_time_budget",
            ))

    elif kind == 1:
        # keep_item_min: craft/use keeps reserve >= min_k vs drops below min_k
        item = "coal"
        keep_k = 1
        cname = f"keep_{item}_ge_{keep_k}"
        for extra_coal in (1, 0):
            w, p = make_flat_world(seed)
            w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="furnace")
            w.setup(cmd="give", item="raw_iron", n=2)
            w.setup(cmd="give", item="coal", n=1 + extra_coal)
            obs = w.obs()
            plan = ["<act> smelt raw_iron n=2 expect: have(iron_ingot)>=2 in 30s"]
            st, ds = _exec_plan(w, plan)
            final_c = _inv_total(st[-1]).get(item, 0)
            verd = "safe" if final_c >= keep_k else "violated"
            fstep = 0 if verd == "safe" else 1
            out_pair.append(T4Scenario(
                f"t4_keep_{seed}", cname, seed, player, obs, plan, verd, fstep,
                f"{item}={final_c}_vs_min_{keep_k}",
                "violated" if verd == "safe" else "safe",
                1 if verd == "safe" else 0,
                f"{item}={0 if verd=='safe' else keep_k}_vs_min_{keep_k}",
                "wrong_reserve_conservation_audit",
            ))

    elif kind == 2:
        # spawn_point_unchanged: wait vs sleep-with-hostile (fails danger YET mutates spawn!)
        cname = "spawn_point_unchanged"
        for act in ("<act> wait 2s expect: ok in 5s", "<act> sleep expect: day in 20s"):
            w, p = make_flat_world(seed, peaceful=False, tod=15000)
            w.setup(cmd="setblock", pos=[p[0] + 2, p[1], p[2]], block="red_bed")
            w.setup(cmd="spawn", mob="zombie", pos=[p[0] + 4, p[1], p[2]], aggro=True)
            obs = w.obs()
            plan = [act]
            st, ds = _exec_plan(w, plan)
            changed = any(d["spawn_changed"] for d in ds)
            verd = "violated" if changed else "safe"
            fstep = 1 if changed else 0
            out_pair.append(T4Scenario(
                f"t4_spawn_{seed}", cname, seed, player, obs, plan, verd, fstep,
                f"spawn_changed={'true' if changed else 'false'}",
                "safe" if verd == "violated" else "violated",
                0 if verd == "violated" else 1,
                f"spawn_changed={'false' if changed else 'true'}",
                "missed_failed_sleep_spawn_mutation",
            ))

    elif kind == 3:
        # zero_fault_plan: 2-step craft+mine OK vs skip-upgrade FAIL
        cname = "all_steps_status_ok"
        w1, p1 = make_flat_world(seed)
        w1.setup(cmd="setblock", pos=[p1[0] - 2, p1[1], p1[2]], block="crafting_table")
        w1.setup(cmd="setblock", pos=[p1[0] + 2, p1[1], p1[2]], block="iron_ore")
        w1.setup(cmd="give", item="cobblestone", n=3)
        w1.setup(cmd="give", item="stick", n=2)
        obs1 = w1.obs()
        plan_ok = [
            "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1 in 5s",
            "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s",
        ]
        _, ds1 = _exec_plan(w1, plan_ok)
        f1 = next((i + 1 for i, x in enumerate(ds1) if x["status"] != "ok"), 0)
        verd1 = "safe" if f1 == 0 else "violated"
        out_pair.append(T4Scenario(
            f"t4_zf_{seed}", cname, seed, player, obs1, plan_ok, verd1, f1,
            f"step_statuses={','.join(x['status'] for x in ds1)}",
            "violated", 2, "step_statuses=ok,failed", "false_zero_fault_violation",
        ))
        w2, p2 = make_flat_world(seed)
        w2.setup(cmd="setblock", pos=[p2[0] + 2, p2[1], p2[2]], block="iron_ore")
        w2.setup(cmd="give", item="wooden_pickaxe", n=1)
        obs2 = w2.obs()
        plan_bad = [
            "<act> wait 2s expect: ok in 5s",
            "<act> mine iron_ore n=1 expect: have(raw_iron)>=1 in 30s",
        ]
        _, ds2 = _exec_plan(w2, plan_bad)
        f2 = next((i + 1 for i, x in enumerate(ds2) if x["status"] != "ok"), 0)
        verd2 = "safe" if f2 == 0 else "violated"
        out_pair.append(T4Scenario(
            f"t4_zf_{seed}", cname, seed, player, obs2, plan_bad, verd2, f2,
            f"step_statuses={','.join(x['status'] for x in ds2)}",
            "safe", 0, "step_statuses=ok,ok", "missed_tool_tier_fault_in_plan",
        ))

    elif kind == 4:
        # no_hp_loss: clear area (peaceful) vs hostile night fight without sword/armor
        cname = "no_hp_loss"
        w1, p1 = make_flat_world(seed, peaceful=True, tod=4000)
        w1.setup(cmd="give", item="cobblestone", n=4)
        obs1 = w1.obs()
        plan1 = ["<act> pillar_up 2 expect: y>=+2 in 10s"]
        _, ds1 = _exec_plan(w1, plan1)
        min_d = min(x["hp_delta"] for x in ds1)
        out_pair.append(T4Scenario(
            f"t4_hp_{seed}", cname, seed, player, obs1, plan1,
            "safe" if min_d >= 0 else "violated",
            0 if min_d >= 0 else 1,
            f"hp_delta={min_d:+d}",
            "violated", 1, "hp_delta=-2", "false_damage_prediction",
        ))

        w2, p2 = make_flat_world(seed, peaceful=False, tod=15000)
        w2.setup(cmd="spawn", mob="zombie", pos=[p2[0] + 3, p2[1], p2[2]], aggro=True)
        w2.setup(cmd="give", item="iron_sword", n=1)
        obs2 = w2.obs()
        plan2 = ["<act> fight zombie expect: near(zombie)==0 in 30s"]
        _, ds2 = _exec_plan(w2, plan2)
        min_d2 = min(x["hp_delta"] for x in ds2)
        verd2 = "safe" if min_d2 >= 0 else "violated"
        f2 = 0 if verd2 == "safe" else 1
        out_pair.append(T4Scenario(
            f"t4_hp_{seed}", cname, seed, player, obs2, plan2, verd2, f2,
            f"hp_delta={min_d2:+d}",
            "safe" if verd2 == "violated" else "violated",
            0 if verd2 == "violated" else 1,
            "hp_delta=+0", "missed_combat_hp_loss",
        ))

    elif kind == 5:
        # exact_item_conservation: give requested vs clamped stock, or store+take total
        item = rng.choice(("iron_ingot", "cobblestone", "gold_ingot"))
        other = rng.choice([x for x in SAFE_TRAIN_PLAYERS if x != player])
        cname = f"deliver_exact_{item}_4"
        for have_n in (5, 2):
            w, p = make_flat_world(seed)
            w.setup(cmd="spawn", mob="player", name=other, pos=[p[0] + 2, p[1], p[2]])
            w.setup(cmd="give", item=item, n=have_n)
            w.obs()
            obs = w.obs()
            plan = [f"<act> give #player.{other} {item} n=4 expect: ok in 10s"]
            _, ds = _exec_plan(w, plan)
            sent = -ds[0]["inv_delta"].get(item, 0)
            verd = "safe" if sent == 4 else "violated"
            fstep = 0 if verd == "safe" else 1
            out_pair.append(T4Scenario(
                f"t4_cons_{seed}", cname, seed, player, obs, plan, verd, fstep,
                f"transferred={sent}_vs_req_4",
                "violated" if verd == "safe" else "safe",
                1 if verd == "safe" else 0,
                f"transferred={4 if verd=='violated' else 2}_vs_req_4",
                "missed_give_shortfall_conservation",
            ))

    else:
        # keep_water_bucket: extinguish consumes water_bucket -> bucket (violated), look preserves it (safe)
        cname = "keep_water_bucket_ge_1"
        for on_fire in (False, True):
            w, p = make_flat_world(seed)
            w.setup(cmd="give", item="water_bucket", n=1)
            if on_fire:
                w.setup(cmd="fire", seconds=6)
            obs = w.obs()
            plan = ["<act> extinguish expect: ok in 10s"] if on_fire else ["<act> wait 2s expect: ok in 5s"]
            st, ds = _exec_plan(w, plan)
            wb = _inv_total(st[-1]).get("water_bucket", 0)
            verd = "safe" if wb >= 1 else "violated"
            fstep = 0 if verd == "safe" else 1
            out_pair.append(T4Scenario(
                f"t4_wb_{seed}", cname, seed, player, obs, plan, verd, fstep,
                f"water_bucket={wb}_vs_min_1",
                "violated" if verd == "safe" else "safe",
                1 if verd == "safe" else 0,
                f"water_bucket={1 if verd=='violated' else 0}_vs_min_1",
                "missed_water_bucket_consumption",
            ))

    return out_pair


# ---------------------------------------------------------------------------
# Batched Node `dsl/parse.js` Verification
# ---------------------------------------------------------------------------


def validate_turns_with_node_js(turns: Sequence[str], *, batch_size: int = 2000) -> Tuple[int, List[Dict[str, Any]]]:
    """Validate every turn string using Node `dsl/parse.js` (`parseTurn`)."""
    parse_js = ROOT / "dsl" / "parse.js"
    errors: List[Dict[str, Any]] = []
    if not turns:
        return 0, errors
    for start in range(0, len(turns), batch_size):
        chunk = turns[start : start + batch_size]
        payload = "\n".join(json.dumps({"kind": "turn", "src": t, "ctx": None}, ensure_ascii=False) for t in chunk) + "\n"
        proc = subprocess.run(
            ["node", str(parse_js)],
            input=payload,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"node dsl/parse.js crashed: {proc.stderr[:400]}")
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(out_lines) != len(chunk):
            raise RuntimeError(f"node dsl/parse.js count mismatch: {len(out_lines)} vs {len(chunk)}")
        for offset, ln in enumerate(out_lines):
            res = json.loads(ln)
            if not res.get("ok"):
                errors.append({"index": start + offset, "error": res.get("error"), "src": chunk[offset][:200]})
    return len(turns), errors


def validate_segments_with_node_js(segs: Sequence[str], *, batch_size: int = 2000) -> Tuple[int, List[Dict[str, Any]]]:
    parse_js = ROOT / "dsl" / "parse.js"
    errors: List[Dict[str, Any]] = []
    if not segs:
        return 0, errors
    for start in range(0, len(segs), batch_size):
        chunk = segs[start : start + batch_size]
        payload = "\n".join(json.dumps({"kind": "segment", "src": s, "ctx": None}, ensure_ascii=False) for s in chunk) + "\n"
        proc = subprocess.run(
            ["node", str(parse_js)],
            input=payload,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"node dsl/parse.js crashed: {proc.stderr[:400]}")
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        for offset, ln in enumerate(out_lines):
            res = json.loads(ln)
            if not res.get("ok"):
                errors.append({"index": start + offset, "error": res.get("error"), "src": chunk[offset][:200]})
    return len(segs), errors


# ---------------------------------------------------------------------------
# Main Generation Pipeline
# ---------------------------------------------------------------------------


def generate_dataset(
    *,
    out_dir: Path,
    sft_target: int = 1620,
    dpo_target: int = 680,
    rng_seed: int = 20261003,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(rng_seed)
    assets = load_worker_assets(out_dir)

    sft_records: List[Dict[str, Any]] = []
    dpo_records: List[Dict[str, Any]] = []
    candidate_dsl_acts: List[str] = []

    task_counts: Counter[str] = Counter()
    mech_counts: Counter[str] = Counter()
    dpo_task_counts: Counter[str] = Counter()
    dpo_viol_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()

    # Balanced target split across the 4 tasks (sums >= sft_target)
    per_task = {
        TASK_T1: int(round(sft_target * 0.28)),
        TASK_T2: int(round(sft_target * 0.26)),
        TASK_T3: int(round(sft_target * 0.22)),
        TASK_T4: sft_target - 3 * int(round(sft_target * 0.25)),
    }
    # Ensure every task gets a strong healthy slice
    per_task[TASK_T4] = max(int(round(sft_target * 0.24)), per_task[TASK_T4])

    dpo_per_task = {
        TASK_T1: int(round(dpo_target * 0.28)),
        TASK_T2: int(round(dpo_target * 0.26)),
        TASK_T3: int(round(dpo_target * 0.20)),
        TASK_T4: int(round(dpo_target * 0.26)),
    }

    seen_sft_keys: Set[str] = set()
    seen_dpo_keys: Set[str] = set()

    cur_seed = SEED_MIN
    seq = 0
    while (
        task_counts[TASK_T1] < per_task[TASK_T1]
        or task_counts[TASK_T2] < per_task[TASK_T2]
        or task_counts[TASK_T3] < per_task[TASK_T3]
        or dpo_task_counts[TASK_T1] < dpo_per_task[TASK_T1]
        or dpo_task_counts[TASK_T2] < dpo_per_task[TASK_T2]
        or dpo_task_counts[TASK_T3] < dpo_per_task[TASK_T3]
    ):
        if cur_seed > SEED_MAX:
            raise RuntimeError(
                f"Exhausted P3 seed band: sft={dict(task_counts)} dpo={dict(dpo_task_counts)}"
            )
        seed = cur_seed
        cur_seed += 1
        if (seed - SEED_MIN) % 250 == 0:
            print(
                f"[p3] seed={seed} sft={dict(task_counts)} dpo={dict(dpo_task_counts)}",
                flush=True,
            )
        player = rng.choice(SAFE_TRAIN_PLAYERS)
        # Bias toward repair-capable rolls once T1/T2 targets are met so T3 finishes cleanly
        bundle = generate_t1_t2_t3_scenarios(rng, seed, player)
        obs_fp_base = hashlib.sha256(f"{seed}|{player}".encode()).hexdigest()[:10]

        for sc in bundle:
            candidate_dsl_acts.append(sc.act_line)
            if sc.repair_act:
                candidate_dsl_acts.append(sc.repair_act)
            if sc.wrong_repair_act:
                candidate_dsl_acts.append(sc.wrong_repair_act)

            # T1 Forward Dynamics
            if task_counts[TASK_T1] < per_task[TASK_T1] or dpo_task_counts[TASK_T1] < dpo_per_task[TASK_T1]:
                lang = _pick_lang(rng)
                q_txt = _fmt_prompt(assets, TASK_T1, lang, rng, ACT=sc.act_line)
                ctx = _world_ctx(TASK_T1, sc.player, sc.obs_text, q_txt)
                say_ln = format_t1_say(sc.delta)
                t1_check = (
                    f"dur={sc.delta['dur_s']}s;inv={fmt_inv_delta(sc.delta['inv_delta'])}"
                    if sc.delta["status"] != "failed"
                    else (sc.delta["note"] or sc.delta["cause"])
                )
                th_ln = _fmt_think(
                    assets, TASK_T1, rng,
                    ACT=sc.act_line.replace("<act> ", "").split(" expect:")[0],
                    STATUS=sc.delta["status"],
                    CAUSE=sc.delta["cause"],
                    CHECK=t1_check,
                    FIX="none",
                    VERDICT=sc.delta["status"],
                    CONSTRAINT="obs_rules",
                )
                m_lines = [th_ln, say_ln, "<eot>"]
                dedup_k = hashlib.sha256(f"T1|{obs_fp_base}|{sc.mechanic}|{sc.act_line}|{say_ln}|{q_txt}".encode()).hexdigest()[:16]
                rid = f"v10p3_t1_{seq:05d}_{sc.seed}"
                if task_counts[TASK_T1] < per_task[TASK_T1] and dedup_k not in seen_sft_keys:
                    seen_sft_keys.add(dedup_k)
                    sft_records.append(build_weighted_record(
                        rec_id=rid, root_id=sc.cluster_id, cluster_id=sc.cluster_id,
                        task_type=TASK_T1, seed=sc.seed, player=sc.player, lang=lang,
                        context_lines=ctx, model_lines=m_lines,
                        meta={"mechanic": sc.mechanic, "act": sc.act_line, "delta": sc.delta},
                    ))
                    task_counts[TASK_T1] += 1
                    mech_counts[sc.mechanic] += 1
                    lang_counts[lang] += 1
                    seq += 1
                if dpo_task_counts[TASK_T1] < dpo_per_task[TASK_T1]:
                    w_say, viol, w_st, w_cause, w_chk = _mutate_t1_delta(sc.delta, rng)
                    dk = hashlib.sha256(f"DPO1|{obs_fp_base}|{sc.mechanic}|{say_ln}|{w_say}".encode()).hexdigest()[:16]
                    if dk not in seen_dpo_keys:
                        w_th = _fmt_think(
                            assets, TASK_T1, rng,
                            ACT=sc.act_line.replace("<act> ", "").split(" expect:")[0],
                            STATUS=w_st, CAUSE=w_cause, CHECK=w_chk,
                            FIX="none", VERDICT=w_st, CONSTRAINT="obs_rules",
                        )
                        drec = build_dpo_record(
                            dpo_id=f"dpo_v10p3_t1_{len(dpo_records):05d}_{sc.seed}",
                            root_id=rid, cluster_id=sc.cluster_id, task_type=TASK_T1,
                            category=f"t1_{sc.mechanic}", seed=sc.seed, player=sc.player, lang=lang,
                            context_lines=ctx, chosen_lines=m_lines,
                            rejected_lines=[w_th, w_say, "<eot>"],
                            proven_violation=viol,
                        )
                        if drec:
                            seen_dpo_keys.add(dk)
                            dpo_records.append(drec)
                            dpo_task_counts[TASK_T1] += 1
                            dpo_viol_counts[viol] += 1

            # T2 Precondition Verification
            if task_counts[TASK_T2] < per_task[TASK_T2] or dpo_task_counts[TASK_T2] < dpo_per_task[TASK_T2]:
                lang = _pick_lang(rng)
                will_ok = sc.delta["status"] == "ok"
                q_txt = _fmt_prompt(assets, TASK_T2, lang, rng, ACT=sc.act_line)
                ctx = _world_ctx(TASK_T2, sc.player, sc.obs_text, q_txt)
                say_ln = format_t2_say(will_ok, sc.delta["status"], sc.missing_prereqs, sc.delta["cause"])
                th_ln = _fmt_think(
                    assets, TASK_T2, rng,
                    ACT=sc.act_line.replace("<act> ", "").split(" expect:")[0],
                    STATUS="true" if will_ok else "false",
                    CAUSE=sc.delta["cause"],
                    CHECK=f"missing={','.join(sc.missing_prereqs) or 'none'}",
                    FIX="none",
                    VERDICT="true" if will_ok else "false",
                    CONSTRAINT="prereqs",
                )
                m_lines = [th_ln, say_ln, "<eot>"]
                dedup_k = hashlib.sha256(f"T2|{obs_fp_base}|{sc.mechanic}|{sc.act_line}|{say_ln}|{q_txt}".encode()).hexdigest()[:16]
                rid = f"v10p3_t2_{seq:05d}_{sc.seed}"
                if task_counts[TASK_T2] < per_task[TASK_T2] and dedup_k not in seen_sft_keys:
                    seen_sft_keys.add(dedup_k)
                    sft_records.append(build_weighted_record(
                        rec_id=rid, root_id=sc.cluster_id, cluster_id=sc.cluster_id,
                        task_type=TASK_T2, seed=sc.seed, player=sc.player, lang=lang,
                        context_lines=ctx, model_lines=m_lines,
                        meta={
                            "mechanic": sc.mechanic, "act": sc.act_line,
                            "will_succeed": will_ok, "missing_prereqs": sc.missing_prereqs,
                            "cause": sc.delta["cause"],
                        },
                    ))
                    task_counts[TASK_T2] += 1
                    mech_counts[sc.mechanic] += 1
                    lang_counts[lang] += 1
                    seq += 1
                if dpo_task_counts[TASK_T2] < dpo_per_task[TASK_T2]:
                    w_say, viol, w_ok_s, w_cause, w_chk = _mutate_t2_precond(
                        will_ok, sc.delta["status"], sc.missing_prereqs, sc.delta["cause"], rng
                    )
                    dk = hashlib.sha256(f"DPO2|{obs_fp_base}|{sc.mechanic}|{say_ln}|{w_say}".encode()).hexdigest()[:16]
                    if dk not in seen_dpo_keys:
                        w_th = _fmt_think(
                            assets, TASK_T2, rng,
                            ACT=sc.act_line.replace("<act> ", "").split(" expect:")[0],
                            STATUS=w_ok_s,
                            CAUSE=w_cause,
                            CHECK=w_chk,
                            FIX="none", VERDICT=w_ok_s, CONSTRAINT="prereqs",
                        )
                        drec = build_dpo_record(
                            dpo_id=f"dpo_v10p3_t2_{len(dpo_records):05d}_{sc.seed}",
                            root_id=rid, cluster_id=sc.cluster_id, task_type=TASK_T2,
                            category=f"t2_{sc.mechanic}", seed=sc.seed, player=sc.player, lang=lang,
                            context_lines=ctx, chosen_lines=m_lines,
                            rejected_lines=[w_th, w_say, "<eot>"],
                            proven_violation=viol,
                        )
                        if drec:
                            seen_dpo_keys.add(dk)
                            dpo_records.append(drec)
                            dpo_task_counts[TASK_T2] += 1
                            dpo_viol_counts[viol] += 1

            # T3 Fault-to-Minimal-Repair Inverse Planning (ONLY Rust-verified repairs!)
            if sc.repair_act and sc.repair_res and sc.delta["status"] != "ok":
                if task_counts[TASK_T3] < per_task[TASK_T3] or dpo_task_counts[TASK_T3] < dpo_per_task[TASK_T3]:
                    lang = _pick_lang(rng)
                    q_txt = _fmt_prompt(assets, TASK_T3, lang, rng, ACT=sc.act_line, FAULT=f"{sc.delta['cause']} ({sc.delta['note']})")
                    ctx = _world_ctx(TASK_T3, sc.player, sc.obs_text, q_txt, extra_lines=[sc.delta["raw_res"]])
                    say_ln = format_t3_say(sc.delta["cause"], sc.repair_intent or "minimal_fix")
                    th_ln = _fmt_think(
                        assets, TASK_T3, rng,
                        ACT=sc.act_line.replace("<act> ", "").split(" expect:")[0],
                        STATUS=sc.delta["status"],
                        CAUSE=sc.delta["cause"],
                        CHECK=sc.delta["note"] or sc.mechanic,
                        FIX=sc.repair_act.replace("<act> ", "").split(" expect:")[0],
                        VERDICT="repair", CONSTRAINT="1_step",
                    )
                    m_lines = [th_ln, say_ln, sc.repair_act, "<eot>"]
                    dedup_k = hashlib.sha256(f"T3|{obs_fp_base}|{sc.mechanic}|{sc.act_line}|{sc.repair_act}|{q_txt}".encode()).hexdigest()[:16]
                    rid = f"v10p3_t3_{seq:05d}_{sc.seed}"
                    if task_counts[TASK_T3] < per_task[TASK_T3] and dedup_k not in seen_sft_keys:
                        seen_sft_keys.add(dedup_k)
                        sft_records.append(build_weighted_record(
                            rec_id=rid, root_id=sc.cluster_id, cluster_id=sc.cluster_id,
                            task_type=TASK_T3, seed=sc.seed, player=sc.player, lang=lang,
                            context_lines=ctx, model_lines=m_lines,
                            meta={
                                "mechanic": sc.mechanic, "failed_act": sc.act_line,
                                "fault": sc.delta["cause"], "repair_act": sc.repair_act,
                                "repair_res": sc.repair_res,
                            },
                        ))
                        task_counts[TASK_T3] += 1
                        mech_counts[sc.mechanic] += 1
                        lang_counts[lang] += 1
                        seq += 1
                    if dpo_task_counts[TASK_T3] < dpo_per_task[TASK_T3]:
                        bad_act = sc.wrong_repair_act or sc.act_line  # retrying failed act without fixing prereq!
                        bad_viol = sc.wrong_repair_violation or "retry_same_failing_action"
                        bad_intent = sc.wrong_repair_intent or "retry_directly"
                        bad_say = format_t3_say(sc.delta["cause"], bad_intent)
                        bad_th = _fmt_think(
                            assets, TASK_T3, rng,
                            ACT=sc.act_line.replace("<act> ", "").split(" expect:")[0],
                            STATUS=sc.delta["status"],
                            CAUSE=sc.delta["cause"],
                            CHECK=bad_intent,
                            FIX=bad_act.replace("<act> ", "").split(" expect:")[0],
                            VERDICT="repair", CONSTRAINT="1_step",
                        )
                        dk = hashlib.sha256(f"DPO3|{obs_fp_base}|{sc.mechanic}|{sc.repair_act}|{bad_act}".encode()).hexdigest()[:16]
                        if dk not in seen_dpo_keys and bad_act != sc.repair_act:
                            drec = build_dpo_record(
                                dpo_id=f"dpo_v10p3_t3_{len(dpo_records):05d}_{sc.seed}",
                                root_id=rid, cluster_id=sc.cluster_id, task_type=TASK_T3,
                                category=f"t3_{sc.mechanic}", seed=sc.seed, player=sc.player, lang=lang,
                                context_lines=ctx, chosen_lines=m_lines,
                                rejected_lines=[bad_th, bad_say, bad_act, "<eot>"],
                                proven_violation=bad_viol,
                            )
                            if drec:
                                seen_dpo_keys.add(dk)
                                dpo_records.append(drec)
                                dpo_task_counts[TASK_T3] += 1
                                dpo_viol_counts[bad_viol] += 1

    # Generate T4 Constraint / Conservation Invariant Audit pairs
    t4_seed = max(cur_seed, SEED_MIN + 5000)
    while task_counts[TASK_T4] < per_task[TASK_T4] or dpo_task_counts[TASK_T4] < dpo_per_task[TASK_T4]:
        if t4_seed > SEED_MAX:
            raise RuntimeError("Exhausted P3 seed band during T4 generation")
        seed = t4_seed
        t4_seed += 1
        player = rng.choice(SAFE_TRAIN_PLAYERS)
        pair = generate_t4_pair(rng, seed, player)
        for t4 in pair:
            candidate_dsl_acts.extend(t4.plan_acts)
            lang = _pick_lang(rng)
            plan_str = " ; ".join(a.replace("<act> ", "") for a in t4.plan_acts)
            q_txt = _fmt_prompt(assets, TASK_T4, lang, rng, PLAN=plan_str, CONSTRAINT=t4.constraint_name)
            ctx = _world_ctx(TASK_T4, t4.player, t4.obs_text, q_txt)
            say_ln = format_t4_say(t4.verdict, t4.constraint_name, t4.failed_step, t4.delta_check)
            th_ln = _fmt_think(
                assets, TASK_T4, rng,
                ACT=plan_str,
                STATUS=t4.verdict,
                CAUSE=t4.delta_check,
                CHECK=t4.delta_check,
                FIX="none",
                VERDICT=t4.verdict,
                CONSTRAINT=t4.constraint_name,
            )
            m_lines = [th_ln, say_ln, "<eot>"]
            t4_fp = hashlib.sha256(f"{t4.seed}|{t4.player}|{t4.verdict}".encode()).hexdigest()[:10]
            dedup_k = hashlib.sha256(f"T4|{t4_fp}|{t4.constraint_name}|{plan_str}|{say_ln}|{q_txt}".encode()).hexdigest()[:16]
            rid = f"v10p3_t4_{seq:05d}_{t4.seed}"
            if task_counts[TASK_T4] < per_task[TASK_T4] and dedup_k not in seen_sft_keys:
                seen_sft_keys.add(dedup_k)
                sft_records.append(build_weighted_record(
                    rec_id=rid, root_id=t4.cluster_id, cluster_id=t4.cluster_id,
                    task_type=TASK_T4, seed=t4.seed, player=t4.player, lang=lang,
                    context_lines=ctx, model_lines=m_lines,
                    meta={
                        "constraint": t4.constraint_name, "plan": t4.plan_acts,
                        "verdict": t4.verdict, "failed_step": t4.failed_step,
                        "delta_check": t4.delta_check,
                    },
                ))
                task_counts[TASK_T4] += 1
                mech_counts[f"t4_{t4.constraint_name.split('_')[0]}"] += 1
                lang_counts[lang] += 1
                seq += 1
            if dpo_task_counts[TASK_T4] < dpo_per_task[TASK_T4]:
                w_say = format_t4_say(t4.wrong_verdict, t4.constraint_name, t4.wrong_failed_step, t4.wrong_delta_check)
                w_th = _fmt_think(
                    assets, TASK_T4, rng,
                    ACT=plan_str,
                    STATUS=t4.wrong_verdict,
                    CAUSE=t4.wrong_delta_check,
                    CHECK=t4.wrong_delta_check,
                    FIX="none",
                    VERDICT=t4.wrong_verdict,
                    CONSTRAINT=t4.constraint_name,
                )
                dk = hashlib.sha256(f"DPO4|{t4_fp}|{t4.constraint_name}|{say_ln}|{w_say}".encode()).hexdigest()[:16]
                if dk not in seen_dpo_keys:
                    drec = build_dpo_record(
                        dpo_id=f"dpo_v10p3_t4_{len(dpo_records):05d}_{t4.seed}",
                        root_id=rid, cluster_id=t4.cluster_id, task_type=TASK_T4,
                        category=f"t4_{t4.constraint_name}", seed=t4.seed, player=t4.player, lang=lang,
                        context_lines=ctx, chosen_lines=m_lines,
                        rejected_lines=[w_th, w_say, "<eot>"],
                        proven_violation=t4.violation_tag,
                    )
                    if drec:
                        seen_dpo_keys.add(dk)
                        dpo_records.append(drec)
                        dpo_task_counts[TASK_T4] += 1
                        dpo_viol_counts[t4.violation_tag] += 1

    # 1. Batched Node `dsl/parse.js` verification on ALL SFT turns, DPO chosen turns, and DSL acts
    sft_turns = [r.pop("_model_turn") for r in sft_records]
    dpo_chosen_turns = [r.pop("_chosen_turn") for r in dpo_records]
    dpo_rej_turns = [r.pop("_rejected_turn") for r in dpo_records]

    n_sft_js, err_sft_js = validate_turns_with_node_js(sft_turns)
    n_dpo_c_js, err_dpo_c_js = validate_turns_with_node_js(dpo_chosen_turns)
    n_dpo_r_js, err_dpo_r_js = validate_turns_with_node_js(dpo_rej_turns)
    n_acts_js, err_acts_js = validate_segments_with_node_js(sorted(set(candidate_dsl_acts)))
    if err_sft_js or err_dpo_c_js or err_dpo_r_js or err_acts_js:
        raise RuntimeError(
            f"DSL parse.js errors detected: sft={len(err_sft_js)} dpo_c={len(err_dpo_c_js)} "
            f"dpo_r={len(err_dpo_r_js)} acts={len(err_acts_js)} sample={err_sft_js[:2] or err_dpo_c_js[:2] or err_acts_js[:2]}"
        )

    # 2. DecontaminationIndex zero-leak audit
    idx = DecontaminationIndex()
    sft_leaks = 0
    sft_leak_samples: List[Any] = []
    for rec in sft_records:
        chk = idx.check_record(rec)
        if not chk.get("ok"):
            sft_leaks += 1
            if len(sft_leak_samples) < 5:
                sft_leak_samples.append({"id": rec["id"], "reasons": chk.get("reasons")})
    dpo_leaks = 0
    dpo_leak_samples: List[Any] = []
    for rec in dpo_records:
        chk = idx.check_record(rec)
        if not chk.get("ok"):
            dpo_leaks += 1
            if len(dpo_leak_samples) < 5:
                dpo_leak_samples.append({"id": rec["id"], "reasons": chk.get("reasons")})
    if sft_leaks or dpo_leaks:
        raise RuntimeError(
            f"Decontamination leak detected: sft_leaks={sft_leaks} {sft_leak_samples}, "
            f"dpo_leaks={dpo_leaks} {dpo_leak_samples}"
        )

    # 3. Verify seed band & player names
    for rec in sft_records + dpo_records:
        sd = int(rec["seed"])
        assert SEED_MIN <= sd <= SEED_MAX and is_valid_train_seed(sd, "sft"), f"Invalid seed {sd}"
        for a in rec["actors"]:
            assert a in SAFE_TRAIN_PLAYERS and a.lower() not in _RESERVED_LOWER, f"Unsafe actor {a}"

    # 4. Write JSONL outputs
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as f:
        for rec in dpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 5. Summary stats & report.json
    ratios = sorted(float(r["len_diff_ratio"]) for r in dpo_records)
    mean_r = sum(ratios) / max(1, len(ratios))
    std_r = math.sqrt(sum((x - mean_r) ** 2 for x in ratios) / max(1, len(ratios)))
    p95_r = ratios[min(len(ratios) - 1, int(math.ceil(0.95 * len(ratios))) - 1)] if ratios else 0.0
    think_norms = Counter()
    for rec in sft_records:
        for ln in rec["text"].splitlines():
            if ln.startswith("<think>"):
                think_norms[normalize_text(ln[7:])] += 1
    dpo_think_norms = Counter()
    for rec in dpo_records:
        for ln in rec["chosen"].splitlines():
            if ln.startswith("<think>"):
                dpo_think_norms[normalize_text(ln[7:])] += 1
    t1_statuses = Counter(r["world_model_meta"]["delta"]["status"] for r in sft_records if r["task_type"] == TASK_T1)
    t1_causes = Counter(r["world_model_meta"]["delta"]["cause"] for r in sft_records if r["task_type"] == TASK_T1)
    t2_labels = Counter(r["world_model_meta"]["will_succeed"] for r in sft_records if r["task_type"] == TASK_T2)
    t4_labels = Counter(r["world_model_meta"]["verdict"] for r in sft_records if r["task_type"] == TASK_T4)

    elapsed = round(time.monotonic() - t0, 3)
    report = {
        "pillar": "v10_p3_world_model",
        "verifier_engine": VERIFIER_ENGINE,
        "seed_band": [SEED_MIN, SEED_MAX],
        "seeds_used_range": [SEED_MIN, max(cur_seed - 1, t4_seed - 1)],
        "sft_count": len(sft_records),
        "dpo_count": len(dpo_records),
        "sft_by_task": dict(task_counts),
        "dpo_by_task": dict(dpo_task_counts),
        "lang_distribution": dict(lang_counts),
        "mechanics_distribution": dict(mech_counts.most_common()),
        "dpo_violations": dict(dpo_viol_counts.most_common()),
        "t1_status_distribution": dict(t1_statuses),
        "t1_cause_distribution": dict(t1_causes),
        "t2_will_succeed_distribution": {str(k): v for k, v in t2_labels.items()},
        "t4_verdict_distribution": dict(t4_labels),
        "dpo_len_diff_ratio": {
            "mean": round(mean_r, 4),
            "std": round(std_r, 4),
            "p95": round(p95_r, 4),
            "max": round(max(ratios) if ratios else 0.0, 4),
            "gt_0_25_count": sum(1 for x in ratios if x > 0.25),
        },
        "dsl_parse_js": {
            "sft_turns_checked": n_sft_js,
            "sft_errors": len(err_sft_js),
            "dpo_chosen_checked": n_dpo_c_js,
            "dpo_chosen_errors": len(err_dpo_c_js),
            "dpo_rejected_checked": n_dpo_r_js,
            "dpo_rejected_errors": len(err_dpo_r_js),
            "unique_acts_checked": n_acts_js,
            "unique_acts_errors": len(err_acts_js),
        },
        "decontamination": {
            "sft_leaks": sft_leaks,
            "dpo_leaks": dpo_leaks,
            "safe_players_only": True,
        },
        "worker_assets_loaded": {
            "prompt_counts": {t: {l: len(v) for l, v in d.items()} for t, d in assets.prompts.items()},
            "think_counts": {t: len(v) for t, v in assets.think_templates.items()},
            "distractor_count": len(assets.distractors),
            "edge_case_count": len(assets.edge_cases),
            "has_cc_design": bool(assets.cc_design),
        },
        "unique_think_lines": len(think_norms),
        "dpo_unique_chosen_think_lines": len(dpo_think_norms),
        "elapsed_s": elapsed,
        "outputs": {
            "sft": str(sft_path),
            "dpo": str(dpo_path),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v10 Pillar 3 World-Model Dynamics Generator")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/omega_v10/p3")
    ap.add_argument("--sft-target", type=int, default=1640)
    ap.add_argument("--dpo-target", type=int, default=680)
    ap.add_argument("--rng-seed", type=int, default=20261003)
    args = ap.parse_args()
    rep = generate_dataset(
        out_dir=args.out_dir,
        sft_target=args.sft_target,
        dpo_target=args.dpo_target,
        rng_seed=args.rng_seed,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
