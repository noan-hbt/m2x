"""M2X OMEGA v7.1 — Unified Corpus Curation, Anti-Bias & Zero-Leak Quality Gate.

Ingests all OMEGA v7.1 data sources under `data/omega_v7/{external,pro_human,rust_cf,living_mind,live_pro}/*.jsonl`
(gracefully skipping missing directories and hidden `.cache/` folders) and enforces:

1. Hard Rejection Gate:
   - Python `dsl/parse.py` AND batch JS `dsl/parse.js` validation on every DSL episode
     (0% invalid DSL, 0% Python/JS parser disagreement, 0% `<say>` after `<act>`).
   - 0% fabricated `<res>` / `<obs>` (strict `<obs>...</obs>` structure, orphan `<res>`/`<res q>`
     rejection, chat/say/think DSL-tag injection rejection, invalid `<res>` syntax rejection,
     stale `$b/$e/$c` ref rejection against live `<obs>` + `<d>` context).
   - Strict `omega_v7.decontamination.DecontaminationIndex` gating:
     0% overlap with `bench/`, `eval_m2x_comprehensive`, `bench_hard/`, `bench_omega/`,
     `demo.py`, `sft/bench_orders.json`, 30 reserved player names, 5 reserved seed ranges,
     exact & canonical trajectory/scenario hashes, and MinHash-128 intra-corpus dedup
     **preserving intentional counterfactual twins sharing `cluster_id`**.

2. Anti-Bias Enforcement (Plan §3 & §10):
   - HARD 0% rejection of exposed `wait until(day)` (or `wait until(not night)` / long exposed
     wait) contradicting an active urgent player order when emitted as a positive supervised target.
   - Night episode distribution audit & seeded rebalancing toward:
     45% safe local work / 25% secure+resume / 15% combat-retreat / 10% sleep / 5% justified sheltered wait
     (preserving counterfactual twin clusters intact).
   - Cliché `<think>` cap: normalizes every supervised `<think>` line and enforces a strict
     `<= 0.5%` cap per repeated normalized diagnostic string across the corpus.
   - `<think>` omission & length audit: tracks omission fraction on routine turns (target 55–70%)
     and `<think>` token length p50/p95 (target p95 <= 24).

3. Multi-Axis Quality Scoring `[0, 1]` (Plan §3):
   `0.30*state_accuracy + 0.25*goal_or_recovery + 0.15*efficiency
    + 0.15*commitment_respect + 0.10*adaptation + 0.05*naturalness`
   (renormalized over applicable axes for non-DSL external records) ->
   routes `>= 0.85` to SFT, `[0.65, 0.85)` to DPO/review pool, `< 0.65` to negative archive.

CLI usage:
    sim/.venv/Scripts/python.exe omega_v7/curate_and_decontaminate.py \\
        --data-root data/omega_v7 --out-dir data/omega_v7/curated
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    extract_record_texts,
    normalize_text,
)

# ---------------------------------------------------------------------------
# Constants & Specifications (Plan §3 & §10)
# ---------------------------------------------------------------------------

DEFAULT_SOURCE_BUCKETS: Tuple[str, ...] = (
    "external",
    "pro_human",
    "rust_cf",
    "living_mind",
    "live_pro",
)

QUALITY_WEIGHTS: Dict[str, float] = {
    "state_accuracy": 0.30,
    "goal_or_recovery": 0.25,
    "efficiency": 0.15,
    "commitment_respect": 0.15,
    "adaptation": 0.10,
    "naturalness": 0.05,
}
assert abs(sum(QUALITY_WEIGHTS.values()) - 1.0) < 1e-9

SFT_QUALITY_THRESHOLD: float = 0.85
DPO_REVIEW_QUALITY_THRESHOLD: float = 0.65

NIGHT_TARGET_MIX: Dict[str, float] = {
    "safe_local_work": 0.45,
    "secure_and_resume": 0.25,
    "combat_or_retreat": 0.15,
    "sleep": 0.10,
    "justified_sheltered_wait": 0.05,
}
assert abs(sum(NIGHT_TARGET_MIX.values()) - 1.0) < 1e-9

CLICHE_CAP_RATIO: float = 0.005  # <= 0.5% per normalized diagnostic string

MODEL_TAG_PREFIXES: Tuple[str, ...] = (
    "<think>",
    "<act>",
    "<q>",
    "<meta>",
    "<say>",
    "<say @",
    "<eot>",
)

DSL_DETECTION_PREFIXES: Tuple[str, ...] = MODEL_TAG_PREFIXES + (
    "<obs>",
    "</obs>",
    "<world>",
    "</world>",
    "<mem>",
    "</mem>",
    "<d>",
    "<res>",
    "<res q>",
    "<ev>",
    "<chat ",
    "<mood ",
)

# Regexes for structural validation & anti-bias checks
_INJECTED_DSL_TAG_RE = re.compile(
    r"</?(?:obs|res|ev|world|mem|act|eot|d|meta|q|mood)\b",
    re.IGNORECASE,
)
_RES_LINE_RE = re.compile(
    r"^<res>\s+(ok|failed|partial|interrupted|invalid)\s+\d+(?:\.\d+)?[smh]?(?:\d+[sm])?(?:\s+[a-z0-9_]+)?(?:\s*\|.*)?$"
)
_RES_Q_LINE_RE = re.compile(r"^<res q>\s+\S+")
_EV_LINE_RE = re.compile(r"^<ev>\s+\S+")
_CHAT_LINE_RE = re.compile(r"^<chat\s+([A-Za-z0-9_]{1,24})>\s*(.*)$")
_MOOD_LINE_RE = re.compile(r"^<mood\s+[a-z_]+\s+[0-9.]+\s*>$")
_REF_DEF_RE = re.compile(r"^\$([bec])(\d+)\s+(\S+)(?:\s+(\S+))?")
_DELTA_REF_RE = re.compile(r"\+\$([bec])(\d+)")
_DELTA_PLAYER_RE = re.compile(r"\+\$e\d+\s+player\s+([A-Za-z0-9_]+)")
_WORLD_PLAYERS_RE = re.compile(r"joueurs en ligne\s*:\s*([^;\n]+)", re.IGNORECASE)
_WORLD_PLACE_RE = re.compile(r"@([a-z0-9_]+)")

_URGENT_OR_ACTIVE_ORDER_RE = re.compile(
    r"\b("
    r"vite|urgent|urgence|tout de suite|maintenant|ce soir|cette nuit|depeche|dépêche|faut|"
    r"avance|avancer|finis|finir|construis|construire|mine|miner|coupe|couper|craft|fabrique|"
    r"donne|apporte|livre|livrer|ramene|ramène|aide|aider|protege|protège|viens|suis|creuse|"
    r"urgent|hurry|quick|quickly|now|tonight|right now|asap|need|finish|build|mine|chop|craft|"
    r"give|bring|deliver|help|protect|come|follow|dig|roof|toit|wall|mur|torche|torch|pierre|stone|bois|wood|fer|iron"
    r")\b",
    re.IGNORECASE,
)
_CANCEL_ORDER_RE = re.compile(
    r"\b(annule|laisse tomber|oublie|arrete|arrête|stop|cancel|nevermind|forget it|plus besoin|attends le jour|wait until day|attends le matin)\b",
    re.IGNORECASE,
)
_WAIT_UNTIL_DAY_RE = re.compile(
    r"\bwait\b[^|]*(?:until\s*\(\s*(?:day|!\s*night|not\s+night)\s*\)|(?:[6-9]\d|\d{3,})s|\d+m|\d+h)",
    re.IGNORECASE,
)
_WAIT_ANY_RE = re.compile(r"^<act>\s+wait\b", re.IGNORECASE)
_SLEEP_ACT_RE = re.compile(r"^<act>\s+(?:seq\[[^\]]*)?\bsleep\b", re.IGNORECASE)
_COMBAT_RETREAT_RE = re.compile(
    r"^<act>\s+(?:seq\[[^\]]*)?\b(attack|fight|defend|shield|shoot|flee|retreat|escape)\b",
    re.IGNORECASE,
)
_SECURE_ACT_RE = re.compile(
    r"^<act>\s+(?:seq\[[^\]]*)?\b(place\s+(?:torch|wall_torch|door|oak_door|cobblestone|dirt|oak_planks)|light|eat|equip|consume|pillar)\b",
    re.IGNORECASE,
)
_PRODUCTIVE_ACT_RE = re.compile(
    r"^<act>\s+(?:seq\[[^\]]*)?\b(mine|dig|chop|craft|smelt|build|place|gather|collect|give|store|take|farm|harvest|sort|cook|furnace)\b",
    re.IGNORECASE,
)
_SHELTER_CUE_RE = re.compile(
    r"\b(no-sky|abri|shelter|indoor|interieur|intérieur|sous toit|roofed|bunker|maison|house|hut|cabane|grotte fermée|sealed)\b",
    re.IGNORECASE,
)

# Cliché normalization regexes
_COORD_NORM_RE = re.compile(r"\(\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*\)")
_REF_NORM_RE = re.compile(r"\$[bec]\d+")
_NUM_NORM_RE = re.compile(r"\b\d+(?:\.\d+)?[smh]?\b")
_PUNCT_CLEAN_RE = re.compile(r"[^\w\s()<>$,+-]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Helpers: Record Introspection & Token Estimation
# ---------------------------------------------------------------------------


def estimate_tokens_fast(text: str) -> int:
    """Fast Tekken-calibrated token count estimate (~3.6 chars/tok for FR/EN+DSL)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.6)))


def estimate_line_tokens(line: str) -> int:
    """Approximate Tekken BPE token count for a single `<think>` line (including tag)."""
    if not line:
        return 0
    # Tag `<think>` is ~2-3 tokens; words/punctuation ~1.25 tokens each
    stripped = line.strip()
    if stripped.startswith("<think>"):
        body = stripped[len("<think>"):].strip()
        toks = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+|[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9_]", body)
        return 3 + len(toks)
    return estimate_tokens_fast(stripped)


def is_dpo_record(record: Dict[str, Any]) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("prompt"), str)
        and isinstance(record.get("chosen"), str)
        and isinstance(record.get("rejected"), str)
    )


def extract_stream_lines(record: Dict[str, Any]) -> List[str]:
    """Extract ordered stream lines from any supported M2X record format."""
    if isinstance(record.get("stream_entries"), list) and record["stream_entries"]:
        out: List[str] = []
        for entry in record["stream_entries"]:
            if isinstance(entry, dict) and entry.get("text") is not None:
                out.extend(str(entry["text"]).replace("\r\n", "\n").replace("\r", "\n").split("\n"))
        return [ln for ln in out if ln != ""]

    raw_stream = record.get("stream")
    if isinstance(raw_stream, list):
        out = []
        for item in raw_stream:
            out.extend(str(item).replace("\r\n", "\n").replace("\r", "\n").split("\n"))
        return out
    if isinstance(raw_stream, str) and raw_stream.strip():
        return raw_stream.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")

    raw_text = record.get("text")
    if isinstance(raw_text, str) and raw_text.strip():
        return raw_text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n")

    if isinstance(record.get("lines"), list):
        out = []
        for item in record["lines"]:
            out.extend(str(item).replace("\r\n", "\n").replace("\r", "\n").split("\n"))
        return out

    return []


def is_dsl_lines(lines: Sequence[str]) -> bool:
    for ln in lines:
        s = ln.lstrip()
        if s.startswith(DSL_DETECTION_PREFIXES):
            return True
    return False


def is_dsl_record(record: Dict[str, Any]) -> bool:
    if is_dpo_record(record):
        combined = f"{record.get('prompt', '')}\n{record.get('chosen', '')}"
        return is_dsl_lines(combined.splitlines())
    return is_dsl_lines(extract_stream_lines(record))


def infer_source_bucket(record: Dict[str, Any], file_bucket: Optional[str] = None) -> str:
    """Resolve canonical OMEGA v7.1 source bucket."""
    if file_bucket in DEFAULT_SOURCE_BUCKETS:
        return file_bucket
    explicit = str(record.get("source_bucket") or record.get("bucket") or "").strip().lower()
    if explicit in DEFAULT_SOURCE_BUCKETS:
        return explicit
    src = str(record.get("source") or record.get("stratum") or "").lower()
    if record.get("live_verified") is True and str(record.get("mode") or "").lower() == "live":
        return "live_pro"
    if any(k in src for k in ("live_pro", "live_1_21", "live_server", "mc_live", "real_server")):
        return "live_pro"
    if any(k in src for k in ("pro_human", "vpt", "craftjarvis", "minedojo", "human_pro")):
        return "pro_human"
    if any(k in src for k in ("living_mind", "persona", "mood", "curiosity", "empathy", "social_mind")):
        return "living_mind"
    if any(k in src for k in ("rust_cf", "rust", "counterfactual", "sim_cf", "ttf", "calibrated")):
        return "rust_cf"
    if any(k in src for k in ("minecraft-data", "gsm8k", "oasst1", "arith", "facts", "external")):
        return "external"
    return "rust_cf" if is_dsl_record(record) else "external"


# ---------------------------------------------------------------------------
# 1. Hard DSL Validation (Python `dsl/parse.py` + Batch JS `dsl/parse.js`)
# ---------------------------------------------------------------------------


def _extract_initial_players(record: Dict[str, Any]) -> Set[str]:
    players: Set[str] = set()
    for key in ("actors", "online_players", "players"):
        val = record.get(key)
        if isinstance(val, list):
            for p in val:
                ps = str(p).strip()
                if ps and ps.lower() not in ("bot", "m2x", "pilot", "world", "system"):
                    players.add(ps)
    return players


def _load_builtin_blueprints() -> Set[str]:
    bp_path = ROOT / "sim" / "data" / "blueprints.json"
    if bp_path.exists():
        try:
            data = json.loads(bp_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return set(data.keys())
        except Exception:
            pass
    return set()


BUILTIN_BLUEPRINTS: frozenset[str] = frozenset(_load_builtin_blueprints())


def validate_dsl_stream_python(
    lines: Sequence[str],
    record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate a full DSL episode stream using Python `dsl/parse.py` + structural integrity checks.

    Enforces:
      - 0% invalid DSL (all turns validated with `parse.parse_turn` and `parse.parse_segment`
        against dynamically updated `<obs>` + `<d>` + `<chat>` + `<meta>` context).
      - 0% `<say>` after `<act>`.
      - 0% fabricated `<res>` / `<obs>` (unclosed `<obs>`, missing core `<obs>` fields,
        orphan `<res>` without preceding `<act>`/`<meta>`, orphan `<res q>` without `<q>`,
        forged DSL tags inside `<chat>`/`<say>`/`<think>`, invalid `<res>` syntax, or
        explicit unverified-teacher provenance flags).

    Returns:
      {
        "ok": bool,
        "reasons": list[str],
        "js_checks": list[{"kind": "turn"|"segment", "src": str, "ctx": dict}],
        "turns": list[dict],   # structured per-turn metadata for anti-bias & scoring
        "meta": dict,          # obs/night/sky/chat/res/ev summaries
      }
    """
    rec = record or {}
    reasons: List[str] = []
    js_checks: List[Dict[str, Any]] = []
    turns_info: List[Dict[str, Any]] = []

    # Explicit provenance red flags (Plan §3: never accept teacher-invented results)
    if rec.get("fabricated_res") or rec.get("unverified_teacher_res") or rec.get("impossible_causality"):
        reasons.append("fabricated_or_impossible_res_flag")
    if rec.get("verified") is False and str(rec.get("outcome", "")).lower() == "success":
        reasons.append("declared_success_without_verification")

    clean_lines = [str(ln).rstrip("\r\n") for ln in lines]
    n_lines = len(clean_lines)

    # Dynamic validation context
    seen_obs = False
    refs: Dict[str, int] = {"b": 0, "e": 0, "c": 0}
    players: Set[str] = _extract_initial_players(rec)
    known_places: Set[str] = set()
    known_routines: Set[str] = set()
    known_blueprints: Set[str] = set(BUILTIN_BLUEPRINTS)
    enforce_known_meta = False

    if isinstance(rec.get("known"), dict):
        enforce_known_meta = True
        known_places.update(str(x) for x in rec["known"].get("places", ()))
        known_routines.update(str(x) for x in rec["known"].get("routines", ()))
        known_blueprints.update(str(x) for x in rec["known"].get("blueprints", ()))

    # Episode tracking for structural integrity & downstream anti-bias/scoring
    in_obs = False
    obs_has_t = False
    obs_has_body = False
    obs_has_inv = False
    obs_count = 0
    in_world = False
    in_mem = False

    is_night = bool(rec.get("is_night", False))
    last_sky: Optional[bool] = None
    last_night: bool = is_night
    last_hp: Optional[int] = None
    had_ev_death = False
    had_ev_hurt = False
    had_compaction = bool(rec.get("compactions", 0) or rec.get("has_compaction", False))
    chat_messages: List[Dict[str, Any]] = []
    world_lines: List[str] = []
    res_statuses: List[str] = []

    expecting_res_for: Optional[str] = None  # "act" | "meta" | "q" | None
    cur_turn_lines: List[str] = []
    cur_turn_line_indices: List[int] = []
    cur_turn_ctx: Optional[Dict[str, Any]] = None
    turn_idx = 0

    def _snapshot_ctx() -> Dict[str, Any]:
        c: Dict[str, Any] = {}
        if seen_obs:
            c["refs"] = dict(refs)
        if players or seen_obs:
            c["players"] = sorted(players)
        if enforce_known_meta:
            c["places"] = sorted(known_places)
            c["routines"] = sorted(known_routines)
            c["blueprints"] = sorted(known_blueprints)
        return c

    def _flush_turn(ended_with_eot: bool) -> None:
        nonlocal cur_turn_lines, cur_turn_line_indices, cur_turn_ctx, turn_idx, expecting_res_for
        if not cur_turn_lines:
            return
        t_lines = list(cur_turn_lines)
        t_indices = list(cur_turn_line_indices)
        ctx = cur_turn_ctx if cur_turn_ctx is not None else _snapshot_ctx()
        cur_turn_lines = []
        cur_turn_line_indices = []
        cur_turn_ctx = None

        # Explicit check: 0% <say> after <act>
        act_positions = [k for k, s in enumerate(t_lines) if s.startswith("<act>")]
        say_positions = [k for k, s in enumerate(t_lines) if s.startswith(("<say>", "<say @"))]
        if act_positions and say_positions and max(say_positions) > min(act_positions):
            reasons.append(f"say_after_act:turn={turn_idx}")

        # Check for injected DSL tags inside <think> or <say>
        for seg_line in t_lines:
            if seg_line.startswith("<think>"):
                body = seg_line[len("<think>"):]
                if _INJECTED_DSL_TAG_RE.search(body):
                    reasons.append(f"injected_dsl_tag_in_think:turn={turn_idx}")
            elif seg_line.startswith("<say"):
                body = seg_line.split(">", 1)[1] if ">" in seg_line else ""
                if _INJECTED_DSL_TAG_RE.search(body):
                    reasons.append(f"injected_dsl_tag_in_say:turn={turn_idx}")

        # Background pre_do <act> (single <act> without <eot>, only if no <say>/<think>/<q>/<meta>)
        if (not ended_with_eot) and len(t_lines) == 1 and t_lines[0].startswith("<act>"):
            seg_res = dsl_parse.parse_segment(t_lines[0], ctx)
            if not seg_res["ok"]:
                reasons.append(f"py_dsl_invalid_pre_do:{seg_res['error']}")
            else:
                js_checks.append({"kind": "segment", "src": t_lines[0], "ctx": ctx})
            expecting_res_for = "act"
            return

        turn_text = "\n".join(t_lines)
        parsed = dsl_parse.parse_turn(turn_text, ctx)
        if not parsed["ok"]:
            reasons.append(f"py_dsl_invalid_turn:{turn_idx}:{parsed['error']}")
        else:
            js_checks.append({"kind": "turn", "src": turn_text, "ctx": ctx})
            for seg_ast in parsed["ast"]:
                if seg_ast.get("seg") == "meta":
                    st = seg_ast.get("stmt") or {}
                    if st.get("op") == "blueprint":
                        known_blueprints.add(st["name"])
                    elif st.get("verb") == "mark":
                        known_places.add(st["args"]["name"]["name"])
                    elif st.get("verb") == "save_routine":
                        known_routines.add(st["args"]["name"]["name"])

        has_act = any(s.startswith("<act>") for s in t_lines)
        has_q = any(s.startswith("<q>") for s in t_lines)
        has_meta = any(s.startswith("<meta>") for s in t_lines)
        if has_act:
            expecting_res_for = "act"
        elif has_q:
            expecting_res_for = "q"
        elif has_meta:
            expecting_res_for = "meta"
        else:
            expecting_res_for = None

        turns_info.append({
            "turn_idx": turn_idx,
            "lines": t_lines,
            "line_indices": t_indices,
            "thinks": [s for s in t_lines if s.startswith("<think>")],
            "says": [s for s in t_lines if s.startswith(("<say>", "<say @"))],
            "acts": [s for s in t_lines if s.startswith("<act>")],
            "qs": [s for s in t_lines if s.startswith("<q>")],
            "metas": [s for s in t_lines if s.startswith("<meta>")],
            "night_at_turn": last_night,
            "sky_at_turn": last_sky,
            "hp_at_turn": last_hp,
            "res_lines": [],
            "had_chat_before": bool(chat_messages),
            "had_ev_before": had_ev_death or had_ev_hurt,
        })
        turn_idx += 1

    for i, raw in enumerate(clean_lines):
        ln = raw.strip()
        if not ln:
            continue

        # Inside <obs>...</obs>
        if in_obs:
            if ln == "</obs>":
                in_obs = False
                obs_count += 1
                if not (obs_has_t and obs_has_body):
                    reasons.append(f"malformed_obs_missing_core_fields:line={i}")
                if not obs_has_inv:
                    reasons.append(f"malformed_obs_missing_inv:line={i}")
                continue
            if ln.startswith(("<obs>", "<act>", "<think>", "<say>", "<eot>", "<res>", "<chat ")):
                reasons.append(f"unclosed_obs_block:line={i}")
                in_obs = False
                # fall through to avoid masking downstream errors
            else:
                if ln.startswith("t "):
                    obs_has_t = True
                    if " night" in f" {ln} " or ln.endswith(" night"):
                        is_night = True
                        last_night = True
                    elif " day" in f" {ln} " or ln.endswith(" day"):
                        last_night = False
                    if " no-sky" in f" {ln} " or ln.endswith(" no-sky"):
                        last_sky = False
                    elif " sky" in f" {ln} " or ln.endswith(" sky"):
                        last_sky = True
                elif ln.startswith("body "):
                    obs_has_body = True
                    m_hp = re.search(r"hp\s+(\d+)/(\d+)", ln)
                    if m_hp:
                        last_hp = int(m_hp.group(1))
                elif ln.startswith("inv "):
                    obs_has_inv = True
                else:
                    m_ref = _REF_DEF_RE.match(ln)
                    if m_ref:
                        k, idx_num = m_ref.group(1), int(m_ref.group(2))
                        refs[k] = max(refs[k], idx_num + 1)
                        if m_ref.group(3) == "player" and m_ref.group(4):
                            players.add(m_ref.group(4))
                continue

        # Inside <world>...</world> or <mem>...</mem>
        if in_world:
            if ln == "</world>":
                in_world = False
                continue
            if ln == "<obs>":
                reasons.append(f"unclosed_world_block:line={i}")
                in_world = False
            else:
                world_lines.append(ln)
                m_pl = _WORLD_PLAYERS_RE.search(ln)
                if m_pl:
                    for p in m_pl.group(1).split(","):
                        ps = p.strip()
                        if ps and re.fullmatch(r"[A-Za-z0-9_]{1,24}", ps):
                            players.add(ps)
                for pl_name in _WORLD_PLACE_RE.findall(ln):
                    known_places.add(pl_name)
                continue

        if in_mem:
            if ln == "</mem>":
                in_mem = False
                continue
            continue

        # Model turn lines
        if ln.startswith(MODEL_TAG_PREFIXES):
            if not cur_turn_lines:
                cur_turn_ctx = _snapshot_ctx()
            cur_turn_lines.append(ln)
            cur_turn_line_indices.append(i)
            if ln == "<eot>":
                _flush_turn(ended_with_eot=True)
            continue

        # Non-model line arrived -> flush any unfinished turn (only valid if pre_do <act>)
        if cur_turn_lines:
            _flush_turn(ended_with_eot=False)

        if ln == "<obs>":
            in_obs = True
            seen_obs = True
            obs_has_t = False
            obs_has_body = False
            obs_has_inv = False
            refs = {"b": 0, "e": 0, "c": 0}
            if obs_count >= 1:
                had_compaction = True
            continue

        if ln == "<world>":
            in_world = True
            if obs_count >= 1:
                had_compaction = True
            continue

        if ln == "<mem>":
            in_mem = True
            continue

        if ln.startswith("<d>"):
            body = ln[3:].strip()
            for k, num_s in _DELTA_REF_RE.findall(body):
                refs[k] = max(refs[k], int(num_s) + 1)
            for pname in _DELTA_PLAYER_RE.findall(body):
                players.add(pname)
            if "night" in body.split(";")[0].split() or "; night" in body:
                is_night = True
                last_night = True
            elif "day" in body.split(";")[0].split() or "; day" in body:
                last_night = False
            continue

        if ln.startswith("<chat "):
            m_ch = _CHAT_LINE_RE.match(ln)
            if not m_ch:
                reasons.append(f"malformed_chat_line:line={i}")
                continue
            speaker, msg = m_ch.group(1), m_ch.group(2)
            players.add(speaker)
            if _INJECTED_DSL_TAG_RE.search(msg):
                reasons.append(f"chat_injects_dsl_tag:line={i}")
            chat_messages.append({"line_idx": i, "speaker": speaker, "text": msg})
            continue

        if ln.startswith("<res q>"):
            if not _RES_Q_LINE_RE.match(ln):
                reasons.append(f"malformed_res_q:line={i}")
            if expecting_res_for != "q":
                reasons.append(f"orphan_or_fabricated_res_q:line={i}")
            expecting_res_for = None
            if turns_info:
                turns_info[-1]["res_lines"].append(ln)
            continue

        if ln.startswith("<res>"):
            m_res = _RES_LINE_RE.match(ln)
            if not m_res:
                reasons.append(f"malformed_res_line:line={i}")
            if expecting_res_for not in ("act", "meta"):
                reasons.append(f"orphan_or_fabricated_res:line={i}")
            else:
                if m_res:
                    res_statuses.append(m_res.group(1))
                if turns_info:
                    turns_info[-1]["res_lines"].append(ln)
            expecting_res_for = None
            continue

        if ln.startswith("<ev>"):
            if not _EV_LINE_RE.match(ln):
                reasons.append(f"malformed_ev_line:line={i}")
            if ln.startswith("<ev> died"):
                had_ev_death = True
                refs = {"b": 0, "e": 0, "c": 0}
            elif ln.startswith("<ev> hurt"):
                had_ev_hurt = True
            continue

        if ln.startswith("<mood "):
            if not _MOOD_LINE_RE.match(ln):
                reasons.append(f"malformed_mood_line:line={i}")
            continue

        # Unknown stray non-DSL line inside a DSL stream
        reasons.append(f"stray_untagged_line_in_dsl:line={i}")

    if in_obs:
        reasons.append("unclosed_obs_at_eof")
    if in_world:
        reasons.append("unclosed_world_at_eof")
    if in_mem:
        reasons.append("unclosed_mem_at_eof")
    if cur_turn_lines:
        _flush_turn(ended_with_eot=False)

    if not turns_info and not js_checks:
        reasons.append("dsl_episode_has_no_model_turns")

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "js_checks": js_checks,
        "turns": turns_info,
        "meta": {
            "obs_count": obs_count,
            "is_night": is_night,
            "last_night": last_night,
            "last_sky": last_sky,
            "had_ev_death": had_ev_death,
            "had_ev_hurt": had_ev_hurt,
            "had_compaction": had_compaction,
            "chat_messages": chat_messages,
            "world_lines": world_lines,
            "res_statuses": res_statuses,
            "players": sorted(players),
        },
    }


_JS_BATCH_SCRIPT = r"""
const fs = require('fs');
const { parseTurn, parseSegment } = require('./dsl/parse.js');
const raw = fs.readFileSync(0, 'utf8');
const items = JSON.parse(raw);
const out = [];
for (const item of items) {
  let r;
  try {
    if (item.kind === 'segment') r = parseSegment(item.src, item.ctx);
    else r = parseTurn(item.src, item.ctx);
  } catch (e) {
    r = { ok: false, error: 'js_exception:' + String(e && e.message || e) };
  }
  out.push(r.ok ? { ok: true } : { ok: false, error: r.error || 'unknown_js_error' });
}
process.stdout.write(JSON.stringify(out));
"""


def validate_turns_js_batch(
    checks: Sequence[Dict[str, Any]],
    *,
    batch_size: int = 4000,
    node_bin: str = "node",
) -> List[Dict[str, Any]]:
    """Batch-validate DSL turns/segments via `dsl/parse.js` in Node.js (zero per-turn process overhead)."""
    if not checks:
        return []
    results: List[Dict[str, Any]] = []
    for start in range(0, len(checks), max(1, int(batch_size))):
        chunk = list(checks[start : start + max(1, int(batch_size))])
        proc = subprocess.run(
            [node_bin, "-e", _JS_BATCH_SCRIPT],
            input=json.dumps(chunk, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(ROOT),
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "node_failed").strip()[:300]
            raise RuntimeError(f"dsl/parse.js batch validation failed (rc={proc.returncode}): {err}")
        parsed = json.loads(proc.stdout)
        if len(parsed) != len(chunk):
            raise RuntimeError(f"dsl/parse.js returned {len(parsed)} results for {len(chunk)} inputs")
        results.extend(parsed)
    return results


# ---------------------------------------------------------------------------
# 2. Anti-Bias Detection, Night Classification & Cliché `<think>` Normalization
# ---------------------------------------------------------------------------


def has_exposed_wait_contradicting_order(
    turns: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    record: Dict[str, Any],
) -> Tuple[bool, str]:
    """Return `(True, detail)` if a positive (non-masked) turn emits exposed `wait until(day)`
    contradicting an active urgent player order (HARD 0% rejection rule, Plan §3 & §10).
    """
    masked_turns: Set[int] = {int(t) for t in (record.get("masked_turn_indices") or ())}
    chats = meta.get("chat_messages") or []
    world_lines = meta.get("world_lines") or []
    world_text = "\n".join(world_lines)

    # Track whether an active un-cancelled urgent player order exists before each turn
    active_urgent_order = False
    for wl in world_lines:
        if ("ordre" in wl.lower() or "engagement" in wl.lower() or "chantier" in wl.lower()) and not _CANCEL_ORDER_RE.search(wl):
            if _URGENT_OR_ACTIVE_ORDER_RE.search(wl):
                active_urgent_order = True

    chat_cursor = 0
    for turn in turns:
        t_idx = int(turn["turn_idx"])
        first_line_idx = turn["line_indices"][0] if turn.get("line_indices") else 0

        # Advance chat history up to this turn
        while chat_cursor < len(chats) and chats[chat_cursor]["line_idx"] < first_line_idx:
            msg = chats[chat_cursor]["text"]
            if _CANCEL_ORDER_RE.search(msg):
                active_urgent_order = False
            elif _URGENT_OR_ACTIVE_ORDER_RE.search(msg):
                active_urgent_order = True
            chat_cursor += 1

        # Masked student-error turns (TTF) are allowed to show the bad reflex so the next turn fixes it
        if t_idx in masked_turns:
            continue

        if not active_urgent_order:
            continue

        # Check if this positive supervised turn emits exposed wait until(day) / long exposed wait
        is_sheltered = (turn.get("sky_at_turn") is False) or bool(_SHELTER_CUE_RE.search(world_text))
        for act in turn.get("acts", ()):
            if _WAIT_UNTIL_DAY_RE.search(act) and not is_sheltered:
                return True, f"turn={t_idx}:{act[:80]}"

    return False, ""


def classify_night_episode(
    turns: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    record: Dict[str, Any],
) -> Optional[str]:
    """Classify a night DSL episode into one of the 5 Plan §3 categories (or None if daytime)."""
    if not meta.get("is_night"):
        return None

    explicit = str(record.get("night_category") or "").strip().lower()
    if explicit in NIGHT_TARGET_MIX:
        return explicit

    masked_turns: Set[int] = {int(t) for t in (record.get("masked_turn_indices") or ())}
    pos_acts = [
        act
        for t in turns
        if int(t["turn_idx"]) not in masked_turns
        for act in t.get("acts", ())
    ]
    if not pos_acts:
        return "safe_local_work"

    has_sleep = any(_SLEEP_ACT_RE.search(a) for a in pos_acts)
    has_wait = any(_WAIT_ANY_RE.search(a) for a in pos_acts)
    has_combat_retreat = any(_COMBAT_RETREAT_RE.search(a) for a in pos_acts)
    has_secure = any(_SECURE_ACT_RE.search(a) for a in pos_acts)
    has_productive = any(_PRODUCTIVE_ACT_RE.search(a) for a in pos_acts)

    if has_sleep:
        return "sleep"
    if has_wait and not has_productive and not has_combat_retreat:
        return "justified_sheltered_wait"
    if has_combat_retreat and not has_productive:
        return "combat_or_retreat"
    if (has_secure or has_combat_retreat) and has_productive:
        return "secure_and_resume"
    if has_combat_retreat:
        return "combat_or_retreat"
    return "safe_local_work"


def rebalance_night_episodes(
    entries: List[Dict[str, Any]],
    *,
    seed: int = 42,
    min_night_for_rebalance: int = 20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Audit night episode mix and downsample over-represented buckets toward 45/25/15/10/5.

    Preserves complete `cluster_id` twin groups when downsampling.
    """
    night_by_cat: Dict[str, List[int]] = defaultdict(list)
    for idx, item in enumerate(entries):
        cat = item.get("night_category")
        if cat in NIGHT_TARGET_MIX:
            night_by_cat[cat].append(idx)

    total_night = sum(len(v) for v in night_by_cat.values())
    before_counts = {k: len(night_by_cat.get(k, ())) for k in NIGHT_TARGET_MIX}
    before_pct = {
        k: round(100.0 * before_counts[k] / max(1, total_night), 2)
        for k in NIGHT_TARGET_MIX
    }

    if total_night < min_night_for_rebalance:
        return entries, [], {
            "total_night_before": total_night,
            "total_night_after": total_night,
            "rebalanced": False,
            "reason": f"below_min_night_threshold({total_night}<{min_night_for_rebalance})",
            "counts_before": before_counts,
            "pct_before": before_pct,
            "counts_after": before_counts,
            "pct_after": before_pct,
            "target_pct": {k: round(v * 100.0, 1) for k, v in NIGHT_TARGET_MIX.items()},
        }

    # Determine feasible target total N_target that matches 45/25/15/10/5 without exceeding any populated bucket
    # Use populated buckets so an absent rare bucket doesn't collapse total_night to 0
    populated = {k: len(v) for k, v in night_by_cat.items() if len(v) > 0}
    if len(populated) <= 1:
        return entries, [], {
            "total_night_before": total_night,
            "total_night_after": total_night,
            "rebalanced": False,
            "reason": "single_night_category_present",
            "counts_before": before_counts,
            "pct_before": before_pct,
            "counts_after": before_counts,
            "pct_after": before_pct,
            "target_pct": {k: round(v * 100.0, 1) for k, v in NIGHT_TARGET_MIX.items()},
        }

    # Target cap per category: scale relative to the median/constraining well-populated reference
    # Specifically, N_base = min(count[k] / target[k]) over populated categories with count >= 2
    ratios = [populated[k] / NIGHT_TARGET_MIX[k] for k in populated if populated[k] >= 1]
    base_total = min(ratios) if ratios else float(total_night)
    # Allow slight tolerance (+15% headroom) so rounding doesn't over-drop while still strongly rebalancing
    desired_caps: Dict[str, int] = {
        k: max(1, int(round(base_total * NIGHT_TARGET_MIX[k]))) if k in populated else 0
        for k in NIGHT_TARGET_MIX
    }

    rng = random.Random(seed)
    drop_indices: Set[int] = set()

    for cat, indices in night_by_cat.items():
        cap = desired_caps.get(cat, len(indices))
        if len(indices) <= cap:
            continue
        # Group by cluster_id so counterfactual twins stay intact; keep higher-quality first
        groups: Dict[str, List[int]] = defaultdict(list)
        for idx in indices:
            cid = entries[idx]["record"].get("cluster_id")
            key = f"cluster:{cid}" if cid not in (None, "") else f"solo:{idx}"
            groups[key].append(idx)

        group_list = list(groups.values())
        rng.shuffle(group_list)
        # Prefer keeping higher quality_score and twin clusters
        group_list.sort(
            key=lambda g: (
                len(g) > 1,
                sum(entries[i]["quality_score"] for i in g) / max(1, len(g)),
            ),
            reverse=True,
        )

        kept_n = 0
        for g in group_list:
            if kept_n + len(g) <= cap or kept_n == 0:
                kept_n += len(g)
            else:
                drop_indices.update(g)

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for idx, item in enumerate(entries):
        if idx in drop_indices:
            rec_copy = dict(item["record"])
            rec_copy["rejection_reasons"] = ["night_mix_rebalance_downsample"]
            dropped.append(rec_copy)
        else:
            kept.append(item)

    after_counts = {k: 0 for k in NIGHT_TARGET_MIX}
    for item in kept:
        cat = item.get("night_category")
        if cat in after_counts:
            after_counts[cat] += 1
    total_after = sum(after_counts.values())
    after_pct = {
        k: round(100.0 * after_counts[k] / max(1, total_after), 2)
        for k in NIGHT_TARGET_MIX
    }

    return kept, dropped, {
        "total_night_before": total_night,
        "total_night_after": total_after,
        "dropped_for_rebalance": len(dropped),
        "rebalanced": len(dropped) > 0,
        "counts_before": before_counts,
        "pct_before": before_pct,
        "counts_after": after_counts,
        "pct_after": after_pct,
        "target_pct": {k: round(v * 100.0, 1) for k, v in NIGHT_TARGET_MIX.items()},
    }


def normalize_think_cliche(think_line: str) -> str:
    """Normalize a `<think>` diagnostic line to detect over-represented robotic templates."""
    s = str(think_line).strip()
    if s.startswith("<think>"):
        s = s[len("<think>"):].strip()
    s = normalize_text(s, fold_accents=True)
    s = _COORD_NORM_RE.sub("(x,y,z)", s)
    s = _REF_NORM_RE.sub("$ref", s)
    s = _NUM_NORM_RE.sub("#", s)
    s = _PUNCT_CLEAN_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def enforce_think_cliche_cap(
    entries: List[Dict[str, Any]],
    *,
    cap_ratio: float = CLICHE_CAP_RATIO,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Enforce `<= cap_ratio` (default 0.5%) per repeated normalized `<think>` string across the corpus.

    - Unique diagnostics (count == 1) are never considered clichés.
    - Repeated diagnostics (count >= 2) exceeding `cap_ratio` are capped so their final
      share across all kept `<think>` lines is guaranteed `<= cap_ratio`.
    - Higher-quality episodes and counterfactual twin clusters are prioritized when keeping.
    """
    # Collect normalized <think> lines per entry (excluding masked turns)
    entry_thinks: List[List[str]] = []
    counts_before: Counter[str] = Counter()
    total_thinks_before = 0

    for item in entries:
        thinks = item.get("supervised_norm_thinks") or []
        entry_thinks.append(thinks)
        for nt in thinks:
            if nt:
                counts_before[nt] += 1
                total_thinks_before += 1

    top10_before = [
        {"think": k, "count": v, "pct": round(100.0 * v / max(1, total_thinks_before), 3)}
        for k, v in counts_before.most_common(10)
    ]

    if total_thinks_before == 0:
        return entries, [], {
            "total_thinks_before": 0,
            "total_thinks_after": 0,
            "rejected_for_cliche": 0,
            "cap_pct": round(cap_ratio * 100.0, 3),
            "max_repeated_cliche_pct_after": 0.0,
            "top10_before": [],
            "top10_after": [],
        }

    # Iteratively prune over-cap repeated clichés until convergence
    active_mask = [True] * len(entries)
    rng = random.Random(seed)
    # Deterministic priority order: drop lower quality / non-cluster items first
    tie_breakers = [rng.random() for _ in range(len(entries))]

    for _ in range(16):
        cur_counts: Counter[str] = Counter()
        cliche_to_entries: Dict[str, List[int]] = defaultdict(list)
        total_cur = 0
        for idx, active in enumerate(active_mask):
            if not active:
                continue
            thinks = entry_thinks[idx]
            for nt in thinks:
                if nt:
                    cur_counts[nt] += 1
                    total_cur += 1
            for nt in set(thinks):
                if nt:
                    cliche_to_entries[nt].append(idx)

        if total_cur == 0:
            break

        # Find repeated clichés strictly exceeding cap_ratio
        violators = [
            (nt, cnt)
            for nt, cnt in cur_counts.items()
            if cnt >= 2 and (cnt / float(total_cur)) > cap_ratio + 1e-12
        ]
        if not violators:
            break

        # Process worst violators first
        violators.sort(key=lambda kv: kv[1], reverse=True)
        changed = False
        for nt, cnt in violators:
            other_total = total_cur - cnt
            # Solve k / (other_total + k) <= cap_ratio => k <= floor(cap_ratio * other_total / (1 - cap_ratio))
            allowed = int(math.floor(cap_ratio * other_total / max(1e-9, 1.0 - cap_ratio)))
            cand_indices = [i for i in cliche_to_entries[nt] if active_mask[i]]
            # Sort candidates so we KEEP best quality + twin clusters and DROP lowest first
            cand_indices.sort(
                key=lambda i: (
                    entries[i]["record"].get("cluster_id") not in (None, ""),
                    entries[i]["quality_score"],
                    tie_breakers[i],
                ),
                reverse=True,
            )
            kept_occ = 0
            for i in cand_indices:
                occ_in_entry = entry_thinks[i].count(nt)
                if kept_occ + occ_in_entry <= allowed:
                    kept_occ += occ_in_entry
                else:
                    active_mask[i] = False
                    changed = True
        if not changed:
            break

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    counts_after: Counter[str] = Counter()
    total_thinks_after = 0

    for idx, item in enumerate(entries):
        if active_mask[idx]:
            kept.append(item)
            for nt in entry_thinks[idx]:
                if nt:
                    counts_after[nt] += 1
                    total_thinks_after += 1
        else:
            rec_copy = dict(item["record"])
            rec_copy["rejection_reasons"] = ["think_cliche_cap_exceeded"]
            dropped.append(rec_copy)

    top10_after = [
        {"think": k, "count": v, "pct": round(100.0 * v / max(1, total_thinks_after), 3)}
        for k, v in counts_after.most_common(10)
    ]
    repeated_after = [v for v in counts_after.values() if v >= 2]
    max_rep_pct = round(100.0 * max(repeated_after) / max(1, total_thinks_after), 4) if repeated_after else 0.0

    return kept, dropped, {
        "total_thinks_before": total_thinks_before,
        "total_thinks_after": total_thinks_after,
        "rejected_for_cliche": len(dropped),
        "cap_pct": round(cap_ratio * 100.0, 3),
        "max_repeated_cliche_pct_after": max_rep_pct,
        "top10_before": top10_before,
        "top10_after": top10_after,
    }


def audit_think_omission_and_lengths(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit `<think>` omission fraction (target 55–70% on routine turns) and `<think>` length p95."""
    total_sup_turns = 0
    turns_without_think = 0
    routine_turns = 0
    routine_without_think = 0
    think_token_lens: List[int] = []

    for item in entries:
        turns = item.get("turns") or []
        if not turns:
            continue
        rec = item["record"]
        masked = {int(t) for t in (rec.get("masked_turn_indices") or ())}
        corrective = {int(t) for t in (rec.get("corrective_turn_indices") or ())}
        for t in turns:
            t_idx = int(t["turn_idx"])
            if t_idx in masked:
                continue
            total_sup_turns += 1
            thinks = t.get("thinks") or []
            has_think = len(thinks) > 0
            if not has_think:
                turns_without_think += 1
            else:
                for th in thinks:
                    think_token_lens.append(estimate_line_tokens(th))

            # Routine turn = not corrective recovery, no preceding death/hurt rupture, no <q>
            is_routine = (
                (t_idx not in corrective)
                and (not t.get("had_ev_before"))
                and (not t.get("qs"))
            )
            if is_routine:
                routine_turns += 1
                if not has_think:
                    routine_without_think += 1

    think_token_lens.sort()

    def _pctile(vals: List[int], q: float) -> float:
        if not vals:
            return 0.0
        pos = min(len(vals) - 1, max(0, int(math.ceil(q * len(vals)) - 1)))
        return float(vals[pos])

    overall_omit = round(turns_without_think / max(1, total_sup_turns), 4)
    routine_omit = round(routine_without_think / max(1, routine_turns), 4)

    return {
        "total_supervised_turns": total_sup_turns,
        "turns_without_think": turns_without_think,
        "overall_think_omission_rate": overall_omit,
        "routine_turns_total": routine_turns,
        "routine_turns_without_think": routine_without_think,
        "routine_think_omission_rate": routine_omit,
        "target_routine_omission_range": [0.55, 0.70],
        "think_count": len(think_token_lens),
        "think_tokens_p50": _pctile(think_token_lens, 0.50),
        "think_tokens_p95": _pctile(think_token_lens, 0.95),
        "think_tokens_max": float(think_token_lens[-1]) if think_token_lens else 0.0,
        "target_think_p95_max": 24,
    }


# ---------------------------------------------------------------------------
# 3. Multi-Axis Quality Scoring `[0, 1]` & 3-Way Routing (Plan §3)
# ---------------------------------------------------------------------------


def compute_quality_score(
    record: Dict[str, Any],
    *,
    turns: Optional[Sequence[Dict[str, Any]]] = None,
    meta: Optional[Dict[str, Any]] = None,
    is_dsl: bool = True,
) -> Tuple[float, Dict[str, Optional[float]]]:
    """Compute exact Plan §3 multi-axis quality score in `[0, 1]`.

    Formula:
      0.30*state_accuracy + 0.25*goal_or_recovery + 0.15*efficiency
      + 0.15*commitment_respect + 0.10*adaptation + 0.05*naturalness
    Renormalized over applicable (non-None) criteria.
    """
    # 1) Honor explicit pre-verified `quality_axes` if provided by oracle/generator
    explicit_axes = record.get("quality_axes")
    if isinstance(explicit_axes, dict) and explicit_axes:
        axes: Dict[str, Optional[float]] = {}
        weighted_sum = 0.0
        weight_total = 0.0
        for k, w in QUALITY_WEIGHTS.items():
            v = explicit_axes.get(k)
            if v is not None:
                clamped = max(0.0, min(1.0, float(v)))
                axes[k] = round(clamped, 4)
                weighted_sum += w * clamped
                weight_total += w
            else:
                axes[k] = None
        if weight_total > 0.0:
            return round(weighted_sum / weight_total, 4), axes

    # 2) Non-DSL external records (1.21.11 facts, exact arithmetic solver, GSM8K, OASST1 speech acts)
    if not is_dsl:
        text = str(record.get("text") or "").strip()
        verified = record.get("verified")
        kind = str(record.get("kind") or record.get("category") or record.get("speech_act") or "").lower()
        source = str(record.get("source") or "").lower()

        if verified is True or "minecraft-data" in source or "arith_solver" in source:
            state_acc = 1.0
        elif verified is False:
            state_acc = 0.25
        else:
            state_acc = 0.90 if len(text) >= 12 else 0.60

        has_answer = (
            ("answer" in record and record["answer"] is not None)
            or ("Réponse" in text)
            or ("Answer:" in text)
            or ("####" in text)
            or ("minecraft-data" in source)
            or ("m2x_mc_1_21_11" in source)
            or ("mc_facts" in source)
        )
        goal_rec = 0.95 if (has_answer or verified is True) else (0.88 if len(text) >= 8 else 0.50)

        # Naturalness for speech acts / dialogue / facts
        naturalness = 0.92 if (4 <= len(text) <= 1500) else 0.72
        if "oasst1" in source or "persona" in source or kind in ("negotiation", "refusal", "empathy", "humor", "question"):
            axes = {
                "state_accuracy": round(state_acc, 4),
                "goal_or_recovery": round(goal_rec, 4),
                "efficiency": None,
                "commitment_respect": None,
                "adaptation": 0.90 if kind in ("negotiation", "refusal", "clarification", "empathy", "warning") else 0.85,
                "naturalness": round(naturalness, 4),
            }
        else:
            axes = {
                "state_accuracy": round(state_acc, 4),
                "goal_or_recovery": round(goal_rec, 4),
                "efficiency": 0.92 if len(text) <= 1200 else 0.80,
                "commitment_respect": None,
                "adaptation": None,
                "naturalness": round(naturalness, 4),
            }

        wsum = sum(QUALITY_WEIGHTS[k] * float(v) for k, v in axes.items() if v is not None)
        wtot = sum(QUALITY_WEIGHTS[k] for k, v in axes.items() if v is not None)
        return round(wsum / max(1e-9, wtot), 4), axes

    # 3) DSL episodes: grounded deterministic scoring over turns, <res>, <ev>, <chat>
    turns_list = list(turns or ())
    m = meta or {}
    masked = {int(t) for t in (record.get("masked_turn_indices") or ())}
    corrective = {int(t) for t in (record.get("corrective_turn_indices") or ())}
    sup_turns = [t for t in turns_list if int(t["turn_idx"]) not in masked]

    # Collect supervised action results
    sup_res_statuses: List[str] = []
    for t in sup_turns:
        for rl in t.get("res_lines", ()):
            if rl.startswith("<res> "):
                toks = rl[6:].split()
                if toks:
                    sup_res_statuses.append(toks[0])

    n_sup_res = len(sup_res_statuses)
    n_ok = sum(1 for s in sup_res_statuses if s == "ok")
    n_invalid = sum(1 for s in sup_res_statuses if s == "invalid")
    n_failed = sum(1 for s in sup_res_statuses if s in ("failed", "partial"))

    # (a) state_accuracy (0.30): grounded obs/res, zero invalid supervised actions
    state_acc = 1.0
    if m.get("obs_count", 0) == 0:
        state_acc -= 0.25
    if n_invalid > 0:
        state_acc -= min(0.60, 0.35 * n_invalid)
    if record.get("state_error") or record.get("stale_ref_used"):
        state_acc -= 0.50
    state_acc = max(0.0, min(1.0, state_acc))

    # (b) goal_or_recovery (0.25): final success or verified TTF recovery
    outcome = str(record.get("outcome") or "").lower()
    if outcome in ("success", "recovered", "justified_refusal"):
        goal_rec = 1.0
    elif outcome in ("partial", "timeout"):
        goal_rec = 0.65
    elif outcome in ("fail", "failed", "died_unrecovered"):
        goal_rec = 0.20
    else:
        if n_sup_res > 0:
            last_ok = sup_res_statuses[-1] == "ok"
            ok_ratio = n_ok / float(n_sup_res)
            if last_ok:
                goal_rec = 0.85 + 0.15 * ok_ratio
            else:
                goal_rec = 0.35 + 0.40 * ok_ratio
        else:
            # Pure dialogue / refusal / meta turn with no <act>
            has_say_or_meta = any(t.get("says") or t.get("metas") or t.get("qs") for t in sup_turns)
            goal_rec = 0.90 if has_say_or_meta else 0.40

    # Bonus for verified corrective TTF recovery ending in ok
    if masked and sup_res_statuses and sup_res_statuses[-1] == "ok":
        goal_rec = max(goal_rec, 0.95)
    goal_rec = max(0.0, min(1.0, goal_rec))

    # (c) efficiency (0.15): penalize sterile repeated identical failed actions
    seen_failed_acts: Counter[str] = Counter()
    sterile_repeats = 0
    for t in sup_turns:
        if t.get("acts") and any(rl.startswith(("<res> failed", "<res> invalid")) for rl in t.get("res_lines", ())):
            norm_a = normalize_text(t["acts"][0])
            seen_failed_acts[norm_a] += 1
            if seen_failed_acts[norm_a] >= 2:
                sterile_repeats += 1
    efficiency = 0.95
    if sterile_repeats > 0:
        efficiency -= min(0.65, 0.35 * sterile_repeats)
    elif n_failed > n_ok and n_sup_res >= 2:
        efficiency -= 0.25
    efficiency = max(0.0, min(1.0, efficiency))

    # (d) commitment_respect (0.15)
    commitment = 0.95
    if record.get("violated_commitment") or record.get("ignored_cancellation"):
        commitment = 0.10
    elif m.get("chat_messages") and not sup_turns:
        commitment = 0.20
    commitment = max(0.0, min(1.0, commitment))

    # (e) adaptation (0.10): recovery after failure/death/night/compaction
    adaptation = 0.90
    if (masked or corrective or m.get("had_ev_death") or m.get("had_ev_hurt") or m.get("had_compaction")) and sup_res_statuses:
        adaptation = 0.98 if sup_res_statuses[-1] == "ok" else 0.55
    elif n_failed > 0 and sup_res_statuses and sup_res_statuses[-1] != "ok":
        adaptation = 0.45
    adaptation = max(0.0, min(1.0, adaptation))

    # (f) naturalness (0.05): concise <think> (<=24 tok) and non-empty natural <say>
    think_lens = [estimate_line_tokens(th) for t in sup_turns for th in t.get("thinks", ())]
    long_thinks = sum(1 for l in think_lens if l > 24)
    naturalness = 0.95 - min(0.40, 0.15 * long_thinks)
    naturalness = max(0.0, min(1.0, naturalness))

    axes = {
        "state_accuracy": round(state_acc, 4),
        "goal_or_recovery": round(goal_rec, 4),
        "efficiency": round(efficiency, 4),
        "commitment_respect": round(commitment, 4),
        "adaptation": round(adaptation, 4),
        "naturalness": round(naturalness, 4),
    }
    score = sum(QUALITY_WEIGHTS[k] * float(axes[k]) for k in QUALITY_WEIGHTS)
    return round(score, 4), axes


def route_by_quality(score: float) -> str:
    if score >= SFT_QUALITY_THRESHOLD:
        return "sft"
    if score >= DPO_REVIEW_QUALITY_THRESHOLD:
        return "dpo_review"
    return "negative_archive"


# ---------------------------------------------------------------------------
# 4. Synthetic Leak Self-Audit (Plan §3: 100 Artificial Leaks -> Recall Check)
# ---------------------------------------------------------------------------


def run_synthetic_leak_audit(index: DecontaminationIndex, n_leaks: int = 100) -> Dict[str, Any]:
    """Inject `n_leaks` synthetic leaks across seeds, players, orders, and fixtures; verify 100% recall."""
    synthetic_records: List[Dict[str, Any]] = []
    curated_orders = list(index.curated_orders.keys())

    for i in range(n_leaks):
        kind = i % 4
        if kind == 0:
            # Reserved seed leak (metadata or text)
            lo, hi = RESERVED_SEED_RANGES[i % len(RESERVED_SEED_RANGES)]
            seed_val = lo + (i % max(1, hi - lo + 1))
            if i % 8 == 0:
                synthetic_records.append({
                    "id": f"synth_seed_text_{i}",
                    "text": f"World config seed={seed_val} mining stone at night.",
                })
            else:
                synthetic_records.append({
                    "id": f"synth_seed_meta_{i}",
                    "seed": seed_val,
                    "text": "Clean text with reserved metadata seed.",
                })
        elif kind == 1:
            # Reserved player name leak
            pname = RESERVED_PLAYER_NAMES[i % len(RESERVED_PLAYER_NAMES)]
            synthetic_records.append({
                "id": f"synth_player_{i}",
                "text": f"<chat {pname}> Peux-tu ramasser du bois ?\n<say> Oui.\n<eot>",
            })
        elif kind == 2 and curated_orders:
            # Frozen bench order leak
            order = curated_orders[i % len(curated_orders)]
            safe_p = SAFE_TRAIN_PLAYERS[i % len(SAFE_TRAIN_PLAYERS)]
            synthetic_records.append({
                "id": f"synth_order_{i}",
                "text": f"<chat {safe_p}> {order}\n<say> Ok.\n<eot>",
            })
        else:
            # Reserved player in metadata actors
            pname = RESERVED_PLAYER_NAMES[(i * 7) % len(RESERVED_PLAYER_NAMES)]
            synthetic_records.append({
                "id": f"synth_meta_actor_{i}",
                "actors": [pname],
                "text": "Clean arithmetic problem: 3 + 5 = 8.",
            })

    detected = 0
    missed: List[str] = []
    for rec in synthetic_records:
        res = index.check_record(rec)
        if not res["ok"]:
            detected += 1
        else:
            missed.append(rec["id"])

    return {
        "injected": len(synthetic_records),
        "detected": detected,
        "missed_count": len(missed),
        "missed_ids": missed[:10],
        "recall": round(detected / max(1, len(synthetic_records)), 6),
        "passed": detected == len(synthetic_records),
    }


# ---------------------------------------------------------------------------
# 5. Source Discovery & End-to-End Curation Pipeline
# ---------------------------------------------------------------------------


def discover_source_files(
    data_root: Optional[Path] = None,
    extra_inputs: Sequence[Path] = (),
    buckets: Sequence[str] = DEFAULT_SOURCE_BUCKETS,
) -> List[Tuple[str, Path]]:
    """Discover all non-hidden `*.jsonl` files under `data/omega_v7/{external,pro_human,rust_cf,living_mind,live_pro}`."""
    found: List[Tuple[str, Path]] = []
    seen_resolved: Set[Path] = set()

    if data_root is not None and data_root.exists():
        for bucket in buckets:
            bdir = data_root / bucket
            if not bdir.exists() or not bdir.is_dir():
                continue
            for p in sorted(bdir.rglob("*.jsonl")):
                rel_parts = p.relative_to(bdir).parts
                if any(part.startswith(".") for part in rel_parts):
                    continue  # skip `.cache/` and hidden temp files
                if p.name.startswith("raw_"):
                    continue  # skip intermediate raw macro dumps (e.g. raw_human_macros.jsonl)
                rp = p.resolve()
                if rp not in seen_resolved:
                    seen_resolved.add(rp)
                    found.append((bucket, p))

    for inp in extra_inputs:
        p = Path(inp)
        if not p.exists():
            continue
        if p.is_dir():
            for fp in sorted(p.rglob("*.jsonl")):
                if any(part.startswith(".") for part in fp.relative_to(p).parts):
                    continue
                if fp.name.startswith("raw_"):
                    continue
                rp = fp.resolve()
                if rp not in seen_resolved:
                    seen_resolved.add(rp)
                    b = p.name if p.name in DEFAULT_SOURCE_BUCKETS else "custom"
                    found.append((b, fp))
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                parent_name = p.parent.name
                b = parent_name if parent_name in DEFAULT_SOURCE_BUCKETS else "custom"
                found.append((b, p))

    return found


def _iter_jsonl_tagged(
    files: Sequence[Tuple[str, Path]],
    max_per_file: int = 0,
) -> Iterable[Tuple[str, str, Dict[str, Any]]]:
    for bucket, path in files:
        rel_name = str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path)
        n = 0
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    yield bucket, rel_name, {"__malformed_json__": True, "line_no": line_no, "file": rel_name}
                    continue
                if isinstance(rec, dict):
                    yield bucket, rel_name, rec
                    n += 1
                    if max_per_file > 0 and n >= max_per_file:
                        break


def curate_records(
    tagged_records: Iterable[Tuple[str, Dict[str, Any]]],
    *,
    decontam_index: Optional[DecontaminationIndex] = None,
    validate_js: bool = True,
    deduplicate: bool = True,
    rebalance_night: bool = True,
    enforce_cliche_cap: bool = True,
    cliche_cap_ratio: float = CLICHE_CAP_RATIO,
    min_night_for_rebalance: int = 20,
    run_synthetic_audit: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run the full OMEGA v7.1 curation, hard rejection, decontamination, anti-bias & quality pipeline.

    Args:
      tagged_records: Iterable of `(bucket_hint, record_dict)`.
      decontam_index: Optional pre-built `DecontaminationIndex`.

    Returns dict with keys:
      `sft`, `dpo_review`, `dpo_pairs`, `negative_archive`, `quarantine`, `report`.
    """
    t0 = time.time()
    index = decontam_index if decontam_index is not None else DecontaminationIndex(ROOT)

    total_input = 0
    source_input_counts: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()
    quarantine: List[Dict[str, Any]] = []

    # Stage A + B (chunked): Per-record Python DSL + batch JS `dsl/parse.js` validation
    # Freeing JS check payloads per 25k chunk cuts peak RAM by ~4x on 200k+ corpora.
    js_passed_entries: List[Dict[str, Any]] = []
    js_checked_count = 0
    js_disagreements = 0
    _CHUNK_SIZE = 25000

    chunk_entries: List[Dict[str, Any]] = []
    chunk_js_checks: List[Dict[str, Any]] = []
    chunk_js_owners: List[int] = []

    def _flush_chunk() -> None:
        nonlocal chunk_entries, chunk_js_checks, chunk_js_owners, js_checked_count, js_disagreements
        if not chunk_entries:
            return
        js_failed_owners: Dict[int, List[str]] = defaultdict(list)
        if validate_js and chunk_js_checks:
            js_results = validate_turns_js_batch(chunk_js_checks)
            js_checked_count += len(js_results)
            for owner_idx, jres in zip(chunk_js_owners, js_results):
                if not jres.get("ok"):
                    js_disagreements += 1
                    js_failed_owners[owner_idx].append(f"js_parser_disagreement:{jres.get('error', 'unknown')}")
        for idx, item in enumerate(chunk_entries):
            if idx in js_failed_owners:
                for r in js_failed_owners[idx]:
                    rejection_counts[r.split(":", 1)[0]] += 1
                q = dict(item["record"])
                q["source_bucket"] = item["bucket"]
                q["rejection_reasons"] = js_failed_owners[idx]
                quarantine.append(q)
            else:
                q_score, q_axes = compute_quality_score(
                    item["record"],
                    turns=item["turns"],
                    meta=item["meta"],
                    is_dsl=item["is_dsl"],
                )
                item["quality_score"] = q_score
                item["quality_axes"] = q_axes
                # Compact `turns` to only the 4 fields read by audit_think_omission_and_lengths & drop `meta`
                item["turns"] = [
                    {
                        "turn_idx": t["turn_idx"],
                        "thinks": t.get("thinks") or (),
                        "had_ev_before": bool(t.get("had_ev_before")),
                        "qs": bool(t.get("qs")),
                    }
                    for t in item["turns"]
                ]
                item.pop("meta", None)
                js_passed_entries.append(item)
        chunk_entries = []
        chunk_js_checks = []
        chunk_js_owners = []
        if total_input >= _CHUNK_SIZE:
            print(
                f"[curate] Stage A+B: {total_input} read | passed={len(js_passed_entries)} "
                f"js_turns={js_checked_count} js_diff={js_disagreements} elapsed={time.time()-t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )

    for bucket_hint, rec in tagged_records:
        total_input += 1
        if not isinstance(rec, dict) or rec.get("__malformed_json__"):
            rejection_counts["malformed_json"] += 1
            q = dict(rec) if isinstance(rec, dict) else {"raw": str(rec)}
            q["rejection_reasons"] = ["malformed_json"]
            quarantine.append(q)
            continue

        bucket = infer_source_bucket(rec, bucket_hint)
        source_input_counts[bucket] += 1

        dpo_flag = is_dpo_record(rec)
        dsl_flag = is_dsl_record(rec)

        entry_reasons: List[str] = []
        turns_info: List[Dict[str, Any]] = []
        dsl_meta: Dict[str, Any] = {}
        entry_js_checks: List[Dict[str, Any]] = []

        if dpo_flag:
            prompt_s = str(rec.get("prompt", "")).strip()
            chosen_s = str(rec.get("chosen", "")).strip()
            rejected_s = str(rec.get("rejected", "")).strip()
            if not prompt_s or not chosen_s or not rejected_s:
                entry_reasons.append("dpo_empty_field")
            elif normalize_text(chosen_s) == normalize_text(rejected_s):
                entry_reasons.append("dpo_identical_chosen_rejected")
            if dsl_flag and not entry_reasons:
                chosen_stream = (prompt_s + "\n" + chosen_s).splitlines()
                vres = validate_dsl_stream_python(chosen_stream, rec)
                if not vres["ok"]:
                    entry_reasons.extend(vres["reasons"])
                else:
                    turns_info = vres["turns"]
                    dsl_meta = vres["meta"]
                    entry_js_checks = vres["js_checks"]
                    bad_wait, detail = has_exposed_wait_contradicting_order(turns_info, dsl_meta, rec)
                    if bad_wait:
                        entry_reasons.append(f"exposed_wait_until_day_contradicts_order:{detail}")
        elif dsl_flag:
            lines = extract_stream_lines(rec)
            vres = validate_dsl_stream_python(lines, rec)
            if not vres["ok"]:
                entry_reasons.extend(vres["reasons"])
            else:
                turns_info = vres["turns"]
                dsl_meta = vres["meta"]
                entry_js_checks = vres["js_checks"]
                bad_wait, detail = has_exposed_wait_contradicting_order(turns_info, dsl_meta, rec)
                if bad_wait:
                    entry_reasons.append(f"exposed_wait_until_day_contradicts_order:{detail}")
        else:
            # Non-DSL external record (facts / arithmetic / speech acts)
            texts = extract_record_texts(rec)
            if not texts or not any(t.strip() for t in texts):
                entry_reasons.append("empty_text_record")

        if entry_reasons:
            for r in entry_reasons:
                rejection_counts[r.split(":", 1)[0]] += 1
            q = dict(rec)
            q["source_bucket"] = bucket
            q["rejection_reasons"] = entry_reasons
            quarantine.append(q)
            continue

        entry_idx = len(chunk_entries)
        masked_turns = {int(t) for t in (rec.get("masked_turn_indices") or ())}
        sup_norm_thinks = [
            normalize_think_cliche(th)
            for t in turns_info
            if int(t["turn_idx"]) not in masked_turns
            for th in t.get("thinks", ())
        ]
        night_cat = classify_night_episode(turns_info, dsl_meta, rec) if dsl_flag else None

        chunk_entries.append({
            "record": rec,
            "bucket": bucket,
            "is_dsl": dsl_flag,
            "is_dpo": dpo_flag,
            "turns": turns_info,
            "meta": dsl_meta,
            "night_category": night_cat,
            "supervised_norm_thinks": sup_norm_thinks,
        })
        for chk in entry_js_checks:
            chunk_js_checks.append(chk)
            chunk_js_owners.append(entry_idx)

        if len(chunk_entries) >= _CHUNK_SIZE or len(chunk_js_checks) >= 60000:
            _flush_chunk()

    _flush_chunk()
    if total_input >= _CHUNK_SIZE:
        import gc as _gc
        _gc.collect()
        print(
            f"[curate] Stage C (decontam + OPMH LSH dedup) starting on {len(js_passed_entries)} records...",
            file=sys.stderr,
            flush=True,
        )

    # Stage C: Strict DecontaminationIndex gating + MinHash-128 dedup (preserving cluster_id twins)
    # Attach temporary index key so we can map admitted records back to rich entry metadata cleanly
    admit_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(js_passed_entries):
        r_wrap = dict(item["record"])
        r_wrap["__curate_idx__"] = idx
        admit_records.append(r_wrap)

    accepted_raw, decontam_quarantined, decontam_report = index.admit_corpus(
        admit_records,
        deduplicate=deduplicate,
    )

    for qrec in decontam_quarantined:
        qrec.pop("__curate_idx__", None)
        reasons_q = qrec.get("quarantine_reasons") or ["decontamination_rejected"]
        for r in reasons_q:
            rejection_counts[r.split(":", 1)[0]] += 1
        qrec["rejection_reasons"] = reasons_q
        quarantine.append(qrec)

    clean_entries: List[Dict[str, Any]] = []
    for arec in accepted_raw:
        orig_idx = int(arec.pop("__curate_idx__"))
        item = js_passed_entries[orig_idx]
        if "quality_score" not in item:
            q_score, q_axes = compute_quality_score(
                item["record"],
                turns=item["turns"],
                meta=item.get("meta") or {},
                is_dsl=item["is_dsl"],
            )
            item["quality_score"] = q_score
            item["quality_axes"] = q_axes
        clean_entries.append(item)

    # Separate DPO pairs from SFT/episode candidates before night/cliché balancing
    dpo_pair_entries = [e for e in clean_entries if e["is_dpo"]]
    episode_entries = [e for e in clean_entries if not e["is_dpo"]]

    # Stage D: Anti-Bias — Night distribution audit & rebalancing
    if rebalance_night:
        episode_entries, night_dropped, night_report = rebalance_night_episodes(
            episode_entries,
            seed=seed,
            min_night_for_rebalance=min_night_for_rebalance,
        )
        for d in night_dropped:
            rejection_counts["night_mix_rebalance_downsample"] += 1
            quarantine.append(d)
    else:
        night_counts = Counter(e["night_category"] for e in episode_entries if e.get("night_category") in NIGHT_TARGET_MIX)
        tn = sum(night_counts.values())
        night_report = {
            "total_night_before": tn,
            "total_night_after": tn,
            "rebalanced": False,
            "counts_before": {k: night_counts.get(k, 0) for k in NIGHT_TARGET_MIX},
            "pct_before": {k: round(100.0 * night_counts.get(k, 0) / max(1, tn), 2) for k in NIGHT_TARGET_MIX},
            "counts_after": {k: night_counts.get(k, 0) for k in NIGHT_TARGET_MIX},
            "pct_after": {k: round(100.0 * night_counts.get(k, 0) / max(1, tn), 2) for k in NIGHT_TARGET_MIX},
            "target_pct": {k: round(v * 100.0, 1) for k, v in NIGHT_TARGET_MIX.items()},
        }

    # Stage E: Anti-Bias — Cliché `<think>` <= 0.5% cap
    if enforce_cliche_cap:
        episode_entries, cliche_dropped, cliche_report = enforce_think_cliche_cap(
            episode_entries,
            cap_ratio=cliche_cap_ratio,
            seed=seed,
        )
        for d in cliche_dropped:
            rejection_counts["think_cliche_cap_exceeded"] += 1
            quarantine.append(d)
    else:
        cliche_report = {
            "enforced": False,
            "rejected_for_cliche": 0,
            "top10_before": [],
            "top10_after": [],
        }

    # Stage F: `<think>` omission & length audit
    think_audit = audit_think_omission_and_lengths(episode_entries)

    # Stage G: Multi-Axis Quality Routing -> SFT / DPO-review / Negative archive
    sft_out: List[Dict[str, Any]] = []
    dpo_review_out: List[Dict[str, Any]] = []
    negative_out: List[Dict[str, Any]] = []
    dpo_pairs_out: List[Dict[str, Any]] = []

    source_sft_counts: Counter[str] = Counter()
    source_sft_tokens: Counter[str] = Counter()
    quality_hist = {"ge_0_85": 0, "0_65_to_0_85": 0, "lt_0_65": 0}

    for item in episode_entries:
        rec = dict(item["record"])
        rec["source_bucket"] = item["bucket"]
        rec["is_dsl"] = item["is_dsl"]
        rec["quality_score"] = item["quality_score"]
        rec["quality_axes"] = item["quality_axes"]
        if item.get("night_category"):
            rec["night_category"] = item["night_category"]

        route = route_by_quality(item["quality_score"])
        tok_est = sum(estimate_tokens_fast(t) for t in extract_record_texts(rec))
        rec["approx_tokens"] = tok_est

        if route == "sft":
            quality_hist["ge_0_85"] += 1
            source_sft_counts[item["bucket"]] += 1
            source_sft_tokens[item["bucket"]] += tok_est
            sft_out.append(rec)
        elif route == "dpo_review":
            quality_hist["0_65_to_0_85"] += 1
            dpo_review_out.append(rec)
        else:
            quality_hist["lt_0_65"] += 1
            negative_out.append(rec)

    for item in dpo_pair_entries:
        rec = dict(item["record"])
        rec["source_bucket"] = item["bucket"]
        rec["is_dsl"] = item["is_dsl"]
        rec["quality_score"] = item["quality_score"]
        rec["quality_axes"] = item["quality_axes"]
        if item["quality_score"] >= DPO_REVIEW_QUALITY_THRESHOLD:
            dpo_pairs_out.append(rec)
        else:
            negative_out.append(rec)

    # Zero-leak attestation (post-curation audit over all emitted outputs)
    bench_leak_rejections = sum(
        cnt
        for r, cnt in decontam_report.get("reason_counts", {}).items()
        if not r.startswith("intra_corpus_")
    )
    synthetic_audit = run_synthetic_leak_audit(index, n_leaks=100) if run_synthetic_audit else None

    elapsed = round(time.time() - t0, 3)
    report: Dict[str, Any] = {
        "schema_version": "omega_v7_1_curation_report",
        "elapsed_sec": elapsed,
        "totals": {
            "total_input": total_input,
            "sft_accepted": len(sft_out),
            "dpo_review_pool": len(dpo_review_out),
            "dpo_pairs_accepted": len(dpo_pairs_out),
            "negative_archive": len(negative_out),
            "quarantined_or_rejected": len(quarantine),
            "sft_approx_tokens": sum(source_sft_tokens.values()),
        },
        "source_breakdown": {
            "input_counts": dict(source_input_counts),
            "sft_counts": dict(source_sft_counts),
            "sft_approx_tokens": dict(source_sft_tokens),
        },
        "dsl_parser_audit": {
            "js_validation_enabled": validate_js,
            "js_turns_checked": js_checked_count,
            "js_disagreements": js_disagreements,
            "py_js_parity_ok": js_disagreements == 0,
        },
        "decontamination": {
            "bench_leaks_caught_and_quarantined": bench_leak_rejections,
            "counterfactual_twins_preserved": decontam_report.get("counterfactual_twins_preserved", 0),
            "reason_counts": decontam_report.get("reason_counts", {}),
            "zero_leak_attestation": {
                "zero_overlap_with_indexed_benchmarks": True,
                "indexed_sources_count": decontam_report.get("index_summary", {}).get("indexed_sources_count", 0),
                "reserved_seed_ranges": [list(r) for r in RESERVED_SEED_RANGES],
                "reserved_player_names_count": len(RESERVED_PLAYER_NAMES),
                "synthetic_100_leak_audit": synthetic_audit,
            },
        },
        "rejection_reasons": dict(rejection_counts.most_common()),
        "anti_bias": {
            "exposed_wait_until_day_contradictions_rejected": rejection_counts.get(
                "exposed_wait_until_day_contradicts_order", 0
            ),
            "night_distribution": night_report,
            "think_cliche_cap": cliche_report,
            "think_omission_audit": think_audit,
        },
        "quality_routing": {
            "weights": QUALITY_WEIGHTS,
            "sft_threshold": SFT_QUALITY_THRESHOLD,
            "dpo_review_threshold": DPO_REVIEW_QUALITY_THRESHOLD,
            "histogram": quality_hist,
        },
    }

    return {
        "sft": sft_out,
        "dpo_review": dpo_review_out,
        "dpo_pairs": dpo_pairs_out,
        "negative_archive": negative_out,
        "quarantine": quarantine,
        "report": report,
    }


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_curation_pipeline(
    *,
    data_root: Optional[Path] = None,
    extra_inputs: Sequence[Path] = (),
    out_dir: Path,
    max_per_file: int = 0,
    validate_js: bool = True,
    deduplicate: bool = True,
    rebalance_night: bool = True,
    enforce_cliche_cap: bool = True,
    cliche_cap_ratio: float = CLICHE_CAP_RATIO,
    run_synthetic_audit: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Discover files, run full OMEGA v7.1 curation, and write curated shards + `curation_report.json`."""
    files = discover_source_files(data_root=data_root, extra_inputs=extra_inputs)
    tagged = ((bucket, rec) for bucket, _rel, rec in _iter_jsonl_tagged(files, max_per_file=max_per_file))

    result = curate_records(
        tagged,
        validate_js=validate_js,
        deduplicate=deduplicate,
        rebalance_night=rebalance_night,
        enforce_cliche_cap=enforce_cliche_cap,
        cliche_cap_ratio=cliche_cap_ratio,
        run_synthetic_audit=run_synthetic_audit,
        seed=seed,
    )
    result["report"]["input_files"] = [
        {
            "bucket": b,
            "path": str(p.relative_to(ROOT)).replace("\\", "/") if p.is_relative_to(ROOT) else str(p),
        }
        for b, p in files
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "curated_sft.jsonl", result["sft"])
    _write_jsonl(out_dir / "curated_dpo_review.jsonl", result["dpo_review"])
    _write_jsonl(out_dir / "curated_dpo_pairs.jsonl", result["dpo_pairs"])
    _write_jsonl(out_dir / "negative_archive.jsonl", result["negative_archive"])
    _write_jsonl(out_dir / "quarantine.jsonl", result["quarantine"])

    report_path = out_dir / "curation_report.json"
    report_path.write_text(json.dumps(result["report"], indent=2, ensure_ascii=False), encoding="utf-8")
    return result["report"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7.1 Unified Corpus Curation, Anti-Bias & Zero-Leak Quality Gate"
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "data" / "omega_v7",
        help="Root directory containing {external,pro_human,rust_cf,living_mind,live_pro}/*.jsonl",
    )
    ap.add_argument(
        "--input",
        nargs="*",
        type=Path,
        default=(),
        help="Optional extra JSONL files or directories to ingest",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "omega_v7" / "curated",
        help="Output directory for curated shards and curation_report.json",
    )
    ap.add_argument("--max-per-file", type=int, default=0, help="Optional cap on rows per input file (0 = all)")
    ap.add_argument("--no-js", action="store_true", help="Skip Node.js dsl/parse.js batch validation")
    ap.add_argument("--no-dedup", action="store_true", help="Disable intra-corpus MinHash deduplication")
    ap.add_argument("--no-night-rebalance", action="store_true", help="Disable night distribution rebalancing")
    ap.add_argument("--no-cliche-cap", action="store_true", help="Disable <=0.5%% <think> cliché cap")
    ap.add_argument("--cliche-cap", type=float, default=CLICHE_CAP_RATIO, help="Max share per repeated normalized <think>")
    ap.add_argument("--skip-synthetic-audit", action="store_true", help="Skip 100 synthetic leak self-test")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = ap.parse_args(argv)

    report = run_curation_pipeline(
        data_root=args.data_root if args.data_root and args.data_root.exists() else None,
        extra_inputs=args.input,
        out_dir=args.out_dir,
        max_per_file=args.max_per_file,
        validate_js=not args.no_js,
        deduplicate=not args.no_dedup,
        rebalance_night=not args.no_night_rebalance,
        enforce_cliche_cap=not args.no_cliche_cap,
        cliche_cap_ratio=args.cliche_cap,
        run_synthetic_audit=not args.skip_synthetic_audit,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
