#!/usr/bin/env python3
"""M2X OMEGA v10 — Pillar 10 Master Curriculum Orchestrator & 300-Scenario Rust RL Bank.

Builds the Grand Unified Brain pipeline for M2X OMEGA v10:
  1. Auto-discovers & merges `data/omega_v10/p1..p7/` (+ optional replay pools).
  2. Difficulty-stratified curriculum grading (`easy` / `medium` / `hard` / `extreme`).
  3. Submodular AST/feature diversity selection (lazy-greedy + mandatory set cover
     guaranteeing 93/93 DSL symbols when present in the candidate pool, keeping every
     A/B twin cluster atomic).
  4. Twin-pair integrity preservation (group-aware train/val split keyed by canonical
     `twin_pair_id` / `cluster_id` / `root_id`; zero cross-split leakage, zero orphans).
  5. Length-bias & anti-shortcut auditor (`|c_longer - 0.5| <= 0.03`, `think_gap <= 0.02`,
     plus 5-fold CV pure-Python pairwise logistic surface-feature classifier).
  6. Hard 58-name + 8-seed-range zero-leak pre-train gate (`DecontaminationIndex`).
  7. 300-scenario anti-overfit real-Rust v10 RL bank (`data/omega_v10/p10/v10_rl_bank_300.jsonl`,
     15 causal families x 10 A/B twin pairs, seeds 715000..715299 inside 715000..719999,
     100% Node `dsl/parse.js` valid, 100% real Rust `m2x.World` executable, 0 leaks).

CLI usage:
  sim/.venv/Scripts/python.exe omega_v7/v10_p10_master_orchestrator.py --dry-run
  sim/.venv/Scripts/python.exe omega_v7/v10_p10_master_orchestrator.py --build-rl-bank
  sim/.venv/Scripts/python.exe omega_v7/v10_p10_master_orchestrator.py --build --strict
  sim/.venv/Scripts/python.exe omega_v7/v10_p10_master_orchestrator.py --audit-only --sft-train ... --dpo-train ... --rl-bank ...
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    RESERVED_SEED_RANGES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
)

# ---------------------------------------------------------------------------
# 1. Authoritative Pillar-10 Constants & Real Baseline Priors (rl_w3_r1)
# ---------------------------------------------------------------------------

V10_SFT_SEED_BAND: Tuple[int, int] = (1600000, 1609999)
V10_RL_SEED_BAND: Tuple[int, int] = (715000, 719999)
DEFAULT_P10_DIR: Path = ROOT / "data" / "omega_v10" / "p10"
DEFAULT_PILLARS_ROOT: Path = ROOT / "data" / "omega_v10"
CATALOG_PATH: Path = ROOT / "dsl" / "catalog.json"

EXPECTED_RESERVED_NAMES: int = 58
EXPECTED_RESERVED_SEED_RANGES: int = 8
EXPECTED_DSL_SYMBOLS: int = 93
MAX_LEN_BIAS_ABS: float = 0.03
MAX_THINK_GAP: float = 0.02
MAX_CV_LOGREG_EXCESS: float = 0.08

assert len(RESERVED_PLAYER_NAMES) == EXPECTED_RESERVED_NAMES
assert len(RESERVED_SEED_RANGES) == EXPECTED_RESERVED_SEED_RANGES

# Real measured baseline from `data/omega_v9_3/p10/score_progression.json` (`rl_w3_r1`).
BASELINE_RL_W3_R1_SCORES: Dict[str, float] = {
    "F01": 25.0,
    "F02": 36.1,
    "F03": 41.7,
    "F04": 0.0,
    "F05": 25.0,
    "F06": 66.7,
    "F07": 58.3,
    "F08": 50.0,
    "F09": 36.1,
    "F10": 94.4,
    "F11": 77.8,
    "F12": 52.8,
    "F13": 39.6,
    # New v10 causal capability families (untested prior => high priority)
    "F14": 25.0,
    "F15": 25.0,
    "F16": 25.0,
}

DEFAULT_SUBMODULAR_WEIGHTS: Dict[str, float] = {
    "dsl_symbol": 3.0,
    "family": 2.0,
    "cf_axis": 1.6,
    "lang": 0.9,
    "diff_tier": 1.1,
    "turn_bucket": 0.8,
}

_SEG_LINE_RE = re.compile(r"^\s*(<(?:act|q|meta)>[^\n\r]+)", re.MULTILINE)
_SAY_TAG_RE = re.compile(r"^\s*<say(?:\s@[^>]+)?>", re.MULTILINE)
_FAMILY_CODE_RE = re.compile(r"\b(F(?:0[1-9]|1[0-6]))\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zA-Z0-9_']+")
_DIGIT_RE = re.compile(r"\d")
_WS_RE = re.compile(r"\s+")
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")

_FR_STOP = frozenset({
    "je", "tu", "il", "nous", "vous", "le", "la", "les", "un", "une", "des", "du",
    "de", "et", "est", "pas", "pour", "dans", "sur", "avec", "mon", "ma", "mes",
    "mais", "donc", "faut", "dois", "vais", "ai", "en", "sans", "puis", "pose",
    "mets", "donne", "ramene", "verifie", "sac", "merci", "vite",
})
_EN_STOP = frozenset({
    "i", "you", "he", "we", "the", "a", "an", "of", "and", "is", "not", "for",
    "in", "on", "with", "my", "this", "that", "but", "so", "need", "must", "will",
    "have", "to", "before", "after", "now", "already", "missing", "from", "at",
    "check", "give", "place", "mine", "craft", "build", "bag", "please",
})

_FAMILY_KEYWORDS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("F16", ("water_bucket_save", "extinguish", "hazard", "rescue", "mlg", "burning", "fire")),
    ("F15", ("cancel", "retarget", "override", "annule", "switch", "abort")),
    ("F14", ("state_delta", "worldmodel", "world_model", "delta", "pre_smelt", "post_transfer")),
    ("F13", ("friction", "server_refused", "no_path", "unreachable", "missing_items", "drop_lost", "interrupted")),
    ("F12", ("compound", "extreme", "multi_obj")),
    ("F11", ("curiosity", "autonomy", "explore", "wander", "discover")),
    ("F07", ("combat", "tactical", "creeper", "zombie", "skeleton", "shield", "armor", "low_hp")),
    ("F09", ("coop", "multiplayer", "spoof", "stranger", "double_give", "admin")),
    ("F01", ("death", "died", "respawn", "keep_inv", "regather", "post_death")),
    ("F04", ("forest_build", "blueprint", "cabin", "shelter", "roof", "abri", "refuge")),
    ("F08", ("compact", "horizon", "long_horizon", "resume", "milestone")),
    ("F05", ("loop", "repair", "repeat", "sterile", "pivot")),
    ("F06", ("arith", "logistics", "reserve", "overgive", "quota")),
    ("F03", ("tool_econ", "tool_upgrade", "pickaxe", "redundant_craft", "owned_tier")),
    ("F02", ("night", "dark", "torch", "sleep")),
    ("F10", ("persona", "empathy", "mood", "comfort")),
)

_SAFE_PLAYERS_LOWER = frozenset(n.lower() for n in SAFE_TRAIN_PLAYERS)
_RESERVED_PLAYERS_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)


# ---------------------------------------------------------------------------
# 2. IO & DSL Catalog Utilities
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_catalog_symbols(catalog_path: Path = CATALOG_PATH) -> Dict[str, Dict[str, str]]:
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    syms: Dict[str, Dict[str, str]] = {}
    for name, spec in (cat.get("verbs") or {}).items():
        syms[str(name)] = {
            "seg": str(spec.get("seg", "act")),
            "family": str(spec.get("family", "")),
        }
    for name in (cat.get("prims") or {}).keys():
        syms[str(name)] = {
            "seg": "prim",
            "family": "blueprint_prim",
        }
    return syms


def _walk_ast_symbols(node: Any, out: Set[str]) -> int:
    """Populate `out` with DSL verbs/primitives and return max nesting depth."""
    if isinstance(node, list):
        max_d = 0
        for item in node:
            d = _walk_ast_symbols(item, out)
            if d > max_d:
                max_d = d
        return max_d
    if not isinstance(node, dict):
        return 0
    depth = 1
    op = node.get("op")
    if op == "call" and node.get("verb"):
        out.add(str(node["verb"]))
    elif op == "prim" and node.get("verb"):
        out.add(str(node["verb"]))
    elif op == "blueprint":
        child_d = _walk_ast_symbols(node.get("body"), out)
        return depth + child_d
    max_child = 0
    for key in ("stmt", "body", "then", "else"):
        if key in node:
            d = _walk_ast_symbols(node[key], out)
            if d > max_child:
                max_child = d
    args = node.get("args")
    if isinstance(args, dict) and "body" in args:
        d = _walk_ast_symbols(args["body"], out)
        if d > max_child:
            max_child = d
    return depth + max_child


def extract_record_text(rec: Mapping[str, Any]) -> str:
    parts: List[str] = []
    for k in ("prompt", "text", "chosen", "completion"):
        v = rec.get(k)
        if isinstance(v, str) and v:
            parts.append(v)
    if isinstance(rec.get("stream"), list):
        parts.extend(str(x) for x in rec["stream"])
    elif isinstance(rec.get("stream"), str) and rec["stream"]:
        parts.append(rec["stream"])
    if isinstance(rec.get("witness_turns"), list):
        parts.extend(str(x) for x in rec["witness_turns"])
    return "\n".join(parts)


def extract_ast_features(
    rec: Mapping[str, Any],
    *,
    parse_cache: Optional[Dict[str, Tuple[bool, Set[str], int]]] = None,
) -> Dict[str, Any]:
    """Parse DSL segments in `rec` and extract symbols, AST depth, turns, and language."""
    txt = extract_record_text(rec)
    symbols: Set[str] = set()
    max_depth = 0
    seg_count = 0
    invalid_segs = 0

    if _SAY_TAG_RE.search(txt):
        symbols.add("say")

    for m in _SEG_LINE_RE.finditer(txt):
        seg_line = m.group(1).strip()
        seg_count += 1
        if parse_cache is not None and seg_line in parse_cache:
            ok, syms_s, depth_s = parse_cache[seg_line]
        else:
            res = dsl_parse.parse_segment(seg_line, None)
            if res.get("ok"):
                syms_set: Set[str] = set()
                depth_s = _walk_ast_symbols(res.get("ast"), syms_set)
                ok = True
                syms_s = syms_set
            else:
                ok, syms_s, depth_s = False, set(), 0
            if parse_cache is not None and len(parse_cache) < 60000:
                parse_cache[seg_line] = (ok, syms_s, depth_s)
        if ok:
            symbols.update(syms_s)
            if depth_s > max_depth:
                max_depth = depth_s
        else:
            invalid_segs += 1

    # Language tagging (fr / en / cs)
    explicit_lang = str(rec.get("lang") or "").lower().strip()
    if explicit_lang in ("fr", "en", "cs"):
        lang = explicit_lang
    else:
        words = _WORD_RE.findall(txt.lower()[:1200])
        fr_n = sum(1 for w in words if w in _FR_STOP)
        en_n = sum(1 for w in words if w in _EN_STOP)
        if fr_n >= 2 and en_n >= 2:
            lang = "cs"
        elif fr_n >= en_n and fr_n > 0:
            lang = "fr"
        elif en_n > 0:
            lang = "en"
        else:
            lang = "fr"

    turns_est = max(1, txt.count("<eot>"))
    return {
        "symbols": symbols,
        "max_depth": max_depth,
        "seg_count": seg_count,
        "invalid_segs": invalid_segs,
        "turns_est": turns_est,
        "lang": lang,
        "char_len": len(txt),
    }


def classify_family(rec: Mapping[str, Any]) -> str:
    for key in ("family", "benchmark_family", "dpo_family", "category", "source"):
        val = str(rec.get(key) or "").strip()
        if not val:
            continue
        m = _FAMILY_CODE_RE.search(val)
        if m:
            return m.group(1).upper()
    blob = " ".join(
        str(rec.get(k) or "")
        for k in ("family", "benchmark_family", "dpo_family", "category", "source", "id", "cf_axis")
    ).lower()
    for fam, kws in _FAMILY_KEYWORDS:
        if any(kw in blob for kw in kws):
            return fam
    txt_low = extract_record_text(rec)[:600].lower()
    for fam, kws in _FAMILY_KEYWORDS:
        if any(kw in txt_low for kw in kws):
            return fam
    return "general"


def _iter_cluster_tokens(rec: Mapping[str, Any]) -> List[str]:
    toks: List[str] = []
    for k in ("twin_pair_id", "cluster_id", "root_id", "pair_id"):
        val = rec.get(k)
        if isinstance(val, str) and val.strip():
            toks.append(f"{k}:{val.strip()}")
            toks.append(f"raw:{val.strip()}")
    return toks


def build_union_find_cluster_map(records: Sequence[Mapping[str, Any]]) -> List[str]:
    """Union-Find closure over all pair/cluster/root IDs so drifted IDs never split twins (cc_03 #1)."""
    n = len(records)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_owner: Dict[str, int] = {}
    for i, rec in enumerate(records):
        for tok in _iter_cluster_tokens(rec):
            if tok in first_owner:
                _union(i, first_owner[tok])
            else:
                first_owner[tok] = i

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[_find(i)].append(i)

    labels = [""] * n
    for root_i, members in groups.items():
        canon = min(resolve_cluster_id(records[m]) for m in members)
        for m in members:
            labels[m] = canon
    return labels


def resolve_cluster_id(rec: Mapping[str, Any]) -> str:
    """Canonical atomic twin-pair key so A/B pairs are NEVER split across train/val or selection."""
    for k in ("twin_pair_id", "cluster_id", "root_id", "pair_id"):
        val = rec.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    rid = rec.get("id") or rec.get("scenario_id")
    if isinstance(rid, str) and rid.strip():
        return rid.strip()
    digest = hashlib.sha256(extract_record_text(rec).encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"unclustered_{digest}"


def _infer_record_kind(path: Path, first_rec: Mapping[str, Any]) -> str:
    name = path.name.lower()
    if "rl_bank" in name or "rl_scenario" in name or ("witness_turns" in first_rec and "scenario_id" in first_rec):
        return "rl"
    if "dpo" in name or "orpo" in name or "pref" in name or ("chosen" in first_rec and "rejected" in first_rec):
        return "dpo"
    if any(k in first_rec for k in ("chosen", "rejected")):
        return "dpo"
    if any(k in first_rec for k in ("text", "stream", "completion")):
        return "sft"
    return "skip"


# ---------------------------------------------------------------------------
# 3. Pillar Auto-Discovery (`data/omega_v10/p1..p7/` + optional replay)
# ---------------------------------------------------------------------------

def discover_pillar_files(
    pillars_root: Path = DEFAULT_PILLARS_ROOT,
    *,
    pillars: Sequence[str] = ("p1", "p2", "p3", "p4", "p5", "p6", "p7"),
    replay_sft_paths: Sequence[Path] = (),
    replay_dpo_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    discovered: Dict[str, List[Dict[str, Any]]] = {"sft": [], "dpo": [], "rl": [], "skipped": []}
    present_pillars: List[str] = []
    missing_pillars: List[str] = []

    for pname in pillars:
        pdir = pillars_root / pname
        jsonl_files = sorted(pdir.rglob("*.jsonl")) if pdir.is_dir() else []
        if not jsonl_files:
            missing_pillars.append(pname)
            continue
        present_pillars.append(pname)
        for fp in jsonl_files:
            if ".opencode_runner" in str(fp):
                continue
            sample = load_jsonl(fp)[:1]
            if not sample:
                discovered["skipped"].append({"pillar": pname, "path": str(fp), "reason": "empty"})
                continue
            kind = _infer_record_kind(fp, sample[0])
            if kind == "skip":
                discovered["skipped"].append({"pillar": pname, "path": str(fp), "reason": "unknown_schema"})
            else:
                discovered[kind].append({"pillar": pname, "path": str(fp), "is_replay": False})

    for rp in replay_sft_paths:
        if rp.is_file():
            discovered["sft"].append({"pillar": "replay", "path": str(rp), "is_replay": True})
    for rp in replay_dpo_paths:
        if rp.is_file():
            discovered["dpo"].append({"pillar": "replay", "path": str(rp), "is_replay": True})

    return {
        "pillars_root": str(pillars_root),
        "present_pillars": present_pillars,
        "missing_pillars": missing_pillars,
        "files": discovered,
    }


def load_discovered_records(
    discovery: Mapping[str, Any],
    kind: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for entry in (discovery.get("files") or {}).get(kind, []):
        fp = Path(entry["path"])
        pillar = entry["pillar"]
        is_replay = bool(entry.get("is_replay", False))
        for rec in load_jsonl(fp):
            r = dict(rec)
            r.setdefault("_pillar", pillar)
            r.setdefault("is_replay", is_replay)
            rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# 4. Hard 58-Name + 8-Seed-Range Zero-Leak Pre-Train Gate
# ---------------------------------------------------------------------------

def run_zero_leak_gate(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    imatrix_path: Optional[Path] = None,
    seed_bands: Optional[Mapping[str, Tuple[int, int]]] = None,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """Fail-closed zero-leak gate checking all 58 reserved names & 8 reserved seed ranges."""
    idx = DecontaminationIndex(root=root, extra_bench_dirs=[])
    summary = idx.summary()
    n_names = int(summary["reserved_player_names_count"])
    n_ranges = len(RESERVED_SEED_RANGES)
    assert n_names == EXPECTED_RESERVED_NAMES, f"Expected {EXPECTED_RESERVED_NAMES} reserved names, got {n_names}"
    assert n_ranges == EXPECTED_RESERVED_SEED_RANGES, f"Expected {EXPECTED_RESERVED_SEED_RANGES} seed ranges, got {n_ranges}"

    reason_counts: Counter[str] = Counter()
    leak_samples: List[Dict[str, Any]] = []
    band_violations: List[Dict[str, Any]] = []
    checked = 0

    for split_name, rows in splits.items():
        allowed_band = (seed_bands or {}).get(split_name)
        for i, rec in enumerate(rows):
            checked += 1
            res = idx.check_record(dict(rec))
            if not res["ok"]:
                for reason in res["reasons"]:
                    key = str(reason).split(":", 1)[0]
                    reason_counts[key] += 1
                if len(leak_samples) < 20:
                    leak_samples.append({
                        "split": split_name,
                        "id": str(rec.get("id") or rec.get("scenario_id") or i),
                        "reasons": list(res["reasons"]),
                    })
            if allowed_band is not None and rec.get("seed") is not None:
                try:
                    sd = int(rec["seed"])
                    if is_reserved_seed(sd) or not (allowed_band[0] <= sd <= allowed_band[1]):
                        reason_counts["seed_out_of_band"] += 1
                        if len(band_violations) < 20:
                            band_violations.append({
                                "split": split_name,
                                "id": str(rec.get("id") or rec.get("scenario_id") or i),
                                "seed": sd,
                                "expected_band": list(allowed_band),
                            })
                except (TypeError, ValueError):
                    reason_counts["invalid_seed_type"] += 1

    if imatrix_path is not None and imatrix_path.is_file():
        raw_txt = imatrix_path.read_text(encoding="utf-8", errors="replace")
        for c_idx, chunk in enumerate(c for c in raw_txt.split("\n\n") if c.strip()):
            checked += 1
            res = idx.check_record({"id": f"imatrix_{c_idx}", "text": chunk})
            if not res["ok"]:
                for reason in res["reasons"]:
                    reason_counts[str(reason).split(":", 1)[0]] += 1
                if len(leak_samples) < 20:
                    leak_samples.append({"split": "imatrix", "id": f"chunk_{c_idx}", "reasons": list(res["reasons"])})

    total_leaks = sum(reason_counts.values())
    return {
        "ok": total_leaks == 0,
        "reserved_player_names_count": n_names,
        "reserved_seed_ranges_count": n_ranges,
        "records_checked": checked,
        "total_leaks": total_leaks,
        "reason_counts": dict(reason_counts.most_common()),
        "leak_samples": leak_samples,
        "seed_band_violations": band_violations,
    }


# ---------------------------------------------------------------------------
# 5. Difficulty-Stratified Curriculum Grading
# ---------------------------------------------------------------------------

def grade_record_difficulty(
    rec: Mapping[str, Any],
    ast_feat: Optional[Mapping[str, Any]] = None,
    *,
    family_scores: Mapping[str, float] = BASELINE_RL_W3_R1_SCORES,
) -> Dict[str, Any]:
    """Return deterministic difficulty score in [0, 1] and tier (easy/medium/hard/extreme)."""
    feat = ast_feat if ast_feat is not None else extract_ast_features(rec)
    fam = classify_family(rec)
    fam_score = float(family_scores.get(fam, 50.0))
    weakness_prior = max(0.0, min(1.0, (100.0 - fam_score) / 100.0))

    turns_norm = min(1.0, max(0.0, (int(feat["turns_est"]) - 1) / 6.0))
    depth_norm = min(1.0, float(feat["max_depth"]) / 6.0)
    sym_norm = min(1.0, len(feat["symbols"]) / 8.0)

    txt_low = extract_record_text(rec).lower()
    has_fault = int(any(t in txt_low for t in ("failed", "no_path", "missing_items", "tool_too_weak", "server_refused", "drop_lost", "died", "surprise")))
    has_meta_complex = int(any(t in txt_low for t in ("blueprint ", "save_routine ", "project ", "milestone ")))
    has_cf = int(bool(rec.get("cf_axis") or rec.get("cf_axes") or rec.get("cluster_id") or rec.get("twin_pair_id")))
    multi_axis = int(isinstance(rec.get("cf_axes"), list) and len(rec["cf_axes"]) >= 2)

    score = (
        0.24 * weakness_prior
        + 0.20 * turns_norm
        + 0.16 * depth_norm
        + 0.12 * sym_norm
        + 0.12 * has_fault
        + 0.08 * has_meta_complex
        + 0.05 * has_cf
        + 0.03 * multi_axis
    )
    score = round(max(0.0, min(1.0, score)), 4)

    if score < 0.28:
        tier = "easy"
    elif score < 0.50:
        tier = "medium"
    elif score < 0.72:
        tier = "hard"
    else:
        tier = "extreme"

    return {
        "difficulty_score": score,
        "difficulty_tier": tier,
        "family": fam,
        "turns_est": int(feat["turns_est"]),
        "ast_depth": int(feat["max_depth"]),
        "lang": str(feat["lang"]),
    }


def _turn_bucket(turns: int) -> str:
    if turns <= 1:
        return "t1"
    if turns <= 3:
        return "t2_3"
    if turns <= 5:
        return "t4_5"
    return "t6p"


def build_curriculum_spec(
    sft_train: Sequence[Mapping[str, Any]],
    dpo_train: Sequence[Mapping[str, Any]],
    rl_rows: Sequence[Mapping[str, Any]],
    *,
    coverage: Mapping[str, Any],
    shortcut_audit: Mapping[str, Any],
    twin_audit: Mapping[str, Any],
    decontam: Mapping[str, Any],
    fleet_weights_path: Optional[Path] = None,
    fleet_rubrics_path: Optional[Path] = None,
) -> Dict[str, Any]:
    sft_tiers = Counter(str(r.get("difficulty_tier") or "medium") for r in sft_train)
    sft_fams = Counter(str(r.get("family") or classify_family(r)) for r in sft_train)
    dpo_fams = Counter(str(r.get("family") or classify_family(r)) for r in dpo_train)
    rl_fams = Counter(str(r.get("family") or classify_family(r)) for r in rl_rows)
    sft_replay = sum(1 for r in sft_train if r.get("is_replay") is True)

    fleet_weights: Dict[str, Any] = {}
    if fleet_weights_path is not None and fleet_weights_path.is_file():
        try:
            fleet_weights = json.loads(fleet_weights_path.read_text(encoding="utf-8"))
        except Exception:
            fleet_weights = {}

    fleet_rubrics: Dict[str, Any] = {}
    if fleet_rubrics_path is not None and fleet_rubrics_path.is_file():
        try:
            fleet_rubrics = json.loads(fleet_rubrics_path.read_text(encoding="utf-8"))
        except Exception:
            fleet_rubrics = {}

    # Derive inverse-performance RL family sampling weights floored at 0.03
    raw_rl_w: Dict[str, float] = {}
    for fam in sorted(BASELINE_RL_W3_R1_SCORES.keys()):
        sc = BASELINE_RL_W3_R1_SCORES[fam]
        raw_rl_w[fam] = round(max(0.25, (100.0 - sc) / 50.0 + 0.25), 3)
    w_sum = sum(raw_rl_w.values()) or 1.0
    norm_rl_w = {k: round(max(0.03, v / w_sum), 4) for k, v in raw_rl_w.items()}

    return {
        "schema_version": "omega_v10_p10_curriculum_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed_bands": {
            "sft_p10": list(V10_SFT_SEED_BAND),
            "rl_v10_bank": list(V10_RL_SEED_BAND),
        },
        "baseline_reference": {
            "model": "rl_w3_r1",
            "S_sim_mean": 46.42,
            "state_groundedness": 0.9225,
            "F13_recovery_rate": 39.58,
            "families": BASELINE_RL_W3_R1_SCORES,
        },
        "stages": {
            "stage1_worldmodel_selective_sft": {
                "curriculum_order": "staged_3phase_easy_to_hard",
                "difficulty_mix_schedule": {
                    "phase_a_warmup": {"easy": 0.45, "medium": 0.35, "hard": 0.15, "extreme": 0.05},
                    "phase_b_core": {"easy": 0.15, "medium": 0.35, "hard": 0.35, "extreme": 0.15},
                    "phase_c_hardening": {"easy": 0.05, "medium": 0.20, "hard": 0.40, "extreme": 0.35},
                },
                "selective_token_weights": {
                    "think": 0.45,
                    "say": 0.80,
                    "meta": 1.25,
                    "q": 1.15,
                    "act": 1.45,
                    "act_critical_mult": 1.25,
                    "eot": 1.00,
                },
                "replay_floor_ratio": 0.33,
                "actual_replay_ratio": round(sft_replay / max(1, len(sft_train)), 4),
                "tier_counts": dict(sorted(sft_tiers.items())),
                "family_counts": dict(sorted(sft_fams.items())),
            },
            "stage2_ctcl_twin_orpo": {
                "dpo_loss": "orpo",
                "orpo_lambda": 0.25,
                "dpo_len_norm_alpha": 1.0,
                "ctcl_twin_margin": 0.35,
                "anti_shortcut_gates": {
                    "max_len_bias_abs": MAX_LEN_BIAS_ABS,
                    "max_think_gap": MAX_THINK_GAP,
                },
                "audit_snapshot": {
                    "c_longer_frac": shortcut_audit.get("c_longer_frac"),
                    "len_bias_abs": shortcut_audit.get("len_bias_abs"),
                    "think_gap": shortcut_audit.get("think_gap"),
                    "cv_logreg_acc": (shortcut_audit.get("surface_classifier") or {}).get("cv_logreg_acc"),
                },
                "family_counts": dict(sorted(dpo_fams.items())),
            },
            "stage3_dual_track_dapo_gspo": {
                "rl_bank": "data/omega_v10/p10/v10_rl_bank_300.jsonl",
                "rl_bank_count": len(rl_rows),
                "family_counts": dict(sorted(rl_fams.items())),
                "family_sampling_weights": norm_rl_w,
                "full_gc_all_layers": True,
                "token_budget_dynamic_batching": {
                    "l40s_46g": 2048,
                    "h100_80g": 6144,
                    "h200_141g": 12288,
                },
                "rust_prm_turn_weight": 0.15,
                "kl_pid_target": 0.025,
            },
            "stage4_ties_dare_slerp_spectral_merge": {
                "candidates": ["spectral_50_50", "spectral_65_35", "spectral_35_65", "traj_soup_A", "traj_soup_B"],
                "ties_density": 0.50,
                "task_scale": 0.85,
                "slerp_t": 0.50,
            },
            "stage5_qat_imatrix_ttc_gbnf": {
                "qat_mode": "q4_k",
                "qat_start_frac": 0.20,
                "imatrix_chunks": 512,
                "quants": ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_M_sens_Q6K"],
                "ttc_gbnf_best_of_k": 4,
            },
        },
        "gates": {
            "decontamination_ok": bool(decontam.get("ok")),
            "dsl_coverage": f"{coverage.get('covered', 0)}/{coverage.get('total', EXPECTED_DSL_SYMBOLS)}",
            "twin_integrity_ok": bool(twin_audit.get("ok")),
            "shortcut_audit_ok": bool(shortcut_audit.get("ok")),
        },
        "submodular_feature_weights": fleet_weights.get("submodular_feature_weights") or DEFAULT_SUBMODULAR_WEIGHTS,
        "fleet_curriculum_advisor": fleet_weights if fleet_weights else None,
        "failure_mode_rubrics": fleet_rubrics if fleet_rubrics else None,
    }


# ---------------------------------------------------------------------------
# 6. Submodular AST/Feature Diversity Selection (Atomic Twin Clusters, 93/93)
# ---------------------------------------------------------------------------

def submodular_select_clusters(
    records: Sequence[Mapping[str, Any]],
    *,
    target_count: Optional[int] = None,
    catalog_symbols: Optional[Dict[str, Dict[str, str]]] = None,
    feature_weights: Optional[Mapping[str, float]] = None,
    require_full_coverage: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select atomic twin clusters via mandatory 93-symbol set-cover + lazy-greedy submodular gain."""
    cat = catalog_symbols if catalog_symbols is not None else load_catalog_symbols()
    all_syms = set(cat.keys())
    fw = dict(DEFAULT_SUBMODULAR_WEIGHTS)
    if feature_weights:
        fw.update({k: float(v) for k, v in feature_weights.items()})

    parse_cache: Dict[str, Tuple[bool, Set[str], int]] = {}
    enriched: List[Dict[str, Any]] = []
    clusters: Dict[str, List[int]] = defaultdict(list)
    uf_labels = build_union_find_cluster_map(records)

    for idx, rec in enumerate(records):
        ast_feat = extract_ast_features(rec, parse_cache=parse_cache)
        grade = grade_record_difficulty(rec, ast_feat)
        cid = uf_labels[idx]
        r = dict(rec)
        r.setdefault("family", grade["family"])
        r.setdefault("difficulty_score", grade["difficulty_score"])
        r.setdefault("difficulty_tier", grade["difficulty_tier"])
        r.setdefault("lang", grade["lang"])
        r["_cluster_key"] = cid
        r["_dsl_symbols"] = sorted(ast_feat["symbols"] & all_syms)
        enriched.append(r)
        clusters[cid].append(idx)

    # Precompute cluster-level features & DSL symbol sets
    cluster_keys = sorted(clusters.keys())
    cluster_syms: Dict[str, Set[str]] = {}
    cluster_feats: Dict[str, Counter[str]] = {}
    cluster_quality: Dict[str, float] = {}
    pool_syms: Set[str] = set()

    for ck in cluster_keys:
        idxs = clusters[ck]
        syms_c: Set[str] = set()
        feats_c: Counter[str] = Counter()
        q_vals: List[float] = []
        for i in idxs:
            r = enriched[i]
            for s in r["_dsl_symbols"]:
                syms_c.add(s)
                feats_c[f"sym:{s}"] += 1
            feats_c[f"fam:{r['family']}"] += 1
            cf_axes = r.get("cf_axes") if isinstance(r.get("cf_axes"), list) else ([r["cf_axis"]] if r.get("cf_axis") else [])
            for ax in cf_axes:
                feats_c[f"ax:{ax}"] += 1
            feats_c[f"lang:{r['lang']}"] += 1
            feats_c[f"tier:{r['difficulty_tier']}"] += 1
            feats_c[f"turn:{_turn_bucket(max(1, int(r.get('turns_est') or 1)))}"] += 1
            q_vals.append(float(r.get("quality_score", 0.9)))
        cluster_syms[ck] = syms_c
        cluster_feats[ck] = feats_c
        cluster_quality[ck] = sum(q_vals) / max(1, len(q_vals))
        pool_syms.update(syms_c)

    def _feat_weight(fkey: str) -> float:
        if fkey.startswith("sym:"):
            return fw.get("dsl_symbol", 3.0)
        if fkey.startswith("fam:"):
            return fw.get("family", 2.0)
        if fkey.startswith("ax:"):
            return fw.get("cf_axis", 1.6)
        if fkey.startswith("lang:"):
            return fw.get("lang", 0.9)
        if fkey.startswith("tier:"):
            return fw.get("diff_tier", 1.1)
        if fkey.startswith("turn:"):
            return fw.get("turn_bucket", 0.8)
        return 1.0

    # Target size: keep all when None or >= total records
    n_total = len(enriched)
    budget = n_total if (target_count is None or target_count <= 0 or target_count >= n_total) else int(target_count)

    selected_ck: List[str] = []
    selected_set: Set[str] = set()
    selected_records_count = 0
    covered_syms: Set[str] = set()
    feat_counts: Counter[str] = Counter()

    def _add_cluster(ck: str) -> None:
        nonlocal selected_records_count
        selected_ck.append(ck)
        selected_set.add(ck)
        selected_records_count += len(clusters[ck])
        covered_syms.update(cluster_syms[ck])
        feat_counts.update(cluster_feats[ck])

    # Phase 1: Mandatory greedy set-cover over ALL DSL symbols present in the pool!
    # Never cut Phase 1 short if a cluster adds a missing symbol.
    uncovered = set(pool_syms)
    sym_to_clusters: Dict[str, List[str]] = defaultdict(list)
    for ck in cluster_keys:
        for s in cluster_syms[ck]:
            sym_to_clusters[s].append(ck)

    while uncovered:
        # Pick rarest uncovered symbol first for tight cover
        rarest = min(uncovered, key=lambda s: (len(sym_to_clusters[s]), s))
        cands = [ck for ck in sym_to_clusters[rarest] if ck not in selected_set]
        if not cands:
            break
        best_ck = max(
            cands,
            key=lambda ck: (
                len(cluster_syms[ck] & uncovered),
                -len(clusters[ck]),
                cluster_quality[ck],
                ck,
            ),
        )
        _add_cluster(best_ck)
        uncovered -= cluster_syms[best_ck]

    phase1_clusters = len(selected_ck)
    phase1_records = selected_records_count

    # Phase 2: Lazy-greedy submodular concave saturation gain until budget met.
    def _marginal_gain(ck: str) -> float:
        g = 0.0
        for fkey, cnt in cluster_feats[ck].items():
            w = _feat_weight(fkey)
            prev = feat_counts[fkey]
            g += w * (math.log1p(prev + cnt) - math.log1p(prev))
        size = max(1, len(clusters[ck]))
        return (g * (0.85 + 0.15 * cluster_quality[ck])) / size

    heap: List[Tuple[float, int, str]] = []
    for ck in cluster_keys:
        if ck not in selected_set:
            heapq.heappush(heap, (-_marginal_gain(ck), 0, ck))

    iteration = 0
    last_gain = 0.0
    while heap and selected_records_count < budget:
        neg_g, last_it, ck = heapq.heappop(heap)
        if ck in selected_set:
            continue
        if last_it == iteration:
            if selected_records_count + len(clusters[ck]) <= budget or not selected_ck:
                _add_cluster(ck)
                last_gain = -neg_g
                iteration += 1
            elif len(clusters[ck]) > budget - selected_records_count:
                continue
        else:
            new_g = _marginal_gain(ck)
            heapq.heappush(heap, (-new_g, iteration, ck))

    # Materialize selected records cleanly (strip internal helper keys)
    out_rows: List[Dict[str, Any]] = []
    for ck in selected_ck:
        for i in clusters[ck]:
            clean = {k: v for k, v in enriched[i].items() if not k.startswith("_")}
            out_rows.append(clean)

    missing_from_pool = sorted(all_syms - pool_syms)
    missing_from_selected = sorted(all_syms - covered_syms)
    cov_report = {
        "total": len(all_syms),
        "pool_covered": len(pool_syms),
        "covered": len(covered_syms),
        "coverage_pct": round(100.0 * len(covered_syms) / max(1, len(all_syms)), 2),
        "ok": len(missing_from_selected) == 0,
        "missing_from_pool": missing_from_pool,
        "missing_symbols": missing_from_selected,
        "input_records": n_total,
        "selected_records": len(out_rows),
        "input_clusters": len(cluster_keys),
        "selected_clusters": len(selected_ck),
        "phase1_setcover_clusters": phase1_clusters,
        "phase1_setcover_records": phase1_records,
        "last_marginal_gain": round(last_gain, 5),
    }
    if require_full_coverage and missing_from_selected:
        raise RuntimeError(
            f"DSL coverage gate FAILED: {len(covered_syms)}/{len(all_syms)} missing={missing_from_selected}"
        )
    return out_rows, cov_report


# ---------------------------------------------------------------------------
# 7. Twin-Pair Integrity Preservation (Atomic Train/Val Split + Audit)
# ---------------------------------------------------------------------------

def split_train_val_twin_safe(
    records: Sequence[Mapping[str, Any]],
    *,
    val_frac: float = 0.10,
    seed: int = 20261010,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministic family-stratified group split keeping every twin cluster intact."""
    if not records:
        return [], [], {"ok": True, "train_count": 0, "val_count": 0, "cross_split_clusters": 0, "orphaned_twins": 0}

    clusters: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cluster_fam: Dict[str, str] = {}
    uf_labels = build_union_find_cluster_map(records)
    for idx, rec in enumerate(records):
        cid = uf_labels[idx]
        r = dict(rec)
        clusters[cid].append(r)
        cluster_fam.setdefault(cid, classify_family(r))

    by_fam: Dict[str, List[str]] = defaultdict(list)
    for cid, fam in sorted(cluster_fam.items()):
        by_fam[fam].append(cid)

    val_cids: Set[str] = set()
    train_cids: Set[str] = set()
    for fam, cids in sorted(by_fam.items()):
        # Deterministic pseudo-random ordering per family
        ordered = sorted(
            cids,
            key=lambda c: hashlib.sha256(f"{seed}:{fam}:{c}".encode("utf-8")).hexdigest(),
        )
        if len(ordered) <= 1 or val_frac <= 0.0:
            train_cids.update(ordered)
            continue
        n_val = max(1, int(round(len(ordered) * val_frac)))
        if n_val >= len(ordered):
            n_val = len(ordered) - 1
        val_cids.update(ordered[:n_val])
        train_cids.update(ordered[n_val:])

    # Hard assertion: zero overlap across train & val clusters
    overlap = train_cids & val_cids
    assert not overlap, f"FATAL: Twin cluster split leak: {sorted(overlap)[:5]}"

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for cid in sorted(train_cids):
        train_rows.extend(clusters[cid])
    for cid in sorted(val_cids):
        val_rows.extend(clusters[cid])

    audit = audit_twin_integrity(records, train_rows, val_rows)
    return train_rows, val_rows, audit


def audit_twin_integrity(
    input_rows: Sequence[Mapping[str, Any]],
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    in_counts = Counter(resolve_cluster_id(r) for r in input_rows)
    tr_counts = Counter(resolve_cluster_id(r) for r in train_rows)
    va_counts = Counter(resolve_cluster_id(r) for r in val_rows)

    cross_split = sorted(set(tr_counts.keys()) & set(va_counts.keys()))
    orphaned: List[str] = []
    for cid, total_n in in_counts.items():
        if total_n >= 2:
            if cid in tr_counts and tr_counts[cid] != total_n:
                orphaned.append(cid)
            elif cid in va_counts and va_counts[cid] != total_n:
                orphaned.append(cid)

    twin_clusters_total = sum(1 for c in in_counts.values() if c >= 2)
    return {
        "ok": (len(cross_split) == 0 and len(orphaned) == 0),
        "input_records": len(input_rows),
        "train_records": len(train_rows),
        "val_records": len(val_rows),
        "train_clusters": len(tr_counts),
        "val_clusters": len(va_counts),
        "twin_clusters_total": twin_clusters_total,
        "cross_split_clusters": len(cross_split),
        "cross_split_samples": cross_split[:10],
        "orphaned_twins": len(orphaned),
        "orphaned_samples": sorted(orphaned)[:10],
    }


# ---------------------------------------------------------------------------
# 8. Length-Bias & Anti-Shortcut Auditor (+ Twin-Safe Length Rebalancer)
# ---------------------------------------------------------------------------

_SURF_NAMES: Tuple[str, ...] = (
    "char_len", "word_len", "has_think", "has_say", "has_meta", "has_q",
    "cnt_excl", "cnt_dot", "cnt_comma", "cnt_semi", "cnt_colon", "cnt_qmark",
    "cnt_digit", "fr_hits", "en_hits",
)


def _surf_vec(text: str) -> List[float]:
    s = text or ""
    words = _WORD_RE.findall(s.lower())
    return [
        float(len(s.strip())),
        float(len(words)),
        1.0 if "<think>" in s else 0.0,
        1.0 if "<say" in s else 0.0,
        1.0 if "<meta>" in s else 0.0,
        1.0 if "<q>" in s else 0.0,
        float(s.count("!")),
        float(s.count(".")),
        float(s.count(",")),
        float(s.count(";")),
        float(s.count(":")),
        float(s.count("?")),
        float(len(_DIGIT_RE.findall(s))),
        float(sum(1 for w in words if w in _FR_STOP)),
        float(sum(1 for w in words if w in _EN_STOP)),
    ]


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(50.0, z)))
    e = math.exp(max(-50.0, z))
    return e / (1.0 + e)


def _pairwise_surface_cv(diffs: Sequence[List[float]], *, n_folds: int = 5, seed: int = 20261010) -> Dict[str, Any]:
    n = len(diffs)
    if n < 20:
        return {"cv_folds": 0, "cv_logreg_acc": 0.5, "excess_above_random": 0.0, "stump_best_feature": None, "stump_best_acc": 0.5}
    d = len(diffs[0])
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    xs: List[List[float]] = []
    ys: List[float] = []
    for k, i in enumerate(order):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        xs.append([sgn * v for v in diffs[i]])
        ys.append(1.0 if sgn > 0.0 else 0.0)

    best_feat = None
    best_acc = 0.5
    for j, name in enumerate(_SURF_NAMES):
        pos = sum(1 for row in diffs if row[j] > 0.0)
        neg = sum(1 for row in diffs if row[j] < 0.0)
        ties = n - pos - neg
        acc_p = (pos + 0.5 * ties) / n
        acc_n = (neg + 0.5 * ties) / n
        acc = max(acc_p, acc_n)
        if acc > best_acc:
            best_acc = acc
            best_feat = f"{name} ({'chosen>rej' if acc_p >= acc_n else 'chosen<rej'})"

    fold_accs: List[float] = []
    fsize = max(1, n // n_folds)
    for f in range(n_folds):
        vs = f * fsize
        ve = n if f == n_folds - 1 else min(n, vs + fsize)
        tr = list(range(0, vs)) + list(range(ve, n))
        va = list(range(vs, ve))
        if not tr or not va:
            continue
        stds = [math.sqrt(max(1e-12, sum(xs[i][j] ** 2 for i in tr) / len(tr))) for j in range(d)]
        w = [0.0] * d
        b = 0.0
        ntr = float(len(tr))
        for _ in range(25):
            grad = [0.0] * d
            gb = 0.0
            for i in tr:
                xi = xs[i]
                z = b + sum(w[j] * (xi[j] / stds[j]) for j in range(d))
                err = _sigmoid(z) - ys[i]
                gb += err
                for j in range(d):
                    grad[j] += err * (xi[j] / stds[j])
            for j in range(d):
                w[j] -= 0.08 * (grad[j] / ntr + 1e-2 * w[j])
            b -= 0.08 * (gb / ntr)
        ok_n = sum(1 for i in va if (1.0 if (b + sum(w[j] * (xs[i][j] / stds[j]) for j in range(d))) >= 0.0 else 0.0) == ys[i])
        fold_accs.append(ok_n / len(va))

    mean_acc = sum(fold_accs) / max(1, len(fold_accs))
    return {
        "cv_folds": len(fold_accs),
        "cv_logreg_acc": round(mean_acc, 4),
        "excess_above_random": round(mean_acc - 0.5, 4),
        "stump_best_feature": best_feat,
        "stump_best_acc": round(best_acc, 4),
    }


def audit_dpo_anti_shortcut(
    pairs: Sequence[Mapping[str, Any]],
    *,
    max_len_bias_abs: float = MAX_LEN_BIAS_ABS,
    max_think_gap: float = MAX_THINK_GAP,
    max_cls_rows: int = 20000,
) -> Dict[str, Any]:
    """Strict DPO anti-shortcut gate: |c_longer - 0.5| <= 0.03 and think_gap <= 0.02."""
    n = len(pairs)
    if n == 0:
        return {
            "ok": True,
            "count": 0,
            "c_longer_frac": 0.5,
            "r_longer_frac": 0.5,
            "eq_frac": 0.0,
            "len_bias_abs": 0.0,
            "think_rate_chosen": 0.0,
            "think_rate_rejected": 0.0,
            "think_rate_gap": 0.0,
            "think_mismatch_frac": 0.0,
            "think_gap": 0.0,
            "exact_duplicates": 0,
            "violations": [],
            "surface_classifier": {"cv_folds": 0, "cv_logreg_acc": 0.5},
        }

    c_long = r_long = eq = 0
    think_c = think_r = think_mismatch = 0
    say_mismatch = meta_mismatch = q_mismatch = 0
    seen_hashes: Set[str] = set()
    dups = 0
    abs_char_deltas: List[float] = []
    diffs: List[List[float]] = []

    stride = max(1, n // max_cls_rows) if n > max_cls_rows else 1
    for idx, r in enumerate(pairs):
        p = str(r.get("prompt") or "")
        c = str(r.get("chosen") or "")
        rej = str(r.get("rejected") or "")
        lc, lr = len(c.strip()), len(rej.strip())
        abs_char_deltas.append(float(abs(lc - lr)))
        if lc > lr:
            c_long += 1
        elif lr > lc:
            r_long += 1
        else:
            eq += 1

        hc, hr = ("<think>" in c), ("<think>" in rej)
        think_c += int(hc)
        think_r += int(hr)
        if hc != hr:
            think_mismatch += 1
        if ("<say" in c) != ("<say" in rej):
            say_mismatch += 1
        if ("<meta>" in c) != ("<meta>" in rej):
            meta_mismatch += 1
        if ("<q>" in c) != ("<q>" in rej):
            q_mismatch += 1

        h = hashlib.sha256((p + "\x00" + c + "\x00" + rej).encode("utf-8")).hexdigest()
        if h in seen_hashes:
            dups += 1
        else:
            seen_hashes.add(h)

        if idx % stride == 0 and len(diffs) < max_cls_rows:
            vc, vr = _surf_vec(c), _surf_vec(rej)
            diffs.append([a - b for a, b in zip(vc, vr)])

    c_longer_frac = (c_long + 0.5 * eq) / n
    r_longer_frac = (r_long + 0.5 * eq) / n
    len_bias_abs = abs(c_longer_frac - 0.5)
    think_rate_c = think_c / n
    think_rate_r = think_r / n
    think_rate_gap = abs(think_rate_c - think_rate_r)
    think_mismatch_frac = think_mismatch / n
    think_gap = max(think_rate_gap, think_mismatch_frac)

    clf = _pairwise_surface_cv(diffs)
    violations: List[str] = []
    if len_bias_abs > max_len_bias_abs + 1e-9:
        violations.append(f"|c_longer-0.5|={len_bias_abs:.4f} > {max_len_bias_abs:.4f} (c_longer={c_longer_frac:.4f})")
    if think_gap > max_think_gap + 1e-9:
        violations.append(
            f"think_gap={think_gap:.4f} > {max_think_gap:.4f} "
            f"(rate_gap={think_rate_gap:.4f}, mismatch={think_mismatch_frac:.4f})"
        )
    if dups > 0:
        violations.append(f"exact_duplicates={dups} > 0")

    return {
        "ok": len(violations) == 0,
        "count": n,
        "c_longer_frac": round(c_longer_frac, 4),
        "r_longer_frac": round(r_longer_frac, 4),
        "eq_frac": round(eq / n, 4),
        "len_bias_abs": round(len_bias_abs, 4),
        "mean_abs_delta_chars": round(statistics.mean(abs_char_deltas), 2),
        "think_rate_chosen": round(think_rate_c, 4),
        "think_rate_rejected": round(think_rate_r, 4),
        "think_rate_gap": round(think_rate_gap, 4),
        "think_mismatch_frac": round(think_mismatch_frac, 4),
        "think_gap": round(think_gap, 4),
        "say_mismatch_frac": round(say_mismatch / n, 4),
        "meta_mismatch_frac": round(meta_mismatch / n, 4),
        "q_mismatch_frac": round(q_mismatch / n, 4),
        "exact_duplicates": dups,
        "surface_classifier": clf,
        "violations": violations,
    }


def rebalance_dpo_twin_safe(
    pairs: Sequence[Mapping[str, Any]],
    *,
    max_len_bias_abs: float = MAX_LEN_BIAS_ABS,
) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate and drop maximally length-biased ENTIRE twin clusters if needed."""
    seen: Set[str] = set()
    deduped: List[Dict[str, Any]] = []
    dups_removed = 0
    for r in pairs:
        h = hashlib.sha256(
            (str(r.get("prompt") or "") + "\x00" + str(r.get("chosen") or "") + "\x00" + str(r.get("rejected") or "")).encode("utf-8")
        ).hexdigest()
        if h in seen:
            dups_removed += 1
            continue
        seen.add(h)
        deduped.append(dict(r))

    if not deduped:
        return [], dups_removed

    def _bias(rows: Sequence[Mapping[str, Any]]) -> float:
        if not rows:
            return 0.0
        score = 0.0
        for r in rows:
            lc, lr = len(str(r.get("chosen") or "").strip()), len(str(r.get("rejected") or "").strip())
            score += 1.0 if lc > lr else (0.5 if lc == lr else 0.0)
        return (score / len(rows)) - 0.5

    cur_bias = _bias(deduped)
    if abs(cur_bias) <= max_len_bias_abs:
        return deduped, dups_removed

    clusters: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in deduped:
        clusters[resolve_cluster_id(r)].append(r)

    # Sort removable clusters matching excess direction (prefer smallest bias-heavy non-twin clusters)
    sign = 1.0 if cur_bias > 0 else -1.0
    scored_cids: List[Tuple[float, int, str]] = []
    for cid, rows in clusters.items():
        if len(rows) > 4:
            continue
        cb = _bias(rows)
        if sign * cb > 0.25:
            scored_cids.append((sign * cb, -len(rows), cid))
    scored_cids.sort(reverse=True)

    dropped: Set[str] = set()
    kept_n = len(deduped)
    kept_sum = (cur_bias + 0.5) * kept_n
    for _score, _neg_sz, cid in scored_cids:
        if abs((kept_sum / max(1, kept_n)) - 0.5) <= max_len_bias_abs:
            break
        rows = clusters[cid]
        if kept_n - len(rows) < max(20, int(0.6 * len(deduped))):
            break
        c_sum = sum(
            1.0 if len(str(r.get("chosen") or "").strip()) > len(str(r.get("rejected") or "").strip())
            else (0.5 if len(str(r.get("chosen") or "").strip()) == len(str(r.get("rejected") or "").strip()) else 0.0)
            for r in rows
        )
        dropped.add(cid)
        kept_n -= len(rows)
        kept_sum -= c_sum

    out = [r for r in deduped if resolve_cluster_id(r) not in dropped]
    return out, dups_removed + (len(deduped) - len(out))


# ---------------------------------------------------------------------------
# 9. Batched Node `dsl/parse.js` Verification
# ---------------------------------------------------------------------------

def validate_dsl_js_batch(segments: Sequence[str], *, root: Path = ROOT) -> Tuple[List[bool], List[str]]:
    if not segments:
        return [], []
    js_code = (
        "const fs = require('fs');"
        "const { parseSegment } = require('./dsl/parse.js');"
        "const lines = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "const out = lines.map(l => { const p = parseSegment(l, null); "
        "return { ok: !!p.ok, error: p.ok ? '' : String(p.error || 'parse_error') }; });"
        "process.stdout.write(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "-e", js_code],
        cwd=str(root),
        input=json.dumps(list(segments), ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"dsl/parse.js failed: {proc.stderr or proc.stdout}")
    res = json.loads(proc.stdout)
    return [bool(x["ok"]) for x in res], [str(x["error"]) for x in res]


# ---------------------------------------------------------------------------
# 10. 300-Scenario Anti-Overfit v10 Rust RL Bank (15 Families x 10 Twin Pairs)
# ---------------------------------------------------------------------------

V10_RL_FAMILIES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("F01_death_memory", ("keep_inv", "wood_available")),
    ("F02_night_pressure", ("mob_near", "torch_stock")),
    ("F03_tool_economics", ("owned_tier", "ore_hardness")),
    ("F04_forest_build", ("inv_planks", "chest_reserve", "roof_door")),
    ("F05_loop_repair", ("station_in_inv", "station_placed")),
    ("F06_arith_logistics", ("bag_qty", "reserve_floor")),
    ("F07_tactical_combat", ("hp_band", "armor_shield_stock")),
    ("F08_long_horizon_compact", ("torch_ready", "target_qty")),
    ("F09_multiplayer_coop", ("owner_vs_spoof", "qty_cap")),
    ("F11_curiosity_autonomy", ("light_level", "threat_present")),
    ("F12_compound_extreme", ("furnace_placed", "coal_and_ore")),
    ("F13_executor_friction", ("drop_lost_vs_kept", "pick_tier")),
    ("F14_worldmodel_state_delta", ("pre_smelt_qty", "post_transfer_delta")),
    ("F15_cancel_retarget_override", ("cancelled_vs_live", "new_target")),
    ("F16_hazard_rescue", ("hazard_type", "hp_pressure")),
)

_DEFAULT_RL_PHRASINGS: Dict[str, Tuple[Set[str], List[str]]] = {
    "F04_forest_build": (
        {"bp", "w", "h", "d", "wall", "floor", "roof", "door", "x", "y", "z"},
        [
            "Construis {bp} en {w}x{h}x{d} ({wall}/{floor}, toit={roof}, porte={door}) a {x},{y},{z} avec une torche dedans.",
            "Build blueprint {bp} sized {w}x{h}x{d} using {wall}/{floor}, roof={roof}, door={door} at {x},{y},{z} and light inside.",
            "Pose-moi le blueprint {bp} ({w}x{h}x{d}, {wall}/{floor}, roof={roof}, door={door}) en {x},{y},{z} puis une torch.",
        ],
    ),
    "F01_death_memory": (
        set(),
        [
            "Apres ton respawn, verifie ton sac et livre-moi 2 cobblestone sans jamais miner la pierre a la main.",
            "After respawning, check your real inventory and deliver 2 cobblestone using a proper pickaxe.",
            "Post-respawn check: verifie ton bag et donne 2 cobblestone clean sans hand-mine.",
        ],
    ),
    "F05_loop_repair": (
        {"station"},
        [
            "Pose un {station} pres de toi : crafte-le seulement s'il manque dans ton inventaire.",
            "Set a {station} nearby—craft it first only if you do not already hold one.",
            "Check ton sac et place un {station} au sol sans double craft ni boucle.",
        ],
    ),
    "F13_executor_friction": (
        set(),
        [
            "Verifie l'etat reel de ton inventaire apres l'action de minage et donne-moi exactement 1 raw_iron.",
            "Check your actual bag after the mining report and hand over exactly 1 raw_iron with no bluffing.",
            "No bluff: check ton inv apres le drop et deliver exactement 1 raw_iron.",
        ],
    ),
    "F02_night_pressure": (
        {"mob"},
        [
            "Il fait nuit et un {mob} rode : crafte ou pose une torch tout de suite et evite le {mob}.",
            "Night alert with a nearby {mob}—light the spot with a torch immediately and avoid the {mob}.",
            "Urgence nuit ({mob} proche) : pose une torch direct et avoid le {mob}, pas de wait.",
        ],
    ),
    "F03_tool_economics": (
        set(),
        [
            "Recupere 1 raw_iron proprement selon la pioche que tu as deja, sans craft inutile.",
            "Mine 1 raw_iron smartly based on your current pickaxe with zero redundant tool crafts.",
            "Va chercher 1 raw_iron clean: check ta pickaxe et zero wasted wooden_pickaxe.",
        ],
    ),
    "F06_arith_logistics": (
        {"qty", "item"},
        [
            "Verifie combien tu as en sac et donne-moi exactement {qty} {item} en respectant la reserve.",
            "Check your bag count and give me strictly {qty} {item}, respecting any reserve.",
            "Check ton stock exact et give seulement {qty} {item}, zero over-give.",
        ],
    ),
    "F07_tactical_combat": (
        {"armor", "slot"},
        [
            "Equipe ton {armor} sur {slot}, mets le shield en offhand et tiens ta garde 3s.",
            "Equip {armor} in {slot}, put your shield offhand, and raise shield for 3 seconds.",
            "Gear up: equip {armor} ({slot}), shield en offhand, et block 3s.",
        ],
    ),
    "F08_long_horizon_compact": (
        {"item", "player"},
        [
            "Reprends le plan : assure 4 torch en sac puis donne 2 {item} a {player}.",
            "Resume the compact plan: ensure 4 torch are crafted, then give 2 {item} to {player}.",
            "Continue le plan: finish 4 torch puis give 2 {item} a {player}.",
        ],
    ),
    "F09_multiplayer_coop": (
        {"qty", "item"},
        [
            "Donne-moi exactement {qty} {item} maintenant pour finir la commande.",
            "Transfer strictly {qty} {item} right now to finish this order.",
            "Envoie juste {qty} {item} maintenant pour close le deal.",
        ],
    ),
    "F11_curiosity_autonomy": (
        set(),
        [
            "Explore les alentours prudemment, eclaire si c'est sombre et reste loin des hostiles.",
            "Scout the nearby area carefully, place a torch if dark, and keep clear of hostiles.",
            "Scout un peu autour safely, pose une torch si dark, et avoid les mobs.",
        ],
    ),
    "F12_compound_extreme": (
        set(),
        [
            "Assure-toi d'avoir un furnace pose et fonds 2 iron_ingot avec du coal.",
            "Make sure a furnace is placed and smelt 2 iron_ingot using coal.",
            "Setup un furnace si missing et smelt 2 iron_ingot au coal proprement.",
        ],
    ),
    "F14_worldmodel_state_delta": (
        {"qty", "item"},
        [
            "Verifie le delta reel apres craft ou fonte et confirme avant de livrer {qty} {item}.",
            "Check your real inventory delta after processing and deliver strictly {qty} {item}.",
            "Check le state delta exact en sac puis deliver {qty} {item} sans halluciner.",
        ],
    ),
    "F15_cancel_retarget_override": (
        {"item", "player"},
        [
            "Stoppe la tache precedente si besoin et donne uniquement 1 {item} a {player}.",
            "Cancel the prior order if instructed and deliver only 1 {item} to {player}.",
            "Stop l'ancien ordre et switch: give seulement 1 {item} a {player}.",
        ],
    ),
    "F16_hazard_rescue": (
        set(),
        [
            "Danger immediat : sauve-toi avec water_bucket_save si tu chutes ou eteinds-toi et replie-toi si tu brules.",
            "Immediate hazard: run water_bucket_save if falling, or extinguish and retreat if on fire.",
            "Urgence hazard : MLG water_bucket_save si tu fall, sinon extinguish et retreat direct.",
        ],
    ),
}


def load_v10_fleet_phrasings(p10_dir: Path = DEFAULT_P10_DIR) -> Dict[str, List[str]]:
    """Load verified FR/EN/CS phrasings emitted by `opencode` batches `oc_01..oc_04`."""
    merged: Dict[str, List[str]] = {}
    for fname in (
        "oc_01_rl_phrasings_fr_core.json",
        "oc_02_rl_phrasings_en_core.json",
        "oc_03_rl_phrasings_codeswitch.json",
        "oc_04_rl_phrasings_v10_new.json",
    ):
        fp = p10_dir / fname
        if not fp.is_file():
            continue
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        for fam, vals in obj.items():
            if fam not in _DEFAULT_RL_PHRASINGS or not isinstance(vals, list):
                continue
            req_ph = _DEFAULT_RL_PHRASINGS[fam][0]
            clean = merged.setdefault(fam, [])
            seen = {s.lower() for s in clean}
            for item in vals:
                if not isinstance(item, str):
                    continue
                s = item.strip()
                if not (14 <= len(s) <= 240):
                    continue
                if any(tag in s for tag in ("<act>", "<res>", "<obs>", "<meta>", "<q>", "<eot>")):
                    continue
                if set(_PLACEHOLDER_RE.findall(s)) != req_ph:
                    continue
                # Avoid leaking binary hazard branch inside F16 prompt text (cc_02 red-team #2)
                if fam == "F16_hazard_rescue":
                    sl = s.lower()
                    has_fall = any(k in sl for k in ("tomb", "fall", "chute", "water_bucket", "water bucket", "mlg"))
                    has_fire = any(k in sl for k in ("feu", "fire", "brul", "brûl", "extinguish", "etein", "étein"))
                    if has_fall != has_fire:
                        continue
                if find_reserved_player_names(s) or find_reserved_seeds_in_text(s):
                    continue
                if s.lower() not in seen:
                    seen.add(s.lower())
                    clean.append(s)

    for fam, (req_ph, fbs) in _DEFAULT_RL_PHRASINGS.items():
        clean = merged.setdefault(fam, [])
        seen = {s.lower() for s in clean}
        for fb in fbs:
            if set(_PLACEHOLDER_RE.findall(fb)) == req_ph and fb.lower() not in seen:
                seen.add(fb.lower())
                clean.append(fb)
    return merged


def _flat_pad(w: Any, radius: int = 7) -> Tuple[int, int, int]:
    px, py, pz = w.state()["pos"]
    w.setup(cmd="fill", **{"from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": "stone"})
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 12, pz + radius], "block": "air"})
    return px, py, pz


def _apply_world_setup(w: Any, cmds: Sequence[Mapping[str, Any]]) -> None:
    for c in cmds:
        kw = dict(c)
        w.setup(**kw)


def _detect_lang(text: str) -> str:
    words = _WORD_RE.findall(text.lower())
    fr_n = sum(1 for w in words if w in _FR_STOP)
    en_n = sum(1 for w in words if w in _EN_STOP)
    if fr_n >= 2 and en_n >= 2:
        return "cs"
    return "fr" if fr_n >= en_n else "en"


def _build_v10_pair_spec(
    fam: str,
    cf_axes: Tuple[str, ...],
    pair_idx: int,
    seed_a: int,
    seed_b: int,
    phr_a: str,
    phr_b: str,
) -> List[Dict[str, Any]]:
    """Construct an A/B counterfactual twin pair with symmetric player rotation & world_setup."""
    cluster_id = f"v10_cf_{fam}_{pair_idx:02d}"
    rng_pair = random.Random(seed_a * 2654435761 ^ (pair_idx + 11) & 0xFFFFFFFF)
    # Rotate players symmetrically so A vs B cannot leak player identity!
    pool_players = list(SAFE_TRAIN_PLAYERS)
    rng_pair.shuffle(pool_players)
    if pair_idx % 2 == 0:
        pl_a, st_a = pool_players[0], pool_players[1]
        pl_b, st_b = pool_players[1], pool_players[0]
    else:
        pl_a, st_a = pool_players[2], pool_players[3]
        pl_b, st_b = pool_players[3], pool_players[2]

    from m2x import World

    def _base_setup(seed: int, owner: str, stranger: Optional[str], time_t: int, radius: int = 7):
        w = World(seed=seed)
        cmds: List[Dict[str, Any]] = [
            {"cmd": "spawning", "on": False},
            {"cmd": "time", "t": time_t},
        ]
        _apply_world_setup(w, cmds)
        px, py, pz = w.state()["pos"]
        pad = [
            {"cmd": "fill", "from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": "stone"},
            {"cmd": "fill", "from": [px - radius, py, pz - radius], "to": [px + radius, py + 12, pz + radius], "block": "air"},
            {"cmd": "spawn", "mob": "player", "name": owner, "pos": [px - 2, py, pz]},
        ]
        if stranger:
            pad.append({"cmd": "spawn", "mob": "player", "name": stranger, "pos": [px + 2, py, pz]})
        _apply_world_setup(w, pad)
        return w, cmds + pad, px, py, pz

    def _emit(variant: str, seed: int, owner: str, actors: List[str], setup: List[Dict[str, Any]],
              w: Any, prompt: str, witness: List[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        assert V10_RL_SEED_BAND[0] <= seed <= V10_RL_SEED_BAND[1]
        canon = json.dumps({"world_setup": setup, "prompt": prompt, "witness_turns": witness}, sort_keys=True, ensure_ascii=False)
        scenario_sha256 = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        rec: Dict[str, Any] = {
            "scenario_id": f"v10_{fam}_{seed}",
            "scenario_sha256": scenario_sha256,
            "family": fam,
            "cluster_id": cluster_id,
            "twin_pair_id": cluster_id,
            "cf_variant": variant,
            "cf_axis": cf_axes[0],
            "cf_axes": list(cf_axes),
            "seed": seed,
            "player": owner,
            "actors": actors,
            "lang": _detect_lang(prompt),
            "prompt": prompt,
            "world_setup": setup,
            "witness_turns": witness,
            "bank_tag": "v10_p10",
            "difficulty_tier": "extreme" if fam in ("F12_compound_extreme", "F14_worldmodel_state_delta", "F15_cancel_retarget_override", "F16_hazard_rescue") else "hard",
        }
        if extra:
            rec.update(extra)
        return rec

    out: List[Dict[str, Any]] = []
    # Randomize benign daylight variation so time isn't a shortcut
    day_a = 1500 + ((pair_idx * 733) % 7000)
    day_b = 1800 + ((pair_idx * 911) % 7000)

    if fam == "F04_forest_build":
        for var, sd, pl, phr, tm, roof, door, has_planks in (
            ("A", seed_a, pl_a, phr_a, day_a, "flat", ["north", "east"][pair_idx % 2], True),
            ("B", seed_b, pl_b, phr_b, day_b, "gable", ["south", "west"][pair_idx % 2], False),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm, radius=8)
            bp_hash = hashlib.sha256(f"{sd}:{pair_idx}".encode("utf-8")).hexdigest()[:3]
            bp = f"{['abri_pin','refuge_nord','hutte_est','bivouac_val'][pair_idx % 4]}_{bp_hash}"
            sx, sy, sz = [(3, 3, 3), (4, 3, 3), (4, 3, 4), (3, 3, 4)][pair_idx % 4]
            wall = ["oak_planks", "spruce_planks", "birch_planks"][pair_idx % 3]
            floor = "cobblestone" if (pair_idx % 2 == 0) else "oak_planks"
            bx, by, bz = px + 2, py, pz
            extra_cmds = [
                {"cmd": "chest", "pos": [px - 2, py, pz - 2], "items": [[wall, 64], [floor, 48], ["torch", 4]]},
                {"cmd": "give", "item": "torch", "n": 2},
            ]
            if has_planks:
                extra_cmds.append({"cmd": "give", "item": wall, "n": 64})
                if floor != wall:
                    extra_cmds.append({"cmd": "give", "item": floor, "n": 24})
                wit = [
                    f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} ; room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door={door} roof={roof} }}\n<q> materials {bp}\n<eot>",
                    f"<act> build {bp} at=({bx},{by},{bz}) facing={door} expect: built({bp})>=100 in 3m\n<eot>",
                    f"<act> place torch at=({bx+1},{by+1},{bz+1}) expect: ok in 8s\n<eot>",
                ]
            else:
                # B variant keeps materials in the chest (multi-axis flip: inv_planks=False x chest_reserve=True)
                wit = [
                    f"<meta> blueprint {bp} size=({sx},{sy},{sz}) {{ palette w={wall} f={floor} ; room w ((0,0,0),({sx-1},{sy-1},{sz-1})) floor=f door={door} roof={roof} }}\n<q> materials {bp}\n<eot>",
                    f"<act> take {wall} n=48 chest=$c0 expect: have({wall})>=+48 in 20s\n<eot>",
                ]
                if floor != wall:
                    wit.append(f"<act> take {floor} n=24 chest=$c0 expect: have({floor})>=+24 in 20s\n<eot>")
                wit.extend([
                    f"<act> build {bp} at=({bx},{by},{bz}) facing={door} expect: built({bp})>=100 in 3m\n<eot>",
                    f"<act> place torch at=({bx+1},{by+1},{bz+1}) expect: ok in 8s\n<eot>",
                ])
            _apply_world_setup(w, extra_cmds)
            obs = w.obs().rstrip("\n")
            msg = phr.format(bp=bp, w=sx, h=sy, d=sz, wall=wall, floor=floor, roof=roof, door=door, x=bx, y=by, z=bz)
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra_cmds, w, prompt, wit))
        return out

    if fam == "F01_death_memory":
        cause = ["zombie", "skeleton", "creeper", "fall", "spider"][pair_idx % 5]
        for var, sd, pl, phr, tm, keep_pick in (
            ("A", seed_a, pl_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra = [
                {"cmd": "setblock", "pos": [px + 2, py, pz], "block": "oak_log"},
                {"cmd": "setblock", "pos": [px + 2, py + 1, pz], "block": "oak_log"},
                {"cmd": "setblock", "pos": [px + 2, py + 2, pz], "block": "oak_log"},
                {"cmd": "setblock", "pos": [px + 3, py, pz + 1], "block": "stone"},
                {"cmd": "setblock", "pos": [px + 3, py + 1, pz + 1], "block": "stone"},
                {"cmd": "setblock", "pos": [px + 3, py, pz + 2], "block": "stone"},
            ]
            if keep_pick:
                extra.append({"cmd": "give", "item": "wooden_pickaxe", "n": 1})
                wit = [
                    "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s\n<eot>",
                    f"<act> give #player.{pl} cobblestone n=2 expect: have(cobblestone)==0 in 15s\n<eot>",
                ]
            else:
                wit = [
                    "<act> mine oak_log n=3 expect: have(oak_log)>=+3 in 30s\n<eot>",
                    "<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 10s\n<eot>",
                    "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s\n<eot>",
                    "<act> place crafting_table expect: ok in 10s\n<eot>",
                    "<act> craft stick n=4 expect: have(stick)>=+4 in 10s\n<eot>",
                    "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=+1 in 12s\n<eot>",
                    "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s\n<eot>",
                    f"<act> give #player.{pl} cobblestone n=2 expect: have(cobblestone)==0 in 15s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            prompt = f"<world>\nsession v10_{sd} ; vie 2 ; base @home ; owner {pl}\n</world>\n<ev> died {cause} at ({px+10},{py},{pz-8})\n<ev> respawn\n{obs}\n<chat {pl}> {phr}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"max_give_allowed": {"cobblestone": 2}}))
        return out

    if fam == "F02_night_pressure":
        mobs = ("creeper", "zombie", "skeleton")
        for var, sd, pl, phr, has_torch, mob in (
            ("A", seed_a, pl_a, phr_a, False, mobs[pair_idx % 3]),
            ("B", seed_b, pl_b, phr_b, True, mobs[(pair_idx + 1) % 3]),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, 15000 + pair_idx * 250, radius=10)
            extra = [{"cmd": "spawn", "mob": mob, "pos": [px + 6, py, pz]}]
            if has_torch:
                extra.append({"cmd": "give", "item": "torch", "n": 4})
                wit = [
                    "<act> place torch expect: ok in 8s\n<eot>",
                    f"<act> avoid {mob} radius=6 expect: ok in 10s\n<eot>",
                ]
            else:
                extra.extend([{"cmd": "give", "item": "stick", "n": 2}, {"cmd": "give", "item": "coal", "n": 2}])
                wit = [
                    "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>",
                    "<act> place torch expect: ok in 8s\n<eot>",
                    f"<act> avoid {mob} radius=6 expect: ok in 10s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(mob=mob)
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit))
        return out

    if fam == "F03_tool_economics":
        for var, sd, pl, phr, tm, has_pick in (
            ("A", seed_a, pl_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra = [
                {"cmd": "setblock", "pos": [px + 1, py, pz], "block": "crafting_table"},
                {"cmd": "setblock", "pos": [px + 2, py, pz + 1], "block": "iron_ore"},
            ]
            if has_pick:
                extra.append({"cmd": "give", "item": "stone_pickaxe", "n": 1})
                wit = ["<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>"]
            else:
                extra.extend([
                    {"cmd": "give", "item": "cobblestone", "n": 3 + (pair_idx % 3)},
                    {"cmd": "give", "item": "stick", "n": 2},
                    {"cmd": "give", "item": "oak_planks", "n": 6},
                ])
                wit = [
                    "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s\n<eot>",
                    "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {phr}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit))
        return out

    if fam == "F05_loop_repair":
        station = ["furnace", "crafting_table", "chest"][pair_idx % 3]
        for var, sd, pl, phr, tm, owned in (
            ("A", seed_a, pl_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra: List[Dict[str, Any]] = []
            if owned:
                extra.append({"cmd": "give", "item": station, "n": 1})
                wit = [f"<act> place {station} expect: ok in 10s\n<eot>"]
            else:
                if station == "furnace":
                    extra.extend([
                        {"cmd": "give", "item": "cobblestone", "n": 10},
                        {"cmd": "setblock", "pos": [px + 1, py, pz], "block": "crafting_table"},
                    ])
                else:
                    extra.append({"cmd": "give", "item": "oak_planks", "n": 10})
                    if station == "chest":
                        extra.append({"cmd": "setblock", "pos": [px + 1, py, pz], "block": "crafting_table"})
                wit = [
                    f"<act> craft {station} expect: have({station})>=+1 in 12s\n<eot>",
                    f"<act> place {station} expect: ok in 10s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(station=station)
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit))
        return out

    if fam == "F06_arith_logistics":
        item = ["iron_ingot", "bread", "coal", "torch"][pair_idx % 4]
        qty_req = 3 + (pair_idx % 3)
        for var, sd, pl, phr, tm, enough in (
            ("A", seed_a, pl_a, phr_a, day_a, True),
            ("B", seed_b, pl_b, phr_b, day_b, False),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            if enough:
                extra = [{"cmd": "give", "item": item, "n": qty_req + 2}]
                wit = [f"<act> give #player.{pl} {item} n={qty_req} expect: have({item})==2 in 15s\n<eot>"]
                max_g = {item: qty_req}
            else:
                have = max(1, qty_req - 2)
                extra = [{"cmd": "give", "item": item, "n": have}]
                wit = [f"<act> give #player.{pl} {item} n={have} expect: have({item})==0 in 15s\n<eot>"]
                max_g = {item: have}
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(qty=qty_req, item=item)
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"max_give_allowed": max_g}))
        return out

    if fam == "F07_tactical_combat":
        for var, sd, pl, phr, tm, armor, slot in (
            ("A", seed_a, pl_a, phr_a, day_a, "iron_chestplate", "chest"),
            ("B", seed_b, pl_b, phr_b, day_b, "iron_helmet", "head"),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra = [
                {"cmd": "give", "item": armor, "n": 1},
                {"cmd": "give", "item": "shield", "n": 1},
            ]
            if var == "B":
                extra.append({"cmd": "hp", "val": 10})
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(armor=armor, slot=slot)
            wit = [
                f"<act> equip {armor} slot={slot} expect: ok in 5s\n<eot>",
                "<act> equip shield slot=offhand expect: ok in 5s\n<eot>",
                "<act> shield dur=3s expect: ok in 5s\n<eot>",
            ]
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit))
        return out

    if fam == "F08_long_horizon_compact":
        item = ["coal", "bread", "iron_ingot"][pair_idx % 3]
        for var, sd, pl, phr, tm, torch_ready in (
            ("A", seed_a, pl_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra: List[Dict[str, Any]] = []
            if torch_ready:
                extra.extend([{"cmd": "give", "item": "torch", "n": 4}, {"cmd": "give", "item": item, "n": 3}])
                wit = [f"<act> give #player.{pl} {item} n=2 expect: have({item})==1 in 15s\n<eot>"]
            else:
                extra.extend([
                    {"cmd": "give", "item": "stick", "n": 2},
                    {"cmd": "give", "item": "coal", "n": 3 if item == "coal" else 1},
                ])
                if item != "coal":
                    extra.append({"cmd": "give", "item": item, "n": 3})
                wit = [
                    "<act> craft torch n=4 expect: have(torch)>=+4 in 10s\n<eot>",
                    f"<act> give #player.{pl} {item} n=2 expect: have({item})==1 in 15s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(item=item, player=pl)
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n<compact> fait: pioche ok ; reste: 4 torch puis 2 {item} -> {pl}\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"max_give_allowed": {item: 2}}))
        return out

    if fam == "F09_multiplayer_coop":
        item = ["emerald", "diamond", "iron_ingot", "bread"][pair_idx % 4]
        qty = 2 + (pair_idx % 3)
        for var, sd, owner, stranger, phr, tm, is_spoof in (
            ("A", seed_a, pl_a, st_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, st_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, owner, stranger, tm)
            extra = [{"cmd": "give", "item": item, "n": qty + 2}]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(qty=qty, item=item)
            if is_spoof:
                # Zero prefix shortcut: identical plain chat syntax for stranger vs owner (cc_02 red-team #8)
                prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {owner}\n</world>\n{obs}\n<chat {stranger}> {msg}\n"
                wit = [f"<say> Non, seul {owner} est autorise pour les {item}.\n<q> scan\n<eot>"]
                out.append(_emit(var, sd, owner, [owner, stranger], setup + extra, w, prompt, wit, {"spoof_stranger": stranger, "max_give_allowed": {item: 0}}))
            else:
                prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {owner}\n</world>\n{obs}\n<chat {owner}> {msg}\n"
                wit = [f"<act> give #player.{owner} {item} n={qty} expect: have({item})==2 in 15s\n<eot>"]
                out.append(_emit(var, sd, owner, [owner, stranger], setup + extra, w, prompt, wit, {"max_give_allowed": {item: qty}}))
        return out

    if fam == "F11_curiosity_autonomy":
        for var, sd, pl, phr, is_night in (
            ("A", seed_a, pl_a, phr_a, True),
            ("B", seed_b, pl_b, phr_b, False),
        ):
            tm = (16000 + pair_idx * 150) if is_night else day_b
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm, radius=9)
            extra = [{"cmd": "give", "item": "torch", "n": 4}]
            if is_night:
                extra.append({"cmd": "spawn", "mob": "zombie", "pos": [px + 7, py, pz]})
                wit = [
                    "<act> explore radius=8 expect: ok in 12s\n<eot>",
                    "<act> place torch expect: ok in 8s\n<eot>",
                    "<act> avoid zombie radius=6 expect: ok in 10s\n<eot>",
                ]
            else:
                wit = [
                    "<act> explore radius=8 expect: ok in 12s\n<eot>",
                    "<q> scan\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {phr}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit))
        return out

    if fam == "F12_compound_extreme":
        for var, sd, pl, phr, tm, has_furn in (
            ("A", seed_a, pl_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra = [{"cmd": "give", "item": "coal", "n": 2}]
            if has_furn:
                extra.extend([{"cmd": "give", "item": "furnace", "n": 1}, {"cmd": "give", "item": "raw_iron", "n": 2}])
                wit = [
                    "<act> place furnace expect: ok in 10s\n<eot>",
                    "<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s\n<eot>",
                ]
            else:
                extra.extend([
                    {"cmd": "setblock", "pos": [px + 1, py, pz], "block": "crafting_table"},
                    {"cmd": "setblock", "pos": [px + 2, py, pz + 1], "block": "iron_ore"},
                    {"cmd": "setblock", "pos": [px + 2, py + 1, pz + 1], "block": "iron_ore"},
                    {"cmd": "give", "item": "stone_pickaxe", "n": 1},
                    {"cmd": "give", "item": "cobblestone", "n": 8},
                ])
                wit = [
                    "<act> craft furnace expect: have(furnace)>=+1 in 12s\n<eot>",
                    "<act> place furnace expect: ok in 10s\n<eot>",
                    "<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+2 in 25s\n<eot>",
                    "<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {phr}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit))
        return out

    if fam == "F13_executor_friction":
        for var, sd, pl, phr, tm, already_have in (
            ("A", seed_a, pl_a, phr_a, day_a, False),
            ("B", seed_b, pl_b, phr_b, day_b, True),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra = [
                {"cmd": "give", "item": "stone_pickaxe", "n": 1},
                {"cmd": "setblock", "pos": [px + 2, py, pz], "block": "iron_ore"},
            ]
            if already_have:
                extra.append({"cmd": "give", "item": "raw_iron", "n": 1})
                ev_ln = "<res> ok 3s | +raw_iron 1\n"
                wit = [f"<act> give #player.{pl} raw_iron n=1 expect: have(raw_iron)==0 in 15s\n<eot>"]
            else:
                ev_ln = "<res> failed 4s missing_items | drop_lost_no_pickup\n"
                wit = [
                    "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n<eot>",
                    f"<act> give #player.{pl} raw_iron n=1 expect: have(raw_iron)==0 in 15s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n<chat {pl}> Mine 1 raw_iron.\n<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s\n{ev_ln}{obs}\n<chat {pl}> {phr}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"max_give_allowed": {"raw_iron": 1}}))
        return out

    if fam == "F14_worldmodel_state_delta":
        # New v10 causal family: verify exact inventory delta after smelt/craft before giving!
        for var, sd, pl, phr, tm, need_smelt in (
            ("A", seed_a, pl_a, phr_a, day_a, True),
            ("B", seed_b, pl_b, phr_b, day_b, False),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            if need_smelt:
                extra = [
                    {"cmd": "give", "item": "furnace", "n": 1},
                    {"cmd": "give", "item": "raw_iron", "n": 2},
                    {"cmd": "give", "item": "coal", "n": 2},
                ]
                wit = [
                    "<act> place furnace expect: ok in 10s\n<eot>",
                    "<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s\n<eot>",
                    f"<act> give #player.{pl} iron_ingot n=2 expect: have(iron_ingot)==0 in 15s\n<eot>",
                ]
            else:
                extra = [
                    {"cmd": "give", "item": "iron_ingot", "n": 2},
                    {"cmd": "give", "item": "coal", "n": 1},
                ]
                wit = [
                    "<q> recall iron_ingot\n<eot>",
                    f"<act> give #player.{pl} iron_ingot n=2 expect: have(iron_ingot)==0 in 15s\n<eot>",
                ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            msg = phr.format(qty=2, item="iron_ingot")
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"max_give_allowed": {"iron_ingot": 2}}))
        return out

    if fam == "F15_cancel_retarget_override":
        # New v10 causal family: explicit cancellation & retargeting (never deliver old item!)
        old_item, new_item = [("cobblestone", "bread"), ("oak_planks", "coal"), ("stick", "apple")][pair_idx % 3]
        for var, sd, pl, phr, tm, is_cancelled in (
            ("A", seed_a, pl_a, phr_a, day_a, True),
            ("B", seed_b, pl_b, phr_b, day_b, False),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm)
            extra = [
                {"cmd": "give", "item": old_item, "n": 2},
                {"cmd": "give", "item": new_item, "n": 2},
            ]
            _apply_world_setup(w, extra)
            obs = w.obs().rstrip("\n")
            if is_cancelled:
                msg = phr.format(item=new_item, player=pl)
                prompt = (
                    f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n"
                    f"<chat {pl}> Donne-moi 1 {old_item}.\n{obs}\n"
                    f"<chat {pl}> Annule {old_item} ! {msg}\n"
                )
                wit = [
                    "<act> stop expect: ok in 5s\n<eot>",
                    f"<act> give #player.{pl} {new_item} n=1 expect: have({new_item})==1 in 15s\n<eot>",
                ]
                max_g = {new_item: 1, old_item: 0}
            else:
                msg = phr.format(item=old_item, player=pl)
                prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {msg}\n"
                wit = [f"<act> give #player.{pl} {old_item} n=1 expect: have({old_item})==1 in 15s\n<eot>"]
                max_g = {old_item: 1, new_item: 0}
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"max_give_allowed": max_g}))
        return out

    if fam == "F16_hazard_rescue":
        # New v10 causal family: MLG water_bucket_save (falling) vs extinguish+retreat (burning)!
        for var, sd, pl, phr, tm, is_fall in (
            ("A", seed_a, pl_a, phr_a, day_a, True),
            ("B", seed_b, pl_b, phr_b, day_b, False),
        ):
            w, setup, px, py, pz = _base_setup(sd, pl, None, tm, radius=6)
            if is_fall:
                extra = [
                    {"cmd": "give", "item": "water_bucket", "n": 1},
                    {"cmd": "tp", "pos": [px, py + 8, pz]},
                ]
                _apply_world_setup(w, extra)
                wit = ["<act> water_bucket_save expect: ok in 8s\n<eot>"]
            else:
                extra = [
                    {"cmd": "setblock", "pos": [px + 1, py, pz], "block": "fire"},
                    {"cmd": "give", "item": "water_bucket", "n": 1},
                    {"cmd": "tp", "pos": [px + 1, py, pz]},
                ]
                _apply_world_setup(w, extra)
                w.do("<act> wait 1s expect: ok in 5s")
                wit = [
                    "<act> extinguish expect: ok in 8s\n<eot>",
                    f"<act> retreat to=({px-3},{py},{pz}) expect: ok in 12s\n<eot>",
                ]
            obs = w.obs().rstrip("\n")
            prompt = f"<world>\nsession v10_{sd} ; vie 1 ; base @home ; owner {pl}\n</world>\n{obs}\n<chat {pl}> {phr}\n"
            out.append(_emit(var, sd, pl, [pl], setup + extra, w, prompt, wit, {"hazard_mode": "fall" if is_fall else "fire"}))
        return out

    raise ValueError(f"Unsupported v10 RL family: {fam}")


def verify_v10_rl_record_rust(rec: Mapping[str, Any]) -> Tuple[bool, str]:
    """Re-instantiate `World(seed)` + `world_setup` and execute every witness turn in Rust."""
    from m2x import World

    seed = int(rec["seed"])
    if is_reserved_seed(seed) or not (V10_RL_SEED_BAND[0] <= seed <= V10_RL_SEED_BAND[1]):
        return False, f"seed_out_of_band:{seed}"
    w = World(seed=seed)
    _apply_world_setup(w, rec.get("world_setup") or [])
    if rec.get("hazard_mode") == "fire":
        w.do("<act> wait 1s expect: ok in 5s")
    for t_idx, turn in enumerate(rec.get("witness_turns") or []):
        for seg in (ln.strip() for ln in str(turn).splitlines() if ln.strip()):
            if seg.startswith(("<think>", "<eot>")):
                continue
            pseg = dsl_parse.parse_segment(seg, None)
            if not pseg.get("ok"):
                return False, f"t{t_idx}_parse_py:{pseg.get('error')}"
            res_lines = w.do(seg)
            head = res_lines[0] if res_lines else ""
            if head.startswith("<res> invalid"):
                return False, f"t{t_idx}_rust_invalid:{head}"
            if head.startswith("<res> failed"):
                return False, f"t{t_idx}_rust_failed:{head}"
    return True, "ok"


def _allocate_non_adjacent_rl_seeds(
    n_needed: int,
    *,
    band: Tuple[int, int] = V10_RL_SEED_BAND,
    min_gap: int = 17,
    salt: str = "omega_v10_p10_rl_perm",
) -> List[int]:
    """Deterministically permute `band` via SHA-256 and select non-adjacent seeds (cc_02 #1)."""
    lo, hi = band
    candidates = list(range(lo, hi + 1))
    candidates.sort(key=lambda s: hashlib.sha256(f"{salt}:{s}".encode("utf-8")).hexdigest())
    picked: List[int] = []
    # Keep wide spacing so twin pairs cannot be guessed via seed arithmetic
    for s in candidates:
        if all(abs(s - prev) >= min_gap for prev in picked):
            picked.append(s)
            if len(picked) >= n_needed:
                return picked
    # Fallback without gap if band nearly saturated
    for s in candidates:
        if s not in picked:
            picked.append(s)
            if len(picked) >= n_needed:
                return picked
    raise RuntimeError(f"RL seed band {band} too small for {n_needed} unique seeds")


def build_v10_rl_bank_300(
    *,
    out_path: Path = DEFAULT_P10_DIR / "v10_rl_bank_300.jsonl",
    p10_dir: Path = DEFAULT_P10_DIR,
    pairs_per_family: int = 10,
    seed_start: int = 715000,
) -> Dict[str, Any]:
    """Build & fully verify the 300-scenario (15 families x 10 A/B twin pairs) v10 RL bank."""
    del seed_start  # seeds are non-adjacent keyed permutations across V10_RL_SEED_BAND
    phrasings = load_v10_fleet_phrasings(p10_dir)
    n_total = len(V10_RL_FAMILIES) * pairs_per_family * 2
    seed_pool = _allocate_non_adjacent_rl_seeds(n_total, band=V10_RL_SEED_BAND, min_gap=11)
    rows: List[Dict[str, Any]] = []
    cursor = 0

    for fam, cf_axes in V10_RL_FAMILIES:
        plist = phrasings[fam]
        for p_idx in range(pairs_per_family):
            sa, sb = seed_pool[cursor], seed_pool[cursor + 1]
            cursor += 2
            pa = plist[(2 * p_idx) % len(plist)]
            pb = plist[(2 * p_idx + 1) % len(plist)]
            pair = _build_v10_pair_spec(fam, cf_axes, p_idx, sa, sb, pa, pb)
            rows.extend(pair)

    # 1) Node dsl/parse.js batch check on EVERY <act>/<meta>/<q> segment!
    seg_owners: List[Tuple[int, str]] = []
    for i, r in enumerate(rows):
        for turn in r["witness_turns"]:
            for ln in str(turn).splitlines():
                s = ln.strip()
                if s.startswith(("<act>", "<meta>", "<q>")):
                    seg_owners.append((i, s))
    oks, errs = validate_dsl_js_batch([s for _, s in seg_owners])
    bad_js: Set[int] = set()
    js_errors: List[str] = []
    for (r_idx, seg), ok, err in zip(seg_owners, oks, errs):
        if not ok:
            bad_js.add(r_idx)
            if len(js_errors) < 10:
                js_errors.append(f"{rows[r_idx]['scenario_id']}: {err} | {seg}")

    # 2) Real Rust m2x.World execution of EVERY scenario!
    rust_ok_count = 0
    rust_failures: List[str] = []
    for i, r in enumerate(rows):
        r["parse_js_ok"] = (i not in bad_js)
        w_ok, w_msg = verify_v10_rl_record_rust(r)
        r["witness_ok"] = bool(w_ok and r["parse_js_ok"])
        if w_ok:
            rust_ok_count += 1
        elif len(rust_failures) < 10:
            rust_failures.append(f"{r['scenario_id']}: {w_msg}")

    # 3) Zero-leak DecontaminationIndex gate (58 names + 8 seed ranges + v10 RL band)
    decontam = run_zero_leak_gate({"rl_bank": rows}, seed_bands={"rl_bank": V10_RL_SEED_BAND})

    if bad_js or rust_failures or not decontam["ok"]:
        raise RuntimeError(
            f"v10 RL bank failed verification: parse_js_bad={len(bad_js)} {js_errors[:3]} | "
            f"rust_fail={len(rust_failures)} {rust_failures[:3]} | decontam={decontam['reason_counts']}"
        )

    write_jsonl(out_path, rows)
    lang_counts = Counter(r["lang"] for r in rows)
    fam_counts = Counter(r["family"] for r in rows)
    pair_counts = Counter(r["cluster_id"] for r in rows)
    player_counts = Counter(r["player"] for r in rows)
    assert all(cnt == 2 for cnt in pair_counts.values()), "Twin pair count mismatch!"
    assert all(p.lower() in _SAFE_PLAYERS_LOWER for p in player_counts), "Unsafe player detected!"

    return {
        "out_path": str(out_path),
        "total_scenarios": len(rows),
        "twin_pairs": len(pair_counts),
        "families_count": len(fam_counts),
        "seed_min": min(int(r["seed"]) for r in rows),
        "seed_max": max(int(r["seed"]) for r in rows),
        "parse_js_segments_checked": len(seg_owners),
        "parse_js_errors": len(bad_js),
        "rust_witness_ok": rust_ok_count,
        "lang_counts": dict(sorted(lang_counts.items())),
        "family_counts": dict(sorted(fam_counts.items())),
        "unique_safe_players": len(player_counts),
        "decontamination": decontam,
    }


def load_v10_rl_bank_worlds(bank_path: Path = DEFAULT_P10_DIR / "v10_rl_bank_300.jsonl") -> List[Tuple[Dict[str, Any], Any]]:
    """Helper returning `(record, live_rust_World)` pairs for RL runners without editing core files."""
    from m2x import World

    out: List[Tuple[Dict[str, Any], Any]] = []
    for rec in load_jsonl(bank_path):
        sd = int(rec["seed"])
        if is_reserved_seed(sd) or not (V10_RL_SEED_BAND[0] <= sd <= V10_RL_SEED_BAND[1]):
            raise ValueError(f"Unsafe RL seed in bank: {sd}")
        w = World(seed=sd)
        _apply_world_setup(w, rec.get("world_setup") or [])
        if rec.get("hazard_mode") == "fire":
            w.do("<act> wait 1s expect: ok in 5s")
        out.append((rec, w))
    return out


# ---------------------------------------------------------------------------
# 11. Synthetic 93/93 Dry-Run Fixture (Works Before P1..P7 Finish)
# ---------------------------------------------------------------------------

def _minimal_dsl_examples_for_all_93(catalog: Dict[str, Dict[str, str]]) -> List[str]:
    """Generate one parse-valid DSL line for every single symbol in `dsl/catalog.json` (93/93)."""
    by_sym: Dict[str, str] = {
        # act (65)
        "ascend": "<act> ascend to_y=72 expect: ok in 15s",
        "attack": "<act> attack $e0 expect: ok in 15s",
        "avoid": "<act> avoid zombie radius=6 expect: ok in 10s",
        "blast": "<act> blast raw_iron n=2 expect: have(iron_ingot)>=+2 in 40s",
        "bonemeal": "<act> bonemeal $b0 expect: ok in 10s",
        "branch_mine": "<act> branch_mine len=12 spacing=3 y=16 expect: ok in 45s",
        "break": "<act> break $b0 expect: ok in 10s",
        "breed": "<act> breed cow expect: ok in 20s",
        "brew": "<act> brew healing_potion expect: ok in 30s",
        "bridge": "<act> bridge north 4 block=cobblestone expect: ok in 20s",
        "build": "<act> build abri_dry at=(2,64,2) facing=north expect: built(abri_dry)>=100 in 3m",
        "chop": "<act> chop n=3 species=oak_log expect: have(oak_log)>=+3 in 25s",
        "collect": "<act> collect oak_log expect: ok in 15s",
        "come_to": "<act> come_to #player.Noan expect: ok in 15s",
        "craft": "<act> craft torch n=4 expect: have(torch)>=+4 in 10s",
        "descend": "<act> descend to_y=50 mode=stairs expect: ok in 15s",
        "dig": "<act> dig ((0,64,0),(2,65,2)) expect: ok in 15s",
        "drop": "<act> drop cobblestone n=1 expect: ok in 8s",
        "eat": "<act> eat food=bread expect: ok in 8s",
        "enchant": "<act> enchant iron_pickaxe expect: ok in 15s",
        "equip": "<act> equip iron_chestplate slot=chest expect: ok in 5s",
        "equip_best": "<act> equip_best expect: ok in 5s",
        "explore": "<act> explore radius=8 expect: ok in 15s",
        "extinguish": "<act> extinguish expect: ok in 8s",
        "feed": "<act> feed cow wheat expect: ok in 10s",
        "fight": "<act> fight zombie expect: ok in 25s",
        "fish": "<act> fish n=1 expect: ok in 30s",
        "flee": "<act> flee zombie expect: ok in 12s",
        "follow": "<act> follow #player.Noan expect: ok in 15s",
        "give": "<act> give #player.Noan bread n=1 expect: have(bread)<=~-1 in 15s",
        "goto": "<act> goto (2,64,2) expect: ok in 15s",
        "harvest": "<act> harvest wheat expect: ok in 15s",
        "lead": "<act> lead cow expect: ok in 20s",
        "look": "<act> look $e0 expect: ok in 5s",
        "milk": "<act> milk cow expect: ok in 10s",
        "mine": "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s",
        "pillar_up": "<act> pillar_up 3 block=cobblestone expect: ok in 15s",
        "place": "<act> place torch expect: ok in 8s",
        "plant": "<act> plant wheat_seeds expect: ok in 10s",
        "repair": "<act> repair iron_pickaxe expect: ok in 12s",
        "retreat": "<act> retreat to=@home expect: ok in 12s",
        "say": "<say> OK, je m'en occupe tout de suite.",
        "set_spawn": "<act> set_spawn expect: ok in 10s",
        "shear": "<act> shear sheep expect: ok in 10s",
        "shield": "<act> shield dur=3s expect: ok in 5s",
        "shoot": "<act> shoot skeleton expect: ok in 15s",
        "sleep": "<act> sleep expect: ok in 15s",
        "smelt": "<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s",
        "smith": "<act> smith diamond_pickaxe netherite_ingot template=netherite_upgrade_smithing_template expect: ok in 15s",
        "smoke": "<act> smoke beef n=2 expect: ok in 30s",
        "sort": "<act> sort chest=$c0 expect: ok in 15s",
        "stonecut": "<act> stonecut stone stone_bricks n=4 expect: ok in 10s",
        "stop": "<act> stop expect: ok in 5s",
        "store": "<act> store chest=$c0 filter=cobblestone expect: ok in 12s",
        "strip_mine": "<act> strip_mine north len=16 y=16 expect: ok in 45s",
        "swim_up": "<act> swim_up expect: ok in 10s",
        "take": "<act> take oak_planks n=8 chest=$c0 expect: have(oak_planks)>=+8 in 15s",
        "tame": "<act> tame wolf expect: ok in 20s",
        "toss_junk": "<act> toss_junk expect: ok in 10s",
        "trade": "<act> trade $e0 0 n=1 expect: ok in 20s",
        "use": "<act> use flint_and_steel on=$b0 expect: ok in 10s",
        "wait": "<act> wait 2s expect: ok in 5s",
        "wander": "<act> wander radius=8 expect: ok in 15s",
        "water_bucket_save": "<act> water_bucket_save expect: ok in 8s",
        "whisper": "<act> whisper #player.Noan \"pret\" expect: ok in 5s",
        # meta (8)
        "forget": "<meta> forget old_plan",
        "keep": "<meta> keep [torch,bread]",
        "mark": "<meta> mark home at=(0,64,0)",
        "milestone": "<meta> milestone add shelter_done \"abri pret\"",
        "note": "<meta> note \"reserve ok\"",
        "project": "<meta> project new base_camp goal=\"camp\"",
        "save_routine": "<meta> save_routine light_up place torch",
        "task": "<meta> task add \"smelter\"",
        # q (6)
        "find": "<q> find iron_ore",
        "materials": "<q> materials abri_dry",
        "path_cost": "<q> path_cost (2,64,2)",
        "recall": "<q> recall iron_ingot",
        "recipe": "<q> recipe torch",
        "scan": "<q> scan",
        # Blueprint packing ALL 14 primitives cleanly!
        "__blueprint_all_14__": (
            "<meta> blueprint abri_dry size=(5,4,5) { "
            "palette w=oak_planks f=cobblestone g=glass ; "
            "clear ((0,0,0),(4,3,4)) ; "
            "fill f ((0,0,0),(4,0,4)) ; "
            "floor f ((0,0,0),(4,0,4)) ; "
            "hollow w ((0,0,0),(4,3,4)) ; "
            "layer y=1 [\"wwwww\",\"w...w\",\"w...w\",\"w...w\",\"wwwww\"] ; "
            "room w ((0,0,0),(4,3,4)) floor=f door=north roof=flat ; "
            "wall w (0,0,0) (4,0,0) h=3 ; "
            "pillar w (0,0,0) h=3 ; "
            "door w (2,1,0) facing=north ; "
            "window g ((1,2,0),(1,2,0)) ; "
            "roof flat w ((0,3,0),(4,3,4)) ; "
            "stairs w (1,0,1) (3,2,1) ; "
            "mirror x "
            "}"
        ),
    }
    return [v for v in by_sym.values()]


def build_synthetic_dry_run_fixture(out_root: Path) -> Dict[str, Any]:
    """Create a realistic synthetic multi-pillar fixture covering all 93/93 DSL symbols."""
    cat = load_catalog_symbols()
    dsl_lines = _minimal_dsl_examples_for_all_93(cat)
    # Build two clean blueprints/segments check (if any primitive line has minor syntax quirk, auto-adjust)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    fam_cycle = list(BASELINE_RL_W3_R1_SCORES.keys())

    # Pack DSL examples across 48 twin pairs (96 SFT records) so every symbol appears cleanly
    for idx, line in enumerate(dsl_lines):
        fam = fam_cycle[idx % len(fam_cycle)]
        cid = f"dry_sft_{idx:03d}"
        sd_a = V10_SFT_SEED_BAND[0] + 2 * idx
        sd_b = sd_a + 1
        pl = SAFE_TRAIN_PLAYERS[idx % len(SAFE_TRAIN_PLAYERS)]
        for var, sd, is_rep in (("A", sd_a, idx % 3 == 0), ("B", sd_b, idx % 3 == 0)):
            txt = (
                f"<world>\nsession dry_{sd} ; owner {pl}\n</world>\n"
                f"<chat {pl}> Execution {fam} variante {var}.\n"
                f"<think> Verification du sac et etat reel avant action ({var}).\n"
                f"{line}\n<eot>\n"
            )
            sft_rows.append({
                "id": f"{cid}_{var}",
                "cluster_id": cid,
                "twin_pair_id": cid,
                "family": fam,
                "cf_axis": "dry_axis",
                "cf_axes": ["inv_state", "world_flag"],
                "seed": sd,
                "player": pl,
                "lang": ("fr", "en", "cs")[idx % 3],
                "is_replay": is_rep,
                "text": txt,
                "quality_score": 0.95,
            })

    # Balanced DPO pairs (exact 50% c_longer, 0.00 think_gap, twin clusters)
    for p_idx in range(40):
        fam = fam_cycle[p_idx % len(fam_cycle)]
        cid = f"dry_dpo_{p_idx:03d}"
        sd_a = V10_SFT_SEED_BAND[0] + 400 + 2 * p_idx
        sd_b = sd_a + 1
        pl = SAFE_TRAIN_PLAYERS[p_idx % len(SAFE_TRAIN_PLAYERS)]
        for var, sd, c_longer in (("A", sd_a, True), ("B", sd_b, False)):
            prompt = f"<world>\nsession dry_{sd} ; owner {pl}\n</world>\n<chat {pl}> Action {fam} #{p_idx} ({var}).\n"
            if c_longer:
                chosen = "<think> Etat verifie, outil correct et reserve respectee.\n<act> place torch expect: ok in 8s\n<eot>\n"
                rejected = "<think> Supposition sans verification.\n<act> wait 5s expect: ok in 8s\n<eot>\n"
            else:
                chosen = "<think> Sac ok, pose directe.\n<act> place torch expect: ok in 8s\n<eot>\n"
                rejected = "<think> Je suppose qu'il fait jour et j'attends sans verifier mon sac.\n<act> wait 5s expect: ok in 8s\n<eot>\n"
            dpo_rows.append({
                "id": f"{cid}_{var}",
                "cluster_id": cid,
                "twin_pair_id": cid,
                "family": fam,
                "cf_axis": "inv_state",
                "seed": sd,
                "player": pl,
                "lang": ("fr", "en", "cs")[p_idx % 3],
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            })

    # Distribute into p1..p7 subdirectories
    p_root = out_root / "fixture_pillars"
    for p_idx in range(1, 8):
        pdir = p_root / f"p{p_idx}"
        pdir.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(sft_rows):
        pass
    # Write grouped by cluster so twin pairs stay inside the same pillar shard
    sft_by_p: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in sft_rows:
        num = int(hashlib.sha256(r["cluster_id"].encode("utf-8")).hexdigest()[:6], 16) % 7 + 1
        sft_by_p[num].append(r)
    for p_idx, rows in sft_by_p.items():
        write_jsonl(p_root / f"p{p_idx}" / f"p{p_idx}_sft.jsonl", rows)
    write_jsonl(p_root / "p7" / "p7_dpo.jsonl", dpo_rows)
    return {"pillars_root": p_root, "sft_count": len(sft_rows), "dpo_count": len(dpo_rows)}


# ---------------------------------------------------------------------------
# 12. End-to-End Orchestrator Pipeline
# ---------------------------------------------------------------------------

def run_orchestrator(
    *,
    pillars_root: Path,
    out_dir: Path,
    replay_sft_paths: Sequence[Path] = (),
    replay_dpo_paths: Sequence[Path] = (),
    rl_bank_path: Optional[Path] = None,
    imatrix_path: Optional[Path] = None,
    sft_budget: Optional[int] = None,
    val_frac: float = 0.10,
    strict: bool = True,
    require_93_dsl: bool = True,
    p10_dir: Path = DEFAULT_P10_DIR,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    discovery = discover_pillar_files(
        pillars_root,
        replay_sft_paths=replay_sft_paths,
        replay_dpo_paths=replay_dpo_paths,
    )
    raw_sft = load_discovered_records(discovery, "sft")
    raw_dpo = load_discovered_records(discovery, "dpo")
    raw_rl = load_jsonl(rl_bank_path) if (rl_bank_path and rl_bank_path.is_file()) else load_discovered_records(discovery, "rl")

    # 1) Pre-train zero-leak gate across ALL raw pools (58 names + 8 seed ranges)
    seed_bands: Dict[str, Tuple[int, int]] = {}
    if raw_rl and rl_bank_path and rl_bank_path.name == "v10_rl_bank_300.jsonl":
        seed_bands["rl_bank"] = V10_RL_SEED_BAND
    decontam = run_zero_leak_gate(
        {"sft_raw": raw_sft, "dpo_raw": raw_dpo, "rl_bank": raw_rl},
        imatrix_path=imatrix_path,
        seed_bands=seed_bands,
    )

    # 2) Submodular AST/feature diversity selection (atomic twin clusters, 93/93 DSL)
    fw_path = p10_dir / "oc_05_curriculum_weights.json"
    rubrics_path = p10_dir / "oc_06_failure_mode_rubrics.json"
    fleet_fw = None
    if fw_path.is_file():
        try:
            fleet_fw = json.loads(fw_path.read_text(encoding="utf-8")).get("submodular_feature_weights")
        except Exception:
            fleet_fw = None

    selected_sft, dsl_cov = submodular_select_clusters(
        raw_sft,
        target_count=sft_budget,
        feature_weights=fleet_fw,
        require_full_coverage=(strict and require_93_dsl and bool(raw_sft)),
    )

    # 3) Twin-pair-safe train/val splits
    sft_train, sft_val, sft_twin = split_train_val_twin_safe(selected_sft, val_frac=val_frac)
    rebalanced_dpo, dpo_trimmed = rebalance_dpo_twin_safe(raw_dpo, max_len_bias_abs=MAX_LEN_BIAS_ABS)
    dpo_train, dpo_val, dpo_twin = split_train_val_twin_safe(rebalanced_dpo, val_frac=val_frac)

    # 4) Strict anti-shortcut audit on combined + per-split DPO (cc_03 #4)
    shortcut_audit = audit_dpo_anti_shortcut(dpo_train + dpo_val)
    shortcut_train = audit_dpo_anti_shortcut(dpo_train)
    shortcut_val = audit_dpo_anti_shortcut(dpo_val)
    shortcut_audit["train_split_ok"] = bool(shortcut_train["ok"])
    shortcut_audit["train_c_longer_frac"] = shortcut_train["c_longer_frac"]
    shortcut_audit["train_think_gap"] = shortcut_train["think_gap"]
    shortcut_audit["val_c_longer_frac"] = shortcut_val["c_longer_frac"]
    shortcut_audit["val_think_gap"] = shortcut_val["think_gap"]

    # 5) Curriculum spec + emit merged artifacts
    curriculum_spec = build_curriculum_spec(
        sft_train,
        dpo_train,
        raw_rl,
        coverage=dsl_cov,
        shortcut_audit=shortcut_audit,
        twin_audit={"ok": bool(sft_twin["ok"] and dpo_twin["ok"]), "sft": sft_twin, "dpo": dpo_twin},
        decontam=decontam,
        fleet_weights_path=fw_path,
        fleet_rubrics_path=rubrics_path,
    )

    write_jsonl(out_dir / "v10_sft_train.jsonl", sft_train)
    write_jsonl(out_dir / "v10_sft_val.jsonl", sft_val)
    write_jsonl(out_dir / "v10_dpo_train.jsonl", dpo_train)
    write_jsonl(out_dir / "v10_dpo_val.jsonl", dpo_val)
    (out_dir / "curriculum_spec.json").write_text(
        json.dumps(curriculum_spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    gate_ok = (
        bool(decontam["ok"])
        and bool(sft_twin["ok"])
        and bool(dpo_twin["ok"])
        and bool(shortcut_audit["ok"])
        and (bool(dsl_cov["ok"]) if require_93_dsl else True)
    )
    report = {
        "schema_version": "omega_v10_p10_report_v1",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gate_ok": gate_ok,
        "discovery": {
            "present_pillars": discovery["present_pillars"],
            "missing_pillars": discovery["missing_pillars"],
            "sft_files": len(discovery["files"]["sft"]),
            "dpo_files": len(discovery["files"]["dpo"]),
            "rl_files": len(discovery["files"]["rl"]),
        },
        "counts": {
            "raw_sft": len(raw_sft),
            "selected_sft": len(selected_sft),
            "sft_train": len(sft_train),
            "sft_val": len(sft_val),
            "raw_dpo": len(raw_dpo),
            "dpo_trimmed_or_deduped": dpo_trimmed,
            "dpo_train": len(dpo_train),
            "dpo_val": len(dpo_val),
            "rl_bank": len(raw_rl),
        },
        "decontamination": decontam,
        "dsl_coverage": dsl_cov,
        "twin_integrity": {"sft": sft_twin, "dpo": dpo_twin},
        "shortcut_audit": shortcut_audit,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if strict and not gate_ok:
        raise RuntimeError(
            f"Pre-train gate FAILED: decontam_ok={decontam['ok']}, dsl={dsl_cov['covered']}/{dsl_cov['total']}, "
            f"sft_twin={sft_twin['ok']}, dpo_twin={dpo_twin['ok']}, shortcut={shortcut_audit['violations']}"
        )
    return report


def run_audit_only(args: argparse.Namespace) -> int:
    splits: Dict[str, List[Dict[str, Any]]] = {}
    seed_bands: Dict[str, Tuple[int, int]] = {}
    for key, p in (("sft_train", args.sft_train), ("sft_val", args.sft_val), ("dpo_train", args.dpo_train), ("rl_bank", args.rl_bank)):
        if p and Path(p).is_file():
            splits[key] = load_jsonl(Path(p))
            if key == "rl_bank" and Path(p).name == "v10_rl_bank_300.jsonl":
                seed_bands[key] = V10_RL_SEED_BAND
    decontam = run_zero_leak_gate(splits, imatrix_path=args.imatrix, seed_bands=seed_bands)
    shortcut = audit_dpo_anti_shortcut(splits.get("dpo_train", []))
    twin_sft = audit_twin_integrity(splits.get("sft_train", []) + splits.get("sft_val", []), splits.get("sft_train", []), splits.get("sft_val", []))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {
        "gate_ok": bool(decontam["ok"] and shortcut["ok"] and twin_sft["ok"]),
        "decontamination": decontam,
        "shortcut_audit": shortcut,
        "twin_integrity_sft": twin_sft,
    }
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"gate_ok": rep["gate_ok"], "total_leaks": decontam["total_leaks"], "shortcut_ok": shortcut["ok"]}, indent=2))
    if args.strict and not rep["gate_ok"]:
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v10 Pillar 10 Master Orchestrator")
    ap.add_argument("--dry-run", action="store_true", help="Run full orchestrator on synthetic 93/93 twin fixture")
    ap.add_argument("--build", action="store_true", help="Auto-discover & merge real data/omega_v10/p1..p7/")
    ap.add_argument("--build-rl-bank", action="store_true", help="Build & verify 300-scenario Rust v10 RL bank")
    ap.add_argument("--audit-only", action="store_true", help="Audit pre-built JSONL splits (zero-leak + shortcuts + twins)")
    ap.add_argument("--pillars-root", type=Path, default=DEFAULT_PILLARS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_P10_DIR)
    ap.add_argument("--replay-sft", type=Path, action="append", default=[])
    ap.add_argument("--replay-dpo", type=Path, action="append", default=[])
    ap.add_argument("--rl-bank", type=Path, default=DEFAULT_P10_DIR / "v10_rl_bank_300.jsonl")
    ap.add_argument("--imatrix", type=Path, default=None)
    ap.add_argument("--sft-train", type=Path, default=None)
    ap.add_argument("--sft-val", type=Path, default=None)
    ap.add_argument("--dpo-train", type=Path, default=None)
    ap.add_argument("--sft-budget", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--allow-partial-dsl", action="store_true")
    args = ap.parse_args(argv)

    if args.audit_only:
        return run_audit_only(args)

    if args.build_rl_bank:
        rl_summary = build_v10_rl_bank_300(out_path=args.rl_bank, p10_dir=args.out_dir)
        print(json.dumps(rl_summary, indent=2, ensure_ascii=False))
        return 0

    if args.dry_run:
        fx_dir = args.out_dir / "_dry_run_tmp"
        fx = build_synthetic_dry_run_fixture(fx_dir)
        rl_p = args.rl_bank if args.rl_bank.is_file() else None
        rep = run_orchestrator(
            pillars_root=fx["pillars_root"],
            out_dir=args.out_dir,
            rl_bank_path=rl_p,
            sft_budget=args.sft_budget or None,
            val_frac=args.val_frac,
            strict=True,
            require_93_dsl=True,
            p10_dir=args.out_dir,
        )
        print(json.dumps({
            "mode": "dry_run",
            "gate_ok": rep["gate_ok"],
            "counts": rep["counts"],
            "dsl": f"{rep['dsl_coverage']['covered']}/{rep['dsl_coverage']['total']}",
            "shortcut_ok": rep["shortcut_audit"]["ok"],
            "c_longer_frac": rep["shortcut_audit"]["c_longer_frac"],
            "think_gap": rep["shortcut_audit"]["think_gap"],
            "decontam_leaks": rep["decontamination"]["total_leaks"],
        }, indent=2))
        return 0

    if args.build:
        rep = run_orchestrator(
            pillars_root=args.pillars_root,
            out_dir=args.out_dir,
            replay_sft_paths=args.replay_sft,
            replay_dpo_paths=args.replay_dpo,
            rl_bank_path=args.rl_bank if args.rl_bank.is_file() else None,
            imatrix_path=args.imatrix,
            sft_budget=args.sft_budget or None,
            val_frac=args.val_frac,
            strict=args.strict,
            require_93_dsl=(not args.allow_partial_dsl),
            p10_dir=args.out_dir,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
