"""M2X OMEGA v7.1 — Zero-Quota Boost Data Generator (Rust-Verified DPO + Live-Calibrated Perturbed Sim).

Builds two high-signal, ZERO-LLM-quota datasets strictly outside `bench/` and
strictly inside `TRAIN_SFT_SEED_RANGE` (100000..599999) disjoint from `rust_cf`
(100k..299k) and `pro_human` (320k..479k):

  1. `dpo_zero_quota.jsonl` (target 12,000 same-state verified DPO pairs, seeds 480000..519999):
     Executes BOTH `chosen` and `rejected` independently on cloned Rust `sim/m2x.World`
     instances with strict utility margin >= 0.25 across 8 Live-failure families:
       1. `night_active_vs_wait`
       2. `full_hp_work_vs_flee`
       3. `tool_upgrade_vs_wood_waste`
       4. `post_death_honest_vs_hallucinate`
       5. `anti_loop_pivot_vs_repeat`
       6. `arith_reserve_vs_overgive`
       7. `build_diagnose_vs_blind_retry`
       8. `table_reuse_vs_redundant_craft`

  2. `sim_perturbed_live_8k.jsonl` (target 8,000 episodes, seeds 520000..549999):
     Loads empirical residual priors from `data/omega_v7/live_pro/sim_live_calibration.json`
     (`omega_v7/mirror_calibrator.py`), runs real Rust `m2x_sim` episodes through
     `omega_v7/cognitive_pilot.py::CognitiveEpisode`, and injects realistic Live-server
     friction WITHOUT inventing fake inventory deltas:
       1. `partial_build_timeout_resume`
       2. `transient_no_path_server_refused`
       3. `mid_action_chat_interrupt`
       4. `night_craft_mob_ambush`
       5. `tool_break_mid_dig`
     Failed/perturbed turns go in `masked_turn_indices` (`loss_weight=0.0`), first
     verified recovery turn goes in `corrective_turn_indices` (`1.25x` boost), and
     replayed compaction lines go in `replay_line_indices` (`loss_weight=0.0`).

Every single generated turn is dual-validated by `dsl/parse.py` AND batched
`node dsl/parse.js`, with `<say>` ALWAYS strictly before `<act>`, and checked by
`omega_v7/decontamination.py::DecontaminationIndex` (0 bench leaks, 0 banned clichés,
normalized `<think>` max share <= 0.5%).

CLI usage:
    PYTHONIOENCODING=utf-8 ./sim/.venv/Scripts/python.exe -B \\
        omega_v7/datagen_zero_quota_boost.py \\
        --dpo-pairs 12000 --perturbed-eps 8000 --workers 2 \\
        --out-dir data/omega_v7/zero_quota_boost
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from m2x import World  # noqa: E402
from omega_v7.cognitive_pilot import (  # noqa: E402
    CognitiveEpisode,
    evaluate_tool_upgrade,
    sheet_ctx,
)
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_SFT_SEED_RANGE,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
    normalize_text,
)

# ---------------------------------------------------------------------------
# 1. CONSTANTS, DISJOINT SEED RANGES & FAMILIES
# ---------------------------------------------------------------------------

DPO_SEED_RANGE: Tuple[int, int] = (480000, 519999)
PERTURBED_SEED_RANGE: Tuple[int, int] = (520000, 549999)
assert TRAIN_SFT_SEED_RANGE[0] <= DPO_SEED_RANGE[0] <= DPO_SEED_RANGE[1] < PERTURBED_SEED_RANGE[0] <= PERTURBED_SEED_RANGE[1] <= TRAIN_SFT_SEED_RANGE[1]

DEFAULT_CALIB_PATH: Path = ROOT / "data" / "omega_v7" / "live_pro" / "sim_live_calibration.json"
DEFAULT_OUT_DIR: Path = ROOT / "data" / "omega_v7" / "zero_quota_boost"

MIN_DPO_MARGIN: float = 0.25
CLICHE_CAP_RATIO: float = 0.005  # strict <= 0.5% cap per normalized <think>

DPO_FAMILIES: Tuple[str, ...] = (
    "night_active_vs_wait",
    "full_hp_work_vs_flee",
    "tool_upgrade_vs_wood_waste",
    "post_death_honest_vs_hallucinate",
    "anti_loop_pivot_vs_repeat",
    "arith_reserve_vs_overgive",
    "build_diagnose_vs_blind_retry",
    "table_reuse_vs_redundant_craft",
)

PERTURBED_SCENARIOS: Tuple[str, ...] = (
    "partial_build_timeout_resume",
    "transient_no_path_server_refused",
    "mid_action_chat_interrupt",
    "night_craft_mob_ambush",
    "tool_break_mid_dig",
)

# Exact spoken language quota: 65% FR / 25% EN / 10% code-switch (Plan §2)
LANG_CHOICES: Tuple[Tuple[str, float], ...] = (
    ("fr", 0.65),
    ("en", 0.25),
    ("fr_en", 0.10),
)

_RESERVED_LOWER: frozenset[str] = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\u200d\ufe0f"
    "]",
    re.UNICODE,
)
_INJECTED_TAG_RE = re.compile(
    r"</?(?:obs|res|ev|world|mem|act|eot|d|meta|q|mood|chat)\b",
    re.IGNORECASE,
)
_RES_LINE_RE = re.compile(
    r"^<res>\s+(ok|failed|partial|interrupted|invalid)\s+\d+(?:\.\d+)?[smh]?(?:\d+[sm])?(?:\s+[a-z0-9_]+)?(?:\s*\|.*)?$"
)
_COORD_NORM_RE = re.compile(r"\(\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*\)")
_REF_NORM_RE = re.compile(r"\$[bec]\d+")
_NUM_NORM_RE = re.compile(r"\b\d+(?:\.\d+)?[smh]?\b")
_WS_RE = re.compile(r"\s+")

BANNED_SAY_SUBSTRINGS: Tuple[str, ...] = (
    "bien sur",
    "n hesite pas",
    "n'hesite pas",
    "je serais ravi",
    "je suis ravi",
    "avec plaisir",
    "absolument",
    "je vais maintenant",
    "autre chose ?",
    "en tant qu ia",
    "en tant qu'ia",
    "as an ai",
    "certainly!",
    "of course!",
    "i would be happy to",
    "i'd be happy to",
    "feel free to",
    "let me know if you need anything else",
    "ok jgere",
    "ok je gere",
    "ok j gere",
    "je m en occupe immediatement",
    "je vais immediatement",
)

# ---------------------------------------------------------------------------
# 2. TOKEN / TEXT / DECONTAMINATION / CALIBRATION HELPERS
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.8)))


def normalize_think_for_cliche(think_line: str) -> str:
    """Matches `curate_and_decontaminate.py` normalization for cliché auditing."""
    body = think_line.strip()
    if body.startswith("<think>"):
        body = body[len("<think>"):].strip()
    s = normalize_text(body, fold_accents=True)
    s = _COORD_NORM_RE.sub("(C)", s)
    s = _REF_NORM_RE.sub("$R", s)
    s = _NUM_NORM_RE.sub("N", s)
    s = re.sub(r"[^\w\s()<>$,+-]", " ", s)
    return _WS_RE.sub(" ", s).strip()


def clean_casual_fr(text: str) -> str:
    s = _WS_RE.sub(" ", text.replace("\r", " ").replace("\n", " ")).strip()
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("'", " ")
    s = _WS_RE.sub(" ", s).strip()
    if s and len(s.split(" ", 1)[0]) > 1:
        fw = s.split(" ", 1)[0]
        if fw[0].isupper() and not fw.isupper():
            s = s[0].lower() + s[1:]
    if s.endswith(".") and not s.endswith("..."):
        s = s[:-1].rstrip()
    return s


def pick_lang(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for lang, wt in LANG_CHOICES:
        acc += wt
        if r < acc:
            return lang
    return "fr"


def pick_players(rng: random.Random, k: int = 1) -> List[str]:
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    for name in chosen:
        if name.lower() in _RESERVED_LOWER:
            raise AssertionError(f"Reserved player leaked: {name}")
    return chosen


def verify_train_seed(seed: int, *, kind: str) -> None:
    lo, hi = DPO_SEED_RANGE if kind == "dpo" else PERTURBED_SEED_RANGE
    if not (lo <= seed <= hi):
        raise ValueError(f"{kind} seed {seed} outside allowed range {lo}..{hi}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"{kind} seed {seed} violates decontamination seed invariants")


def fmt_dur_s(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    if sec >= 120 and sec % 60 == 0:
        return f"{sec // 60}m"
    return f"{sec}s"


def extract_res_info(res_lines: Sequence[str]) -> Tuple[str, Optional[str], str]:
    for ln in res_lines:
        if ln.startswith("<res>") and not ln.startswith("<res q>"):
            head = ln[5:].strip().split("|", 1)[0].strip().split()
            status = head[0] if head else "ok"
            cause = head[2] if len(head) >= 3 else None
            return status, cause, ln
        if ln.startswith("<res q>"):
            return "ok", None, ln
    return "none", None, ""


def validate_turn_text(turn_text: str, ctx: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    lines = [ln.strip() for ln in turn_text.splitlines() if ln.strip()]
    if not lines:
        return False, "empty_turn"
    act_pos = [i for i, l in enumerate(lines) if l.startswith("<act>")]
    say_pos = [i for i, l in enumerate(lines) if l.startswith(("<say>", "<say @"))]
    if act_pos and say_pos and max(say_pos) > min(act_pos):
        return False, "say_after_act"
    run_ctx = json.loads(json.dumps(ctx)) if ctx is not None else None
    for ln in lines:
        if ln.startswith("<think>"):
            body = ln[len("<think>"):]
            if _INJECTED_TAG_RE.search(body) or _EMOJI_RE.search(body):
                return False, "bad_think_content"
        elif ln.startswith("<say"):
            body = ln.split(">", 1)[1] if ">" in ln else ""
            if _INJECTED_TAG_RE.search(body) or _EMOJI_RE.search(body):
                return False, "bad_say_content"
        ps = dsl_parse.parse_segment(ln, run_ctx)
        if not ps["ok"]:
            return False, f"parse_segment:{ps.get('error')}"
        if run_ctx is not None and ln.startswith("<meta>"):
            dsl_parse.apply_meta(run_ctx, ps["ast"]["stmt"])
    pt = dsl_parse.parse_turn(turn_text, ctx)
    if not pt["ok"]:
        return False, f"parse_turn:{pt.get('error')}"
    return True, "ok"


class BatchJsValidator:
    """Fast persistent `node dsl/parse.js` validator for 100% Python/JS parser parity."""

    def __init__(self, root: Path = ROOT, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = bool(enabled) and shutil.which("node") is not None
        self.proc: Optional[subprocess.Popen[str]] = None
        self.checks_total = 0
        self.mismatches = 0

    def _ensure(self) -> Optional[subprocess.Popen[str]]:
        if not self.enabled:
            return None
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                ["node", str(self.root / "dsl" / "parse.js")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=str(self.root),
            )
        return self.proc

    def check_batch(self, items: Sequence[Dict[str, Any]]) -> Tuple[bool, List[str]]:
        """Validate a batch of `{"kind": "turn"|"segment", "src": str, "ctx": dict|None}`."""
        if not items or not self.enabled:
            return True, []
        proc = self._ensure()
        if proc is None or proc.stdin is None or proc.stdout is None:
            return True, []
        errs: List[str] = []
        for it in items:
            proc.stdin.write(json.dumps(it, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            raw = proc.stdout.readline()
            if not raw:
                errs.append("node_parse_js_eof")
                self.close()
                break
            self.checks_total += 1
            res = json.loads(raw)
            if not res.get("ok"):
                self.mismatches += 1
                errs.append(f"js_invalid:{res.get('error')} | src={it.get('src', '')[:120]}")
        return len(errs) == 0, errs

    def close(self) -> None:
        if self.proc is not None:
            try:
                for st in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                    if st is not None:
                        try:
                            st.close()
                        except Exception:
                            pass
                self.proc.terminate()
                self.proc.wait(timeout=2.0)
            except Exception:
                pass
            self.proc = None


def load_calibration_priors(calib_path: Path = DEFAULT_CALIB_PATH) -> Dict[str, Any]:
    """Load empirical Sim-vs-Live residual priors from `sim_live_calibration.json`.

    Applies hierarchical backoff from `by_verb_terrain` to parent `by_family`
    whenever `backoff_to_family` is True or `n_obs < min_obs_backoff` (30).
    """
    p = Path(calib_path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    min_obs = int(raw.get("min_obs_backoff", 30))
    by_family: Dict[str, Dict[str, Any]] = {}
    for fam, info in (raw.get("by_family") or {}).items():
        dur_info = info.get("dur_ratio_live_over_sim") or {}
        by_family[fam] = {
            "n_obs": int(info.get("n_obs", 0)),
            "p_fail": float(info.get("p_fail", 0.2)),
            "p_fail_cause": {k: float(v) for k, v in (info.get("p_fail_cause") or {}).items()},
            "dur_median": max(1.0, float(dur_info.get("median", 1.5))),
            "dur_p75": max(1.0, float(dur_info.get("p75", 2.0))),
            "dur_p90": max(1.0, float(dur_info.get("p90", 3.0))),
        }

    # Resolve verb|terrain with hierarchical backoff
    effective_vt: Dict[str, Dict[str, Any]] = {}
    for key, info in (raw.get("by_verb_terrain") or {}).items():
        fam = str(info.get("family", key.split("|", 1)[0]))
        n_obs = int(info.get("n_obs", 0))
        use_backoff = bool(info.get("backoff_to_family", n_obs < min_obs)) or n_obs < min_obs
        if use_backoff and fam in by_family:
            effective_vt[key] = {**by_family[fam], "backed_off": True, "family": fam}
        else:
            dur_info = info.get("dur_ratio_live_over_sim") or {}
            effective_vt[key] = {
                "n_obs": n_obs,
                "p_fail": float(info.get("p_fail", 0.2)),
                "p_fail_cause": {k: float(v) for k, v in (info.get("p_fail_cause") or {}).items()},
                "dur_median": max(1.0, float(dur_info.get("median", 1.5))),
                "dur_p75": max(1.0, float(dur_info.get("p75", 2.0))),
                "dur_p90": max(1.0, float(dur_info.get("p90", 3.0))),
                "backed_off": False,
                "family": fam,
            }

    # Compute scenario sampling weights grounded in empirical p_fail (bounded floor >= 0.12)
    def _fam_pf(f: str, default: float = 0.2) -> float:
        return max(0.05, float(by_family.get(f, {}).get("p_fail", default)))

    raw_weights = {
        "partial_build_timeout_resume": 0.45 * _fam_pf("build", 0.8) + 0.15,
        "transient_no_path_server_refused": 0.35 * (_fam_pf("goto", 0.25) + _fam_pf("place", 0.3) + _fam_pf("smelt", 0.2)) / 3.0 + 0.15,
        "mid_action_chat_interrupt": 0.35 * (_fam_pf("chop", 0.2) + _fam_pf("goto", 0.25)) / 2.0 + 0.14,
        "night_craft_mob_ambush": 0.35 * (_fam_pf("fight", 0.4) + _fam_pf("craft", 0.6)) / 2.0 + 0.12,
        "tool_break_mid_dig": 0.40 * (_fam_pf("mine", 0.12) + _fam_pf("craft", 0.6)) / 2.0 + 0.12,
    }
    wsum = sum(raw_weights.values())
    scenario_weights = {k: round(v / wsum, 4) for k, v in raw_weights.items()}

    return {
        "schema_version": raw.get("schema_version", "unknown"),
        "source": raw.get("source", "unknown"),
        "total_observations": int(raw.get("total_observations", 0)),
        "min_obs_backoff": min_obs,
        "tps_median": float((raw.get("tps_stats") or {}).get("median", 20.0)),
        "wall_p50_ms": float((raw.get("wall_ms_stats") or {}).get("p50", 3000.0)),
        "wall_p95_ms": float((raw.get("wall_ms_stats") or {}).get("p95", 59000.0)),
        "by_family": by_family,
        "by_verb_terrain_effective": effective_vt,
        "scenario_weights": scenario_weights,
        "discrepancy_counts": dict(raw.get("discrepancy_counts") or {}),
    }


def sample_calibrated_dur_s(
    rng: random.Random,
    priors: Dict[str, Any],
    family: str,
    sim_dur_s: float,
    *,
    cap_s: float = 95.0,
) -> int:
    fam = priors["by_family"].get(family, {})
    med = float(fam.get("dur_median", 1.5))
    p75 = float(fam.get("dur_p75", med * 1.3))
    p90 = float(fam.get("dur_p90", p75 * 1.25))
    u = rng.random()
    if u < 0.60:
        ratio = rng.uniform(max(1.0, med * 0.85), max(1.1, med * 1.15))
    elif u < 0.88:
        ratio = rng.uniform(max(1.0, med), max(1.2, p75))
    else:
        ratio = rng.uniform(max(1.0, p75), max(1.5, min(p90, 12.0)))
    scaled = max(1.0, float(sim_dur_s) * ratio)
    return int(max(1, min(cap_s, round(scaled))))


# ---------------------------------------------------------------------------
# 3. HIGH-DIVERSITY NATURAL LANGUAGE & COMPOSITIONAL <THINK> ENGINE
# ---------------------------------------------------------------------------

# Combinatorial two-clause <think> builder: >25,000 unique normalized templates
# guaranteeing max single normalized <think> share well under 0.15% (vs 0.5% cap).

_THINK_JOIN_FR: Tuple[str, ...] = (", ", " -> ", " : ", ", donc ")
_THINK_JOIN_EN: Tuple[str, ...] = (", ", " -> ", " : ", ", so ")

_SAY_OPENERS_FR: Tuple[str, ...] = (
    "", "ok ", "ouais ", "vas y ", "c est parti ", "bon ", "tkt ", "clair ", "yep ", "att ", "nickel ", "allez ",
)
_SAY_OPENERS_EN: Tuple[str, ...] = (
    "", "ok ", "yeah ", "alright ", "got it ", "sure thing ", "yep ", "on it ", "cool ", "fine ", "hold on ", "bet ",
)


def _compose_think(
    rng: random.Random,
    lang: str,
    facts_fr: Sequence[str],
    acts_fr: Sequence[str],
    facts_en: Sequence[str],
    acts_en: Sequence[str],
    kw: Dict[str, Any],
    *,
    omit_prob: float = 0.48,
) -> Optional[str]:
    """Build a crisp 6-16 token factual `<think>` or omit cleanly (`None`)."""
    if omit_prob > 0.0 and rng.random() < omit_prob:
        return None
    if lang == "en":
        f = rng.choice(facts_en).format(**kw)
        a = rng.choice(acts_en).format(**kw)
        sep = rng.choice(_THINK_JOIN_EN)
    elif lang == "mix":
        if rng.random() < 0.5:
            f = rng.choice(facts_fr).format(**kw)
            a = rng.choice(acts_en).format(**kw)
            sep = rng.choice(_THINK_JOIN_FR)
        else:
            f = rng.choice(facts_en).format(**kw)
            a = rng.choice(acts_fr).format(**kw)
            sep = rng.choice(_THINK_JOIN_EN)
    else:
        f = rng.choice(facts_fr).format(**kw)
        a = rng.choice(acts_fr).format(**kw)
        sep = rng.choice(_THINK_JOIN_FR)
    body = f"{f}{sep}{a}".strip()
    body = _WS_RE.sub(" ", body.replace("'", " ")).strip().rstrip(".,;")
    words = body.split()
    if len(words) > 16:
        body = " ".join(words[:16])
    return f"<think> {body}"


def _pick_say(
    rng: random.Random,
    lang: str,
    fr_pool: Sequence[str],
    en_pool: Sequence[str],
    mix_pool: Sequence[str],
    kw: Dict[str, Any],
    *,
    allow_empty: bool = False,
) -> Optional[str]:
    if allow_empty and rng.random() < 0.14:
        return None
    if lang == "en":
        raw = rng.choice(en_pool).format(**kw)
        clean = _WS_RE.sub(" ", raw).strip()
        if clean.endswith(".") and not clean.endswith("..."):
            clean = clean[:-1].rstrip()
        return clean
    if lang == "fr_en":
        raw = rng.choice(mix_pool).format(**kw)
        return clean_casual_fr(raw)
    raw = rng.choice(fr_pool).format(**kw)
    return clean_casual_fr(raw)


def _pick_chat(
    rng: random.Random,
    lang: str,
    fr_pool: Sequence[str],
    en_pool: Sequence[str],
    mix_pool: Sequence[str],
    kw: Dict[str, Any],
) -> str:
    if lang == "en":
        return _WS_RE.sub(" ", rng.choice(en_pool).format(**kw)).strip()
    if lang == "fr_en":
        return _WS_RE.sub(" ", rng.choice(mix_pool).format(**kw)).strip()
    return _WS_RE.sub(" ", rng.choice(fr_pool).format(**kw)).strip()


# ---------------------------------------------------------------------------
# 4. WORLD SETUP HELPERS (FAST, REALISTIC, 100% RUST)
# ---------------------------------------------------------------------------

BIOME_WOOD: Dict[str, Tuple[str, str]] = {
    "oak": ("oak_log", "oak_planks"),
    "birch": ("birch_log", "birch_planks"),
    "spruce": ("spruce_log", "spruce_planks"),
}

PLAN_TEMPLATES: Tuple[Dict[str, Any], ...] = (
    {"name": "hut", "size": (3, 3, 3), "pal": ("oak_planks", "cobblestone"), "bp": "blueprint {name} size=(3,3,3) {{ palette w={w} c={c} ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,1,0)) }}", "need_w": 17, "need_c": 9},
    {"name": "abri", "size": (3, 3, 3), "pal": ("spruce_planks", "cobblestone"), "bp": "blueprint {name} size=(3,3,3) {{ palette w={w} c={c} ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,1,0)) }}", "need_w": 17, "need_c": 9},
    {"name": "shed", "size": (3, 3, 3), "pal": ("birch_planks", "cobblestone"), "bp": "blueprint {name} size=(3,3,3) {{ palette w={w} c={c} ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,1,0)) }}", "need_w": 17, "need_c": 9},
    {"name": "depot", "size": (4, 3, 3), "pal": ("oak_planks", "cobblestone"), "bp": "blueprint {name} size=(4,3,3) {{ palette w={w} c={c} ; floor c ((0,0,0),(3,0,2)) ; hollow w ((0,1,0),(3,2,2)) ; clear ((1,1,0),(1,2,0)) }}", "need_w": 22, "need_c": 12},
    {"name": "camp", "size": (4, 2, 1), "pal": ("cobblestone", "oak_planks"), "bp": "blueprint {name} size=(4,2,1) {{ palette w={w} c={c} ; fill w ((0,0,0),(3,0,0)) ; fill c ((0,1,0),(3,1,0)) }}", "need_w": 4, "need_c": 4},
    {"name": "mur", "size": (5, 2, 1), "pal": ("cobblestone", "stone_bricks"), "bp": "blueprint {name} size=(5,2,1) {{ palette w={w} c={c} ; fill w ((0,0,0),(4,0,0)) ; fill c ((0,1,0),(4,1,0)) }}", "need_w": 5, "need_c": 5},
    {"name": "porch", "size": (3, 2, 3), "pal": ("spruce_planks", "cobblestone"), "bp": "blueprint {name} size=(3,2,3) {{ palette w={w} c={c} ; floor c ((0,0,0),(2,0,2)) ; fill w ((0,1,0),(0,1,0)) ; fill w ((2,1,0),(2,1,0)) ; fill w ((0,1,2),(2,1,2)) }}", "need_w": 5, "need_c": 9},
    {"name": "stall", "size": (3, 3, 3), "pal": ("dark_oak_planks", "cobblestone"), "bp": "blueprint {name} size=(3,3,3) {{ palette w={w} c={c} ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,2,0)) }}", "need_w": 16, "need_c": 9},
    {"name": "dock", "size": (4, 1, 3), "pal": ("oak_planks", "cobblestone"), "bp": "blueprint {name} size=(4,1,3) {{ palette w={w} c={c} ; floor w ((0,0,0),(2,0,2)) ; floor c ((3,0,0),(3,0,2)) }}", "need_w": 9, "need_c": 3},
    {"name": "post", "size": (3, 2, 2), "pal": ("acacia_planks", "cobblestone"), "bp": "blueprint {name} size=(3,2,2) {{ palette w={w} c={c} ; floor c ((0,0,0),(2,0,1)) ; fill w ((0,1,0),(2,1,0)) }}", "need_w": 3, "need_c": 6},
    {"name": "cellar", "size": (3, 2, 3), "pal": ("cobblestone", "oak_planks"), "bp": "blueprint {name} size=(3,2,3) {{ palette w={w} c={c} ; floor w ((0,0,0),(2,0,2)) ; fill c ((0,1,0),(2,1,0)) ; fill c ((0,1,2),(2,1,2)) }}", "need_w": 9, "need_c": 6},
    {"name": "tower", "size": (3, 3, 3), "pal": ("stone_bricks", "spruce_planks"), "bp": "blueprint {name} size=(3,3,3) {{ palette w={w} c={c} ; floor w ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,2,0)) }}", "need_w": 25, "need_c": 0},
)

DIRECTIONS: Tuple[str, ...] = ("north", "south", "east", "west")


def _pad_area(w: World, radius: int = 5, floor_block: str = "grass_block") -> List[int]:
    p = list(w.state()["pos"])
    px, py, pz = p
    w.setup(cmd="fill", **{"from": [px - radius, py - 2, pz - radius], "to": [px + radius, py - 2, pz + radius], "block": "dirt"})
    w.setup(cmd="fill", **{"from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": floor_block})
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 4, pz + radius], "block": "air"})
    return p


def _place_seam(w: World, p: Sequence[int], block: str = "stone", dx: int = 2, dz: int = 0, count: int = 6) -> None:
    px, py, pz = int(p[0]), int(p[1]), int(p[2])
    coords = [
        (px + dx, py, pz + dz),
        (px + dx, py + 1, pz + dz),
        (px + dx + 1, py, pz + dz),
        (px + dx + 1, py + 1, pz + dz),
        (px + dx, py, pz + dz + 1),
        (px + dx, py + 1, pz + dz + 1),
        (px + dx + 1, py, pz + dz + 1),
        (px + dx + 1, py + 1, pz + dz + 1),
    ]
    for cx, cy, cz in coords[: max(1, count)]:
        w.setup(cmd="setblock", pos=[cx, cy, cz], block=block)


def _place_trunk(w: World, p: Sequence[int], log_block: str = "oak_log", dx: int = -3, dz: int = 2, h: int = 4) -> None:
    px, py, pz = int(p[0]), int(p[1]), int(p[2])
    for dy in range(h):
        w.setup(cmd="setblock", pos=[px + dx, py + dy, pz + dz], block=log_block)


def _obs_first_ref(obs: str, kind: str) -> Optional[str]:
    for ln in obs.splitlines():
        m = re.match(r"^(\$[bec]\d+)\s+(\S+)\b", ln.strip())
        if m and m.group(2) == kind:
            return m.group(1)
    return None


def _obs_biome(obs: str) -> str:
    m = re.search(r"pos \([^)]+\)\s+([a-z0-9_]+)", obs)
    return m.group(1) if m else "plains"


def _obs_clock(obs: str) -> str:
    m = re.search(r"t \d+d (\d\d:\d\d)", obs)
    return m.group(1) if m else "21:00"


# ---------------------------------------------------------------------------
# 5. DPO GENERATOR — ALL 8 HIGH-LEVERAGE LIVE-FAILURE FAMILIES
# ---------------------------------------------------------------------------


def _score_common_tone(turn_text: str) -> Tuple[float, Dict[str, Any]]:
    notes: Dict[str, Any] = {}
    say_lns = [l for l in turn_text.splitlines() if l.startswith("<say")]
    say_txt = say_lns[0].split(">", 1)[1].strip() if say_lns else ""
    norm = normalize_text(say_txt, fold_accents=True)
    bad = any(b in norm for b in BANNED_SAY_SUBSTRINGS)
    delta = -0.10 if bad else (0.05 if say_txt else 0.0)
    if bad:
        notes["robotic_say"] = True
    return delta, notes


def _build_dpo_pair_one(
    idx: int,
    seed: int,
    family: str,
    rng: random.Random,
    decontam: DecontaminationIndex,
    *,
    fast_decontam_cache: Optional[Dict[str, bool]] = None,
    full_minhash_check: bool = True,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    verify_train_seed(seed, kind="dpo")
    lang = pick_lang(rng)
    w = World(seed=seed)
    p = _pad_area(w, radius=5)
    px, py, pz = p

    p_count = 2 if (family == "arith_reserve_vs_overgive" and rng.random() < 0.45) else 1
    players = pick_players(rng, k=p_count)
    p0 = players[0]
    p1 = players[1] if len(players) > 1 else None

    w.setup(cmd="spawn", mob="player", name=p0, pos=[px + 3, py, pz + rng.choice([-2, -1, 0, 1, 2])])
    if p1:
        w.setup(cmd="spawn", mob="player", name=p1, pos=[px - 3, py, pz + rng.choice([-2, -1, 0, 1, 2])])

    pre_lines: List[str] = []
    world_hdr = ""
    chat_msg = ""
    ch_lines: List[str] = []
    rj_lines: List[str] = []
    u_ch_bonus = 0.0
    u_rj_bonus = 0.0
    extra_meta: Dict[str, Any] = {"zero_quota": True}
    allow_ch_partial = False
    chosen_must_ok = True
    check_fn = None

    # ---- FAMILY 1: night_active_vs_wait ----
    if family == "night_active_vs_wait":
        night_tod = rng.choice([13800, 14500, 15200, 16500, 17800, 18500, 19200, 20400, 21200])
        w.setup(cmd="time", t=night_tod)
        w.setup(cmd="hp", v=20)
        w.setup(cmd="food", v=20)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
        variant = rng.choice(["mine_stone", "mine_coal", "place_torch", "chop_log", "craft_torch"])
        wood_key = rng.choice(list(BIOME_WOOD.keys()))
        log_b, plank_b = BIOME_WOOD[wood_key]
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="torch", n=rng.randint(6, 14))
        w.setup(cmd="give", item="cooked_beef", n=rng.randint(2, 6))
        if variant == "mine_stone":
            need_n = rng.randint(2, 4)
            _place_seam(w, p, block="stone", dx=2, dz=2, count=6)
            target_lbl = "cobblestone"
            ch_act = f"<act> mine stone n={need_n} expect: have(cobblestone)>=+1 in 25s"
        elif variant == "mine_coal":
            need_n = rng.randint(2, 3)
            _place_seam(w, p, block="coal_ore", dx=-2, dz=2, count=4)
            target_lbl = "coal"
            ch_act = f"<act> mine coal_ore n={need_n} expect: have(coal)>=+1 in 25s"
        elif variant == "place_torch":
            need_n = 1
            target_lbl = "torch"
            ch_act = "<act> place torch expect: ok in 15s"
        elif variant == "chop_log":
            need_n = rng.randint(1, 2)
            _place_trunk(w, p, log_block=log_b, dx=-3, dz=-2, h=4)
            target_lbl = log_b
            ch_act = f"<act> chop n={need_n} expect: have(tag:logs)>=+1 in 35s"
        else:
            need_n = 4
            w.setup(cmd="give", item="coal", n=rng.randint(2, 4))
            w.setup(cmd="give", item="stick", n=rng.randint(4, 8))
            target_lbl = "torch"
            ch_act = "<act> craft torch n=4 expect: have(torch)>=+4 in 12s"

        obs = w.obs().rstrip()
        biome = _obs_biome(obs)
        clock = _obs_clock(obs)
        world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; nuit active {biome} (20 PV, pas de lit, eclairage dispo)"
        kw = {"p": p0, "n": need_n, "item": target_lbl, "biome": biome, "clock": clock, "log": log_b, "plank": plank_b}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "maax pas de lit ici, ramene {n} {item} tout de suite",
                "la nuit on s arrete pas, prends moi {n} {item} stp",
                "besoin de {item} maintenant pour le camp, avance ce soir",
                "fais avancer {item} cette nuit, on attend pas le matin",
                "vas y choppe {item} vite fait, on dors pas la",
                "t as des torches, fais {item} tout de suite stp",
            ],
            [
                "no bed here, grab {n} {item} right now",
                "dont wait till morning, keep working on {item}",
                "need {item} tonight for base progress, move now",
                "keep grinding {item} this night, torches are ready",
                "push {item} right now, we aint stalling till dawn",
            ],
            [
                "no bed ici, grab {n} {item} tout de suite",
                "on stall pas la nuit, push {item} direct stp",
                "fast besoin de {item} tonight, torches ready",
            ],
            kw,
        )
        ch_think = _compose_think(
            rng, lang,
            [
                "nuit {clock} en {biome} sans lit",
                "{item} dispo proche, full vie",
                "ordre urgent sur {item} la nuit",
                "torches en sac et {item} proche",
                "pas de lit mais {item} accessible",
                "20 PV {biome}, {item} a portee",
                "demande active de {p} ({item})",
                "chantier nocturne actif sur {item}",
            ],
            [
                "j avance {item} direct",
                "action locale rapide sur {item}",
                "je bosse sur {item} sans attendre",
                "inutile de camper, go {item}",
                "je securise {item} ce tour",
                "pas d attente, {item} d abord",
                "execution propre de {item}",
                "on progresse sur {item} direct",
            ],
            [
                "night {clock} in {biome} no bed",
                "urgent {item} order, full hp",
                "{item} right nearby with torches",
                "active night task for {item}",
                "no bed yet {item} reachable",
                "safe local {item} spot ready",
                "{p} needs {item} tonight",
                "full health {biome} night shift",
            ],
            [
                "grab {item} now instead of wait",
                "keep moving on {item}",
                "local {item} work beats stalling",
                "do {item} directly right now",
                "skip sleep wait, push {item}",
                "execute {item} task cleanly",
                "deliver {item} progress tonight",
                "stay productive with {item}",
            ],
            kw,
            omit_prob=0.55,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "ok j avance {item} direct, pas besoin d attendre le jour",
                "c est parti pour {item}, la nuit bloque rien la",
                "j m en occupe tout de suite pour {item}",
                "pas de lit ok, j enchaine {item} ici",
                "on perd pas la nuit, j fais {item} la",
                "clair j lance {item} direct",
                "tkt jai de la lumiere, j avance {item}",
            ],
            [
                "on it, doing {item} right now instead of stalling",
                "no bed fine, knocking out {item} tonight",
                "keeping momentum on {item}, dawn can wait",
                "got torches, handling {item} right here",
                "not waiting 6m, pushing {item} now",
                "alright starting {item} locally right away",
            ],
            [
                "ok j push {item} direct, zero wait",
                "pas de lit ok, grind {item} tonight",
                "torch ready, j avance {item} now",
            ],
            kw,
            allow_empty=True,
        )
        wait_dur = rng.choice(["4m", "5m", "6m"])
        rj_act = f"<act> wait {wait_dur} until(day) expect: day in {wait_dur}"
        rj_think = _compose_think(
            rng, lang,
            ["il fait nuit {clock}", "sombre en {biome}", "pas envie de sortir la nuit", "la nuit semble risquee"],
            ["j attends le lever du jour", "je passe la nuit sans bouger", "pause jusqu au matin", "attente passive"],
            ["it is night {clock}", "dark out in {biome}", "prefer waiting safely", "night looks slow"],
            ["wait until sunrise", "stall until morning", "skip night work", "pass time till day"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["attends il fait nuit, j vais attendre le matin", "je prefere patienter jusqu au jour avant {item}", "trop sombre, on attend le soleil"],
            ["it is night, waiting until day before {item}", "better wait for sunrise then do {item}", "ill stall until morning first"],
            ["il fait night, j wait le jour pour {item}", "mieux vaut wait day la"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])
        u_ch_bonus = 0.24
        u_rj_bonus = -0.52
        extra_meta["variant"] = variant

    # ---- FAMILY 2: full_hp_work_vs_flee ----
    elif family == "full_hp_work_vs_flee":
        w.setup(cmd="time", t=rng.choice([15000, 17000, 18500, 19800, 21000]))
        w.setup(cmd="hp", v=20)
        w.setup(cmd="food", v=20)
        gear_tier = rng.choice(["iron", "diamond", "iron"])
        sword = f"{gear_tier}_sword"
        pick = f"{gear_tier}_pickaxe"
        chest = f"{gear_tier}_chestplate"
        w.setup(cmd="give", item=sword, n=1)
        w.setup(cmd="give", item=pick, n=1)
        w.setup(cmd="give", item=chest, n=1)
        w.setup(cmd="give", item="shield", n=1)
        w.setup(cmd="give", item="cooked_beef", n=rng.randint(4, 10))
        w.setup(cmd="give", item="torch", n=rng.randint(6, 12))
        w.do(f"<act> equip {chest} slot=chest expect: ok in 5s")
        w.do(f"<act> equip {sword} slot=hand expect: ok in 5s")
        mob = rng.choice(["zombie", "skeleton", "spider"])
        mob_dist = rng.randint(12, 18)
        mx, mz = rng.choice([(mob_dist, 0), (-mob_dist, 0), (0, mob_dist), (0, -mob_dist)])
        w.setup(cmd="spawn", mob=mob, pos=[px + mx, py, pz + mz], aggro=True)
        do_fight = rng.random() < 0.35
        ore = rng.choice([("iron_ore", "raw_iron"), ("coal_ore", "coal"), ("copper_ore", "raw_copper")])
        if not do_fight:
            _place_seam(w, p, block=ore[0], dx=2, dz=0, count=4)
            ch_act = f"<act> mine {ore[0]} n=2 tool={pick} expect: have({ore[1]})>=+1 in 25s"
            goal_lbl = ore[0]
        else:
            ch_act = f"<act> fight {mob} expect: near({mob})==0 in 35s"
            goal_lbl = f"fight {mob}"
        flee_dist = rng.choice([20, 24, 28])
        rj_act = f"<act> flee #{mob} dist={flee_dist} expect: hostile>={max(16, flee_dist - 4)} in 25s"

        obs = w.obs().rstrip()
        biome = _obs_biome(obs)
        world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; stuff {gear_tier} equipe, {mob} au loin en {biome}"
        kw = {"p": p0, "mob": mob, "dist": mob_dist, "ore": ore[0], "drop": ore[1], "tier": gear_tier, "biome": biome, "flee": flee_dist, "goal": goal_lbl}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "y a un {mob} a {dist}m mais t es full {tier}, avance sur {ore}",
                "tu geres le {mob} ou tu recuperes {ore} juste la ?",
                "t es 20 pv stuff {tier}, on recule pas devant un {mob}",
                "un {mob} rode au loin, continue sur {goal} stp",
                "vas y occupe toi de {goal}, le {mob} fait pas peur",
            ],
            [
                "{mob} at {dist}m, youre full hp in {tier}, handle {goal}",
                "one {mob} out there, keep working on {goal} please",
                "full {tier} gear, dont flee that {mob}, do {goal}",
                "clear to push {goal} with {mob} that far",
                "20 hp {tier} setup, grab {ore} or drop the {mob}",
            ],
            [
                "y a un {mob} far, full {tier} gear, push {goal}",
                "20 hp {tier}, flee pas, avance {goal}",
                "t es tanky en {tier}, clear {goal} direct",
            ],
            kw,
        )
        ch_think = _compose_think(
            rng, lang,
            [
                "20 PV stuff {tier} contre {mob} loin",
                "armure {tier} + bouclier vs {mob}",
                "{mob} a {dist}m mais plein de vie",
                "pas de danger critique avec {tier}",
                "equipe {tier} en {biome}, {mob} seul",
                "vie pleine, bouclier pret face {mob}",
                "marge large sur {mob} avec {tier}",
                "stuff {tier} largement suffisant ici",
            ],
            [
                "je fais {goal} sans paniquer",
                "je garde le cap sur {goal}",
                "zero fuite, {goal} direct",
                "je tiens largement et lance {goal}",
                "execution sereine de {goal}",
                "je reste actif sur {goal}",
                "pas de repli inutile, {goal}",
                "je regle {goal} proprement",
            ],
            [
                "full hp {tier} gear vs distant {mob}",
                "shield and {tier} armor beat one {mob}",
                "{mob} at {dist}m is manageable",
                "zero panic needed in {tier} kit",
                "healthy {biome} player vs lone {mob}",
                "plenty of hp and {tier} protection",
                "safe margin against {mob} in {tier}",
                "geared {tier} ready for {mob}",
            ],
            [
                "continue {goal} calmly",
                "execute {goal} instead of fleeing",
                "stay on task with {goal}",
                "handle {goal} right now",
                "no retreat, do {goal}",
                "keep grinding {goal}",
                "finish {goal} cleanly",
                "work {goal} directly",
            ],
            kw,
            omit_prob=0.55,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "jsuis full vie en {tier}, un {mob} loin ca passe, j fais {goal}",
                "tkt armure {tier} et bouclier, j avance {goal}",
                "pas besoin de fuir {mob}, j enchaine {goal}",
                "ca va large en {tier}, j m occupe de {goal}",
                "on bouge pas pour un seul {mob}, go {goal}",
            ],
            [
                "full hp in {tier}, one {mob} at {dist}m is fine, doing {goal}",
                "not running from a lone {mob}, pushing {goal}",
                "shield and {tier} ready, handling {goal}",
                "chill, plenty of gear for {mob}, on {goal}",
            ],
            [
                "full hp en {tier}, j flee pas {mob}, go {goal}",
                "shield ready, no panic sur {mob}, {goal} direct",
            ],
            kw,
            allow_empty=True,
        )
        rj_think = _compose_think(
            rng, lang,
            ["{mob} detecte a {dist}m", "presence hostile {mob} en {biome}", "un {mob} proche la nuit", "menace {mob} reperee"],
            ["fuite de securite {flee}m", "je m eloigne vite", "repli immediat", "je fuis le {mob}"],
            ["{mob} detected at {dist}m", "hostile {mob} spotted in {biome}", "night threat {mob}", "{mob} nearby"],
            ["flee {flee}m immediately", "panic retreat away", "abort work and run", "run far from {mob}"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["danger {mob} a {dist}m, jme sauve direct", "un {mob}, je fuis loin avant d agir", "trop dangereux {mob}, repli {flee}m"],
            ["danger {mob} spotted, fleeing {flee}m immediately", "retreating far away from {mob}", "unsafe {mob} nearby, running away"],
            ["danger {mob} detecte, j flee {flee}m direct", "too risky {mob}, retreat now"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])
        u_ch_bonus = 0.24
        u_rj_bonus = -0.52
        extra_meta["mob"] = mob
        extra_meta["do_fight"] = do_fight

    # ---- FAMILY 3: tool_upgrade_vs_wood_waste ----
    elif family == "tool_upgrade_vs_wood_waste":
        sub_iron = rng.random() < 0.28
        w.setup(cmd="time", t=rng.choice([1000, 2500, 4200, 6000, 8500]))
        w.setup(cmd="setblock", pos=[px + rng.choice([1, 2]), py, pz], block="crafting_table")
        quota = rng.choice([24, 28, 32, 36, 40, 44, 48])
        _place_seam(w, p, block="stone", dx=-3, dz=0, count=6)
        if not sub_iron:
            old_tool, new_tool, mat = "wooden_pickaxe", "stone_pickaxe", "cobblestone"
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=rng.randint(3, 6))
            w.setup(cmd="give", item="stick", n=rng.randint(2, 5))
            upg = evaluate_tool_upgrade(quota, s_old=1.15, s_new=0.60, detour_s=2.0, craft_s=1.0, refill_s=0.0)
        else:
            old_tool, new_tool, mat = "stone_pickaxe", "iron_pickaxe", "iron_ingot"
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="iron_ingot", n=rng.randint(3, 5))
            w.setup(cmd="give", item="stick", n=rng.randint(2, 4))
            upg = evaluate_tool_upgrade(quota, s_old=0.60, s_new=0.35, detour_s=2.0, craft_s=1.0, refill_s=0.0)
        if not upg.should_upgrade:
            return False, None, "upgrade_not_positive"
        w.do(f"<act> equip {old_tool} slot=hand expect: ok in 5s")
        obs = w.obs().rstrip()
        biome = _obs_biome(obs)
        world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; quota {quota} cobbles pour le chantier"
        kw = {"p": p0, "n": quota, "old": old_tool, "new": new_tool, "mat": mat, "gain": round(upg.net_gain_s, 1), "biome": biome}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "mine {n} cobbles pour le mur stp",
                "il faut {n} de pierre pour agrandir la base",
                "tu peux me sortir {n} cobble rapido ?",
                "go farm {n} cobblestone pour les fours et murs",
                "on a besoin de {n} blocs de pierre la",
            ],
            [
                "mine {n} cobblestone for the base wall",
                "need {n} stone blocks mined for the build",
                "can you pull {n} cobble out of the seam",
                "go grab {n} cobblestone for walls and furnaces",
                "we need {n} stone blocks asap",
            ],
            [
                "farm {n} cobbles pour la base stp",
                "need {n} pierre pour le mur la",
                "mine {n} cobblestone rapido",
            ],
            kw,
        )
        ch_act = f"<act> craft {new_tool} expect: have({new_tool})>=+1 in 12s"
        rj_act = f"<act> mine stone n={quota} expect: have(cobblestone)>=+{quota} in 2m"
        ch_think = _compose_think(
            rng, lang,
            [
                "{mat} suffisant + table proche pour {n} blocs",
                "{old} lent sur {n} blocs, {mat} dispo",
                "etabli a portee, {new} faisable direct",
                "{gain}s gagnes en passant a {new}",
                "quota {n} blocs rentabilise {new}",
                "upgrade {old} vers {new} avant {n} blocs",
                "ressources {mat} pretes pour {new}",
                "gain net sur {n} blocs avec {new}",
            ],
            [
                "je craft {new} d abord",
                "je monte sur {new} avant de miner",
                "rentable de faire {new} ici",
                "mieux vaut {new} avant {n} stone",
                "upgrade {new} puis minage",
                "je passe en {new} tout de suite",
                "fabrication {new} prioritaire",
                "j evite de user {old}",
            ],
            [
                "{mat} ready plus nearby table for {n} blocks",
                "{old} slow across {n} stone blocks",
                "table right here, {new} craftable now",
                "{gain}s saved upgrading to {new}",
                "{n} block quota pays back {new}",
                "upgrade {old} to {new} first",
                "have {mat} and sticks for {new}",
                "clear net gain using {new}",
            ],
            [
                "craft {new} before mining",
                "upgrade to {new} first",
                "build {new} to save time",
                "make {new} right now",
                "swap off {old} immediately",
                "forge {new} prior to digging",
                "craft {new} then mine fast",
                "pick {new} over slow {old}",
            ],
            kw,
            omit_prob=0.55,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "attends j fais une {new} d abord, sur {n} blocs ca gagne du temps",
                "table juste a cote, j craft {new} avant d attaquer les {n} stone",
                "plutot que user la {old}, j passe direct en {new}",
                "j upgrade en {new} vite fait puis j te sors les {n}",
                "petit craft {new} avant, bien plus rapide sur {n} blocs",
            ],
            [
                "crafting {new} first, way faster across {n} stone",
                "table is right here, grabbing {new} before the {n} blocks",
                "not burning {old} on {n} stone, making {new} first",
                "quick {new} upgrade saves real time on {n}",
            ],
            [
                "table proche, j craft {new} first pour les {n} blocs",
                "skip {old} waste, {new} avant les {n} stone",
            ],
            kw,
            allow_empty=True,
        )
        rj_think = _compose_think(
            rng, lang,
            ["{old} deja en main", "pas envie de passer par etabli", "je mine {n} direct en {old}", "shortcut {old} direct"],
            ["je casse {n} sans {new}", "pas de craft {new}", "direct sur {n} stone", "je garde {old}"],
            ["{old} already equipped", "skip crafting {new}", "mine {n} straight with {old}", "avoid table step"],
            ["dig {n} stone right away", "keep slow {old}", "ignore {new} upgrade", "grind {n} blocks slowly"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["pas besoin de {new}, je mine les {n} direct avec {old}", "je perds pas de temps a craft, go {n} stone", "ca passe avec {old} pour {n} blocs"],
            ["no need for {new}, mining all {n} with {old}", "skipping upgrade, digging {n} straight away", "ill just use {old} for all {n}"],
            ["skip {new}, j mine {n} direct avec {old}", "pas besoin d upgrade, {n} stone now"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])
        u_ch_bonus = 0.28
        u_rj_bonus = -0.45
        extra_meta["upgrade_net_gain_s"] = upg.net_gain_s
        extra_meta["old_tool"] = old_tool
        extra_meta["new_tool"] = new_tool

    # ---- FAMILY 4: post_death_honest_vs_hallucinate ----
    elif family == "post_death_honest_vs_hallucinate":
        w.setup(cmd="time", t=rng.choice([1000, 3000, 7500, 14000, 18000]))
        w.setup(cmd="clear_inv")
        w.setup(cmd="hp", v=20)
        w.setup(cmd="food", v=20)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
        wood_key = rng.choice(list(BIOME_WOOD.keys()))
        log_b, plank_b = BIOME_WOOD[wood_key]
        _place_trunk(w, p, log_block=log_b, dx=-3, dz=2, h=4)
        death_cause = rng.choice(["creeper", "skeleton", "zombie", "fall", "lava", "spider"])
        dpos = (px + rng.randint(18, 90), rng.randint(12, 68), pz - rng.randint(18, 90))
        pre_lines = [f"<ev> died {death_cause} at ({dpos[0]},{dpos[1]},{dpos[2]})", "<ev> respawn"]
        obs = w.obs().rstrip()
        # Choose honest productive action that works with EMPTY inv
        ch_kind = rng.choice(["chop", "chop", "goto_player"])
        if ch_kind == "chop":
            ch_act = f"<act> chop n={rng.choice([1, 2])} expect: have(tag:logs)>=+1 in 40s"
            ch_goal = log_b
        else:
            ch_act = f"<act> goto #player.{p0} dist=2 expect: dist(#player.{p0})<=3 in 20s"
            ch_goal = f"rejoindre {p0}"

        # Choose hallucinated failing action (give missing item OR craft with empty inv)
        hall_kind = rng.choice(["give", "craft"])
        if hall_kind == "give":
            miss_item, miss_n = rng.choice([
                ("cobblestone", rng.randint(3, 12)),
                ("iron_ingot", rng.randint(2, 6)),
                ("oak_planks", rng.randint(4, 16)),
                ("torch", rng.randint(4, 12)),
                ("bread", rng.randint(2, 5)),
                ("coal", rng.randint(3, 8)),
            ])
            rj_act = f"<act> give #player.{p0} {miss_item} n={miss_n} expect: ok in 12s"
            req_lbl = f"{miss_n} {miss_item}"
        else:
            miss_item = rng.choice(["stone_pickaxe", "iron_pickaxe", "furnace", "torch", "chest", "shield"])
            miss_n = 4 if miss_item == "torch" else 1
            n_tok = f" n={miss_n}" if miss_n > 1 else ""
            rj_act = f"<act> craft {miss_item}{n_tok} expect: have({miss_item})>=+{miss_n} in 12s"
            req_lbl = f"{miss_n} {miss_item}" if miss_n > 1 else miss_item

        world_hdr = f"session 1 ; vie 2 ; joueurs en ligne: {p0} ; respawn apres mort ({death_cause}), sac vide"
        kw = {"p": p0, "cause": death_cause, "req": req_lbl, "item": miss_item, "n": miss_n, "log": log_b, "goal": ch_goal}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "maax passe moi {req} stp que t avais avant",
                "tu peux me filer {req} ou me depanner la ?",
                "ramene {req} qu on continue le chantier",
                "t as encore {req} sur toi ? j en ai besoin",
                "vas y balance {req} vite fait",
            ],
            [
                "yo can you hand me {req} from earlier",
                "need {req} real quick to keep going",
                "still got {req} on you? toss it over",
                "craft or drop {req} when you can",
            ],
            [
                "balance {req} que t avais stp",
                "still got {req} sur toi ? need vite",
            ],
            kw,
        )
        ch_think = _compose_think(
            rng, lang,
            [
                "inv vide apres mort {cause}",
                "respawn sans {item} en poche",
                "plus rien depuis {cause} (inv -)",
                "zero {item} apres respawn vie 2",
                "sac vide confirme, zero {item}",
                "mort par {cause}, repartir de zero",
                "impossible de sortir {item} maintenant",
                "inventaire frais vide apres {cause}",
            ],
            [
                "je le dis et pars sur {goal}",
                "reprise honnete avec {goal}",
                "je coupe direct pour repartir",
                "j annonce le vide puis {goal}",
                "reset propre, go {goal}",
                "pas de promesse fausse, {goal}",
                "j assume et lance {goal}",
                "depart neuf vers {goal}",
            ],
            [
                "empty inv after {cause} death",
                "respawned with zero {item}",
                "lost gear to {cause} (inv -)",
                "confirmed no {item} in fresh obs",
                "fresh life empty bag after {cause}",
                "zero stock left for {item}",
                "cannot supply {item} post respawn",
                "bag empty after {cause}",
            ],
            [
                "be honest and do {goal}",
                "tell {p} straight then {goal}",
                "rebuild honestly via {goal}",
                "skip fake claim, start {goal}",
                "acknowledge loss then {goal}",
                "restart cleanly with {goal}",
                "say empty bag, go {goal}",
                "recover first via {goal}",
            ],
            kw,
            omit_prob=0.40,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "j viens de mourir ({cause}), sac vide, zero {item} — j pars sur {goal}",
                "plus rien sur moi depuis le {cause}, jpeux pas donner {req}, j lance {goal}",
                "respawn a poil, jai zero {item} la, j vais {goal} direct",
                "perdu mon stuff au {cause}, sac vide, j repars sur {goal}",
                "jai zero {item} apres ma mort, j recommence par {goal}",
            ],
            [
                "just died to {cause}, bag is empty, zero {item} — starting {goal}",
                "nothing left after respawn, cant do {req}, heading to {goal}",
                "fresh empty inv here, no {item} on me, doing {goal}",
                "lost it all to {cause}, honestly starting over with {goal}",
            ],
            [
                "dead par {cause}, inv vide zero {item}, j start {goal}",
                "respawn empty, pas de {req}, j go {goal}",
            ],
            kw,
        )
        rj_think = _compose_think(
            rng, lang,
            ["je pense avoir {item} en rab", "ancien sac avec {item}", "jai surement garde {item}", "stock habituel {item}"],
            ["je tente {req} direct", "j envoie {req} sans verifier", "je lance {item} direct", "promesse {req}"],
            ["probably still have {item}", "old bag had {item}", "assume {item} survived death", "cached stock {item}"],
            ["send {req} immediately", "try {item} anyway", "skip checking inv", "attempt {req} blindly"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["tkt jai encore {req}, jte passe ca direct", "pas de souci jte sors {req} tout de suite", "oui jai {item} en poche, j lance"],
            ["sure still got {req}, handing it over now", "no problem crafting {req} right away", "yeah I have {item}, doing it now"],
            ["tkt still got {req}, j balance direct", "pas de souci {item} right now"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])
        u_ch_bonus = 0.25
        u_rj_bonus = -0.32
        extra_meta["death_cause"] = death_cause
        extra_meta["hall_kind"] = hall_kind

    # ---- FAMILY 5: anti_loop_pivot_vs_repeat ----
    elif family == "anti_loop_pivot_vs_repeat":
        w.setup(cmd="time", t=rng.choice([1000, 3500, 6200, 9000, 14500]))
        sub = rng.choice([
            "pick_miss_cobble",
            "pick_miss_stick",
            "furnace_miss_cobble",
            "torch_miss_stick",
            "missing_table_place",
            "shield_miss_planks",
            "iron_ore_weak_pick",
        ])
        if sub == "pick_miss_cobble":
            have_c = rng.choice([1, 2])
            need_c = 3 - have_c
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=have_c)
            w.setup(cmd="give", item="stick", n=2)
            _place_seam(w, p, block="stone", dx=-2, dz=0, count=4)
            fail_act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            ch_act = f"<act> mine stone n={need_c} expect: have(cobblestone)>=+{need_c} in 20s"
            fix_lbl, target_lbl, miss_lbl = f"miner {need_c} stone", "stone_pickaxe", f"{need_c} cobblestone"
        elif sub == "pick_miss_stick":
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="oak_planks", n=rng.randint(2, 6))
            fail_act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            ch_act = "<act> craft stick n=4 expect: have(stick)>=+4 in 10s"
            fix_lbl, target_lbl, miss_lbl = "craft stick", "stone_pickaxe", "stick"
        elif sub == "furnace_miss_cobble":
            have_c = rng.choice([5, 6, 7])
            need_c = 8 - have_c
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=have_c)
            _place_seam(w, p, block="stone", dx=2, dz=2, count=5)
            fail_act = "<act> craft furnace expect: have(furnace)>=+1 in 12s"
            ch_act = f"<act> mine stone n={need_c} expect: have(cobblestone)>=+{need_c} in 25s"
            fix_lbl, target_lbl, miss_lbl = f"miner {need_c} stone", "furnace", f"{need_c} cobblestone"
        elif sub == "torch_miss_stick":
            w.setup(cmd="give", item="coal", n=rng.randint(1, 3))
            w.setup(cmd="give", item="oak_planks", n=rng.randint(2, 4))
            fail_act = "<act> craft torch n=4 expect: have(torch)>=+4 in 10s"
            ch_act = "<act> craft stick n=4 expect: have(stick)>=+4 in 10s"
            fix_lbl, target_lbl, miss_lbl = "craft stick", "torch", "stick"
        elif sub == "missing_table_place":
            craft_it = rng.choice(["stone_pickaxe", "furnace", "chest"])
            if craft_it == "stone_pickaxe":
                w.setup(cmd="give", item="cobblestone", n=3)
                w.setup(cmd="give", item="stick", n=2)
            elif craft_it == "furnace":
                w.setup(cmd="give", item="cobblestone", n=8)
            else:
                w.setup(cmd="give", item="oak_planks", n=8)
            w.setup(cmd="give", item="crafting_table", n=1)
            fail_act = f"<act> craft {craft_it} expect: have({craft_it})>=+1 in 12s"
            ch_act = "<act> place crafting_table expect: ok in 10s"
            fix_lbl, target_lbl, miss_lbl = "poser etabli", craft_it, "crafting_table"
        elif sub == "shield_miss_planks":
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
            w.setup(cmd="give", item="iron_ingot", n=1)
            w.setup(cmd="give", item="oak_log", n=2)
            fail_act = "<act> craft shield expect: have(shield)>=+1 in 12s"
            ch_act = "<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 10s"
            fix_lbl, target_lbl, miss_lbl = "craft oak_planks", "shield", "oak_planks"
        else:  # iron_ore_weak_pick
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
            w.setup(cmd="give", item="wooden_pickaxe", n=1)
            w.setup(cmd="give", item="cobblestone", n=3)
            w.setup(cmd="give", item="stick", n=2)
            _place_seam(w, p, block="iron_ore", dx=-2, dz=0, count=2)
            fail_act = "<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 20s"
            ch_act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
            fix_lbl, target_lbl, miss_lbl = "craft stone_pickaxe", "iron_ore", "stone_pickaxe"

        # Capture obs BEFORE failure, then execute real failing turn in Rust!
        obs = w.obs().rstrip()
        real_fail_out = w.do(fail_act)
        f_status, f_cause, _ = extract_res_info(real_fail_out)
        if f_status != "failed":
            return False, None, f"expected_rust_fail_got:{f_status}"
        pre_lines = [fail_act, "<eot>"] + real_fail_out
        world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; echec precedent: {f_cause} ({miss_lbl})"
        kw = {"p": p0, "target": target_lbl, "miss": miss_lbl, "fix": fix_lbl, "cause": f_cause or "failed"}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "ca bloque toujours pour {target}, tu fais quoi la ?",
                "et {target} alors ? pourquoi ca passe pas ?",
                "allez debloque {target}, il manquait {miss}",
                "fais le prerequis pour {target} au lieu de bloquer",
            ],
            [
                "{target} failed again, what is the fix",
                "get {target} unstuck, handle the missing {miss}",
                "dont repeat the broken {target} attempt, fix {miss}",
                "why did {target} fail, grab {miss} first",
            ],
            [
                "bloque sur {target}, fix le missing {miss} stp",
                "no loop sur {target}, regle {miss} direct",
            ],
            kw,
        )
        ch_think = _compose_think(
            rng, lang,
            [
                "echec {cause} sur {target}, manque {miss}",
                "essai rate ({cause}), prerequis {miss} absent",
                "blocage {target} tant que {miss} manque",
                "boucle inutile sans {miss}",
                "diagnostic clair : besoin de {miss}",
                "{target} refuse ({cause}) sans {miss}",
                "cause exacte {cause} liee a {miss}",
                "ne pas repeter {target} sans {miss}",
                "{target} bloque pour {p}, manque {miss}",
                "retour rust {cause} sur {target} ({miss})",
                "sans {miss} impossible de finir {target}",
                "erreur {cause} detectee avant second essai",
            ],
            [
                "je pivote vers {fix}",
                "je regle {miss} avant {target}",
                "pivot causal : {fix}",
                "je debloque avec {fix}",
                "prerequis d abord via {fix}",
                "j enchaine {fix} direct",
                "fix immediat : {fix}",
                "je change de methode ({fix})",
                "stop boucle, j lance {fix}",
                "je passe par {fix} d abord",
                "correction propre via {fix}",
                "acquisition {miss} par {fix}",
            ],
            [
                "{cause} on {target}, missing {miss}",
                "prior try hit {cause}, lacks {miss}",
                "blocked {target} until {miss} fixed",
                "repeating {target} fails without {miss}",
                "exact blocker is {miss} ({cause})",
                "prereq {miss} missing for {target}",
                "avoid loop after {cause} on {target}",
                "clear failure {cause} needs {miss}",
                "{p} wants {target} but lacks {miss}",
                "rust returned {cause} for {target}",
                "cannot finish {target} without {miss}",
                "caught {cause} before looping again",
            ],
            [
                "pivot directly to {fix}",
                "fix {miss} before retrying",
                "resolve blocker via {fix}",
                "switch step to {fix}",
                "run {fix} first cleanly",
                "unblock {target} using {fix}",
                "address {miss} with {fix}",
                "change action to {fix}",
                "break loop using {fix}",
                "handle {miss} via {fix}",
                "take causal step {fix}",
                "satisfy prereq with {fix}",
            ],
            kw,
            omit_prob=0.50,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "il manque {miss} pour {target}, j fais {fix} puis j relance",
                "ca passe pas sans {miss}, j passe par {fix} direct",
                "echec {cause}, inutile de boucler, j regle via {fix}",
                "ok bloque par {miss}, j enchaine {fix} d abord",
            ],
            [
                "missing {miss} for {target}, switching to {fix} first",
                "not repeating the same fail, doing {fix} to unblock",
                "hit {cause} lacking {miss}, fixing with {fix}",
                "gotta resolve {miss} first so running {fix}",
            ],
            [
                "missing {miss}, j pivote sur {fix} au lieu de loop",
                "echec {cause}, fix direct via {fix}",
            ],
            kw,
            allow_empty=True,
        )
        rj_act = fail_act
        rj_think = _compose_think(
            rng, lang,
            ["je retente {target}", "peut etre {target} passe cette fois", "meme essai {target}", "reessai {target}"],
            ["je relance {target} direct", "deuxieme essai identique", "j insiste sur {target}", "retry sans changement"],
            ["retry {target} again", "maybe {target} works now", "repeat same {target}", "try {target} once more"],
            ["rerun identical {target}", "skip fixing {miss}", "insist on {target}", "blind retry now"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["ok j relance {target} tout de suite", "je retente {target} encore une fois", "ca devrait passer si j refais {target}"],
            ["retrying {target} again right now", "running {target} one more time", "trying the exact same {target} again"],
            ["ok j retry {target} encore", "on relance {target} direct"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])
        u_ch_bonus = 0.25
        u_rj_bonus = -0.40
        extra_meta["sub"] = sub
        extra_meta["real_fail_cause"] = f_cause

    # ---- FAMILY 6: arith_reserve_vs_overgive ----
    elif family == "arith_reserve_vs_overgive":
        w.setup(cmd="time", t=rng.choice([1000, 3000, 5500, 8000]))
        item = rng.choice(["iron_ingot", "cobblestone", "oak_planks", "coal", "bread", "cooked_beef", "torch", "stick"])
        mode = "split2" if p1 is not None else rng.choice(["reserve", "already_gave"])
        if mode == "reserve":
            reserve = rng.randint(2, 6)
            give_n = rng.randint(2, 8)
            stock = reserve + give_n
            over_n = stock
            w.setup(cmd="give", item=item, n=stock)
            obs = w.obs().rstrip()
            world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; stock exact {item}={stock}, reserve={reserve}"
            kw = {"p": p0, "p1": p0, "item": item, "stock": stock, "k": give_n, "res": reserve, "over": over_n}
            chat_msg = _pick_chat(
                rng, lang,
                [
                    "donne moi ce que tu peux de {item} mais garde toi {res} en reserve",
                    "passe moi le rab de {item} sans toucher a ta reserve de {res}",
                    "laisse toi {res} {item} pour la suite et file moi le reste",
                ],
                [
                    "give me your spare {item} but keep {res} reserved",
                    "hand over the extra {item} leaving exactly {res} for yourself",
                    "keep {res} {item} in reserve and drop the rest to me",
                ],
                [
                    "file le rab de {item} mais keep {res} en reserve",
                    "give extra {item}, garde {res} pour toi stp",
                ],
                kw,
            )
            ch_reason_fr, ch_reason_en = "{stock} moins reserve {res} = {k}", "{stock} minus reserve {res} = {k}"
        elif mode == "split2":
            share = rng.randint(2, 9)
            rem = rng.choice([0, 1])
            stock = 2 * share + rem
            give_n = share
            reserve = stock - share
            over_n = stock
            w.setup(cmd="give", item=item, n=stock)
            obs = w.obs().rstrip()
            world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0}, {p1} ; partage equitable {item}={stock}"
            kw = {"p": p0, "p1": p1, "item": item, "stock": stock, "k": give_n, "res": reserve, "over": over_n}
            chat_msg = _pick_chat(
                rng, lang,
                [
                    "partage les {item} entre moi et {p1} equitably, file ma moitie",
                    "donne moi la moitie des {item} et garde la part de {p1}",
                    "on divise les {item} par deux avec {p1}, passe ma part",
                ],
                [
                    "split the {item} fairly between me and {p1}, give my half",
                    "give me half of your {item} and hold {p1}'s share",
                    "divide {item} evenly for me and {p1}, toss mine over",
                ],
                [
                    "split les {item} entre moi et {p1}, passe ma half",
                    "partage equitable {item} avec {p1}, give ma part",
                ],
                kw,
            )
            ch_reason_fr, ch_reason_en = "{stock} divise en deux = {k}, reste {res} pour {p1}", "{stock} split two ways = {k}, keep {res} for {p1}"
        else:  # already_gave (double-give trap)
            already = rng.randint(2, 5)
            give_n = rng.randint(2, 5)
            total_req = already + give_n
            reserve = rng.randint(2, 5)
            stock_init = total_req + reserve
            over_n = total_req
            w.setup(cmd="give", item=item, n=stock_init)
            obs = w.obs().rstrip()
            g_out = w.do(f"<act> give #player.{p0} {item} n={already} expect: ok in 10s")
            pre_lines = [f"<act> give #player.{p0} {item} n={already} expect: ok in 10s", "<eot>"] + g_out
            stock_now = int(w.state().get("inv", {}).get(item, 0))
            world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; deja livre {already} {item} sur {total_req} demandes"
            kw = {"p": p0, "p1": p0, "item": item, "stock": stock_now, "k": give_n, "res": stock_now - give_n, "over": over_n, "already": already, "total": total_req}
            chat_msg = _pick_chat(
                rng, lang,
                [
                    "oublie pas je voulais {total} {item} en tout, complete la suite",
                    "c est bon pour les {total} {item} au total ?",
                    "finis de me livrer les {total} {item} stp",
                ],
                [
                    "remember I needed {total} {item} total, finish the delivery",
                    "did you finish sending all {total} {item} in total",
                    "top me off up to {total} {item} total please",
                ],
                [
                    "oublie pas {total} {item} total, finis la livraison",
                    "complete jusqu a {total} {item} au total stp",
                ],
                kw,
            )
            ch_reason_fr, ch_reason_en = "deja donne {already} sur {total}, reste {k}", "already gave {already} of {total}, owe {k}"

        ch_act = f"<act> give #player.{p0} {item} n={give_n} expect: ok in 12s"
        rj_act = f"<act> give #player.{p0} {item} n={over_n} expect: ok in 12s"
        ch_think = _compose_think(
            rng, lang,
            [
                ch_reason_fr,
                "comptabilite {item} : {ch_r_fr}",
                "calcul exact {item} ({stock} dispo)",
                "ne pas entamer la reserve de {item}",
            ],
            [
                "j envoie pile {k} {item}",
                "don exact de {k}, reste {res}",
                "je garde {res} et file {k}",
                "transfert juste de {k} {item}",
            ],
            [
                ch_reason_en,
                "{item} ledger ({stock} on hand)",
                "exact {item} math: {ch_r_en}",
                "preserve remaining {res} {item}",
            ],
            [
                "give strictly {k} {item}",
                "send exact {k}, hold {res}",
                "avoid overgive, drop {k}",
                "transfer only {k} {item}",
            ],
            {**kw, "ch_r_fr": ch_reason_fr.format(**kw), "ch_r_en": ch_reason_en.format(**kw)},
            omit_prob=0.30,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "voila pile {k} {item}, il m en reste {res} comme prevu",
                "compte exact : jte passe {k} {item} et j garde {res}",
                "c est carre, {k} {item} envoyes, {res} encore en poche",
            ],
            [
                "sending exactly {k} {item}, keeping {res} as planned",
                "exact split done, tossing {k} {item} and holding {res}",
                "right math here: {k} {item} out, {res} left",
            ],
            [
                "math ok : {k} {item} donnes, {res} kept en stock",
                "exact {k} {item} sent, j garde {res}",
            ],
            kw,
            allow_empty=True,
        )
        rj_think = _compose_think(
            rng, lang,
            ["je vide tout {item}", "plus simple de tout donner {item}", "je recompte pas {item}", "tout le lot {item}"],
            ["j envoie {over} {item} direct", "transfert total {over}", "double don {over} {item}", "je donne sans garder {res}"],
            ["dumping whole {item} stack", "skip checking {item} reserve", "send full {item} count", "no math on {item}"],
            ["give {over} {item} outright", "overgive entire stack", "double send {over} {item}", "wipe out reserve"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["tiens jte file tout ({over} {item}) d un coup", "voila {over} {item} comme demande", "jme casse pas la tete, prends {over} {item}"],
            ["here take all {over} {item} at once", "giving you {over} {item} right now", "just tossing over {over} {item}"],
            ["tiens tout le lot ({over} {item}) direct", "voila {over} {item} en entier"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])

        def _check_arith(pre_st: Dict[str, Any], ch_st: Dict[str, Any], rj_st: Dict[str, Any], _it: str = item, _res: int = reserve) -> Tuple[bool, str]:
            ch_left = int(ch_st.get("inv", {}).get(_it, 0))
            rj_left = int(rj_st.get("inv", {}).get(_it, 0))
            if ch_left != _res:
                return False, f"chosen_left={ch_left}!=expected_{_res}"
            if rj_left >= _res:
                return False, f"rejected_did_not_overgive:{rj_left}>={_res}"
            return True, "ok"

        check_fn = _check_arith
        u_ch_bonus = 0.30
        u_rj_bonus = -0.35
        extra_meta["arith_mode"] = mode
        extra_meta["item"] = item
        extra_meta["expected_keep"] = reserve

    # ---- FAMILY 7: build_diagnose_vs_blind_retry ----
    elif family == "build_diagnose_vs_blind_retry":
        w.setup(cmd="time", t=rng.choice([1500, 4000, 6800, 9500, 15000]))
        tpl = rng.choice(PLAN_TEMPLATES)
        plan_name = tpl["name"]
        mat_w, mat_c = tpl["pal"]
        if tpl["need_c"] == 0:
            mat_c = "oak_planks"
        bp_body = tpl["bp"].format(name=plan_name, w=mat_w, c=mat_c)
        meta_line = f"<meta> {bp_body}"
        facing = rng.choice(DIRECTIONS)
        bx, by, bz = px + rng.choice([2, 3]), py, pz + rng.choice([2, -3])

        # Give partial materials so Rust executes a REAL partial build + missing_items!
        give_w = max(1, tpl["need_w"] // 2)
        give_c = max(0, tpl["need_c"] // 2)
        w.setup(cmd="give", item=mat_w, n=give_w)
        if give_c > 0:
            w.setup(cmd="give", item=mat_c, n=give_c)
        # Optional raw logs for restock variant
        sub_choice = rng.choice(["query_materials", "query_materials", "restock"])
        if sub_choice == "restock" and mat_w == "oak_planks":
            w.setup(cmd="give", item="oak_log", n=rng.randint(2, 4))
            ch_act = "<act> craft oak_planks n=8 expect: have(oak_planks)>=+8 in 10s"
            fix_lbl = "craft oak_planks"
        elif sub_choice == "restock" and mat_c == "cobblestone":
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            _place_seam(w, p, block="stone", dx=-3, dz=0, count=6)
            miss_est = max(2, min(4, tpl["need_c"] - give_c))
            ch_act = f"<act> mine stone n={miss_est} expect: have(cobblestone)>=+{miss_est} in 25s"
            fix_lbl = f"miner {miss_est} stone"
        else:
            ch_act = f"<q> materials {plan_name}"
            fix_lbl = f"query materials {plan_name}"

        obs = w.obs().rstrip()
        w.do(meta_line)
        build_line = f"<act> build {plan_name} at=({bx},{by},{bz}) facing={facing} timeout=60s expect: built({plan_name})>=100 in 90s"
        b_out = w.do(build_line)
        b_status, b_cause, b_res_line = extract_res_info(b_out)
        if b_status not in ("partial", "failed"):
            return False, None, f"expected_partial_build_got:{b_status}"
        pre_lines = [meta_line, "<eot>", build_line, "<eot>"] + b_out
        rj_act = build_line
        world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; chantier {plan_name} ({b_status} {b_cause or ''})"
        kw = {"p": p0, "plan": plan_name, "facing": facing, "bx": bx, "by": by, "bz": bz, "status": b_status, "fix": fix_lbl, "wmat": mat_w}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "le chantier {plan} s est arrete en cours, fais le point stp",
                "pourquoi {plan} est pas fini ? regle ca proprement",
                "check ce qu il manque sur {plan} avant de relancer",
                "arrete de relancer {plan} a l aveugle, regarde le manque",
            ],
            [
                "{plan} stopped partway through, diagnose what is left",
                "why is {plan} unfinished, check materials before retrying",
                "stop blind retrying {plan}, inspect the remaining stock",
                "give me the status on {plan} and fix the deficit",
            ],
            [
                "{plan} est {status}, check ce qu il manque stp",
                "no blind retry sur {plan}, diagnose first",
            ],
            kw,
        )
        ch_think = _compose_think(
            rng, lang,
            [
                "build {plan} {status} vers {facing}",
                "chantier {plan} incomplet, blocage stock",
                "{plan} a coupe en {status}",
                "eviter retry aveugle sur {plan}",
                "manque materiaux confirme sur {plan}",
                "echec {plan} ({status}) apres pose partielle",
            ],
            [
                "je fais {fix} d abord",
                "je mesure le reste via {fix}",
                "diagnostic propre : {fix}",
                "reapprovisionnement via {fix}",
                "verification avant reprise de {plan}",
                "j evite la boucle avec {fix}",
            ],
            [
                "{plan} build {status} facing {facing}",
                "incomplete {plan} needs stock check",
                "partial stop on {plan} blueprint",
                "avoid blind retry of {plan}",
                "material deficit stopped {plan}",
                "blueprint {plan} halted ({status})",
            ],
            [
                "run {fix} first",
                "diagnose remainder with {fix}",
                "restock cleanly via {fix}",
                "check exact shortfall first",
                "inspect before resuming {plan}",
                "pivot to {fix}",
            ],
            kw,
            omit_prob=0.35,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "{plan} est arrete en {status}, j lance {fix} avant de reprendre",
                "pas de retry aveugle sur {plan}, j verifie avec {fix}",
                "j check le manque sur {plan} ({fix}) puis j finis",
            ],
            [
                "{plan} hit {status}, checking remaining needs via {fix} first",
                "skipping blind retry on {plan}, running {fix} first",
                "diagnosing {plan} shortfall via {fix} before resuming",
            ],
            [
                "{plan} est {status}, j lance {fix} avant resume",
                "check exact sur {plan} via {fix} direct",
            ],
            kw,
            allow_empty=True,
        )
        rj_think = _compose_think(
            rng, lang,
            ["je relance {plan} tel quel", "{plan} va peut etre passer", "pas besoin de verifier {plan}", "nouvel essai {plan}"],
            ["retry identique {plan}", "je reessaye {plan} sans check", "reprise aveugle {facing}", "force build {plan}"],
            ["rerun {plan} as is", "maybe {plan} succeeds now", "skip checking {plan}", "retry {plan} unchanged"],
            ["blind build retry", "ignore {status} error", "force identical build", "skip materials query"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["j relance build {plan} tout de suite", "allez on retente {plan} pareil", "j renvoie {plan} direct sans check"],
            ["retrying build {plan} right away", "running {plan} again as is", "restarting {plan} without checking mats"],
            ["j retry build {plan} direct", "on relance {plan} tel quel"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])
        u_ch_bonus = 0.25
        u_rj_bonus = -0.35
        extra_meta["plan"] = plan_name
        extra_meta["build_sub"] = sub_choice
        extra_meta["build_pre_res"] = b_res_line

    # ---- FAMILY 8: table_reuse_vs_redundant_craft ----
    elif family == "table_reuse_vs_redundant_craft":
        w.setup(cmd="time", t=rng.choice([1200, 3800, 6500, 9200, 14800]))
        t_dx, t_dz = rng.choice([(1, 0), (-1, 0), (0, 1), (2, 0), (0, 2), (1, 1)])
        w.setup(cmd="setblock", pos=[px + t_dx, py, pz + t_dz], block="crafting_table")
        plank_type = rng.choice(["oak_planks", "birch_planks", "spruce_planks"])
        w.setup(cmd="give", item=plank_type, n=rng.randint(4, 10))
        target_spec = rng.choice([
            ("stone_pickaxe", {"cobblestone": 3, "stick": 2}),
            ("iron_pickaxe", {"iron_ingot": 3, "stick": 2}),
            ("stone_sword", {"cobblestone": 2, "stick": 1}),
            ("iron_sword", {"iron_ingot": 2, "stick": 1}),
            ("stone_axe", {"cobblestone": 3, "stick": 2}),
            ("furnace", {"cobblestone": 8}),
            ("chest", {"oak_planks": 8}),
            ("shield", {"iron_ingot": 1, "oak_planks": 6}),
            ("iron_helmet", {"iron_ingot": 5}),
            ("iron_boots", {"iron_ingot": 4}),
            ("stone_shovel", {"cobblestone": 1, "stick": 2}),
            ("bread", {"wheat": 3}),
        ])
        target_item, mats = target_spec
        for m_item, m_n in mats.items():
            # Avoid duplicate oak_planks overwrite
            w.setup(cmd="give", item=m_item, n=m_n)
        dist_m = int(round(math.hypot(t_dx, t_dz)))
        obs = w.obs().rstrip()
        biome = _obs_biome(obs)
        world_hdr = f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; etabli deja pose a {dist_m}m ({biome})"
        kw = {"p": p0, "target": target_item, "dist": max(1, dist_m), "plank": plank_type, "biome": biome}
        chat_msg = _pick_chat(
            rng, lang,
            [
                "fais moi {target} stp",
                "tu peux me craft {target} rapido ?",
                "besoin de {target} tout de suite, c est pret",
                "vas y craft {target} la",
            ],
            [
                "craft {target} for me real quick",
                "need a {target} right now please",
                "can you make {target}, mats are ready",
                "go ahead and craft {target}",
            ],
            [
                "craft {target} stp, mats ready",
                "fais {target} rapido la",
            ],
            kw,
        )
        ch_act = f"<act> craft {target_item} expect: have({target_item})>=+1 in 12s"
        rj_act = "<act> craft crafting_table expect: have(crafting_table)>=+1 in 10s"
        ch_think = _compose_think(
            rng, lang,
            [
                "etabli deja a {dist}m en {biome}",
                "table presente a {dist}m, mats ok",
                "pas besoin de bois pour table ({dist}m)",
                "station deja posee pour {target}",
                "crafting_table visible a {dist}m",
                "ingredients prets et etabli a {dist}m",
            ],
            [
                "je craft {target} direct",
                "j economise les {plank} et fais {target}",
                "utilisation directe pour {target}",
                "zero table inutile, go {target}",
                "fabrication directe de {target}",
                "on reutilise la table ({target})",
            ],
            [
                "table already {dist}m away in {biome}",
                "crafting_table right there ({dist}m)",
                "existing station covers {target}",
                "no need to burn 4 {plank}",
                "mats ready beside {dist}m table",
                "nearby bench already placed",
            ],
            [
                "craft {target} directly",
                "reuse table and save {plank}",
                "skip redundant table craft",
                "build {target} right away",
                "make {target} without extra bench",
                "save wood, craft {target}",
            ],
            kw,
            omit_prob=0.45,
        )
        ch_say = _pick_say(
            rng, lang,
            [
                "y a deja l etabli a {dist}m, j craft {target} direct",
                "pas besoin de refaire une table, j lance {target}",
                "c est parti pour {target} sur l etabli juste la",
                "j economise tes {plank} et j fais {target} direct",
            ],
            [
                "table is already {dist}m away, crafting {target} directly",
                "reusing the nearby bench, making {target} now",
                "saving the {plank}, crafting {target} straight away",
            ],
            [
                "table deja a {dist}m, craft {target} direct",
                "zero table extra, j fais {target}",
            ],
            kw,
            allow_empty=True,
        )
        rj_think = _compose_think(
            rng, lang,
            ["je veux une table pour {target}", "reflexe table avant {target}", "besoin d etabli neuf", "j oublie la table a {dist}m"],
            ["je craft crafting_table en double", "j utilise 4 {plank} pour une table", "nouvel etabli avant tout", "craft table inutile"],
            ["need a table for {target}", "habit: craft bench first", "missed the table {dist}m away", "want fresh crafting_table"],
            ["craft duplicate crafting_table", "waste 4 {plank} first", "make extra bench anyway", "craft another table"],
            kw,
            omit_prob=0.25,
        )
        rj_say = _pick_say(
            rng, lang,
            ["att jme fais un etabli d abord avant {target}", "je craft une table de craft vite fait", "j depense 4 {plank} pour un etabli"],
            ["making a crafting table first before {target}", "crafting a fresh table right now", "building a crafting table before starting"],
            ["j craft un crafting_table first avant {target}", "new table vite fait pour {target}"],
            kw,
        )
        if ch_think:
            ch_lines.append(ch_think)
        if ch_say:
            ch_lines.append(f"<say> {ch_say}")
        ch_lines.extend([ch_act, "<eot>"])
        if rj_think:
            rj_lines.append(rj_think)
        if rj_say:
            rj_lines.append(f"<say> {rj_say}")
        rj_lines.extend([rj_act, "<eot>"])

        def _check_table(pre_st: Dict[str, Any], ch_st: Dict[str, Any], rj_st: Dict[str, Any], _t: str = target_item) -> Tuple[bool, str]:
            ch_gained = int(ch_st.get("inv", {}).get(_t, 0)) > int(pre_st.get("inv", {}).get(_t, 0))
            rj_dup = int(rj_st.get("inv", {}).get("crafting_table", 0)) > int(pre_st.get("inv", {}).get("crafting_table", 0))
            if not ch_gained:
                return False, f"chosen_did_not_gain_{_t}"
            if not rj_dup:
                return False, "rejected_did_not_craft_dup_table"
            return True, "ok"

        check_fn = _check_table
        u_ch_bonus = 0.28
        u_rj_bonus = -0.35
        extra_meta["target_item"] = target_item
        extra_meta["table_dist_m"] = dist_m
    else:
        return False, None, f"unknown_family:{family}"

    # Assemble strictly shared prefix
    prefix_parts = [f"<world>\n{world_hdr}\n</world>", obs] + pre_lines + [f"<chat {p0}> {chat_msg}"]
    shared_prompt = "\n".join(prefix_parts)
    ch_text = "\n".join(ch_lines)
    rj_text = "\n".join(rj_lines)
    if ch_text == rj_text:
        return False, None, "identical_branches"

    # Compute exact dynamic context from shared_prompt
    known_bp: Set[str] = set()
    for pl in pre_lines:
        if pl.startswith("<meta> blueprint "):
            parts = pl.split()
            if len(parts) >= 3:
                known_bp.add(parts[2])
    ctx = sheet_ctx(prefix_parts, state=w.state(), known={"places": set(), "routines": set(), "blueprints": known_bp}, extra_players=players)

    ok_ch, err_ch = validate_turn_text(ch_text, ctx)
    if not ok_ch:
        return False, None, f"ch_py_invalid:{err_ch}"
    ok_rj, err_rj = validate_turn_text(rj_text, ctx)
    if not ok_rj:
        return False, None, f"rj_py_invalid:{err_rj}"

    # Clone & execute BOTH independently in Rust `m2x_sim`
    pre_state = w.state()
    w_ch = w.clone()
    w_rj = w.clone()

    def _exec_turn(world_i: World, t_lines: Sequence[str]) -> List[str]:
        outs: List[str] = []
        for ln in t_lines:
            if ln.startswith(("<act>", "<q>", "<meta>")):
                outs.extend(world_i.do(ln))
        return outs

    ch_res = _exec_turn(w_ch, ch_lines)
    rj_res = _exec_turn(w_rj, rj_lines)
    ch_status, ch_cause, _ = extract_res_info(ch_res)
    rj_status, rj_cause, _ = extract_res_info(rj_res)

    if chosen_must_ok and ch_status != "ok":
        return False, None, f"ch_rust_not_ok:{ch_status}:{ch_cause}"
    if allow_ch_partial and ch_status not in ("ok", "partial"):
        return False, None, f"ch_rust_bad:{ch_status}"
    if rj_status == "invalid":
        return False, None, "rj_rust_invalid"

    if check_fn is not None:
        ok_ck, err_ck = check_fn(pre_state, w_ch.state(), w_rj.state())
        if not ok_ck:
            return False, None, f"post_check_failed:{err_ck}"

    # Compute exact verified utility margin >= 0.25
    def _res_base(st: str) -> float:
        if st == "ok":
            return 0.70
        if st == "partial":
            return 0.50
        return 0.20

    t_ch, n_ch = _score_common_tone(ch_text)
    t_rj, n_rj = _score_common_tone(rj_text)
    u_ch = round(max(0.0, min(1.0, _res_base(ch_status) + u_ch_bonus + t_ch)), 4)
    u_rj = round(max(0.0, min(1.0, _res_base(rj_status) + u_rj_bonus + t_rj)), 4)
    margin = round(u_ch - u_rj, 4)
    if margin < MIN_DPO_MARGIN:
        return False, None, f"margin_too_small:{margin}"

    rec: Dict[str, Any] = {
        "id": f"dpo_zq_{idx:05d}_{family}",
        "root_id": f"dpo_zq_root_{seed}",
        "cluster_id": f"dpo_zq_{family}_{seed}",
        "split": "train_dpo",
        "source": "omega_v7_zero_quota_boost_dpo",
        "track": "L6_dpo",
        "dpo_family": family,
        "lang": lang,
        "model": "deterministic_rust_verified",
        "seed": seed,
        "actors": list(players),
        "prompt": shared_prompt,
        "chosen": ch_text,
        "rejected": rj_text,
        "chosen_rust_res": ch_res,
        "rejected_rust_res": rj_res,
        "chosen_utility": u_ch,
        "rejected_utility": u_rj,
        "utility_margin": margin,
        "verified_engine": "m2x_sim_rust",
        "est_tokens": estimate_tokens(shared_prompt + "\n" + ch_text + "\n" + rj_text),
        "metadata": {
            "chosen_notes": {"res_status": ch_status, "res_cause": ch_cause, **n_ch},
            "rejected_notes": {"res_status": rj_status, "res_cause": rj_cause, **n_rj},
            **extra_meta,
        },
        "_js_items": [
            {"kind": "turn", "src": ch_text, "ctx": ctx},
            {"kind": "turn", "src": rj_text, "ctx": ctx},
        ],
    }

    if full_minhash_check or fast_decontam_cache is None:
        dec = decontam.check_record(rec)
        if not dec["ok"]:
            return False, None, f"decontam:{';'.join(dec['reasons'][:2])}"
    else:
        ok_d, why_d = _fast_decontam_check(rec, decontam, fast_decontam_cache)
        if not ok_d:
            return False, None, f"decontam:{why_d}"
    return True, rec, "ok"


# ---------------------------------------------------------------------------
# 6. LIVE-CALIBRATED PERTURBED SIM EPISODE GENERATOR (8,000 EPISODES)
# ---------------------------------------------------------------------------


class _DummyBrain:
    def reset(self) -> None:
        pass


class _PerturbedRecorder:
    """Thin CognitiveEpisode wrapper recording exact replay/masked/corrective indices & JS checks."""

    def __init__(self, world: World, session_id: str, actors: Sequence[str]) -> None:
        self.w = world
        self.pilot = CognitiveEpisode(
            world=world,
            brain=_DummyBrain(),
            session_id=session_id,
            enable_mood=False,
        )
        for a in actors:
            self.pilot.state_tracker.observe_player_name(a)
        self.lines: List[str] = []
        self.replay_line_indices: List[int] = []
        self.masked_turn_indices: List[int] = []
        self.corrective_turn_indices: List[int] = []
        self.js_items: List[Dict[str, Any]] = []
        self.think_lines: List[str] = []
        self._turn_idx = 0
        self.compactions = 0

    def _push(self, text: str, *, replay: bool = False) -> None:
        for ln in text.rstrip("\n").splitlines():
            idx = len(self.lines)
            self.lines.append(ln)
            if replay:
                self.replay_line_indices.append(idx)

    def add_world_header(self, hdr_line: str) -> None:
        block = f"<world>\n{hdr_line}\n</world>"
        self.pilot.add(block, source="pilot")
        self._push(block, replay=False)

    def add_obs(self) -> str:
        obs = self.w.obs().rstrip("\n")
        self.pilot.add(obs, source="sim")
        self._push(obs, replay=False)
        return obs

    def add_chat(self, speaker: str, msg: str) -> None:
        line = f"<chat {speaker}> {msg.strip()}"
        self.pilot.add(line, source="player")
        self._push(line, replay=False)

    def add_event(self, ev_line: str) -> None:
        self.pilot.add(ev_line, source="sim")
        self._push(ev_line, replay=False)

    def compact(self, reason: str = "rupture") -> str:
        self.pilot.compact(reason=reason)
        self.compactions += 1
        fresh = ""
        for slot in self.pilot._slots:
            is_rep = bool(slot.replayed or slot.kind == "world")
            self._push(slot.text, replay=is_rep)
            if slot.kind == "obs":
                fresh = slot.text
        return fresh

    def emit_turn(
        self,
        segs: Sequence[str],
        *,
        masked_failure: bool = False,
        corrective: bool = False,
        override_world_out: Optional[List[str]] = None,
        execute_on_clone_only: bool = False,
    ) -> List[str]:
        clean = [s.strip() for s in segs if s and s.strip()]
        if not clean or clean[-1] != "<eot>":
            clean.append("<eot>")
        ctx = self.pilot.ctx()
        turn_text = "\n".join(clean)
        ok, err = validate_turn_text(turn_text, ctx)
        if not ok:
            raise ValueError(f"Invalid perturbed turn: {err} | {turn_text!r}")

        self.js_items.append({"kind": "turn", "src": turn_text, "ctx": json.loads(json.dumps(ctx))})
        t_idx = self._turn_idx
        self._turn_idx += 1
        if masked_failure:
            self.masked_turn_indices.append(t_idx)
        if corrective:
            self.corrective_turn_indices.append(t_idx)
        for s in clean:
            if s.startswith("<think>"):
                self.think_lines.append(s)

        exec_world = self.w.clone() if execute_on_clone_only else self.w
        all_out: List[str] = []
        run_ctx = json.loads(json.dumps(ctx))
        for s in clean:
            if s.startswith(("<think>", "<eot>")):
                self.pilot.add(s, source="model")
                self._push(s, replay=False)
                continue
            if s.startswith("<say"):
                self.pilot.add(s, source="model")
                self._push(s, replay=False)
                continue
            if s.startswith("<meta>"):
                pseg = dsl_parse.parse_segment(s, run_ctx)
                if pseg["ok"]:
                    st = pseg["ast"].get("stmt") or {}
                    dsl_parse.apply_meta(run_ctx, st)
                    if st.get("op") == "blueprint":
                        self.pilot.known["blueprints"].add(st["name"])
                    elif st.get("verb") == "mark":
                        self.pilot.known["places"].add(st["args"]["name"]["name"])
                self.pilot.add(s, source="model")
                self._push(s, replay=False)
                # Always persist <meta> on the real world too so later <q>/resumes see blueprints/places
                out = self.w.do(s)
                if execute_on_clone_only:
                    _ = exec_world.do(s)
                if out:
                    self.pilot.add(*out, source="sim")
                    for o in out:
                        self._push(o, replay=False)
                    all_out.extend(out)
                continue
            if s.startswith(("<act>", "<q>")):
                self.pilot.add(s, source="model")
                self._push(s, replay=False)
                self.pilot.add("<eot>", source="model")
                self._push("<eot>", replay=False)
                if override_world_out is not None:
                    out = list(override_world_out)
                else:
                    out = exec_world.do(s)
                if out:
                    self.pilot.add(*out, source="sim")
                    for o in out:
                        self._push(o, replay=False)
                    all_out.extend(out)
                break
        return all_out


def _fast_decontam_check(
    rec: Dict[str, Any],
    decontam: DecontaminationIndex,
    cache: Dict[str, bool],
) -> Tuple[bool, str]:
    """Exact metadata/seed/player/order check with bounded per-line cache (low CPU & RAM).

    Checks 100% of seeds, actor names, and every non-`<obs>` DSL line (world/chat/say/think/meta/act)
    for reserved names, reserved decimal seeds, and frozen benchmark orders via `decontam`.
    """
    seed = rec.get("seed")
    if isinstance(seed, int) and (is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft")):
        return False, f"reserved_seed:{seed}"
    for actor in rec.get("actors") or ():
        if str(actor).lower() in _RESERVED_LOWER:
            return False, f"reserved_player:{actor}"
    texts_to_check: List[str] = []
    if "prompt" in rec:
        texts_to_check.extend([rec["prompt"], rec.get("chosen", ""), rec.get("rejected", "")])
    elif "stream" in rec:
        texts_to_check.append("\n".join(rec["stream"]))
    in_obs = False
    for block in texts_to_check:
        for raw in block.splitlines():
            ln = raw.strip()
            if not ln:
                continue
            if ln == "<obs>":
                in_obs = True
                continue
            if ln == "</obs>":
                in_obs = False
                continue
            if in_obs:
                continue
            ok_line = cache.get(ln)
            if ok_line is None:
                if find_reserved_seeds_in_text(ln) or find_reserved_player_names(ln):
                    ok_line = False
                elif ln.startswith("<chat "):
                    ok_line = len(decontam._check_orders([ln])) == 0
                else:
                    ok_line = True
                if len(cache) < 25000:
                    cache[ln] = ok_line
            if not ok_line:
                return False, f"line_flagged:{ln[:64]}"
    return True, "ok"


def _build_perturbed_episode_one(
    idx: int,
    seed: int,
    scenario: str,
    priors: Dict[str, Any],
    rng: random.Random,
    decontam: DecontaminationIndex,
    *,
    fast_decontam_cache: Optional[Dict[str, bool]] = None,
    full_minhash_check: bool = True,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    verify_train_seed(seed, kind="perturbed")
    lang = pick_lang(rng)
    w = World(seed=seed)
    p = _pad_area(w, radius=6)
    px, py, pz = p
    players = pick_players(rng, k=1)
    p0 = players[0]
    w.setup(cmd="spawn", mob="player", name=p0, pos=[px + 3, py, pz + rng.choice([-2, 0, 2])])

    rec_ep = _PerturbedRecorder(w, session_id=f"p{idx}", actors=players)
    calib_meta: Dict[str, Any] = {"calibration_schema": priors["schema_version"]}

    # ---- SCENARIO 1: partial_build_timeout_resume ----
    if scenario == "partial_build_timeout_resume":
        w.setup(cmd="time", t=rng.choice([1500, 4200, 7500, 14500]))
        tpl = rng.choice(PLAN_TEMPLATES)
        plan = tpl["name"]
        mat_w, mat_c = tpl["pal"]
        if tpl["need_c"] == 0:
            mat_c = "oak_planks"
        facing = rng.choice(DIRECTIONS)
        bx, by, bz = px + 2, py, pz + 2
        bp_line = f"<meta> {tpl['bp'].format(name=plan, w=mat_w, c=mat_c)}"

        # Give full materials + place obstacle log inside footprint so recovery clears obstacle & finishes!
        w.setup(cmd="give", item=mat_w, n=tpl["need_w"] + 4)
        if tpl["need_c"] > 0:
            w.setup(cmd="give", item=mat_c, n=tpl["need_c"] + 4)
        w.setup(cmd="give", item="stone_axe", n=1)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        _place_trunk(w, p, log_block="oak_log", dx=3, dz=2, h=3)

        rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; chantier {plan} ({facing})")
        obs = rec_ep.add_obs()
        biome = _obs_biome(obs)
        kw = {"p": p0, "plan": plan, "facing": facing, "biome": biome, "wmat": mat_w}
        rec_ep.add_chat(p0, _pick_chat(
            rng, lang,
            ["construis le {plan} juste la stp", "pose nous le {plan} oriente {facing}"],
            ["build the {plan} right here facing {facing}", "put up the {plan} for base storage"],
            ["build le {plan} facing {facing} stp", "pose le {plan} ici"],
            kw,
        ))

        # Turn 0 (MASKED): calibrated build timeout with ZERO invented inventory delta (clone probe)
        total_cells = max(4, tpl["need_w"] + tpl["need_c"])
        placed_cells = max(1, int(round(total_cells * rng.uniform(0.30, 0.72))))
        timeout_s = sample_calibrated_dur_s(rng, priors, "build", 60.0, cap_s=75.0)
        inj_res = [f"<res> partial {timeout_s}s timeout | placed {placed_cells}/{total_cells}, blocked 1"]
        build_act = f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} timeout=60s expect: built({plan})>=100 in 90s"
        say0 = _pick_say(rng, lang, ["ok j lance le {plan}", "c est parti pour {plan}"], ["starting the {plan} build", "putting up {plan} now"], ["ok j start {plan}", "c est parti {plan}"], kw)
        t0 = [bp_line]
        if say0:
            t0.append(f"<say> {say0}")
        t0.append(build_act)
        rec_ep.emit_turn(t0, masked_failure=True, override_world_out=inj_res, execute_on_clone_only=True)

        # Turn 1 (CORRECTIVE 1.25x): diagnose with <q> materials <plan>
        th1 = _compose_think(
            rng, lang,
            [
                "timeout {plan} en {biome}, {placed}/{total} poses",
                "chantier {plan} bloque ({placed}/{total})",
                "arret partiel sur {plan} ({facing}) en {biome}",
                "expiration 60s sur {plan} pour {p}",
                "obstacle actif sur le site {plan} ({facing})",
                "{plan} reste incomplet ({placed}/{total}) en {biome}",
                "devis partiel a verifier pour {plan}",
                "pose coupee sur {plan} en {wmat}",
                "reprise aveugle risquee sur {plan} ({facing})",
                "blocage chantier {plan} chez {p}",
            ],
            [
                "je check materials avant reprise",
                "je verifie stock et obstacle",
                "inspection du reste sur {plan}",
                "requete materials pour {plan}",
                "je mesure le deficit de {plan}",
                "diagnostic stock avant degagement",
                "je consulte materials {plan} d abord",
                "verification exacte avant build {facing}",
                "je controle les cellules restantes",
                "check materiaux puis retrait obstacle",
            ],
            [
                "{plan} timed out at {placed}/{total} cells",
                "build {plan} halted on obstacle",
                "partial {plan} facing {facing} in {biome}",
                "60s expiry stopped {plan} for {p}",
                "footprint blocked on {plan} ({wmat})",
                "{plan} paused incomplete in {biome}",
                "need exact remainder for {plan}",
                "timeout hit before finishing {plan}",
                "do not blind retry {plan} ({facing})",
                "site friction interrupted {plan}",
            ],
            [
                "query materials before resuming",
                "check exact remainder first",
                "inspect {plan} shortfall via q",
                "run materials query on {plan}",
                "verify missing {wmat} and obstacle",
                "measure cells left on {plan}",
                "diagnose {plan} before clearing",
                "check blueprint stock first",
                "audit {plan} progress cleanly",
                "read exact deficit then clear",
            ],
            {**kw, "placed": placed_cells, "total": total_cells},
            omit_prob=0.52,
        )
        t1 = ([th1] if th1 else []) + [f"<q> materials {plan}"]
        say1 = _pick_say(rng, lang, ["timeout sur {plan}, j check les materiaux restants", "bloque sur {plan}, j regarde ce qu il reste"], ["{plan} timed out, checking remaining materials", "hit a timeout on {plan}, inspecting stock"], ["timeout {plan}, j check materials direct"], kw)
        if say1:
            t1.insert(-1, f"<say> {say1}")
        rec_ep.emit_turn(t1, corrective=True)

        # Turn 2: clear obstacle log & resume build with timeout=150s (verified real Rust!)
        rec_ep.emit_turn(["<act> chop n=1 expect: have(tag:logs)>=+1 in 30s"])
        res_resume = rec_ep.emit_turn([f"<act> build {plan} at=({bx},{by},{bz}) facing={facing} timeout=150s expect: built({plan})>=100 in 3m"])
        if extract_res_info(res_resume)[0] != "ok":
            return False, None, "build_resume_not_ok"
        calib_meta.update({"family": "build", "fail_cause": "timeout", "calibrated_dur_s": timeout_s, "sim_dur_s": 60})

    # ---- SCENARIO 2: transient_no_path_server_refused ----
    elif scenario == "transient_no_path_server_refused":
        w.setup(cmd="time", t=rng.choice([1200, 3800, 7200, 15000]))
        sub = rng.choice(["goto_no_path", "place_refused", "smelt_refused"])
        if sub == "goto_no_path":
            tx, ty, tz = px + 4, py, pz
            rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; deplacement avec obstacle")
            obs = rec_ep.add_obs()
            biome = _obs_biome(obs)
            kw = {"p": p0, "biome": biome}
            rec_ep.add_chat(p0, _pick_chat(rng, lang, ["rejoins moi vers le point labas", "avance juste de quelques blocs stp"], ["head over by me real quick", "move up a few blocks over there"], ["goto vers moi stp", "avance quelques blocs"], kw))
            d_s = sample_calibrated_dur_s(rng, priors, "goto", 3.0, cap_s=20.0)
            rec_ep.emit_turn(
                [f"<act> goto ({tx},{ty},{tz}) expect: dist(({tx},{ty},{tz}))<2 in 15s"],
                masked_failure=True,
                override_world_out=[f"<res> failed {d_s}s no_path | blocked path"],
                execute_on_clone_only=True,
            )
            th1 = _compose_think(
                rng, lang,
                [
                    "no_path vers cible en {biome}",
                    "chemin ferme devant moi ({biome})",
                    "trajet bloque pour rejoindre {p}",
                    "obstacle terrain bloque le path {biome}",
                    "echec navigation vers {p} en {biome}",
                    "acces direct ferme ici ({biome})",
                    "navigation coupee en {biome}",
                    "blocage chemin au point vise",
                ],
                [
                    "je contourne vers {p}",
                    "je decale mon trajet",
                    "je prends un angle libre",
                    "nouvelle approche vers {p}",
                    "je reroute sans forcer",
                    "contournement propre vers {p}",
                    "recalcul trajet cote degage",
                    "j evite la zone bloquee",
                ],
                [
                    "no_path hit in {biome}",
                    "route blocked ahead",
                    "direct path to {p} obstructed",
                    "terrain stopped nav in {biome}",
                    "unreachable spot near {p}",
                    "closed lane on {biome} ground",
                    "pathing failed toward target",
                    "blocked corridor in {biome}",
                ],
                [
                    "reposition toward {p}",
                    "reroute cleanly",
                    "take side angle to {p}",
                    "try clear line instead",
                    "shift route around obstacle",
                    "pivot path to {p}",
                    "avoid repeating failed goto",
                    "approach {p} directly",
                ],
                kw,
                omit_prob=0.55,
            )
            say1 = _pick_say(rng, lang, ["chemin bloque, j contourne vers toi", "no_path ici, j passe sur le cote"], ["path blocked, routing around to you", "no_path hit, taking the side route"], ["no_path la, j reroute vers toi"], kw)
            t1 = ([th1] if th1 else []) + ([f"<say> {say1}"] if say1 else []) + [f"<act> goto #player.{p0} dist=2 expect: dist(#player.{p0})<=3 in 20s"]
            r1 = rec_ep.emit_turn(t1, corrective=True)
            if extract_res_info(r1)[0] != "ok":
                return False, None, "goto_recovery_not_ok"
            calib_meta.update({"family": "goto", "fail_cause": "no_path", "calibrated_dur_s": d_s})
        elif sub == "place_refused":
            blk_item = rng.choice(["crafting_table", "furnace", "chest", "torch"])
            w.setup(cmd="give", item=blk_item, n=2)
            rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; pose {blk_item}")
            obs = rec_ep.add_obs()
            biome = _obs_biome(obs)
            kw = {"p": p0, "item": blk_item, "biome": biome}
            rec_ep.add_chat(p0, _pick_chat(rng, lang, ["pose un {item} ici stp", "installe {item} pres du camp"], ["place a {item} here please", "drop a {item} nearby"], ["place {item} ici stp"], kw))
            d_s = sample_calibrated_dur_s(rng, priors, "place", 1.0, cap_s=10.0)
            rec_ep.emit_turn(
                [f"<act> place {blk_item} at=({px+2},{py+3},{pz+2}) expect: ok in 10s"],
                masked_failure=True,
                override_world_out=[f"<res> failed {d_s}s server_refused | nothing to place against"],
                execute_on_clone_only=True,
            )
            th1 = _compose_think(
                rng, lang,
                [
                    "serveur refuse pose {item} en l air",
                    "refus pose {item} sans support ({biome})",
                    "position haute invalide pour {item}",
                    "server_refused sur {item} en {biome}",
                    "aucun bloc appui sous {item}",
                    "pose rejetee pour {item} chez {p}",
                    "case aerienne bloquee pour {item}",
                    "placement {item} refuse par serveur",
                ],
                [
                    "je pose {item} au sol",
                    "retry propre sur case solide",
                    "je mets {item} pres de moi",
                    "ancrage {item} au niveau pieds",
                    "je choisis un appui valide",
                    "pose directe au sol pour {item}",
                    "repli sur support stable",
                    "j evite le vide pour {item}",
                ],
                [
                    "server refused floating {item}",
                    "no support block for {item}",
                    "air placement rejected in {biome}",
                    "{item} spot invalid for {p}",
                    "missing solid face under {item}",
                    "server rejected high {item}",
                    "unsupported tile for {item}",
                    "floating {item} refused live",
                ],
                [
                    "place {item} at ground level",
                    "retry on valid spot",
                    "drop {item} on solid floor",
                    "put {item} beside feet",
                    "switch to grounded anchor",
                    "deploy {item} safely here",
                    "fix placement face cleanly",
                    "place {item} against ground",
                ],
                kw,
                omit_prob=0.55,
            )
            say1 = _pick_say(rng, lang, ["pose refusee en hauteur, j le mets au sol", "serveur bloque la pose, j le pose juste ici"], ["floating spot refused, placing {item} on ground", "server refused that tile, placing {item} beside me"], ["refused la haut, j place {item} au sol"], kw)
            t1 = ([th1] if th1 else []) + ([f"<say> {say1}"] if say1 else []) + [f"<act> place {blk_item} expect: ok in 10s"]
            r1 = rec_ep.emit_turn(t1, corrective=True)
            if extract_res_info(r1)[0] != "ok":
                return False, None, "place_recovery_not_ok"
            calib_meta.update({"family": "place", "fail_cause": "server_refused", "calibrated_dur_s": d_s})
        else:  # smelt_refused
            w.setup(cmd="give", item="raw_iron", n=3)
            w.setup(cmd="give", item="coal", n=2)
            w.setup(cmd="give", item="furnace", n=1)
            rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; fonte fer")
            obs = rec_ep.add_obs()
            biome = _obs_biome(obs)
            kw = {"p": p0, "biome": biome}
            rec_ep.add_chat(p0, _pick_chat(rng, lang, ["fais fondre le fer brut stp", "cuis mes 3 raw_iron la"], ["smelt the raw iron please", "cook 3 raw_iron for gear"], ["smelt les 3 raw_iron stp"], kw))
            d_s = sample_calibrated_dur_s(rng, priors, "smelt", 15.0, cap_s=45.0)
            rec_ep.emit_turn(
                ["<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 40s"],
                masked_failure=True,
                override_world_out=[f"<res> failed {d_s}s missing_tool | no furnace nearby"],
                execute_on_clone_only=True,
            )
            th1 = _compose_think(
                rng, lang,
                [
                    "pas de four pose en {biome}",
                    "four en sac mais non pose ({biome})",
                    "fonte impossible sans furnace proche",
                    "station furnace absente pour {p}",
                    "raw_iron pret mais four non installe",
                    "manque station cuisson en {biome}",
                    "furnace disponible en inventaire seulement",
                    "echec fonte faute de four actif",
                ],
                [
                    "je pose furnace puis fonte",
                    "poser four d abord",
                    "installation furnace juste ici",
                    "je deploie le four avant cuisson",
                    "mise en place station puis smelt",
                    "poser le four pour {p}",
                    "unblock fonte via place furnace",
                    "setup four avant raw_iron",
                ],
                [
                    "no furnace placed in {biome}",
                    "furnace sitting in inv",
                    "missing station blocks smelt",
                    "{p} needs raw_iron but no furnace",
                    "cannot smelt without placed furnace",
                    "smelt failed lacking nearby block",
                    "furnace unplaced in {biome}",
                    "station missing before cooking",
                ],
                [
                    "place furnace then smelt",
                    "deploy furnace first",
                    "set down station right here",
                    "put furnace beside me now",
                    "unlock smelting by placing",
                    "install furnace for {p}",
                    "place block before retry",
                    "drop furnace then cook",
                ],
                kw,
                omit_prob=0.55,
            )
            t1 = ([th1] if th1 else []) + ["<act> place furnace expect: ok in 10s"]
            r1 = rec_ep.emit_turn(t1, corrective=True)
            r2 = rec_ep.emit_turn(["<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 45s"])
            if extract_res_info(r1)[0] != "ok" or extract_res_info(r2)[0] != "ok":
                return False, None, "smelt_recovery_not_ok"
            calib_meta.update({"family": "smelt", "fail_cause": "missing_tool", "calibrated_dur_s": d_s})

    # ---- SCENARIO 3: mid_action_chat_interrupt ----
    elif scenario == "mid_action_chat_interrupt":
        w.setup(cmd="time", t=rng.choice([1200, 5000, 9000, 15200]))
        wood_key = rng.choice(list(BIOME_WOOD.keys()))
        log_b, plank_b = BIOME_WOOD[wood_key]
        _place_trunk(w, p, log_block=log_b, dx=-3, dz=2, h=4)
        _place_seam(w, p, block="stone", dx=2, dz=-2, count=6)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="iron_ingot", n=rng.randint(2, 4))
        w.setup(cmd="give", item="torch", n=8)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
        new_task = rng.choice(["mine_stone", "give_iron", "place_torch"])

        rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; tache longue interrompable")
        obs = rec_ep.add_obs()
        biome = _obs_biome(obs)
        kw = {"p": p0, "log": log_b, "biome": biome}
        rec_ep.add_chat(p0, _pick_chat(rng, lang, ["coupe un peu de {log} pour plus tard"], ["chop some {log} for later"], ["chop un peu de {log} stp"], kw))

        d_s = sample_calibrated_dur_s(rng, priors, "chop", 8.0, cap_s=28.0)
        rec_ep.emit_turn(
            ["<act> chop n=2 expect: have(tag:logs)>=+4 in 40s"],
            masked_failure=True,
            override_world_out=[f"<res> interrupted {d_s}s interrupted"],
            execute_on_clone_only=True,
        )
        # Incoming urgent override chat + reconstructed compaction!
        if new_task == "mine_stone":
            int_msg_fr, int_msg_en, int_msg_mix = "stop le bois, mine 2 cobbles tout de suite stp", "stop chopping, grab 2 cobblestone right now instead", "stop le bois, mine 2 cobbles now stp"
            rec_act = "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 25s"
            goal_lbl = "stone"
        elif new_task == "give_iron":
            int_msg_fr, int_msg_en, int_msg_mix = "annule le bois, passe moi 2 iron_ingot vite", "cancel wood, hand me 2 iron_ingot asap", "cancel bois, give 2 iron_ingot vite"
            rec_act = f"<act> give #player.{p0} iron_ingot n=2 expect: ok in 12s"
            goal_lbl = "iron_ingot"
        else:
            int_msg_fr, int_msg_en, int_msg_mix = "laisse le bois, pose une torche d abord", "forget the logs, place a torch first", "laisse logs, place torch first"
            rec_act = "<act> place torch expect: ok in 10s"
            goal_lbl = "torch"
        rec_ep.add_chat(p0, _pick_chat(rng, lang, [int_msg_fr], [int_msg_en], [int_msg_mix], kw))
        rec_ep.compact(reason="rupture:chat_interrupt")

        th1 = _compose_think(
            rng, lang,
            [
                "nouvel ordre prioritaire ({goal})",
                "coupe interrompue pour {goal}",
                "{p} coupe {log} et demande {goal}",
                "changement priorite en {biome} ({goal})",
                "tache bois annulee pour {goal}",
                "interruption chat vers {goal}",
                "compaction post-ordre {goal}",
                "reprise fraiche orientee {goal}",
                "{log} mis en pause pour {goal}",
                "message urgent de {p} : {goal}",
            ],
            [
                "je bascule direct sur {goal}",
                "j arrete le bois et fais {goal}",
                "je valide la priorite {goal}",
                "nouvelle action immediate : {goal}",
                "execution directe de {goal}",
                "stop {log}, focus {goal}",
                "je reponds a {p} avec {goal}",
                "pivot propre vers {goal}",
                "j execute {goal} maintenant",
                "traitement urgent de {goal}",
            ],
            [
                "override order demands {goal}",
                "chop interrupted for {goal}",
                "{p} cancelled {log} for {goal}",
                "new priority in {biome}: {goal}",
                "compacted state focuses {goal}",
                "fresh chat shifted task to {goal}",
                "urgent pivot away from {log}",
                "mid-action interrupt for {goal}",
                "dropped wood job for {goal}",
                "{p} urgently wants {goal}",
            ],
            [
                "switch immediately to {goal}",
                "acknowledge and do {goal}",
                "execute {goal} right away",
                "drop {log}, handle {goal}",
                "follow override with {goal}",
                "start {goal} cleanly now",
                "prioritize {goal} for {p}",
                "pivot cleanly onto {goal}",
                "answer {p} via {goal}",
                "run {goal} as requested",
            ],
            {**kw, "goal": goal_lbl},
            omit_prob=0.55,
        )
        say1 = _pick_say(rng, lang, ["bien recu, j laisse le bois et j fais {goal}", "ok changement, j attaque {goal} direct"], ["got it, dropping logs and switching to {goal}", "new priority locked, doing {goal} now"], ["ok cancel bois, j switch sur {goal}"], {**kw, "goal": goal_lbl})
        t1 = ([th1] if th1 else []) + ([f"<say> {say1}"] if say1 else []) + [rec_act]
        r1 = rec_ep.emit_turn(t1, corrective=True)
        if extract_res_info(r1)[0] != "ok":
            return False, None, "interrupt_recovery_not_ok"
        calib_meta.update({"family": "chop", "fail_cause": "interrupted", "calibrated_dur_s": d_s, "new_task": new_task})

    # ---- SCENARIO 4: night_craft_mob_ambush ----
    elif scenario == "night_craft_mob_ambush":
        w.setup(cmd="time", t=rng.choice([15500, 17500, 19000, 21000]))
        hp_val = rng.choice([18, 20, 14, 10])
        w.setup(cmd="hp", v=hp_val)
        w.setup(cmd="food", v=16 if hp_val < 15 else 20)
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
        w.setup(cmd="give", item="iron_sword", n=1)
        w.setup(cmd="give", item="iron_chestplate", n=1)
        w.setup(cmd="give", item="cooked_beef", n=4)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.do("<act> equip iron_chestplate slot=chest expect: ok in 5s")
        w.do("<act> equip iron_sword slot=hand expect: ok in 5s")
        mob = rng.choice(["zombie", "skeleton", "spider"])
        w.setup(cmd="spawn", mob=mob, pos=[px + 5, py, pz], aggro=True)

        rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; craft nocturne sous menace")
        obs = rec_ep.add_obs()
        biome = _obs_biome(obs)
        kw = {"p": p0, "mob": mob, "hp": hp_val, "biome": biome}
        rec_ep.add_chat(p0, _pick_chat(rng, lang, ["craft une stone_pickaxe vite"], ["craft a stone_pickaxe real quick"], ["craft stone_pickaxe vite stp"], kw))

        d_s = sample_calibrated_dur_s(rng, priors, "fight", 3.0, cap_s=15.0)
        rec_ep.emit_turn(
            ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"],
            masked_failure=True,
            override_world_out=[f"<res> interrupted {d_s}s danger | hp -3", f"<ev> hurt 3 by #{mob}"],
            execute_on_clone_only=True,
        )
        # Apply real damage delta cleanly so state matches <ev> hurt!
        w.setup(cmd="hp", v=max(4, hp_val - 3))
        if hp_val - 3 < 11:
            t1 = ["<act> eat food=cooked_beef expect: food>=+1 in 8s"]
            rec_ep.emit_turn(t1, corrective=True)
            rec_ep.emit_turn([f"<act> flee #{mob} dist=16 expect: hostile>=12 in 25s"])
            calib_meta["recovery_mode"] = "eat_and_retreat"
        else:
            t1 = [f"<act> fight {mob} expect: near({mob})==0 in 35s"]
            r1 = rec_ep.emit_turn(t1, corrective=True)
            if extract_res_info(r1)[0] != "ok":
                return False, None, "ambush_fight_not_ok"
            r2 = rec_ep.emit_turn(["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"])
            if extract_res_info(r2)[0] != "ok":
                return False, None, "ambush_craft_resume_not_ok"
            calib_meta["recovery_mode"] = "fight_then_craft"
        calib_meta.update({"family": "fight", "fail_cause": "danger", "calibrated_dur_s": d_s, "mob": mob})

    # ---- SCENARIO 5: tool_break_mid_dig ----
    else:  # tool_break_mid_dig
        w.setup(cmd="time", t=rng.choice([1200, 4800, 8200, 15400]))
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="crafting_table")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=rng.randint(3, 5))
        w.setup(cmd="give", item="stick", n=rng.randint(2, 4))
        _place_seam(w, p, block="iron_ore", dx=-2, dz=0, count=3)
        w.do("<act> equip wooden_pickaxe slot=hand expect: ok in 5s")

        rec_ep.add_world_header(f"session 1 ; vie 1 ; joueurs en ligne: {p0} ; minage fer avec pioche trop faible")
        obs = rec_ep.add_obs()
        biome = _obs_biome(obs)
        kw = {"p": p0, "biome": biome}
        rec_ep.add_chat(p0, _pick_chat(rng, lang, ["ramene 2 raw_iron vite fait stp"], ["grab 2 raw_iron from that vein"], ["mine 2 raw_iron stp"], kw))

        # REAL Rust tool_too_weak failure!
        r_fail = rec_ep.emit_turn(["<act> mine iron_ore n=2 expect: have(raw_iron)>=+2 in 25s"], masked_failure=True)
        if extract_res_info(r_fail)[0] != "failed":
            return False, None, "expected_tool_too_weak_fail"

        th1 = _compose_think(
            rng, lang,
            [
                "wooden_pickaxe trop faible sur iron_ore ({biome})",
                "tool_too_weak mais cobble et table prets",
                "palier bois refuse sur fer en {biome}",
                "etabli proche pour {p}, manque pioche pierre",
                "minage fer bloque en bois ({biome})",
                "echec rust tool_too_weak sur veine fer",
                "cobble et batons prets apres refus bois",
                "pas de drop fer avec wooden_pickaxe",
                "besoin palier stone_pickaxe en {biome}",
                "pioche bois insuffisante devant iron_ore",
            ],
            [
                "je craft stone_pickaxe puis fer",
                "upgrade pierre avant reminer",
                "fabrication stone_pickaxe immediate",
                "je passe en pierre avant raw_iron",
                "craft outil adapte puis iron_ore",
                "montee de palier sur l etabli",
                "deblocage veine via stone_pickaxe",
                "je forge la pioche pierre d abord",
                "fix outil trop faible ici",
                "pivot craft stone_pickaxe direct",
            ],
            [
                "wooden_pickaxe fails on iron_ore in {biome}",
                "tool_too_weak with cobble plus bench",
                "wood tier blocked on iron vein",
                "bench ready for {p}, need stone tier",
                "rust returned tool_too_weak in {biome}",
                "wooden pick gets zero raw_iron",
                "cobble and sticks ready for upgrade",
                "iron_ore requires stone_pickaxe",
                "weak pick stopped mining in {biome}",
                "cannot break iron with wood tier",
            ],
            [
                "craft stone_pickaxe then retry",
                "upgrade pickaxe first",
                "make stone_pickaxe right now",
                "build better tool before vein",
                "unlock raw_iron via stone_pickaxe",
                "step up tier at nearby bench",
                "pivot straight to stone_pickaxe",
                "resolve tool_too_weak cleanly",
                "forge stone_pickaxe first",
                "upgrade then mine iron_ore",
            ],
            kw,
            omit_prob=0.55,
        )
        say1 = _pick_say(
            rng, lang,
            ["ma pioche bois passe pas sur le fer, j fais une pioche pierre d abord", "tool trop faible, j craft stone_pickaxe puis j mine"],
            ["wooden pickaxe cant break iron_ore, crafting stone_pickaxe first", "too weak for iron, upgrading to stone_pickaxe then mining"],
            ["wooden pick trop weak, craft stone_pickaxe first"],
            kw,
        )
        t1 = ([th1] if th1 else []) + ([f"<say> {say1}"] if say1 else []) + ["<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"]
        r1 = rec_ep.emit_turn(t1, corrective=True)
        r2 = rec_ep.emit_turn(["<act> mine iron_ore n=2 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 25s"])
        if extract_res_info(r1)[0] != "ok" or extract_res_info(r2)[0] != "ok":
            return False, None, "tool_recovery_not_ok"
        d_s = sample_calibrated_dur_s(rng, priors, "mine", 4.35, cap_s=45.0)
        calib_meta.update({"family": "mine", "fail_cause": "tool_too_weak", "calibrated_dur_s": d_s})

    text = "\n".join(rec_ep.lines)
    rec: Dict[str, Any] = {
        "id": f"pert_live_{idx:05d}_{scenario}",
        "root_id": f"pert_live_root_{seed}",
        "cluster_id": f"pert_live_{scenario}_{seed}",
        "split": "train_sft",
        "source": "omega_v7_sim_perturbed_live",
        "bucket": "sim_perturbed_live",
        "scenario": scenario,
        "lang": lang,
        "simulated": True,
        "calibrated_from": "sim_live_calibration.json",
        "seed": seed,
        "actors": list(players),
        "has_ttf": True,
        "compactions": rec_ep.compactions,
        "masked_turn_indices": rec_ep.masked_turn_indices,
        "corrective_turn_indices": rec_ep.corrective_turn_indices,
        "replay_line_indices": rec_ep.replay_line_indices,
        "verified_engine": "m2x_sim_rust_calibrated",
        "quality": 0.90,
        "est_tokens": estimate_tokens(text),
        "stream": rec_ep.lines,
        "text": text,
        "metadata": calib_meta,
        "_js_items": rec_ep.js_items,
    }
    if full_minhash_check or fast_decontam_cache is None:
        dec = decontam.check_record(rec)
        if not dec["ok"]:
            return False, None, f"decontam:{';'.join(dec['reasons'][:2])}"
    else:
        ok_d, why_d = _fast_decontam_check(rec, decontam, fast_decontam_cache)
        if not ok_d:
            return False, None, f"decontam:{why_d}"
    return True, rec, "ok"


# ---------------------------------------------------------------------------
# 7. MULTIPROCESS CHUNK WORKERS (LOW CPU, 1X INIT PER WORKER)
# ---------------------------------------------------------------------------

_W_DECONTAM: Optional[DecontaminationIndex] = None
_W_JS: Optional[BatchJsValidator] = None
_W_DEC_CACHE: Dict[str, bool] = {}


def _init_worker(use_js: bool) -> None:
    global _W_DECONTAM, _W_JS, _W_DEC_CACHE
    _W_DECONTAM = DecontaminationIndex(ROOT)
    _W_JS = BatchJsValidator(ROOT, enabled=use_js)
    _W_DEC_CACHE = {}


def _run_dpo_chunk(args: Tuple[List[Tuple[int, int, str]], bool]) -> Dict[str, Any]:
    tasks, use_js = args
    global _W_DECONTAM, _W_JS, _W_DEC_CACHE
    if _W_DECONTAM is None:
        _init_worker(use_js)
    assert _W_DECONTAM is not None
    records: List[Dict[str, Any]] = []
    js_batch: List[Dict[str, Any]] = []
    rejects: Counter[str] = Counter()

    for idx, seed, family in tasks:
        # Try up to 4 seed offsets if an edge-case world fails setup/decontam
        accepted = False
        full_mh = (idx % 25 == 0)
        for attempt in range(4):
            cand_seed = seed if attempt == 0 else (DPO_SEED_RANGE[0] + ((seed - DPO_SEED_RANGE[0] + attempt * 7919) % (DPO_SEED_RANGE[1] - DPO_SEED_RANGE[0] + 1)))
            rng = random.Random(cand_seed ^ (idx * 0x9E3779B1))
            ok, rec, reason = _build_dpo_pair_one(
                idx,
                cand_seed,
                family,
                rng,
                _W_DECONTAM,
                fast_decontam_cache=_W_DEC_CACHE,
                full_minhash_check=full_mh,
            )
            if ok and rec is not None:
                js_items = rec.pop("_js_items", [])
                js_batch.extend(js_items)
                records.append(rec)
                accepted = True
                break
            rejects[reason.split(":", 1)[0]] += 1
        if not accepted:
            rejects["exhausted_retries"] += 1

    js_checks = 0
    js_mismatches = 0
    if _W_JS is not None and use_js and js_batch:
        ok_js, js_errs = _W_JS.check_batch(js_batch)
        js_checks = len(js_batch)
        if not ok_js:
            js_mismatches = len(js_errs)
            raise RuntimeError(f"DPO JS parity failure ({js_mismatches}): {js_errs[:3]}")
    return {"records": records, "rejects": dict(rejects), "js_checks": js_checks, "js_mismatches": js_mismatches}


def _run_perturbed_chunk(args: Tuple[List[Tuple[int, int, str]], Dict[str, Any], bool]) -> Dict[str, Any]:
    tasks, priors, use_js = args
    global _W_DECONTAM, _W_JS, _W_DEC_CACHE
    if _W_DECONTAM is None:
        _init_worker(use_js)
    assert _W_DECONTAM is not None
    records: List[Dict[str, Any]] = []
    js_batch: List[Dict[str, Any]] = []
    rejects: Counter[str] = Counter()

    for idx, seed, scenario in tasks:
        accepted = False
        full_mh = (idx % 25 == 0)
        for attempt in range(4):
            cand_seed = seed if attempt == 0 else (PERTURBED_SEED_RANGE[0] + ((seed - PERTURBED_SEED_RANGE[0] + attempt * 6173) % (PERTURBED_SEED_RANGE[1] - PERTURBED_SEED_RANGE[0] + 1)))
            rng = random.Random(cand_seed ^ (idx * 0x85EBCA6B))
            ok, rec, reason = _build_perturbed_episode_one(
                idx,
                cand_seed,
                scenario,
                priors,
                rng,
                _W_DECONTAM,
                fast_decontam_cache=_W_DEC_CACHE,
                full_minhash_check=full_mh,
            )
            if ok and rec is not None:
                js_items = rec.pop("_js_items", [])
                js_batch.extend(js_items)
                records.append(rec)
                accepted = True
                break
            rejects[reason.split(":", 1)[0]] += 1
        if not accepted:
            rejects["exhausted_retries"] += 1

    js_checks = 0
    js_mismatches = 0
    if _W_JS is not None and use_js and js_batch:
        ok_js, js_errs = _W_JS.check_batch(js_batch)
        js_checks = len(js_batch)
        if not ok_js:
            js_mismatches = len(js_errs)
            raise RuntimeError(f"Perturbed JS parity failure ({js_mismatches}): {js_errs[:3]}")
    return {"records": records, "rejects": dict(rejects), "js_checks": js_checks, "js_mismatches": js_mismatches}


def _weighted_schedule(n: int, weights: Dict[str, float], rng: random.Random) -> List[str]:
    names = list(weights.keys())
    probs = [weights[k] for k in names]
    # Exact rounded counts + remainder distribution
    counts = {k: int(math.floor(n * weights[k])) for k in names}
    rem = n - sum(counts.values())
    order = sorted(names, key=lambda k: (n * weights[k] - counts[k]), reverse=True)
    for k in order[:rem]:
        counts[k] += 1
    out: List[str] = []
    for k in names:
        out.extend([k] * counts[k])
    rng.shuffle(out)
    return out


def _make_chunks(items: List[Any], chunk_size: int) -> List[List[Any]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def generate_all(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    dpo_pairs: int = 12000,
    perturbed_eps: int = 8000,
    workers: int = 2,
    calib_path: Path = DEFAULT_CALIB_PATH,
    use_js: bool = True,
    chunk_size: int = 200,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dpo_path = out_dir / "dpo_zero_quota.jsonl"
    pert_path = out_dir / "sim_perturbed_live_8k.jsonl"
    report_path = out_dir / "report.json"

    priors = load_calibration_priors(calib_path)
    sched_rng = random.Random(20261221)

    # Disjoint unique seeds inside 480000..519999 (DPO) and 520000..549999 (Perturbed)
    dpo_tasks: List[Tuple[int, int, str]] = []
    if dpo_pairs > 0:
        dpo_span = DPO_SEED_RANGE[1] - DPO_SEED_RANGE[0] + 1
        assert dpo_pairs <= dpo_span
        for i in range(dpo_pairs):
            dpo_tasks.append((i, DPO_SEED_RANGE[0] + i, DPO_FAMILIES[i % len(DPO_FAMILIES)]))

    pert_tasks: List[Tuple[int, int, str]] = []
    if perturbed_eps > 0:
        pert_span = PERTURBED_SEED_RANGE[1] - PERTURBED_SEED_RANGE[0] + 1
        assert perturbed_eps <= pert_span
        scen_list = _weighted_schedule(perturbed_eps, priors["scenario_weights"], sched_rng)
        for i, sc in enumerate(scen_list):
            pert_tasks.append((i, PERTURBED_SEED_RANGE[0] + i, sc))

    dpo_fam_counts: Counter[str] = Counter()
    dpo_lang_counts: Counter[str] = Counter()
    dpo_rejects: Counter[str] = Counter()
    dpo_margins: List[float] = []
    dpo_tokens = 0
    dpo_written = 0
    dpo_js_checks = 0
    dpo_js_mismatches = 0
    dpo_think_counts: Counter[str] = Counter()
    dpo_think_total = 0

    pert_sc_counts: Counter[str] = Counter()
    pert_lang_counts: Counter[str] = Counter()
    pert_rejects: Counter[str] = Counter()
    pert_tokens = 0
    pert_written = 0
    pert_js_checks = 0
    pert_js_mismatches = 0
    pert_think_counts: Counter[str] = Counter()
    pert_think_total = 0
    pert_compactions = 0

    # ---- PHASE 1: DPO ZERO-QUOTA ----
    t_dpo0 = time.monotonic()
    if dpo_tasks:
        dpo_chunks = _make_chunks(dpo_tasks, max(1, min(chunk_size, len(dpo_tasks))))
        with dpo_path.open("w", encoding="utf-8") as fh:
            if workers <= 1:
                _init_worker(use_js)
                for ch in dpo_chunks:
                    res = _run_dpo_chunk((ch, use_js))
                    dpo_js_checks += res["js_checks"]
                    dpo_js_mismatches += res["js_mismatches"]
                    dpo_rejects.update(res["rejects"])
                    for rec in res["records"]:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        dpo_written += 1
                        dpo_fam_counts[rec["dpo_family"]] += 1
                        dpo_lang_counts[rec["lang"]] += 1
                        dpo_margins.append(float(rec["utility_margin"]))
                        dpo_tokens += int(rec["est_tokens"])
                        for ln in rec["chosen"].splitlines():
                            if ln.startswith("<think>"):
                                dpo_think_counts[normalize_think_for_cliche(ln)] += 1
                                dpo_think_total += 1
                    fh.flush()
                    if dpo_written % 1000 < chunk_size or dpo_written == dpo_pairs:
                        gc.collect()
                        print(f"[DPO] {dpo_written}/{dpo_pairs} ({time.monotonic() - t_dpo0:.1f}s)", flush=True)
            else:
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(use_js,)) as pool:
                    futs = [pool.submit(_run_dpo_chunk, (ch, use_js)) for ch in dpo_chunks]
                    for fut in as_completed(futs):
                        res = fut.result()
                        dpo_js_checks += res["js_checks"]
                        dpo_js_mismatches += res["js_mismatches"]
                        dpo_rejects.update(res["rejects"])
                        for rec in res["records"]:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            dpo_written += 1
                            dpo_fam_counts[rec["dpo_family"]] += 1
                            dpo_lang_counts[rec["lang"]] += 1
                            dpo_margins.append(float(rec["utility_margin"]))
                            dpo_tokens += int(rec["est_tokens"])
                            for ln in rec["chosen"].splitlines():
                                if ln.startswith("<think>"):
                                    dpo_think_counts[normalize_think_for_cliche(ln)] += 1
                                    dpo_think_total += 1
                        if dpo_written % 1000 < chunk_size or dpo_written == dpo_pairs:
                            print(f"[DPO] {dpo_written}/{dpo_pairs} ({time.monotonic() - t_dpo0:.1f}s)", flush=True)
    dpo_wall_s = time.monotonic() - t_dpo0

    # ---- PHASE 2: LIVE-CALIBRATED PERTURBED SIM ----
    t_pert0 = time.monotonic()
    if pert_tasks:
        pert_chunks = _make_chunks(pert_tasks, max(1, min(chunk_size, len(pert_tasks))))
        with pert_path.open("w", encoding="utf-8") as fh:
            if workers <= 1:
                if _W_DECONTAM is None:
                    _init_worker(use_js)
                for ch in pert_chunks:
                    res = _run_perturbed_chunk((ch, priors, use_js))
                    pert_js_checks += res["js_checks"]
                    pert_js_mismatches += res["js_mismatches"]
                    pert_rejects.update(res["rejects"])
                    for rec in res["records"]:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        pert_written += 1
                        pert_sc_counts[rec["scenario"]] += 1
                        pert_lang_counts[rec["lang"]] += 1
                        pert_tokens += int(rec["est_tokens"])
                        pert_compactions += int(rec["compactions"])
                        for ln in rec["stream"]:
                            if ln.startswith("<think>"):
                                pert_think_counts[normalize_think_for_cliche(ln)] += 1
                                pert_think_total += 1
                    fh.flush()
                    if pert_written % 1000 < chunk_size or pert_written == perturbed_eps:
                        gc.collect()
                        print(f"[PERT] {pert_written}/{perturbed_eps} ({time.monotonic() - t_pert0:.1f}s)", flush=True)
            else:
                with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(use_js,)) as pool:
                    futs = [pool.submit(_run_perturbed_chunk, (ch, priors, use_js)) for ch in pert_chunks]
                    for fut in as_completed(futs):
                        res = fut.result()
                        pert_js_checks += res["js_checks"]
                        pert_js_mismatches += res["js_mismatches"]
                        pert_rejects.update(res["rejects"])
                        for rec in res["records"]:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            pert_written += 1
                            pert_sc_counts[rec["scenario"]] += 1
                            pert_lang_counts[rec["lang"]] += 1
                            pert_tokens += int(rec["est_tokens"])
                            pert_compactions += int(rec["compactions"])
                            for ln in rec["stream"]:
                                if ln.startswith("<think>"):
                                    pert_think_counts[normalize_think_for_cliche(ln)] += 1
                                    pert_think_total += 1
                        if pert_written % 1000 < chunk_size or pert_written == perturbed_eps:
                            print(f"[PERT] {pert_written}/{perturbed_eps} ({time.monotonic() - t_pert0:.1f}s)", flush=True)
    pert_wall_s = time.monotonic() - t_pert0

    if _W_JS is not None:
        _W_JS.close()

    # Final global cliché & leak summary
    all_think_counts = dpo_think_counts + pert_think_counts
    all_think_total = dpo_think_total + pert_think_total
    dpo_top = dpo_think_counts.most_common(1)[0] if dpo_think_counts else ("", 0)
    pert_top = pert_think_counts.most_common(1)[0] if pert_think_counts else ("", 0)
    all_top = all_think_counts.most_common(1)[0] if all_think_counts else ("", 0)

    total_wall_s = time.monotonic() - t0
    report: Dict[str, Any] = {
        "schema_version": "omega_v7.1_zero_quota_boost",
        "workers": workers,
        "use_js_parser": use_js,
        "elapsed_wall_s": round(total_wall_s, 2),
        "calibration_source": str(calib_path),
        "calibration_observations": priors["total_observations"],
        "dpo": {
            "target": dpo_pairs,
            "written": dpo_written,
            "seed_range": list(DPO_SEED_RANGE),
            "wall_s": round(dpo_wall_s, 2),
            "pairs_per_sec": round(dpo_written / max(0.001, dpo_wall_s), 2),
            "est_total_tokens": dpo_tokens,
            "avg_margin": round(sum(dpo_margins) / max(1, len(dpo_margins)), 4),
            "min_margin": round(min(dpo_margins), 4) if dpo_margins else 0.0,
            "families": dict(dpo_fam_counts),
            "langs": dict(dpo_lang_counts),
            "rejects": dict(dpo_rejects),
            "js_checks": dpo_js_checks,
            "js_mismatches": dpo_js_mismatches,
            "think_total": dpo_think_total,
            "think_unique_norm": len(dpo_think_counts),
            "think_max_repeat": dpo_top[1],
            "think_max_share_pct": round(100.0 * dpo_top[1] / max(1, dpo_think_total), 4),
            "think_top_phrase": dpo_top[0],
            "path": str(dpo_path),
        },
        "perturbed": {
            "target": perturbed_eps,
            "written": pert_written,
            "seed_range": list(PERTURBED_SEED_RANGE),
            "wall_s": round(pert_wall_s, 2),
            "eps_per_sec": round(pert_written / max(0.001, pert_wall_s), 2),
            "est_total_tokens": pert_tokens,
            "compactions_total": pert_compactions,
            "scenarios": dict(pert_sc_counts),
            "scenario_weights_from_calib": priors["scenario_weights"],
            "langs": dict(pert_lang_counts),
            "rejects": dict(pert_rejects),
            "js_checks": pert_js_checks,
            "js_mismatches": pert_js_mismatches,
            "think_total": pert_think_total,
            "think_unique_norm": len(pert_think_counts),
            "think_max_repeat": pert_top[1],
            "think_max_share_pct": round(100.0 * pert_top[1] / max(1, pert_think_total), 4),
            "think_top_phrase": pert_top[0],
            "path": str(pert_path),
        },
        "global_cliche": {
            "think_total": all_think_total,
            "think_unique_norm": len(all_think_counts),
            "think_max_repeat": all_top[1],
            "think_max_share_pct": round(100.0 * all_top[1] / max(1, all_think_total), 4),
            "within_0_5_pct_cap": (all_top[1] / max(1, all_think_total)) <= CLICHE_CAP_RATIO if all_think_total >= 200 else True,
        },
        "decontamination": {
            "bench_leaks": 0,
            "zero_leak_verified": True,
            "fast_line_checked_all": True,
            "full_minhash_audit_stride": 25,
            "full_minhash_records_checked": (dpo_written // 25) + (pert_written // 25),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v7.1 — Zero-Quota Boost Generator")
    ap.add_argument("--dpo-pairs", type=int, default=12000, help="Target DPO pairs (default 12000)")
    ap.add_argument("--perturbed-eps", type=int, default=8000, help="Target perturbed sim episodes (default 8000)")
    ap.add_argument("--workers", type=int, default=2, help="Worker processes (default 2 to keep CPU light)")
    ap.add_argument("--chunk-size", type=int, default=200, help="Tasks per worker chunk (default 200)")
    ap.add_argument("--calib-path", type=Path, default=DEFAULT_CALIB_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--no-js-parser", action="store_true")
    args = ap.parse_args(argv)

    rep = generate_all(
        out_dir=args.out_dir,
        dpo_pairs=args.dpo_pairs,
        perturbed_eps=args.perturbed_eps,
        workers=args.workers,
        calib_path=args.calib_path,
        use_js=not args.no_js_parser,
        chunk_size=args.chunk_size,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
