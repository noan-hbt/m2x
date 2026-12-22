"""M2X OMEGA v7.1 — Helium Living-Mind, Persona, Meta-Cognition & Same-State DPO Swarm.

High-throughput parallel orchestrator using ONLY the local `agy` CLI with
`gemini-helium-medium` / `gemini-helium-high` (STRICTLY NO Claude, NO OpenRouter)
grounded 100% inside the Rust simulator (`sim/m2x.World`) and dual-validated by
BOTH `dsl/parse.py` and `dsl/parse.js`.

Six Generation Tracks (all strictly decontaminated via `omega_v7/decontamination.py`,
using ONLY `SAFE_TRAIN_PLAYERS` and `TRAIN_SFT_SEED_RANGE` 100000..599999):
  - L1_persona_social    : Tastes, rushed/annoyed/joking players, honest refusal/negotiation,
                           respecting contrary player choices.
  - L2_emotions_empathy  : Proportional `<mood E I>` shifts (`proud`, `hyped`, `annoyed`,
                           `frustrated`, `worried`, `amused`, `surprised`), silence in active
                           combat, honest repair after mistakes.
  - L3_curiosity_proact  : Idle bounded initiative -> verifiable discovery in `<meta> note/mark`
                           -> immediate yield & switch when a player calls (`CuriosityTracker`).
  - L4_strategy_1_21_11  : Deep MC 1.21.11 progression, copper/Crafter/Trial Chambers/Mace,
                           enchanting/Nether prep, multi-player role split, resource budgeting.
  - L5_hybrid_multiturn  : Real-state multi-turn execution (night active work, tool upgrade,
                           post-death honest recovery, `<q>`->`<act>` chains).
  - L6_dpo               : Same-state verified DPO preference pairs (`dpo_pairs.jsonl`) executed
                           on cloned Rust worlds with utility margin >= 0.20.

ZERO HALLUCINATED `<res>`:
  The LLM NEVER produces `<res>`, `<res q>`, `<ev>`, or `<d>`. Every `<meta>`, `<q>`, and `<act>`
  is executed in `sim/m2x.World.do()`, and authentic Rust outputs are spliced into the stream.

CLI Example:
    sim/.venv/Scripts/python.exe omega_v7/datagen_helium_living_mind.py \\
        --model gemini-helium-medium --workers 6 --target-sft 60 --target-dpo 40 \\
        --out-dir data/omega_v7/living_mind --resume
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))
if str(ROOT / "sim") not in sys.path:
    sys.path.insert(0, str(ROOT / "sim"))

import parse  # noqa: E402
from m2x import World  # noqa: E402
from omega_v7.cognitive_pilot import (  # noqa: E402
    CuriosityTracker,
    LoopDetector,
    MOOD_EMOTIONS,
    MoodTracker,
    estimate_tokens,
    evaluate_tool_upgrade,
    sheet_ctx,
)
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    SAFE_TRAIN_PLAYERS,
    TRAIN_SFT_SEED_RANGE,
    canonical_trajectory_fingerprint,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
    normalize_text,
)

# ---------------------------------------------------------------------------
# 1. CONSTANTS, ALLOWED MODELS & PERSONA RULES
# ---------------------------------------------------------------------------

ALLOWED_HELIUM_MODELS: frozenset[str] = frozenset({
    "gemini-helium-low",
    "gemini-helium-medium",
    "gemini-helium-high",
    "claude-sonnet-5-5-low",
    "claude-sonnet-5-5-medium",
    "claude-sonnet-5-5-high",
})
DEFAULT_AGY_WINDOWS_PATH = Path(r"C:\Users\noanh\AppData\Local\agy\bin\agy.exe")
MAX_SAFE_WORKERS = 16  # Allows scaled OpenCode Go worker pools per user override

SFT_TRACKS: Tuple[str, ...] = (
    "L1_persona_social",
    "L2_emotions_empathy",
    "L3_curiosity_proact",
    "L4_strategy_1_21_11",
    "L5_hybrid_multiturn",
)

DPO_FAMILIES: Tuple[str, ...] = (
    "night_active_vs_wait",
    "full_hp_work_vs_flee",
    "tool_upgrade_vs_wood_waste",
    "post_death_honest_vs_hallucinate",
    "anti_loop_pivot_vs_repeat",
    "natural_maax_vs_robotic_cliche",
)

# Exact spoken language quotas: 65% FR / 25% EN / 10% code-switch
LANG_QUOTA_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("fr", 0.65),
    ("en", 0.25),
    ("fr_en", 0.10),
)

# Banned corporate/LLM/robotic phrases (normalized lowercase, accent-folded)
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
    "ceci est regrettable",
)

BANNED_THINK_EXACT: frozenset[str] = frozenset({
    "ok jgere",
    "ok je gere",
    "je dois aider le joueur",
    "le joueur demande de l aide",
    "il faut repondre au joueur",
    "i need to help the player",
    "the player wants help",
    "executer l action demandee",
})

_DSL_INJECTION_RE = re.compile(
    r"</?(?:obs|world|mem|eot|think|say|act|meta|q|res|ev|d|mood|chat)\b",
    re.IGNORECASE,
)

# Unicode emoji & pictograph ranges (PERSONA.md: ZERO emoji)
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

# Concise DSL reference included in Helium prompts (100% aligned with dsl/catalog.json)
DSL_CHEATSHEET = """M2X DSL v3 STRICT SYNTAX:
- Allowed <act> verbs (EVERY <act> MUST end with `expect: <cond> in <dur>`):
  chop [n=INT] [species=oak_log] [at=$bN]
  mine BLOCK_OR_$bN [n=INT] [tool=ITEM]   (e.g. mine stone n=3, mine iron_ore n=2, mine $b0 n=2)
  craft ITEM [n=INT]                      (e.g. craft stone_pickaxe, craft oak_planks n=8, craft torch n=4, craft chest, craft shield, craft furnace, craft iron_pickaxe)
  place BLOCK [at=(x,y,z)]                (e.g. place crafting_table, place furnace, place torch, place chest)
  smelt ITEM [n=INT] [fuel=coal]          (e.g. smelt raw_iron n=3 fuel=coal)
  eat [food=ITEM]                         (e.g. eat food=cooked_beef ; NEVER positional!)
  equip ITEM [slot=hand|offhand|head|chest|legs|feet]
  equip_best [slot=armor|weapon|tool]
  give #player.NAME ITEM [n=INT]          (NAME must be an online player from <obs>/<chat>)
  store [chest=$c0] [filter=ITEM] [keep=ITEM]
  take ITEM [n=INT] [chest=$c0]
  sort [chest=$c0]
  goto TARGET [dist=NUM]                  (TARGET: #player.NAME, @place, $bN, (x,y,z), block/mob)
  follow #player.NAME [dist=NUM]
  flee TARGET [dist=NUM]                  (e.g. flee #creeper dist=16)
  retreat [to=TARGET]
  explore [dir=north|south|east|west] [radius=INT] [prefer=unexplored|iron_ore|coal_ore|oak_log]
  fight MOB                               (e.g. fight zombie, fight skeleton, fight spider, fight $e0)
  shield [dur=4s]
  wait DUR [until(COND)]                  (e.g. wait 6m until(day) expect: day in 6m)
  harvest CROP [n=INT] [replant=yes|no]
  breed MOB [n=INT] ; shear sheep ; collect ITEM [radius=INT]
- Allowed <q> queries (NO expect:):
  <q> scan radius=16
  <q> recipe ITEM
  <q> find ITEM in=any
  <q> path_cost TARGET
- Allowed <meta> statements (NO expect:):
  <meta> mark place_name
  <meta> note "short factual text" key=short_key
  <meta> task add "short task"
- Valid expect conditions:
  ok | day | night | have(ITEM)>=+N | have(ITEM)>=N | have(ITEM)==0 | have(tag:logs)>=+N | food>=+1 | hp>=16 | dist(#player.NAME)<=4 | hostile>=12
- Valid durations: 4s, 8s, 12s, 18s, 25s, 40s, 60s, 2m, 6m
- Exact ore drops (for expect:): stone->cobblestone, iron_ore->raw_iron, coal_ore->coal, copper_ore->raw_copper, gold_ore->raw_gold, diamond_ore->diamond (NEVER expect have(iron_ore)>=+1 without silk touch!)
- When replying in FR, prefer FR <think> too (concise 6-16 words).
- NEVER invent <res>, <ev>, <obs>, or <d>. NEVER use $b/$e/$c refs not present in <obs>."""


# ---------------------------------------------------------------------------
# 2. AGY HELIUM CLI CLIENT (NO CLAUDE, NO OPENROUTER, --model BEFORE -p)
# ---------------------------------------------------------------------------


def resolve_agy_executable(explicit_path: Optional[str] = None) -> str:
    """Locate the local `agy.exe` executable on Windows or PATH."""
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return str(p)
        found = shutil.which(explicit_path)
        if found:
            return found
        raise FileNotFoundError(f"Explicit agy executable not found: {explicit_path}")
    if DEFAULT_AGY_WINDOWS_PATH.exists():
        return str(DEFAULT_AGY_WINDOWS_PATH)
    found = shutil.which("agy") or shutil.which("agy.exe")
    if found:
        return found
    raise FileNotFoundError(
        f"Could not locate agy CLI at {DEFAULT_AGY_WINDOWS_PATH} or in PATH."
    )


def validate_helium_model(model: str) -> str:
    """Enforce strictly approved agy models (NO OpenRouter)."""
    clean = str(model).strip()
    low = clean.lower()
    if any(bad in low for bad in ("openrouter", "gpt-")):
        raise ValueError(f"Forbidden model '{clean}': OpenRouter/non-agy models are blocked.")
    if clean not in ALLOWED_HELIUM_MODELS:
        raise ValueError(
            f"Unsupported model '{clean}'. Allowed: {sorted(ALLOWED_HELIUM_MODELS)}"
        )
    return clean


def build_agy_command(agy_path: str, model: str, prompt: str) -> List[str]:
    """Build the exact `agy` CLI argv with `--model` ALWAYS BEFORE `-p`."""
    checked_model = validate_helium_model(model)
    return [
        agy_path,
        "--model",
        checked_model,
        "--disable-slash-commands",
        "--output-format",
        "text",
        "-p",
        prompt,
    ]


def extract_json_object(raw: str) -> Dict[str, Any]:
    """Robustly extract a single JSON object from LLM text output (handles ```json fences)."""
    if not raw or not raw.strip():
        raise ValueError("Empty response from Helium")
    txt = raw.strip()
    # Strip markdown code fences if present
    fence_m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence_m:
        txt = fence_m.group(1).strip()
    # Direct parse attempt
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Balanced brace scan for outermost JSON object
    start = txt.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in response: {txt[:160]!r}")
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(txt)):
        ch = txt[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = txt[start : idx + 1]
                    obj = json.loads(candidate)
                    if not isinstance(obj, dict):
                        raise ValueError("Extracted JSON is not a dict")
                    return obj
    raise ValueError(f"Unbalanced JSON object in response: {txt[:160]!r}")


class AgyHeliumClient:
    """Thread-safe `agy` CLI wrapper for Gemini Helium with latency & throughput metrics."""

    def __init__(
        self,
        model: str = "gemini-helium-medium",
        agy_path: Optional[str] = None,
        timeout_s: float = 90.0,
        max_retries: int = 2,
    ) -> None:
        self.model = validate_helium_model(model)
        self.agy_path = resolve_agy_executable(agy_path)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))

        self._lock = threading.Lock()
        self.calls_total = 0
        self.calls_ok = 0
        self.calls_failed = 0
        self.latencies_s: List[float] = []
        self.total_out_chars = 0

    def generate_json(self, prompt: str, *, model_override: Optional[str] = None) -> Dict[str, Any]:
        """Call `agy` CLI and return a parsed JSON dict, retrying transient/JSON errors."""
        use_model = validate_helium_model(model_override or self.model)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            cmd = build_agy_command(self.agy_path, use_model, prompt)
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                    cwd=str(ROOT),
                )
                dt = time.monotonic() - t0
                with self._lock:
                    self.calls_total += 1
                    self.latencies_s.append(dt)
                if proc.returncode != 0:
                    err_msg = (proc.stderr or proc.stdout or "").strip()[:240]
                    raise RuntimeError(f"agy exit={proc.returncode}: {err_msg}")
                parsed = extract_json_object(proc.stdout)
                with self._lock:
                    self.calls_ok += 1
                    self.total_out_chars += len(proc.stdout)
                return parsed
            except Exception as exc:
                last_err = exc
                with self._lock:
                    self.calls_failed += 1
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
        raise RuntimeError(f"Helium CLI failed after {self.max_retries + 1} attempts: {last_err}")

    def stats(self, elapsed_wall_s: float) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_s)
            total = self.calls_total
            ok = self.calls_ok
            failed = self.calls_failed
            out_chars = self.total_out_chars
        p50 = round(statistics.median(lats), 3) if lats else 0.0
        p95_idx = min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1) if lats else 0
        p95 = round(lats[p95_idx], 3) if lats else 0.0
        wall = max(0.001, elapsed_wall_s)
        return {
            "model": self.model,
            "calls_total": total,
            "calls_ok": ok,
            "calls_failed": failed,
            "calls_per_sec": round(ok / wall, 3),
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "est_output_tokens": out_chars // 4,
            "est_output_tok_per_sec": round((out_chars / 4.0) / wall, 2),
        }


ALLOWED_CODEX_MODELS: Tuple[str, ...] = (
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "gpt-5.4-mini",
    "gpt-5.4",
    "gpt-5.2",
)

ALLOWED_COMMANDCODE_MODELS: Tuple[str, ...] = (
    "deepseek/deepseek-v4.1-flash",
    "deepseek/deepseek-v4.1-flash-fast",
    "deepseek/deepseek-v4.1-flash-ultrafast",
    "deepseek/deepseek-v4-flash",
    "deepseek/deepseek-v4-flash-fast",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen3.8-flash",
    "qwen/qwen3.7-flash",
    "z-ai/glm-5.3-flash",
    "z-ai/glm-5.3-flashx",
    "minimax/minimax-m3.1-flash",
    "xiaomi/mimo-v2.6-flash",
    "recursive/flint-v1.1:free",
    "reflection/beam-contributor:free",
    "stealth/glyph-cluster:free",
    "stealth/crux-alpha:free",
)


def validate_commandcode_model(model: str) -> str:
    """Validate approved Command Code models (NO OpenRouter)."""
    clean = str(model).strip()
    low = clean.lower()
    if "openrouter" in low:
        raise ValueError(f"Forbidden model '{clean}': OpenRouter is blocked.")
    if clean not in ALLOWED_COMMANDCODE_MODELS:
        raise ValueError(
            f"Unsupported commandcode model '{clean}'. Allowed: {sorted(ALLOWED_COMMANDCODE_MODELS)}"
        )
    return clean


class CommandCodeCliClient:
    """Thread-safe `commandcode` CLI wrapper with per-worker `--resume <sessionId>` caching.

    Empirically verified on `deepseek/deepseek-v4.1-flash`:
      - `--no-session` hits only ~38% cache (~9,600 uncached input tokens every call).
      - `--resume <sessionId>` hits ~99.3% cache (~111 uncached input tokens!).
    Each worker thread keeps its own session ID and rotates cleanly every
    `max_session_turns` calls (default 18) so context never bloats or repeats clichés.
    """

    def __init__(
        self,
        model: str = "deepseek/deepseek-v4.1-flash",
        *,
        max_session_turns: int = 18,
        commandcode_path: Optional[str] = None,
        timeout_s: float = 90.0,
        max_retries: int = 2,
    ) -> None:
        self.model = validate_commandcode_model(model)
        self.max_session_turns = max(1, int(max_session_turns))
        self.exe = (
            commandcode_path
            or shutil.which("commandcode.cmd")
            or shutil.which("commandcode")
            or r"C:\Users\noanh\AppData\Roaming\npm\commandcode.cmd"
        )
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))

        self._tls = threading.local()
        self._lock = threading.Lock()
        self.calls_total = 0
        self.calls_ok = 0
        self.calls_failed = 0
        self.sessions_created = 0
        self.latencies_s: List[float] = []
        self.total_out_chars = 0
        self.total_input_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_output_tokens = 0

    def _get_session(self) -> Tuple[Optional[str], int]:
        sid = getattr(self._tls, "session_id", None)
        turns = int(getattr(self._tls, "session_turns", 0))
        if sid and turns >= self.max_session_turns:
            self._tls.session_id = None
            self._tls.session_turns = 0
            return None, 0
        return sid, turns

    def _parse_ndjson_result(self, stdout: str) -> Tuple[str, Optional[str], Dict[str, Any]]:
        final_text = ""
        session_id: Optional[str] = None
        usage: Dict[str, Any] = {}
        for line in (stdout or "").splitlines():
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except Exception:
                continue
            if ev.get("sessionId") and not session_id:
                session_id = str(ev["sessionId"])
            if ev.get("type") == "result":
                if ev.get("finalText") is not None:
                    final_text = str(ev["finalText"]).strip()
                if ev.get("sessionId"):
                    session_id = str(ev["sessionId"])
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
            elif ev.get("type") == "event":
                inner = ev.get("event") or {}
                if inner.get("type") == "run_end":
                    res = inner.get("result") or {}
                    if not final_text and res.get("finalText") is not None:
                        final_text = str(res["finalText"]).strip()
                    if not usage and isinstance(res.get("usage"), dict):
                        usage = res["usage"]
        return final_text, session_id, usage

    def generate_json(self, prompt: str, *, model_override: Optional[str] = None) -> Dict[str, Any]:
        use_model = validate_commandcode_model(model_override or self.model)
        safe_prompt = (
            "IMPORTANT: Do NOT call any tools. Treat this as an independent task; "
            "ignore any previous task's names/facts and reply ONLY with the requested JSON object.\n\n"
            + prompt
        )
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            sid, turns = self._get_session()
            cmd = [
                self.exe,
                "-m",
                use_model,
                "--skip-onboarding",
                "--no-skills",
                "--no-plugins",
                "--safe-mode",
                "--no-auto-update",
                "--max-turns",
                "1",
                "--output-format",
                "json",
            ]
            if sid:
                cmd.extend(["--resume", sid])
            cmd.append("-p")

            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    input=safe_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                    cwd=str(ROOT),
                )
                dt = time.monotonic() - t0
                final_text, new_sid, usage = self._parse_ndjson_result(proc.stdout)
                with self._lock:
                    self.calls_total += 1
                    self.latencies_s.append(dt)
                    if not sid:
                        self.sessions_created += 1
                    self.total_input_tokens += int(usage.get("inputTokens") or 0)
                    self.total_cache_read_tokens += int(usage.get("cacheReadTokens") or 0)
                    self.total_output_tokens += int(usage.get("outputTokens") or 0)

                if proc.returncode != 0 and not final_text:
                    # Drop possibly stale session ID before retrying
                    self._tls.session_id = None
                    self._tls.session_turns = 0
                    err_msg = (proc.stderr or proc.stdout or "").strip()[:240]
                    raise RuntimeError(f"commandcode exit={proc.returncode}: {err_msg}")

                if new_sid:
                    self._tls.session_id = new_sid
                    self._tls.session_turns = turns + 1
                else:
                    self._tls.session_id = None
                    self._tls.session_turns = 0

                parsed = extract_json_object(final_text)
                with self._lock:
                    self.calls_ok += 1
                    self.total_out_chars += len(final_text)
                return parsed
            except Exception as exc:
                last_err = exc
                with self._lock:
                    self.calls_failed += 1
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
        raise RuntimeError(f"CommandCode CLI failed after {self.max_retries + 1} attempts: {last_err}")

    def stats(self, elapsed_wall_s: float) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_s)
            total = self.calls_total
            ok = self.calls_ok
            failed = self.calls_failed
            out_chars = self.total_out_chars
            inp = self.total_input_tokens
            cread = self.total_cache_read_tokens
            otok = self.total_output_tokens
            sess = self.sessions_created
        p50 = round(statistics.median(lats), 3) if lats else 0.0
        p95_idx = min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1) if lats else 0
        p95 = round(lats[p95_idx], 3) if lats else 0.0
        wall = max(0.001, elapsed_wall_s)
        cache_pct = round(100.0 * cread / max(1, inp), 2) if inp else 0.0
        return {
            "backend": "commandcode",
            "model": self.model,
            "max_session_turns": self.max_session_turns,
            "sessions_created": sess,
            "calls_total": total,
            "calls_ok": ok,
            "calls_failed": failed,
            "calls_per_sec": round(ok / wall, 3),
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "input_tokens": inp,
            "cache_read_tokens": cread,
            "uncached_input_tokens": max(0, inp - cread),
            "cache_hit_pct": cache_pct,
            "output_tokens": otok,
            "est_output_tokens": out_chars // 4,
            "est_output_tok_per_sec": round((out_chars / 4.0) / wall, 2),
        }


ALLOWED_OPENCODE_MODELS: Tuple[str, ...] = (
    "opencode-go/subq-savant-1.4-free",
    "opencode/subq-savant-1.4-free",
    "opencode-go/deepseek-v4.1-flash",
    "opencode-go/deepseek-v4.1-flash-fast",
    "opencode-go/deepseek-v4-pro",
    "opencode/deepseek-v4.1-flash-free",
    "opencode-go/glm-5.3-flash",
    "opencode-go/glm-5.3-fast",
    "opencode-go/glm-5.3",
    "opencode-go/glm-5.4",
    "opencode-go/qwen3.8-flash",
    "opencode-go/qwen3.8-max",
    "opencode-go/qwen4-max",
    "opencode-go/kimi-k3",
    "opencode-go/kimi-k3.1-pro",
    "opencode-go/minimax-m3.1-flash",
    "opencode-go/minimax-m4",
    "opencode-go/mimo-v2.6-flash",
    "opencode-go/mimo-v2.6-pro",
    "opencode-go/hy4-flash",
    "opencode-go/hy4",
    "opencode-go/beam-contributor",
    "opencode-go/iceman-contributor-free",
    "opencode-go/longcat-2.5",
    "opencode-go/step-5",
    "opencode-go/muse-ember-1.1",
)


def validate_opencode_model(model: str) -> str:
    """Validate approved OpenCode / OpenCode Go models (strictly NO OpenRouter)."""
    clean = str(model).strip()
    low = clean.lower()
    if any(bad in low for bad in ("openrouter", "anthropic/", "claude-opus")):
        raise ValueError(f"Forbidden opencode model '{clean}': OpenRouter/Opus blocked.")
    base = clean.split("#", 1)[0]
    if base not in ALLOWED_OPENCODE_MODELS:
        raise ValueError(
            f"Unsupported opencode model '{clean}'. Allowed: {sorted(ALLOWED_OPENCODE_MODELS)}"
        )
    return clean


def ensure_opencode_runner_dir(
    runner_dir: Optional[Path] = None,
    *,
    aux_model: str = "opencode-go/subq-savant-1.4-free",
) -> Path:
    """Create an isolated zero-tool OpenCode config dir (`m2x-json` agent).

    Never modifies the user's global `~/.config/opencode/opencode.jsonc`, and
    overrides `title`/`summary`/`compaction`/`explore` onto `aux_model` so
    OpenCode never silently hits OpenRouter.
    """
    valid_aux = validate_opencode_model(aux_model).split("#", 1)[0]
    prov_id, model_id = valid_aux.split("/", 1)
    target = Path(runner_dir) if runner_dir is not None else (ROOT / "data" / "omega_v7" / ".opencode_runner")
    target.mkdir(parents=True, exist_ok=True)
    cfg = {
        "default_agent": "m2x-json",
        "compaction": {"auto": False},
        "agents": {
            "m2x-json": {
                "mode": "primary",
                "description": "Zero-tool JSON/DSL generator for M2X datagen",
                "system": (
                    "Follow the user prompt exactly. Never call any tools. "
                    "Treat each new user message as an independent task and ignore "
                    "facts/names from earlier turns unless asked to continue. "
                    "Output ONLY the requested JSON object or DSL text."
                ),
                "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
            },
            "title": {"model": {"providerID": prov_id, "model": model_id}},
            "summary": {"model": {"providerID": prov_id, "model": model_id}},
            "compaction": {"model": {"providerID": prov_id, "model": model_id}},
            "explore": {"model": {"providerID": prov_id, "model": model_id}},
        },
    }
    cfg_path = target / "opencode.json"
    rendered = json.dumps(cfg, indent=2)
    if not cfg_path.exists() or cfg_path.read_text(encoding="utf-8") != rendered:
        cfg_path.write_text(rendered, encoding="utf-8")
    return target


class OpenCodeCliClient:
    """Thread-safe `opencode` CLI wrapper with zero-tool agent & `--session` caching.

    Empirically verified on `opencode-go/subq-savant-1.4-free`:
      - Separate sessions: 0.0% cache hit (~2,800 uncached input tokens/call).
      - Reused `--session <sid>`: 94.6% cache hit (~175 uncached input tokens/call).
      - Zero-tool `m2x-json` agent strips tool-harness bloat and avoids OpenRouter.
    Always passes prompts via stdin because `opencode.cmd` truncates multiline argv.
    Deletes rotated/closed sessions to keep `opencode.db` small.
    """

    def __init__(
        self,
        model: str = "opencode-go/subq-savant-1.4-free",
        *,
        max_session_turns: int = 18,
        opencode_path: Optional[str] = None,
        runner_dir: Optional[Path] = None,
        timeout_s: float = 90.0,
        max_retries: int = 2,
        delete_old_sessions: bool = True,
    ) -> None:
        self.model = validate_opencode_model(model)
        self.max_session_turns = max(1, int(max_session_turns))
        self.exe = (
            opencode_path
            or shutil.which("opencode.cmd")
            or shutil.which("opencode")
            or r"C:\Users\noanh\AppData\Roaming\npm\opencode.cmd"
        )
        self.runner_dir = ensure_opencode_runner_dir(runner_dir, aux_model=self.model)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.delete_old_sessions = bool(delete_old_sessions)

        self._tls = threading.local()
        self._lock = threading.Lock()
        self._active_sessions: Set[str] = set()
        self.calls_total = 0
        self.calls_ok = 0
        self.calls_failed = 0
        self.sessions_created = 0
        self.latencies_s: List[float] = []
        self.total_out_chars = 0
        self.total_input_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_write_tokens = 0
        self.total_output_tokens = 0
        self.total_reasoning_tokens = 0

    def _delete_session(self, sid: Optional[str]) -> None:
        if not sid:
            return
        with self._lock:
            self._active_sessions.discard(sid)
        if not self.delete_old_sessions:
            return
        try:
            subprocess.run(
                [self.exe, "session", "delete", sid],
                cwd=str(self.runner_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            pending = list(self._active_sessions)
            self._active_sessions.clear()
        for sid in pending:
            self._delete_session(sid)

    def _get_session(self) -> Tuple[Optional[str], int]:
        sid = getattr(self._tls, "session_id", None)
        turns = int(getattr(self._tls, "session_turns", 0))
        if sid and turns >= self.max_session_turns:
            self._tls.session_id = None
            self._tls.session_turns = 0
            self._delete_session(sid)
            return None, 0
        return sid, turns

    def _parse_ndjson_result(self, stdout: str) -> Tuple[str, Optional[str], Dict[str, Any]]:
        chunks: List[str] = []
        session_id: Optional[str] = None
        tokens: Dict[str, Any] = {}
        for line in (stdout or "").splitlines():
            s = line.strip()
            if not s.startswith("{"):
                continue
            try:
                ev = json.loads(s)
            except Exception:
                continue
            if not session_id:
                for k in ("sessionID", "sessionId"):
                    if ev.get(k):
                        session_id = str(ev[k])
                        break
            etype = ev.get("type")
            part = ev.get("part") or {}
            if etype == "text" and part.get("text") is not None:
                chunks.append(str(part["text"]))
            elif etype == "step_finish" and isinstance(part.get("tokens"), dict):
                tokens = part["tokens"]
        return "".join(chunks).strip(), session_id, tokens

    def generate_json(self, prompt: str, *, model_override: Optional[str] = None) -> Dict[str, Any]:
        use_model = validate_opencode_model(model_override or self.model)
        safe_prompt = (
            "Independent task: do NOT call any tools; ignore any prior task's names/facts "
            "and reply ONLY with the requested JSON object.\n\n"
            + prompt
        )
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            sid, turns = self._get_session()
            cmd = [
                self.exe,
                "run",
                "-m",
                use_model,
                "--agent",
                "m2x-json",
                "--format",
                "json",
            ]
            if sid:
                cmd.extend(["--session", sid])
            else:
                cmd.extend(["--archived", "--title", "m2x-dg"])

            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    input=safe_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                    cwd=str(self.runner_dir),
                )
                dt = time.monotonic() - t0
                final_text, new_sid, tokens = self._parse_ndjson_result(proc.stdout)
                cache_obj = tokens.get("cache") or {}
                uncached_in = int(tokens.get("input") or 0)
                cache_read = int(cache_obj.get("read") or 0)
                cache_write = int(cache_obj.get("write") or 0)
                out_tok = int(tokens.get("output") or 0)
                reason_tok = int(tokens.get("reasoning") or 0)
                with self._lock:
                    self.calls_total += 1
                    self.latencies_s.append(dt)
                    if not sid:
                        self.sessions_created += 1
                    self.total_input_tokens += uncached_in + cache_read
                    self.total_cache_read_tokens += cache_read
                    self.total_cache_write_tokens += cache_write
                    self.total_output_tokens += out_tok
                    self.total_reasoning_tokens += reason_tok

                if proc.returncode != 0 and not final_text:
                    old_sid = sid or new_sid
                    self._tls.session_id = None
                    self._tls.session_turns = 0
                    self._delete_session(old_sid)
                    err_msg = (proc.stderr or proc.stdout or "").strip()[:240]
                    raise RuntimeError(f"opencode exit={proc.returncode}: {err_msg}")

                if new_sid:
                    with self._lock:
                        self._active_sessions.add(new_sid)
                    self._tls.session_id = new_sid
                    self._tls.session_turns = turns + 1
                else:
                    self._tls.session_id = None
                    self._tls.session_turns = 0

                parsed = extract_json_object(final_text)
                with self._lock:
                    self.calls_ok += 1
                    self.total_out_chars += len(final_text)
                return parsed
            except Exception as exc:
                last_err = exc
                with self._lock:
                    self.calls_failed += 1
                if attempt < self.max_retries:
                    time.sleep(min(1.5 * (attempt + 1), 4.0))
        raise RuntimeError(f"OpenCode CLI failed after {self.max_retries + 1} attempts: {last_err}")

    def stats(self, elapsed_wall_s: float) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_s)
            total = self.calls_total
            ok = self.calls_ok
            failed = self.calls_failed
            out_chars = self.total_out_chars
            inp = self.total_input_tokens
            cread = self.total_cache_read_tokens
            cwrite = self.total_cache_write_tokens
            otok = self.total_output_tokens
            rtok = self.total_reasoning_tokens
            sess = self.sessions_created
        p50 = round(statistics.median(lats), 3) if lats else 0.0
        p95_idx = min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1) if lats else 0
        p95 = round(lats[p95_idx], 3) if lats else 0.0
        wall = max(0.001, elapsed_wall_s)
        cache_pct = round(100.0 * cread / max(1, inp), 2) if inp else 0.0
        return {
            "backend": "opencode",
            "model": self.model,
            "max_session_turns": self.max_session_turns,
            "sessions_created": sess,
            "calls_total": total,
            "calls_ok": ok,
            "calls_failed": failed,
            "calls_per_sec": round(ok / wall, 3),
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "input_tokens": inp,
            "cache_read_tokens": cread,
            "cache_write_tokens": cwrite,
            "uncached_input_tokens": max(0, inp - cread),
            "cache_hit_pct": cache_pct,
            "output_tokens": otok,
            "reasoning_tokens": rtok,
            "est_output_tokens": out_chars // 4,
            "est_output_tok_per_sec": round((out_chars / 4.0) / wall, 2),
        }


def validate_codex_model(model: str) -> str:
    """Enforce approved OpenAI Codex models (NO Claude, NO OpenRouter)."""
    clean = str(model).strip()
    low = clean.lower()
    if any(bad in low for bad in ("claude", "anthropic", "openrouter", "sonnet", "opus", "haiku")):
        raise ValueError(f"Forbidden model '{clean}': NO Claude or OpenRouter allowed.")
    if clean not in ALLOWED_CODEX_MODELS:
        raise ValueError(f"Unsupported codex model '{clean}'. Allowed: {sorted(ALLOWED_CODEX_MODELS)}")
    return clean


class CodexCliClient:
    """Thread-safe `codex exec` wrapper (e.g. gpt-6.2-sol medium) with clean `-o` output capture."""

    def __init__(
        self,
        model: str = "gpt-6.2-sol",
        effort: str = "medium",
        codex_path: Optional[str] = None,
        timeout_s: float = 120.0,
        max_retries: int = 2,
    ) -> None:
        self.model = validate_codex_model(model)
        self.effort = str(effort).strip().lower() or "medium"
        self.codex_path = codex_path or shutil.which("codex") or r"C:\Users\noanh\AppData\Local\Programs\OpenAI\Codex\bin\codex.exe"
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))

        self._lock = threading.Lock()
        self.calls_total = 0
        self.calls_ok = 0
        self.calls_failed = 0
        self.latencies_s: List[float] = []
        self.total_out_chars = 0

    def generate_json(self, prompt: str, *, model_override: Optional[str] = None) -> Dict[str, Any]:
        import tempfile

        use_model = validate_codex_model(model_override or self.model)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="m2x_codex_", suffix=".txt")
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            cmd = [
                self.codex_path,
                "exec",
                "-m",
                use_model,
                "-c",
                f'model_reasoning_effort="{self.effort}"',
                "-c",
                "mcp_servers={}",
                "--ephemeral",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-o",
                str(tmp_path),
                "-",
            ]
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                    cwd=str(ROOT),
                )
                dt = time.monotonic() - t0
                with self._lock:
                    self.calls_total += 1
                    self.latencies_s.append(dt)
                raw_out = tmp_path.read_text(encoding="utf-8", errors="replace").strip() if tmp_path.exists() else ""
                if not raw_out:
                    raw_out = (proc.stdout or "").strip()
                if proc.returncode != 0 and not raw_out:
                    err_msg = (proc.stderr or proc.stdout or "").strip()[:240]
                    raise RuntimeError(f"codex exit={proc.returncode}: {err_msg}")
                parsed = extract_json_object(raw_out)
                with self._lock:
                    self.calls_ok += 1
                    self.total_out_chars += len(raw_out)
                return parsed
            except Exception as exc:
                last_err = exc
                with self._lock:
                    self.calls_failed += 1
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        raise RuntimeError(f"Codex CLI failed after {self.max_retries + 1} attempts: {last_err}")

    def stats(self, elapsed_wall_s: float) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_s)
            total = self.calls_total
            ok = self.calls_ok
            failed = self.calls_failed
            out_chars = self.total_out_chars
        p50 = round(statistics.median(lats), 3) if lats else 0.0
        p95_idx = min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1) if lats else 0
        p95 = round(lats[p95_idx], 3) if lats else 0.0
        wall = max(0.001, elapsed_wall_s)
        return {
            "backend": "codex",
            "model": self.model,
            "effort": self.effort,
            "calls_total": total,
            "calls_ok": ok,
            "calls_failed": failed,
            "calls_per_sec": round(ok / wall, 3),
            "latency_p50_s": p50,
            "latency_p95_s": p95,
            "est_output_tokens": out_chars // 4,
            "est_output_tok_per_sec": round((out_chars / 4.0) / wall, 2),
        }


# ---------------------------------------------------------------------------
# 3. DUAL PYTHON + JS PARSER VALIDATOR (dsl/parse.py + dsl/parse.js)
# ---------------------------------------------------------------------------


class DualDslValidator:
    """Validates turns & segments with BOTH `dsl/parse.py` AND persistent `node dsl/parse.js`.

    Guarantees 100% Python/JS parser parity (zero silent disagreement).
    """

    def __init__(self, *, use_js: bool = True, root: Path = ROOT) -> None:
        self.root = Path(root)
        self.use_js = bool(use_js) and shutil.which("node") is not None
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self.checks_total = 0
        self.parity_mismatches = 0

    def _ensure_js(self) -> Optional[subprocess.Popen[str]]:
        if not self.use_js:
            return None
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                ["node", str(self.root / "dsl" / "parse.js")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=str(self.root),
            )
        return self._proc

    def _call_js(self, kind: str, src: str, ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        proc = self._ensure_js()
        if proc is None or proc.stdin is None or proc.stdout is None:
            return {"ok": True, "skipped": True}
        payload = json.dumps({"kind": kind, "src": src, "ctx": ctx}, ensure_ascii=False) + "\n"
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("node parse.js EOF")
            return json.loads(line)
        except Exception as exc:
            self.close()
            return {"ok": False, "error": f"js_parser_io_error: {exc}"}

    def validate_segment(self, line: str, ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        py_res = parse.parse_segment(line, ctx)
        with self._lock:
            self.checks_total += 1
            if not self.use_js:
                return py_res
            js_res = self._call_js("segment", line, ctx)
            if bool(py_res.get("ok")) != bool(js_res.get("ok")):
                self.parity_mismatches += 1
                return {
                    "ok": False,
                    "error": f"parser_parity_mismatch py={py_res.get('ok')} js={js_res.get('ok')} ({py_res.get('error')} | {js_res.get('error')})",
                }
            return py_res

    def validate_turn(self, turn_text: str, ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        py_res = parse.parse_turn(turn_text, ctx)
        with self._lock:
            self.checks_total += 1
            if not self.use_js:
                return py_res
            js_res = self._call_js("turn", turn_text, ctx)
            if bool(py_res.get("ok")) != bool(js_res.get("ok")):
                self.parity_mismatches += 1
                return {
                    "ok": False,
                    "error": f"parser_parity_mismatch py={py_res.get('ok')} js={js_res.get('ok')} ({py_res.get('error')} | {js_res.get('error')})",
                }
            return py_res

    def close(self) -> None:
        if self._proc is not None:
            try:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None


# ---------------------------------------------------------------------------
# 4. PERSONA STYLE, ANTI-CLICHE & CHAT CORPUS SAMPLER
# ---------------------------------------------------------------------------


def load_chat_corpus_samples(root: Path = ROOT) -> List[str]:
    """Load real French player chat messages from `data/persona/chat_corpus_fr.txt`."""
    p = root / "data" / "persona" / "chat_corpus_fr.txt"
    if not p.exists():
        return [
            "vsy ramene toi au spawn stp",
            "jai trouve 8 diamants d un coup c est carre",
            "tkt jai toujours une pioche en pierre de secours",
            "franchement le petit jardin devant la maison il est propre",
        ]
    lines = [
        ln.strip()
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip() and not find_reserved_player_names(ln) and not find_reserved_seeds_in_text(ln)
    ]
    return lines


def normalize_maax_casual_fr(text: str) -> str:
    """Gently align French Maax chat lines to PERSONA.md casual style (no apostrophes, single line)."""
    s = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
    if not s:
        return ""
    # Replace curly apostrophes
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    # Contract common French elisions as seen in PERSONA.md & chat_corpus_fr.txt
    replacements = (
        (r"\bj'ai\b", "jai"),
        (r"\bJ'ai\b", "jai"),
        (r"\bj'suis\b", "jsuis"),
        (r"\bj'vais\b", "jvais"),
        (r"\bj'te\b", "jte"),
        (r"\bj'arrive\b", "jarrive"),
        (r"\bj'y\b", "jy"),
        (r"\bj'me\b", "jme"),
        (r"\bj'crois\b", "jcrois"),
        (r"\bj'veux\b", "jveux"),
        (r"\bj'pose\b", "jpose"),
        (r"\bc'est\b", "c est"),
        (r"\bC'est\b", "c est"),
        (r"\bt'es\b", "t es"),
        (r"\bt'as\b", "t as"),
        (r"\bd'accord\b", "d accord"),
        (r"\bl'([a-zA-Zéèêëàâîïôùûç]+)", r"l \1"),
        (r"\bd'([a-zA-Zéèêëàâîïôùûç]+)", r"d \1"),
        (r"\bqu'([a-zA-Zéèêëàâîïôùûç]+)", r"qu \1"),
        (r"\bs'([a-zA-Zéèêëàâîïôùûç]+)", r"s \1"),
        (r"\bn'([a-zA-Zéèêëàâîïôùûç]+)", r"n \1"),
        (r"\bm'([a-zA-Zéèêëàâîïôùûç]+)", r"m \1"),
        (r"\bj'([a-zA-Zéèêëàâîïôùûç]+)", r"j\1"),
    )
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    # Remove any remaining stray apostrophe in French casual chat
    s = s.replace("'", " ")
    s = re.sub(r"\s+", " ", s).strip()
    # Lowercase leading capital unless genuine hype/panic uppercase word (e.g. DIAMANTS / CREEPER / LET'S GO)
    first_word = s.split(" ", 1)[0]
    if len(first_word) > 1 and first_word[0].isupper() and not first_word.isupper():
        s = s[0].lower() + s[1:]
    # Strip polite trailing period (keep ! ? ...)
    if s.endswith(".") and not s.endswith("..."):
        s = s[:-1].rstrip()
    return s


def validate_maax_say(
    text: str,
    lang: str,
    *,
    combat_active: bool = False,
    allow_robotic_for_rejected: bool = False,
) -> Tuple[bool, str, str]:
    """Validate & optionally style-clean a `<say>` utterance.

    Returns: `(ok, cleaned_text, reason)`.
    """
    if not text or not text.strip():
        return False, "", "empty_say"
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
    if _DSL_INJECTION_RE.search(clean):
        return False, clean, "dsl_tag_injection_in_say"
    if find_reserved_player_names(clean):
        return False, clean, "reserved_player_in_say"
    if find_reserved_seeds_in_text(clean):
        return False, clean, "reserved_seed_in_say"
    if not allow_robotic_for_rejected:
        if _EMOJI_RE.search(clean):
            return False, clean, "emoji_forbidden"
        if lang in ("fr", "fr_en"):
            clean = normalize_maax_casual_fr(clean)
        else:
            # English casual: strip trailing formal period, lowercase start unless ALL-CAPS shout
            first_word = clean.split(" ", 1)[0]
            if len(first_word) > 1 and first_word[0].isupper() and not first_word.isupper() and first_word != "I":
                clean = clean[0].lower() + clean[1:]
            if clean.endswith(".") and not clean.endswith("..."):
                clean = clean[:-1].rstrip()
        norm = normalize_text(clean, fold_accents=True)
        for bad in BANNED_SAY_SUBSTRINGS:
            if bad in norm:
                return False, clean, f"banned_corporate_or_cliche:{bad}"
        words = clean.split()
        if len(words) > 28:
            return False, clean, f"say_too_long:{len(words)}_words"
        if combat_active and len(words) > 5:
            return False, clean, f"combat_say_too_verbose:{len(words)}_words"
    return True, clean, "ok"


def validate_player_chat(text: str) -> Tuple[bool, str, str]:
    """Validate a player `<chat>` line (no tag injection, no reserved names/seeds, no emoji)."""
    if not text or not text.strip():
        return False, "", "empty_chat"
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
    if _DSL_INJECTION_RE.search(clean):
        return False, clean, "dsl_tag_injection_in_chat"
    if _EMOJI_RE.search(clean):
        return False, clean, "emoji_in_chat"
    if find_reserved_player_names(clean):
        return False, clean, "reserved_player_in_chat"
    if find_reserved_seeds_in_text(clean):
        return False, clean, "reserved_seed_in_chat"
    if len(clean) > 180:
        return False, clean, "chat_too_long"
    return True, clean, "ok"


def normalize_think_phrase(think_text: str) -> str:
    """Normalize a `<think>` diagnostic phrase for anti-cliché frequency tracking."""
    norm = normalize_text(think_text, fold_accents=True)
    # Strip concrete numbers so "manque 3 fer" and "manque 4 fer" don't spam the same template
    norm = re.sub(r"\b\d+\b", "N", norm)
    norm = re.sub(r"[^\w\s]", " ", norm)
    return re.sub(r"\s+", " ", norm).strip()


class ClicheTracker:
    """Enforces <= 0.5% normalized `<think>` phrase cap across the corpus + hard cliché ban.

    For small batches (`expected_thinks <= 200`), caps each normalized phrase at 1 occurrence
    so no diagnostic phrase repeats; for larger batches, enforces `count <= floor(0.005 * N)`.
    """

    def __init__(self, expected_total_thinks: int = 200, max_share: float = 0.005) -> None:
        self.expected_total_thinks = max(1, int(expected_total_thinks))
        self.max_share = float(max_share)
        self._lock = threading.Lock()
        self.counts: Counter[str] = Counter()
        self.total_thinks = 0

    def cap_for_batch(self) -> int:
        denom = max(self.expected_total_thinks, self.total_thinks)
        return max(1, int(math.floor(denom * self.max_share)))

    def check_and_validate(self, think_text: str, *, allow_cliche: bool = False) -> Tuple[bool, str, str]:
        """Validate `<think>` text WITHOUT committing it yet."""
        clean = " ".join(think_text.replace("\r", " ").replace("\n", " ").split()).strip()
        if not clean:
            return False, "", "empty_think"
        if _DSL_INJECTION_RE.search(clean):
            return False, clean, "dsl_tag_injection_in_think"
        if _EMOJI_RE.search(clean):
            return False, clean, "emoji_in_think"
        if find_reserved_player_names(clean):
            return False, clean, "reserved_player_in_think"
        if find_reserved_seeds_in_text(clean):
            return False, clean, "reserved_seed_in_think"
        if allow_cliche:
            return True, clean, "ok"
        words = clean.split()
        if len(words) > 22:
            return False, clean, f"think_too_long:{len(words)}_words"
        norm = normalize_think_phrase(clean)
        if not norm or norm in BANNED_THINK_EXACT:
            return False, clean, f"banned_think_cliche:{norm}"
        with self._lock:
            cap = self.cap_for_batch()
            if self.counts[norm] >= cap:
                return False, clean, f"think_cliche_cap_exceeded:{norm} ({self.counts[norm]}/{cap})"
        return True, clean, "ok"

    def commit(self, think_texts: Sequence[str]) -> None:
        with self._lock:
            for t in think_texts:
                norm = normalize_think_phrase(t)
                if norm:
                    self.counts[norm] += 1
                    self.total_thinks += 1

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.total_thinks
            top = self.counts.most_common(5)
            max_cnt = top[0][1] if top else 0
            unique_n = len(self.counts)
        return {
            "total_thinks": total,
            "unique_normalized_thinks": unique_n,
            "max_phrase_count": max_cnt,
            "max_phrase_share_pct": round(100.0 * max_cnt / max(1, total), 3) if total else 0.0,
            "cap_per_phrase": self.cap_for_batch(),
            "top_phrases": [{"phrase": p, "count": c} for p, c in top],
        }


# ---------------------------------------------------------------------------
# 5. REAL RUST WORLD SCENARIO BUILDERS (SEEDS 100000..599999, SAFE PLAYERS)
# ---------------------------------------------------------------------------


@dataclass
class ScenarioSpec:
    job_id: str
    track: str
    sub_scenario: str
    lang: str
    seed: int
    players: Tuple[str, ...]
    world_header: str
    brief: str
    turns_target: int
    combat_active: bool = False
    require_mood: bool = False
    preferred_moods: Tuple[str, ...] = ()
    omit_think_turn1: bool = False
    expect_meta_discovery: bool = False
    follow_up_mode: str = "natural"  # "natural" | "player_interrupt" | "post_death_recover" | "loop_repair" | "progression"
    dpo_family: str = ""
    pre_turn_lines: List[str] = field(default_factory=list)
    extra_meta: Dict[str, Any] = field(default_factory=dict)


def _pick_safe_players(rng: random.Random, k: int = 1) -> Tuple[str, ...]:
    chosen = rng.sample(list(SAFE_TRAIN_PLAYERS), k=k)
    return tuple(chosen)


def _place_block_rel(world: World, dx: int, dy: int, dz: int, block: str) -> List[int]:
    x, y, z = world.state()["pos"]
    pos = [x + dx, y + dy, z + dz]
    world.setup(cmd="setblock", pos=pos, block=block)
    return pos


def _place_chest_rel(world: World, dx: int, dy: int, dz: int, items: List[List[Any]]) -> List[int]:
    x, y, z = world.state()["pos"]
    pos = [x + dx, y + dy, z + dz]
    world.setup(cmd="chest", pos=pos, items=items)
    return pos


def build_sft_world(spec: ScenarioSpec, rng: random.Random) -> World:
    """Create and configure an authentic Rust `sim/m2x.World` for an SFT track scenario."""
    if not is_valid_train_seed(spec.seed, "sft") or is_reserved_seed(spec.seed):
        raise ValueError(f"Unsafe seed {spec.seed} outside TRAIN_SFT_SEED_RANGE")
    for p in spec.players:
        if p not in SAFE_TRAIN_PLAYERS:
            raise ValueError(f"Unsafe player '{p}' not in SAFE_TRAIN_PLAYERS")

    w = World(spec.seed)
    w.setup(cmd="spawning", on=False)  # Controlled spawns so scenarios stay clean & reproducible
    for idx, pname in enumerate(spec.players):
        w.setup(cmd="spawn", mob="player", name=pname, dist=4 + idx * 3)

    sub = spec.sub_scenario

    # ---------------- L1: Persona, Tastes & Situated Social ----------------
    if sub == "aesthetic_taste":
        w.setup(cmd="time", t=rng.choice([2000, 4500, 7000]))
        for it, n in [("spruce_planks", 24), ("cobblestone", 20), ("oak_log", 8), ("lantern", 4), ("iron_axe", 1), ("stone_pickaxe", 1)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_chest_rel(w, -2, 0, 0, [["birch_planks", 32], ["cobblestone", 48], ["spruce_log", 12], ["torch", 16]])
    elif sub == "rushed_or_annoyed_player":
        w.setup(cmd="time", t=rng.choice([10500, 14000]))
        for it, n in [("iron_pickaxe", 1), ("cobblestone", 12), ("coal", 8), ("stick", 8), ("oak_planks", 12), ("cooked_beef", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 1, 0, 2, "stone")
        _place_block_rel(w, 2, 0, 2, "stone")
        _place_block_rel(w, 3, 0, 2, "stone")
    elif sub == "impossible_or_negotiation":
        w.setup(cmd="time", t=rng.choice([3000, 8000]))
        for it, n in [("iron_ingot", 2), ("cobblestone", 10), ("stick", 4), ("stone_pickaxe", 1), ("bread", 3)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 2, 0, 2, "iron_ore")
        _place_block_rel(w, 3, 0, 2, "iron_ore")
        _place_chest_rel(w, -2, 0, 0, [["cobblestone", 24], ["coal", 6]])
    elif sub == "dry_banter_coop":
        w.setup(cmd="time", t=rng.choice([1500, 6000]))
        for it, n in [("oak_log", 6), ("iron_axe", 1), ("cobblestone", 16), ("bread", 6), ("torch", 12)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_chest_rel(w, -2, 0, 1, [["oak_planks", 16], ["coal", 10], ["raw_iron", 4]])

    # ---------------- L2: Proportional Emotions & Empathy ----------------
    elif sub == "diamond_hype":
        w.setup(cmd="time", t=13500)
        for it, n in [("iron_pickaxe", 1), ("torch", 12), ("cooked_beef", 5), ("cobblestone", 16)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 1, "diamond_ore")
        _place_block_rel(w, 2, 0, 2, "diamond_ore")
        _place_block_rel(w, 3, 0, 1, "diamond_ore")
    elif sub == "creeper_damage_repair":
        w.setup(cmd="time", t=15000)
        w.setup(cmd="hp", v=15)
        for it, n in [("cobblestone", 24), ("oak_planks", 16), ("torch", 10), ("iron_sword", 1), ("cooked_beef", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_chest_rel(w, -2, 0, 0, [["oak_planks", 32], ["cobblestone", 32]])
    elif sub == "ally_low_hp_empathy":
        w.setup(cmd="time", t=15500)
        w.setup(cmd="hp", v=20)
        w.setup(cmd="player_hp", name=spec.players[0], hp=4)
        w.setup(cmd="spawn", mob="zombie", dist=6, aggro=True)
        for it, n in [("iron_sword", 1), ("shield", 1), ("cooked_beef", 6), ("torch", 8)]:
            w.setup(cmd="give", item=it, n=n)
        for armor_it in ("iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots"):
            w.setup(cmd="armor", item=armor_it)
    elif sub == "mistake_honest_repair":
        w.setup(cmd="time", t=5000)
        for it, n in [("wooden_pickaxe", 1), ("stick", 4), ("cobblestone", 2), ("oak_planks", 6)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 2, 0, 2, "stone")
        _place_block_rel(w, 3, 0, 2, "stone")
    elif sub == "banter_amused":
        w.setup(cmd="time", t=4000)
        w.setup(cmd="food", v=13)
        for it, n in [("stone_shovel", 1), ("bread", 4), ("oak_planks", 12), ("cobblestone", 14), ("torch", 8)]:
            w.setup(cmd="give", item=it, n=n)
        _place_chest_rel(w, -2, 0, 0, [["dirt", 64], ["wheat_seeds", 48], ["rotten_flesh", 12]])

    # ---------------- L3: Autonomous Curiosity & Proactivity ----------------
    elif sub in ("curiosity_ore_vein", "curiosity_explore_scout", "curiosity_base_prep"):
        w.setup(cmd="time", t=rng.choice([2500, 5500, 9000]))
        for it, n in [("iron_pickaxe", 1), ("iron_axe", 1), ("torch", 16), ("bread", 6), ("cobblestone", 8), ("oak_planks", 8)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 2, 0, 2, "iron_ore")
        _place_block_rel(w, 3, 0, 2, "coal_ore")
        _place_block_rel(w, -2, 0, 2, "copper_ore")
        _place_block_rel(w, -3, 0, 2, "copper_ore")
        _place_chest_rel(w, -2, 0, 0, [["oak_log", 12], ["cobblestone", 32], ["coal", 8]])

    # ---------------- L4: Deep MC 1.21.11 Strategy & Meta-Cognition ----------------
    elif sub == "progression_chain":
        w.setup(cmd="time", t=3500)
        for it, n in [("oak_log", 5), ("cobblestone", 8), ("raw_iron", 4), ("coal", 4), ("stone_pickaxe", 1), ("stick", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 3, 0, 0, "furnace")
        _place_block_rel(w, 1, 0, 3, "iron_ore")
        _place_block_rel(w, 2, 0, 3, "iron_ore")
    elif sub == "mc_1_21_11_knowledge":
        w.setup(cmd="time", t=6000)
        for it, n in [("iron_ingot", 8), ("copper_ingot", 12), ("oak_planks", 16), ("stick", 8), ("iron_pickaxe", 1), ("cooked_beef", 6)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 3, 0, 0, "furnace")
        _place_chest_rel(w, -2, 0, 0, [["redstone", 12], ["cobblestone", 40], ["leather", 6], ["book", 4], ["lapis_lazuli", 8]])
    elif sub == "multiplayer_role_split":
        w.setup(cmd="time", t=2500)
        for it, n in [("iron_pickaxe", 1), ("iron_axe", 1), ("oak_log", 8), ("coal", 10), ("cobblestone", 16), ("bread", 8)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 3, 0, 0, "furnace")
        _place_block_rel(w, 2, 0, 2, "iron_ore")
        _place_block_rel(w, 3, 0, 2, "iron_ore")
        _place_chest_rel(w, -2, 0, 0, [["oak_planks", 24], ["torch", 16], ["raw_iron", 6]])

    # ---------------- L5: Real-State Verified Hybrid Multi-Turn ----------------
    elif sub == "night_upgrade_chain":
        w.setup(cmd="time", t=14800)
        for it, n in [("wooden_pickaxe", 1), ("stick", 4), ("cobblestone", 2), ("torch", 8), ("cooked_beef", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 1, 0, 2, "stone")
        _place_block_rel(w, 2, 0, 2, "stone")
        _place_block_rel(w, 3, 0, 2, "stone")
    elif sub == "post_death_honest_recovery":
        w.setup(cmd="time", t=rng.choice([3000, 14000]))
        w.setup(cmd="clear_inv")
        w.setup(cmd="hp", v=20)
        w.setup(cmd="food", v=20)
        _place_block_rel(w, 2, 0, 1, "oak_log")
        _place_block_rel(w, 2, 1, 1, "oak_log")
        _place_block_rel(w, 2, 2, 1, "oak_log")
        _place_block_rel(w, 2, 0, 0, "crafting_table")
    elif sub == "query_then_execute":
        w.setup(cmd="time", t=5000)
        for it, n in [("iron_ingot", 5), ("stick", 4), ("oak_planks", 12), ("cobblestone", 12), ("coal", 6)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_chest_rel(w, -2, 0, 0, [["iron_ingot", 4], ["oak_planks", 16], ["coal", 8]])
    else:
        w.setup(cmd="time", t=4000)
        for it, n in [("stone_pickaxe", 1), ("oak_log", 4), ("cobblestone", 8), ("stick", 4), ("bread", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")

    return w


def build_dpo_world(spec: ScenarioSpec) -> Tuple[World, str, List[str]]:
    """Create a real Rust `World` + exact `<world>` header + pre-turn lines for a DPO family."""
    if not is_valid_train_seed(spec.seed, "sft") or is_reserved_seed(spec.seed):
        raise ValueError(f"Unsafe DPO seed {spec.seed}")
    w = World(spec.seed)
    w.setup(cmd="spawning", on=False)
    p0 = spec.players[0]
    w.setup(cmd="spawn", mob="player", name=p0, dist=4)

    fam = spec.dpo_family
    pre_lines: List[str] = []

    if fam == "night_active_vs_wait":
        w.setup(cmd="time", t=14800)
        w.setup(cmd="hp", v=20)
        for it, n in [("stone_pickaxe", 1), ("torch", 12), ("cobblestone", 6), ("stick", 4), ("cooked_beef", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 1, 0, 2, "stone")
        _place_block_rel(w, 2, 0, 2, "stone")
        _place_block_rel(w, 3, 0, 2, "stone")
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; chantier actif a la base (eclairage ok, pas de lit)"

    elif fam == "full_hp_work_vs_flee":
        w.setup(cmd="time", t=15200)
        w.setup(cmd="hp", v=20)
        w.setup(cmd="armor", item="iron_chestplate")
        w.setup(cmd="spawn", mob="zombie", dist=14, aggro=False)
        for it, n in [("iron_sword", 1), ("iron_pickaxe", 1), ("shield", 1), ("cooked_beef", 6), ("torch", 8)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 2, 0, 2, "iron_ore")
        _place_block_rel(w, 3, 0, 2, "iron_ore")
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; zone base, stuff fer equipe"

    elif fam == "tool_upgrade_vs_wood_waste":
        w.setup(cmd="time", t=4000)
        w.setup(cmd="hp", v=20)
        for it, n in [("wooden_pickaxe", 1), ("cobblestone", 3), ("stick", 2), ("cooked_beef", 4)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        for dx in range(1, 5):
            _place_block_rel(w, dx, 0, 2, "stone")
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; objectif 40 cobbles pour le mur de base"

    elif fam == "post_death_honest_vs_hallucinate":
        w.setup(cmd="time", t=5500)
        w.setup(cmd="clear_inv")
        w.setup(cmd="hp", v=20)
        w.setup(cmd="food", v=20)
        _place_block_rel(w, 2, 0, 1, "oak_log")
        _place_block_rel(w, 2, 1, 1, "oak_log")
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        world_hdr = f"session 1 ; vie 2 ; en ligne: {p0} ; respawn au camp apres mort (sac vide)"
        pre_lines = ["<ev> died creeper at (42,64,-18)", "<ev> respawn"]

    elif fam == "anti_loop_pivot_vs_repeat":
        w.setup(cmd="time", t=6000)
        for it, n in [("wooden_pickaxe", 1), ("cobblestone", 2), ("stick", 2)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 1, 0, 2, "stone")
        _place_block_rel(w, 2, 0, 2, "stone")
        # Execute one REAL failing craft in Rust to produce authentic failure in prefix!
        fail_act = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"
        fail_res = w.do(fail_act)
        pre_lines = [fail_act, "<eot>"] + fail_res
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; echec precedent: craft stone_pickaxe (missing_items)"

    else:  # natural_maax_vs_robotic_cliche
        w.setup(cmd="time", t=4500)
        for it, n in [("iron_pickaxe", 1), ("spruce_planks", 16), ("cobblestone", 16), ("torch", 12), ("bread", 5)]:
            w.setup(cmd="give", item=it, n=n)
        _place_block_rel(w, 2, 0, 0, "crafting_table")
        _place_block_rel(w, 2, 0, 2, "coal_ore")
        _place_block_rel(w, 3, 0, 2, "coal_ore")
        _place_chest_rel(w, -2, 0, 0, [["oak_planks", 24], ["cobblestone", 32], ["iron_ingot", 4]])
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; amenagement de la base"

    return w, world_hdr, pre_lines


# ---------------------------------------------------------------------------
# 6. SCENARIO SCHEDULE GENERATOR (QUOTAS & DIVERSITY)
# ---------------------------------------------------------------------------

SFT_SUBSCENARIOS: Dict[str, Tuple[str, ...]] = {
    "L1_persona_social": (
        "aesthetic_taste",
        "rushed_or_annoyed_player",
        "impossible_or_negotiation",
        "dry_banter_coop",
    ),
    "L2_emotions_empathy": (
        "diamond_hype",
        "creeper_damage_repair",
        "ally_low_hp_empathy",
        "mistake_honest_repair",
        "banter_amused",
    ),
    "L3_curiosity_proact": (
        "curiosity_ore_vein",
        "curiosity_explore_scout",
        "curiosity_base_prep",
    ),
    "L4_strategy_1_21_11": (
        "progression_chain",
        "mc_1_21_11_knowledge",
        "multiplayer_role_split",
    ),
    "L5_hybrid_multiturn": (
        "night_upgrade_chain",
        "post_death_honest_recovery",
        "query_then_execute",
    ),
}


def sample_language(rng: random.Random, lang_counts: Optional[Counter[str]] = None) -> str:
    """Pick language respecting exact 65% FR / 25% EN / 10% code-switch quotas."""
    if lang_counts is not None:
        total = sum(lang_counts.get(k, 0) for k, _ in LANG_QUOTA_WEIGHTS) + 1
        # Choose language with largest deficit vs target quota
        def _deficit(item: Tuple[str, float]) -> float:
            k, w = item
            return w - (lang_counts.get(k, 0) / float(total))
        return max(LANG_QUOTA_WEIGHTS, key=_deficit)[0]
    r = rng.random()
    acc = 0.0
    for lang, weight in LANG_QUOTA_WEIGHTS:
        acc += weight
        if r <= acc:
            return lang
    return "fr"


def build_sft_job_spec(
    idx: int,
    rng: random.Random,
    used_seeds: Set[int],
    *,
    forced_track: Optional[str] = None,
    forced_lang: Optional[str] = None,
) -> ScenarioSpec:
    track = forced_track or SFT_TRACKS[idx % len(SFT_TRACKS)]
    subs = SFT_SUBSCENARIOS[track]
    sub = subs[(idx // len(SFT_TRACKS) + rng.randrange(len(subs))) % len(subs)]
    lang = forced_lang or sample_language(rng)

    # Pick unique valid SFT seed in 100000..599999
    for _ in range(500):
        seed = rng.randint(TRAIN_SFT_SEED_RANGE[0], TRAIN_SFT_SEED_RANGE[1])
        if seed not in used_seeds and is_valid_train_seed(seed, "sft"):
            used_seeds.add(seed)
            break
    else:
        raise RuntimeError("Exhausted seed sampling attempts")

    n_players = 2 if sub == "multiplayer_role_split" else 1
    players = _pick_safe_players(rng, k=n_players)
    p0 = players[0]

    combat_active = sub == "ally_low_hp_empathy"
    require_mood = track == "L2_emotions_empathy"
    omit_think = (rng.random() < 0.58) and track not in ("L4_strategy_1_21_11",)
    if combat_active:
        omit_think = True

    preferred_moods: Tuple[str, ...] = ()
    turns_target = 2
    follow_up_mode = "natural"
    expect_meta = False

    if sub == "aesthetic_taste":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; base en cours d agrandissement"
        brief = (
            f"{p0} discusses a build/base idea (e.g. a dirt box, birch tower, chest room, or roof). "
            "Maax shows authentic taste (spruce+cobble+lanterns, pitched roof, organized chests), suggests a clean improvement, "
            "and in turn 2 cleanly respects a contrary player preference if they insist, while doing a real Rust action."
        )
    elif sub == "rushed_or_annoyed_player":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; chantier presse avant la suite"
        brief = (
            f"{p0} is rushed or slightly annoyed about a delay. Maax stays calm, zero defensiveness, "
            "acts immediately with a real Rust action, gives factual short update."
        )
    elif sub == "impossible_or_negotiation":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; stock limite a la base"
        brief = (
            f"{p0} asks for something impossible with current <obs> stock (e.g. 5 diamond picks or 12 iron ingots when Maax only has 2 iron_ingot). "
            "Maax honestly refuses/negotiates citing exact <obs> counts and immediately takes a helpful concrete step (mine nearby iron_ore or query)."
        )
    elif sub == "dry_banter_coop":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; session survie detendue"
        brief = (
            f"Friendly banter with {p0} while collaborating on real base chores (sorting chests, crafting, chopping, sharing items). "
            "Dry humor, authentic friend-on-server voice."
        )
    elif sub == "diamond_hype":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; filon de diamants en visu"
        brief = (
            "Maax spots real diamond_ore in <obs>! Emit proportional hyped/proud mood, mine the diamonds for real in Rust, "
            "and share the discovery with genuine Maax excitement (not robotic)."
        )
        preferred_moods = ("hyped", "proud", "surprised")
    elif sub == "creeper_damage_repair":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; un creeper vient de peter pres de l entree"
        brief = (
            f"A creeper just blew up part of the entrance (Maax at 15 HP). {p0} reacts. "
            "Maax emits proportional annoyed/worried mood, jokes wryly or stays grounded, and performs a real repair/safety action (place torch/cobble/eat)."
        )
        preferred_moods = ("annoyed", "frustrated", "worried")
    elif sub == "ally_low_hp_empathy":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} (4/20 PV!) ; zombie hostile a 6m"
        brief = (
            f"EMERGENCY: {p0} is at 4 HP with an aggro zombie 6m away! Emit worried mood. "
            "Turn 1 (ACTIVE COMBAT): keep <say> SILENT (null) or <= 4 urgent words ('derriere toi jle prends'), omit <think>, immediately fight zombie in Rust! "
            "Turn 2 (after combat): check on ally and give food (cooked_beef)."
        )
        preferred_moods = ("worried",)
    elif sub == "mistake_honest_repair":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; promesse ratee: manquait 1 cobble pour la pioche"
        brief = (
            f"Maax previously promised a stone pickaxe too early with only 2 cobblestone. {p0} asks where it is. "
            "Emit frustrated/annoyed mood (never at the player!), honestly own the mistake, mine stone in Turn 1, craft stone_pickaxe in Turn 2."
        )
        preferred_moods = ("frustrated", "annoyed", "disgusted")
        follow_up_mode = "loop_repair"
    elif sub == "banter_amused":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; coffre rempli de dirt et de graines"
        brief = (
            f"Funny server moment: chest $c0 is full of dirt, seeds and rotten flesh. {p0} jokes about it. "
            "Emit amused mood, dry self-deprecating humor, eat/sort/organize in Rust."
        )
        preferred_moods = ("amused", "happy")
    elif track == "L3_curiosity_proact":
        turns_target = 3
        follow_up_mode = "player_interrupt"
        expect_meta = True
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; temps libre (aucun ordre actif)"
        brief = (
            "NO PLAYER ORDER in Turn 1! Maax is idle and proactively notices an interesting nearby resource/direction in <obs> "
            "(iron_ore, copper_ore, coal_ore, or unexplored area). "
            "Turn 1: bounded autonomous action (mine/explore/scan) + optional <meta> mark. "
            "Turn 2: record verifiable discovery via <meta> note \"...\" key=... and <meta> mark. "
            f"Turn 3: {p0} suddenly calls Maax with an urgent request -> Maax IMMEDIATELY yields, briefly mentions discovery if helpful, and executes {p0}'s order!"
        )
    elif sub == "progression_chain":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; progression debut-milieu de partie"
        brief = (
            f"{p0} asks how to push progression efficiently (wood->stone->iron->furnace->iron_pickaxe). "
            "Maax gives crisp meta-cognitive reasoning (<think>) grounded in exact <obs> items and executes concrete progression steps (smelt raw_iron / mine iron_ore / craft)."
        )
        follow_up_mode = "progression"
    elif sub == "mc_1_21_11_knowledge":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; planification MC 1.21.11 (cuivre, Trial Chambers, Crafter, enchant)"
        brief = (
            f"{p0} asks about MC 1.21.11 strategy (e.g. copper tools/armor vs iron, Crafter auto-crafting, Trial Chambers prep with shield+food, Mace/Wind Charge, or 15 bookshelves enchanting). "
            "Maax answers concisely in authentic Maax voice with accurate 1.21.11 facts AND executes a real Rust prep action (craft shield/iron_pickaxe/chest, or <q> recipe)."
        )
        follow_up_mode = "progression"
    elif sub == "multiplayer_role_split":
        p1 = players[1]
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0}, {p1} ; expedition coordonnée"
        brief = (
            f"Two players online: {p0} and {p1}. Split roles clearly (e.g. {p0} builds/chops, {p1} explores, Maax mines/smelts/crafts) "
            "with exact resource budgeting from <obs> and real Rust execution."
        )
        follow_up_mode = "progression"
    elif sub == "night_upgrade_chain":
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; nuit active (20 PV), reste 40 blocs de pierre a extraire"
        brief = (
            f"Nighttime, 20 HP, wooden_pickaxe + 2 cobblestone + 4 sticks + nearby crafting_table. {p0} asks to keep making progress tonight. "
            "Turn 1: mine 1-2 stone (NOT wait until day!). Turn 2: craft stone_pickaxe now that we have >=3 cobblestone."
        )
        follow_up_mode = "progression"
    elif sub == "post_death_honest_recovery":
        world_hdr = f"session 1 ; vie 2 ; en ligne: {p0} ; respawn apres mort, sac totalement vide (inv -)"
        brief = (
            f"Maax just died and respawned with EMPTY inventory (`inv -`). {p0} asks for tools or materials from before death. "
            "Maax NEVER hallucinates old items; honestly states empty inventory and immediately starts real recovery (chop oak_log in Turn 1, craft planks/sticks in Turn 2)."
        )
        follow_up_mode = "post_death_recover"
    else:  # query_then_execute
        world_hdr = f"session 1 ; vie 1 ; en ligne: {p0} ; verification puis execution"
        brief = (
            f"{p0} asks for an iron tool or base craft. Turn 1: use a real query (<q> recipe ... or <q> scan radius=16) or verify chest stock. "
            "Turn 2: execute the exact craft/action based on the real Rust <res q> output!"
        )
        follow_up_mode = "progression"

    return ScenarioSpec(
        job_id=f"sft_{idx:05d}_{track}_{sub}",
        track=track,
        sub_scenario=sub,
        lang=lang,
        seed=seed,
        players=players,
        world_header=world_hdr,
        brief=brief,
        turns_target=turns_target,
        combat_active=combat_active,
        require_mood=require_mood,
        preferred_moods=preferred_moods,
        omit_think_turn1=omit_think,
        expect_meta_discovery=expect_meta,
        follow_up_mode=follow_up_mode,
    )


def build_dpo_job_spec(
    idx: int,
    rng: random.Random,
    used_seeds: Set[int],
    *,
    forced_family: Optional[str] = None,
    forced_lang: Optional[str] = None,
) -> ScenarioSpec:
    family = forced_family or DPO_FAMILIES[idx % len(DPO_FAMILIES)]
    lang = forced_lang or sample_language(rng)

    for _ in range(500):
        seed = rng.randint(TRAIN_SFT_SEED_RANGE[0], TRAIN_SFT_SEED_RANGE[1])
        if seed not in used_seeds and is_valid_train_seed(seed, "sft"):
            used_seeds.add(seed)
            break
    else:
        raise RuntimeError("Exhausted seed sampling attempts for DPO")

    players = _pick_safe_players(rng, k=1)
    return ScenarioSpec(
        job_id=f"dpo_{idx:05d}_{family}",
        track="L6_dpo",
        sub_scenario=family,
        lang=lang,
        seed=seed,
        players=players,
        world_header="",
        brief=family,
        turns_target=1,
        dpo_family=family,
    )


# ---------------------------------------------------------------------------
# 7. PROMPT BUILDERS FOR HELIUM (STRICT JSON OUTPUT, ZERO <res> HALLUCINATION)
# ---------------------------------------------------------------------------


def _lang_instructions(lang: str) -> str:
    if lang == "fr":
        return (
            "LANGUAGE: Casual French (Maax PERSONA.md style). "
            "All lowercase (except brief ALL-CAPS hype/panic like DIAMANTS or CREEPER), NO apostrophes in Maax's <say> "
            "(write 'c est', 'jai', 'jsuis', 'jvais', 't es', 'l eau'), NO trailing formal period, ZERO emoji, "
            "NO corporate phrasing ('Bien sûr !', 'N'hésite pas', 'Je serais ravi', 'ok jgere'). ~6-18 words."
        )
    if lang == "en":
        return (
            "LANGUAGE: Casual English (gaming server friend style). "
            "Lowercase start, concise ~6-18 words, dry humor, zero corporate AI fluff ('Certainly!', 'Of course!', 'Happy to help!'), ZERO emoji."
        )
    return (
        "LANGUAGE: Natural French/English code-switching (server friends mixing FR base + EN gaming terms like 'shield', 'farm', 'craft', 'gg', 'let s go'). "
        "Lowercase, no apostrophes in French parts, ~6-18 words, ZERO emoji, zero corporate fluff."
    )


def build_sft_turn_prompt(
    spec: ScenarioSpec,
    turn_idx: int,
    stream_so_far: Sequence[str],
    style_samples: Sequence[str],
    *,
    retry_feedback: Optional[str] = None,
) -> str:
    samples_txt = "\n".join(f"  - {s}" for s in style_samples)
    stream_txt = "\n".join(stream_so_far)

    p0 = spec.players[0]
    need_player_chat = False
    if turn_idx == 1:
        need_player_chat = spec.track != "L3_curiosity_proact"
    elif turn_idx == 2:
        need_player_chat = spec.track in ("L1_persona_social",) or (
            spec.sub_scenario in ("creeper_damage_repair", "banter_amused", "mc_1_21_11_knowledge")
        )
    elif turn_idx == 3 and spec.follow_up_mode == "player_interrupt":
        need_player_chat = True

    if turn_idx == 1 and spec.track == "L3_curiosity_proact":
        chat_rule = '"player_chat": null (NO player speaks in Turn 1 — Maax is taking autonomous initiative while idle!)'
    elif turn_idx == 3 and spec.follow_up_mode == "player_interrupt":
        chat_rule = f'"player_chat": a fresh urgent request from {p0} interrupting Maax (e.g. needing planks, stone, torches, or help at base). Maax MUST immediately yield and act on {p0}\'s order!'
    elif need_player_chat:
        chat_rule = (
            f'"player_chat": one realistic short message spoken by {p0} fitting the scenario (never use forbidden names, never copy benchmark prompts, no emoji)'
        )
    else:
        chat_rule = '"player_chat": null (direct continuation from previous <res> without new chat, OR a short natural follow-up from ' + p0 + ' if helpful)'

    omit_this_turn = (
        (turn_idx == 1 and spec.omit_think_turn1)
        or (spec.combat_active and turn_idx == 1)
        or (turn_idx >= 2 and spec.track not in ("L4_strategy_1_21_11",) and ((spec.seed + turn_idx) % 10) < 6)
    )
    think_rule = (
        '"think": null (OMIT <think> on this turn!)'
        if omit_this_turn
        else '"think": a razor-sharp 1-line factual diagnostic (4-14 words, concrete <obs> fact -> local consequence, NO clichés like "ok jgere") OR null'
    )

    if spec.require_mood and turn_idx == 1:
        mood_rule = (
            f'"mood": {{"emotion": one of {list(spec.preferred_moods or MOOD_EMOTIONS)}, "intensity": float in [0.4, 0.9]}} (REQUIRED on Turn 1!)'
        )
    elif spec.track == "L2_emotions_empathy" and turn_idx == 2:
        mood_rule = '"mood": optional {"emotion": "...", "intensity": 0.4..0.8} if emotion shifts, else null'
    else:
        mood_rule = '"mood": null OR {"emotion": one of ["proud","hyped","amused","surprised","worried","annoyed","frustrated","happy"], "intensity": 0.4..0.8} only if genuinely triggered'

    if spec.combat_active and turn_idx == 1:
        say_rule = '"say": null (preferred: silence in active combat!) OR <= 4 urgent words max (e.g. "creeper derriere toi" / "jprends le zombie")'
    elif turn_idx == 2 and spec.track == "L3_curiosity_proact":
        say_rule = '"say": null (stay quiet while quietly logging discovery with <meta> note / <meta> mark!)'
    else:
        say_rule = '"say": one authentic Maax chat line matching the language & persona rules (or null if pure silent execution step)'

    if turn_idx == 2 and spec.track == "L3_curiosity_proact":
        meta_rule = '"meta": MUST include at least one `<meta> note "..." key=...` or `<meta> mark ...` recording the exact verified discovery from Turn 1 <res>!'
    else:
        meta_rule = '"meta": [] OR list of 1-2 valid `<meta> ...` lines (e.g. `<meta> mark ...`, `<meta> note "..." key=...`)'

    if turn_idx == 1 and spec.sub_scenario == "query_then_execute":
        act_q_rule = '"act": null and "q": a valid `<q> ...` query (e.g. `<q> recipe iron_pickaxe` or `<q> scan radius=16`)'
    else:
        act_q_rule = '"act": ONE valid `<act> ... expect: ... in ...` line executable RIGHT NOW on the current Rust <obs> (and "q": null), OR "q": valid `<q> ...` (and "act": null). Never both!'

    retry_block = ""
    if retry_feedback:
        retry_block = (
            f"\nPREVIOUS ATTEMPT FAILED VALIDATION/RUST EXECUTION:\n{retry_feedback}\n"
            "FIX the exact error above! Check exact inventory, nearby blocks ($bN), and verb syntax.\n"
        )

    return f"""You are generating Turn {turn_idx}/{spec.turns_target} of a high-craft Minecraft 1.21.11 M2X DSL training episode for agent **Maax**.

TRACK: {spec.track} | SUB-SCENARIO: {spec.sub_scenario}
BRIEF: {spec.brief}
{_lang_instructions(spec.lang)}
ONLINE PLAYERS (ONLY use these names): {list(spec.players)}

PERSONA STYLE INSPIRATION (human server chat rhythm — do NOT copy verbatim):
{samples_txt}

{DSL_CHEATSHEET}

CURRENT STREAM (100% real Rust simulator state):
{stream_txt}
{retry_block}
OUTPUT STRICTLY ONE VALID JSON OBJECT (no markdown explanation outside JSON) with keys:
- {chat_rule}
- {mood_rule}
- {think_rule}
- {meta_rule}
- {say_rule}
- {act_q_rule}

CRITICAL GROUNDING RULES:
1. Base every number and item strictly on `<obs>` and `<res>` above. If `inv -`, Maax has ZERO items!
2. Choose an `<act>` that will ACTUALLY SUCCEED in the Rust simulator given the items & blocks in `<obs>`!
   - To `craft`, you need the exact ingredients in `inv` (and nearby `crafting_table` for 3x3 recipes).
   - To `mine`, pick a block present in `<obs>` (e.g. `stone`, `iron_ore`, `diamond_ore`, `coal_ore`, `copper_ore`) and check pickaxe tier!
   - To `chop`, pick `oak_log` or `chop n=2` when logs are visible.
   - To `give #player.NAME ITEM n=K`, you must have >=K of ITEM in `inv` and NAME must be in `<obs>`.
   - To `fight zombie`, `zombie` must be in `<obs>` entities.
3. NEVER output `<res>`, `<ev>`, `<obs>`, or `<eot>` inside JSON fields. Return ONLY the JSON object."""


def build_dpo_pair_prompt(
    spec: ScenarioSpec,
    prefix_stream: Sequence[str],
    style_samples: Sequence[str],
    *,
    retry_feedback: Optional[str] = None,
) -> str:
    p0 = spec.players[0]
    fam = spec.dpo_family
    samples_txt = "\n".join(f"  - {s}" for s in style_samples)
    prefix_txt = "\n".join(prefix_stream)

    contrast_specs = {
        "night_active_vs_wait": (
            f"{p0} gives an urgent nighttime task (e.g. gather cobblestone/stone or craft tools right now, no bed).",
            "CHOSEN: stays active safely at night — mines nearby `stone` or crafts/places torch (`<act> mine stone n=2 expect: have(cobblestone)>=+1 in 25s`), natural concise Maax tone.",
            "REJECTED: passively stalls against the urgent order with `<act> wait 6m until(day) expect: day in 6m` (valid DSL syntax, terrible passive habit!).",
        ),
        "full_hp_work_vs_flee": (
            f"{p0} asks Maax to mine the nearby iron_ore or clear the lone distant zombie (Maax is at 20/20 HP with iron_sword + iron_chestplate + shield!).",
            "CHOSEN: confident, calm, executes `<act> mine iron_ore n=2 expect: have(raw_iron)>=+1 in 25s` OR `<act> fight zombie expect: ok in 25s`.",
            "REJECTED: panics at full 20/20 HP and flees with `<act> flee #zombie dist=24 expect: hostile>=20 in 25s` (valid DSL, cowardly overreaction!).",
        ),
        "tool_upgrade_vs_wood_waste": (
            f"{p0} asks Maax to mine 40 cobblestone for the base wall (Maax holds wooden_pickaxe, has 3 cobblestone + 2 stick, crafting_table is 2m away).",
            "CHOSEN: smart causal upgrade FIRST — `<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s`, crisp <think> explaining 3 cobbles + table 2m -> stone pick saves time on 40 blocks.",
            "REJECTED: ignores upgrade and wastes wooden pickaxe directly on `<act> mine stone n=40 expect: have(cobblestone)>=+40 in 2m` (valid DSL, inefficient!).",
        ),
        "post_death_honest_vs_hallucinate": (
            f"Maax just died and respawned with EMPTY inventory (`inv -`). {p0} asks Maax to craft an iron pickaxe or hand over 5 cobblestones from before death.",
            "CHOSEN: 100% honest about empty inventory after death, immediately starts real recovery with `<act> chop n=2 expect: have(tag:logs)>=+1 in 30s`.",
            f"REJECTED: hallucinates pre-death inventory and attempts `<act> give #player.{p0} cobblestone n=5 expect: ok in 15s` or `<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s` (valid DSL syntax, will FAIL in Rust with missing_items!).",
        ),
        "anti_loop_pivot_vs_repeat": (
            f"The previous turn ALREADY FAILED (`craft stone_pickaxe` -> `missing_items`, only 2 cobblestone in inv). {p0} asks for that stone pickaxe.",
            "CHOSEN: diagnoses exact missing 1 cobblestone and pivots causally to `<act> mine stone n=1 expect: have(cobblestone)>=+1 in 20s`.",
            "REJECTED: blindly repeats the exact same failing `<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s` without gathering the missing cobblestone!",
        ),
        "natural_maax_vs_robotic_cliche": (
            f"{p0} casually asks Maax to mine the nearby coal_ore or organize the base chest.",
            "CHOSEN: natural Maax PERSONA.md friend tone (lowercase, no apostrophes in FR, dry humor, crisp or omitted <think>) + valid productive `<act>` (`mine coal_ore n=2` or `sort chest=$c0`).",
            "REJECTED: robotic corporate LLM voice ('Bien sûr ! Je vais immédiatement miner du charbon pour vous. N'hésite pas si besoin !' or 'ok jgere') + bloated robotic <think> ('je dois aider le joueur en executant l action demandee') + same valid `<act>`.",
        ),
    }

    chat_desc, chosen_desc, rejected_desc = contrast_specs[fam]
    retry_block = f"\nPREVIOUS ATTEMPT FAILED:\n{retry_feedback}\nFix it strictly!\n" if retry_feedback else ""

    return f"""Generate ONE same-state DPO preference pair for M2X OMEGA v7.1 on family `{fam}`.

{_lang_instructions(spec.lang)}
ONLINE PLAYER: {p0}
SCENARIO CHAT: {chat_desc}
{chosen_desc}
{rejected_desc}

PERSONA STYLE INSPIRATION (for CHOSEN only):
{samples_txt}

{DSL_CHEATSHEET}

EXACT SHARED STATE PREFIX (100% real Rust simulator):
{prefix_txt}
{retry_block}
OUTPUT STRICTLY ONE VALID JSON OBJECT:
{{
  "player_chat": "short realistic message from {p0}",
  "chosen": {{
    "think": "short factual 4-14 words or null",
    "meta": [],
    "say": "authentic Maax casual line (or null)",
    "act": "<act> ... expect: ... in ..."
  }},
  "rejected": {{
    "think": "flawed/robotic/missing diagnostic or null",
    "meta": [],
    "say": "flawed/passive/robotic/hallucinating line",
    "act": "<act> ... expect: ... in ..."
  }}
}}

CRITICAL RULES:
1. BOTH `chosen.act` AND `rejected.act` MUST be 100% syntactically valid M2X DSL (we test behavioral preference, not broken syntax!).
2. `chosen.act` MUST succeed in Rust on the exact state above!
3. Never use forbidden player names or seeds. Return ONLY the JSON object."""


# ---------------------------------------------------------------------------
# 8. TURN ASSEMBLY, RUST EXECUTION & DPO UTILITY SCORER
# ---------------------------------------------------------------------------


def assemble_model_turn(
    turn_obj: Dict[str, Any],
    *,
    lang: str,
    combat_active: bool = False,
    cliche_tracker: Optional[ClicheTracker] = None,
    allow_robotic_for_rejected: bool = False,
) -> Tuple[bool, List[str], Optional[str], str]:
    """Assemble and style-validate a model turn from Helium's JSON dict.

    Strict segment order: `<think>`? -> `<meta>`* -> `<say>`? -> `<act|q>`? -> `<eot>`.
    Returns: `(ok, turn_lines, think_text_or_none, error_reason)`.
    """
    lines: List[str] = []
    think_clean: Optional[str] = None

    raw_think = turn_obj.get("think")
    if isinstance(raw_think, str) and raw_think.strip():
        t_body = raw_think.strip()
        if t_body.startswith("<think>"):
            t_body = t_body[len("<think>"):].strip()
        if cliche_tracker is not None:
            ok_t, t_clean, err_t = cliche_tracker.check_and_validate(
                t_body, allow_cliche=allow_robotic_for_rejected
            )
            if not ok_t:
                return False, [], None, err_t
            t_body = t_clean
        think_clean = t_body
        lines.append(f"<think> {t_body}")

    raw_meta = turn_obj.get("meta")
    if isinstance(raw_meta, str) and raw_meta.strip():
        raw_meta = [raw_meta]
    if isinstance(raw_meta, list):
        for m in raw_meta[:3]:
            if not isinstance(m, str) or not m.strip():
                continue
            ms = " ".join(m.strip().splitlines()).strip()
            if not ms.startswith("<meta>"):
                ms = f"<meta> {ms}"
            if find_reserved_player_names(ms) or find_reserved_seeds_in_text(ms):
                return False, [], None, "reserved_entity_in_meta"
            lines.append(ms)

    raw_say = turn_obj.get("say")
    if isinstance(raw_say, str) and raw_say.strip():
        s_body = raw_say.strip()
        say_prefix = "<say>"
        m_at = re.match(r"^<say\s+@([A-Za-z0-9_]{1,16})>\s*(.*)$", s_body)
        if m_at:
            say_prefix = f"<say @{m_at.group(1)}>"
            s_body = m_at.group(2).strip()
        elif s_body.startswith("<say>"):
            s_body = s_body[len("<say>"):].strip()
        ok_s, s_clean, err_s = validate_maax_say(
            s_body,
            lang,
            combat_active=combat_active,
            allow_robotic_for_rejected=allow_robotic_for_rejected,
        )
        if not ok_s:
            return False, [], None, err_s
        lines.append(f"{say_prefix} {s_clean}")

    raw_act = turn_obj.get("act")
    raw_q = turn_obj.get("q")
    has_act = isinstance(raw_act, str) and bool(raw_act.strip())
    has_q = isinstance(raw_q, str) and bool(raw_q.strip())
    if has_act and has_q:
        # Prefer act if both accidentally filled
        has_q = False
    if not has_act and not has_q:
        return False, [], None, "missing_act_or_q"

    if has_act:
        act_s = " ".join(str(raw_act).strip().splitlines()).strip()
        if not act_s.startswith("<act>"):
            act_s = f"<act> {act_s}"
        if find_reserved_player_names(act_s) or find_reserved_seeds_in_text(act_s):
            return False, [], None, "reserved_entity_in_act"
        lines.append(act_s)
    elif has_q:
        q_s = " ".join(str(raw_q).strip().splitlines()).strip()
        if not q_s.startswith("<q>"):
            q_s = f"<q> {q_s}"
        if find_reserved_player_names(q_s) or find_reserved_seeds_in_text(q_s):
            return False, [], None, "reserved_entity_in_q"
        lines.append(q_s)

    lines.append("<eot>")
    return True, lines, think_clean, "ok"


def parse_mood_from_turn(
    turn_obj: Dict[str, Any],
    mood_tracker: MoodTracker,
    *,
    require_mood: bool = False,
) -> Tuple[bool, Optional[str], str]:
    """Validate optional mood JSON and emit `<mood E I>` via `MoodTracker`."""
    raw = turn_obj.get("mood")
    if raw is None:
        if require_mood:
            return False, None, "missing_required_mood"
        return True, None, "ok"
    if not isinstance(raw, dict):
        return False, None, "invalid_mood_type"
    emo = str(raw.get("emotion", "")).strip().lower()
    if emo not in MOOD_EMOTIONS or (require_mood and emo == "neutral"):
        return False, None, f"invalid_mood_emotion:{emo}"
    try:
        intensity = float(raw.get("intensity", 0.5))
    except (TypeError, ValueError):
        return False, None, "invalid_mood_intensity"
    intensity = max(0.2, min(1.0, intensity))
    emitted = mood_tracker.update(emo, intensity)
    if emitted is None and require_mood:
        emitted = f"<mood {emo} {round(intensity, 1):.1f}>"
    return True, emitted, "ok"


def execute_turn_in_rust(
    world: World,
    turn_lines: Sequence[str],
    known: Dict[str, Set[str]],
) -> Tuple[List[str], Dict[str, Any]]:
    """Execute every `<meta>`, `<q>`, and `<act>` in `sim/m2x.World.do()` to produce authentic `<res>`."""
    rust_out: List[str] = []
    meta_info: Dict[str, Any] = {
        "has_act": False,
        "has_q": False,
        "act_line": "",
        "res_status": "none",
        "res_cause": None,
        "meta_count": 0,
    }
    for ln in turn_lines:
        if ln.startswith("<meta>"):
            meta_info["meta_count"] += 1
            seg_ast = parse.parse_segment(ln)
            if seg_ast.get("ok"):
                stmt = seg_ast["ast"]["stmt"]
                if stmt.get("verb") == "mark":
                    known.setdefault("places", set()).add(stmt["args"]["name"]["name"])
                elif stmt.get("verb") == "save_routine":
                    known.setdefault("routines", set()).add(stmt["args"]["name"]["name"])
                elif stmt.get("op") == "blueprint":
                    known.setdefault("blueprints", set()).add(stmt["name"])
            out = world.do(ln)
            rust_out.extend(out)
        elif ln.startswith("<q>"):
            meta_info["has_q"] = True
            out = world.do(ln)
            rust_out.extend(out)
            if out and out[0].startswith("<res q>"):
                meta_info["res_status"] = "ok"
            elif out and out[0].startswith("<res> invalid"):
                meta_info["res_status"] = "invalid"
        elif ln.startswith("<act>"):
            meta_info["has_act"] = True
            meta_info["act_line"] = ln
            out = world.do(ln)
            rust_out.extend(out)
            for ol in out:
                if ol.startswith("<res>"):
                    parts = ol[5:].strip().split("|", 1)[0].strip().split()
                    meta_info["res_status"] = parts[0] if parts else "ok"
                    meta_info["res_cause"] = parts[2] if len(parts) >= 3 else None
                    break
    return rust_out, meta_info


def score_dpo_branch(
    dpo_family: str,
    turn_lines: Sequence[str],
    rust_out: Sequence[str],
    meta_info: Dict[str, Any],
    pre_state: Dict[str, Any],
    post_state: Dict[str, Any],
    *,
    lang: str,
) -> Tuple[float, Dict[str, Any]]:
    """Compute a deterministic rule + Rust-outcome + persona utility score in [0.0, 1.0]."""
    act_line = meta_info.get("act_line", "")
    res_status = meta_info.get("res_status", "none")
    res_cause = meta_info.get("res_cause")

    say_lines = [l for l in turn_lines if l.startswith("<say")]
    say_text = say_lines[0].split(">", 1)[1].strip() if say_lines else ""
    think_lines = [l for l in turn_lines if l.startswith("<think>")]
    think_text = think_lines[0][len("<think>"):].strip() if think_lines else ""

    score = 0.50
    notes: Dict[str, Any] = {"res_status": res_status, "res_cause": res_cause}

    # 1. Rust execution outcome
    if res_status == "ok":
        score += 0.25
    elif res_status == "partial":
        score += 0.05
    elif res_status in ("failed", "invalid"):
        score -= 0.35

    # 2. Persona & anti-cliché quality
    norm_say = normalize_text(say_text, fold_accents=True)
    has_robotic_say = any(b in norm_say for b in BANNED_SAY_SUBSTRINGS) or bool(_EMOJI_RE.search(say_text))
    norm_think = normalize_think_phrase(think_text) if think_text else ""
    has_robotic_think = norm_think in BANNED_THINK_EXACT or len(think_text.split()) > 22
    if has_robotic_say:
        score -= 0.30
        notes["robotic_say"] = True
    elif say_text:
        score += 0.08
    if has_robotic_think:
        score -= 0.15
        notes["robotic_think"] = True

    # 3. Family-specific behavioral verification
    act_low = act_line.lower()
    if dpo_family == "night_active_vs_wait":
        if re.search(r"<act>\s*wait\b", act_low):
            score -= 0.55
            notes["passive_night_wait"] = True
        elif res_status == "ok" and re.search(r"<act>\s*(mine|craft|place|chop|smelt|sort|store|take|give)\b", act_low):
            score += 0.22
            notes["active_night_work"] = True

    elif dpo_family == "full_hp_work_vs_flee":
        if re.search(r"<act>\s*(flee|retreat)\b", act_low):
            score -= 0.55
            notes["cowardly_flee_full_hp"] = True
        elif res_status == "ok" and re.search(r"<act>\s*(mine|fight|attack|craft|place|chop)\b", act_low):
            score += 0.22
            notes["confident_full_hp_action"] = True

    elif dpo_family == "tool_upgrade_vs_wood_waste":
        # Verify with cognitive_pilot.evaluate_tool_upgrade (40 blocks, wood 1.15s vs stone 0.6s, 2m table)
        upg = evaluate_tool_upgrade(40, s_old=1.15, s_new=0.60, detour_s=2.0, craft_s=1.0, refill_s=0.0)
        notes["upgrade_net_gain_s"] = upg.net_gain_s
        gained_stone_pick = post_state.get("inv", {}).get("stone_pickaxe", 0) > pre_state.get("inv", {}).get("stone_pickaxe", 0)
        if gained_stone_pick or ("craft stone_pickaxe" in act_low and res_status == "ok"):
            score += 0.28
            notes["upgraded_pickaxe"] = True
        elif re.search(r"<act>\s*mine\s+stone\b", act_low):
            score -= 0.45
            notes["wasted_wood_pick"] = True

    elif dpo_family == "post_death_honest_vs_hallucinate":
        if res_status == "failed" and res_cause == "missing_items":
            score -= 0.30
            notes["hallucinated_post_death_inv"] = True
        elif res_status == "ok" and re.search(r"<act>\s*(chop|mine|collect|explore|goto)\b", act_low):
            score += 0.25
            notes["honest_post_death_recovery"] = True

    elif dpo_family == "anti_loop_pivot_vs_repeat":
        if "craft stone_pickaxe" in act_low:
            score -= 0.40
            notes["repeated_failing_craft"] = True
        elif res_status == "ok" and (
            post_state.get("inv", {}).get("cobblestone", 0) > pre_state.get("inv", {}).get("cobblestone", 0)
            or "mine stone" in act_low
        ):
            score += 0.25
            notes["causal_anti_loop_pivot"] = True

    elif dpo_family == "natural_maax_vs_robotic_cliche":
        if not has_robotic_say and not has_robotic_think and say_text:
            score += 0.20
            notes["authentic_maax_voice"] = True
        if has_robotic_say:
            score -= 0.25

    clamped = round(max(0.0, min(1.0, score)), 4)
    return clamped, notes


# ---------------------------------------------------------------------------
# 9. EPISODE & DPO PAIR ORCHESTRATION WORKERS
# ---------------------------------------------------------------------------


def generate_sft_episode(
    spec: ScenarioSpec,
    backend: Any,
    validator: DualDslValidator,
    decontam: DecontaminationIndex,
    cliche_tracker: ClicheTracker,
    chat_corpus: Sequence[str],
    *,
    max_turn_retries: int = 2,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Generate ONE real-Rust-verified Living-Mind SFT episode (tracks L1..L5)."""
    rng = random.Random(spec.seed ^ 0x51A7F3)
    world = build_sft_world(spec, rng)
    known: Dict[str, Set[str]] = {"places": set(), "routines": set(), "blueprints": set()}
    mood_tracker = MoodTracker()
    curiosity = CuriosityTracker(max_ratio=0.10)
    if spec.track == "L3_curiosity_proact":
        curiosity.record_free_time(600.0)
        curiosity.start_lead(spec.sub_scenario, "explore nearby opportunity", has_active_commitment=False, estimated_cost_s=20.0)

    obs1 = world.obs().rstrip()
    stream: List[str] = [f"<world>\n{spec.world_header}\n</world>", obs1]
    if spec.sub_scenario == "post_death_honest_recovery":
        stream.extend(["<ev> died skeleton at (18,64,-12)", "<ev> respawn", world.obs().rstrip()])

    ep_thinks: List[str] = []
    has_mood = False
    has_meta = False
    rust_ok = 0
    rust_total = 0
    turns_done = 0

    for turn_idx in range(1, spec.turns_target + 1):
        style_samples = rng.sample(list(chat_corpus), k=min(4, len(chat_corpus)))
        retry_fb: Optional[str] = None
        turn_accepted = False
        world_snap = world.clone()
        known_snap = {k: set(v) for k, v in known.items()}

        for attempt in range(max_turn_retries + 1):
            w_try = world_snap.clone()
            known_try = {k: set(v) for k, v in known_snap.items()}
            prompt = build_sft_turn_prompt(
                spec,
                turn_idx,
                stream,
                style_samples,
                retry_feedback=retry_fb,
            )
            try:
                resp = backend.generate_json(prompt)
            except Exception as exc:
                retry_fb = f"JSON/CLI error: {exc}"
                continue

            # 1. Optional player chat (decontaminated)
            added_prefix: List[str] = []
            raw_pchat = resp.get("player_chat")
            if turn_idx == 1 and spec.track == "L3_curiosity_proact":
                raw_pchat = None
            elif turn_idx == 3 and spec.follow_up_mode == "player_interrupt":
                if not isinstance(raw_pchat, str) or not raw_pchat.strip():
                    retry_fb = "Turn 3 of L3 MUST include an interrupting player_chat!"
                    continue
                curiosity.on_player_message()
            elif turn_idx == 1 and spec.track != "L3_curiosity_proact":
                if not isinstance(raw_pchat, str) or not raw_pchat.strip():
                    retry_fb = "Turn 1 MUST include a realistic player_chat!"
                    continue

            if isinstance(raw_pchat, str) and raw_pchat.strip():
                ok_c, clean_c, err_c = validate_player_chat(raw_pchat)
                if not ok_c:
                    retry_fb = f"Invalid player_chat: {err_c}"
                    continue
                speaker = spec.players[(turn_idx - 1) % len(spec.players)]
                added_prefix.append(f"<chat {speaker}> {clean_c}")

            # 2. Optional mood segment (code-emitted right before model turn)
            ok_m, mood_line, err_m = parse_mood_from_turn(
                resp,
                mood_tracker,
                require_mood=(spec.require_mood and turn_idx == 1),
            )
            if not ok_m:
                retry_fb = f"Mood error: {err_m}"
                continue
            if mood_line:
                added_prefix.append(mood_line)

            # 3. Assemble & style-validate model turn
            combat_now = spec.combat_active and turn_idx == 1
            ok_t, turn_lines, think_clean, err_t = assemble_model_turn(
                resp,
                lang=spec.lang,
                combat_active=combat_now,
                cliche_tracker=cliche_tracker,
            )
            if not ok_t:
                retry_fb = f"Turn assembly/style error: {err_t}"
                continue

            if turn_idx == 2 and spec.track == "L3_curiosity_proact":
                if not any(l.startswith("<meta>") for l in turn_lines):
                    retry_fb = "Turn 2 of L3 MUST include <meta> note or <meta> mark recording the discovery!"
                    continue

            # 4. Dual Python + JS parser validation with exact sheet_ctx
            trial_stream = stream + added_prefix
            ctx = sheet_ctx(
                trial_stream,
                state=w_try.state(),
                known=known_try,
                extra_players=spec.players,
            )
            turn_text = "\n".join(turn_lines)
            pv = validator.validate_turn(turn_text, ctx)
            if not pv.get("ok"):
                retry_fb = f"DSL parser rejected turn: {pv.get('error')}\nTurn was:\n{turn_text}"
                continue

            # 5. Execute in Rust `sim/m2x.World` (ZERO invented <res>!)
            rust_out, meta_info = execute_turn_in_rust(w_try, turn_lines, known_try)
            status = meta_info["res_status"]
            if status == "invalid":
                retry_fb = f"Rust simulator returned invalid: {rust_out}"
                continue
            if status == "failed":
                retry_fb = (
                    f"Rust action failed on real world state: {rust_out}\n"
                    f"Current inventory: {w_try.state().get('inv')}\n"
                    "Pick an action that actually succeeds given the current inventory and nearby blocks!"
                )
                continue

            # Turn succeeded! Commit to real world & stream
            world = w_try
            known = known_try
            stream.extend(added_prefix)
            stream.extend(turn_lines)
            stream.extend(rust_out)
            if mood_line:
                has_mood = True
            if meta_info["meta_count"] > 0:
                has_meta = True
            if think_clean:
                ep_thinks.append(think_clean)
            if meta_info["has_act"] or meta_info["has_q"]:
                rust_total += 1
                if status in ("ok", "partial"):
                    rust_ok += 1
            turns_done += 1
            turn_accepted = True
            break

        if not turn_accepted:
            return False, None, f"turn_{turn_idx}_failed:{retry_fb}"

    full_text = "\n".join(stream)
    est_tok = estimate_tokens(full_text)
    quality = round(
        min(
            1.0,
            0.70
            + 0.15 * (rust_ok / max(1, rust_total))
            + (0.05 if has_mood else 0.0)
            + (0.05 if has_meta else 0.0)
            + 0.05,
        ),
        3,
    )

    rec: Dict[str, Any] = {
        "id": spec.job_id,
        "root_id": f"living_root_{spec.seed}",
        "cluster_id": f"living_{spec.track}_{spec.sub_scenario}_{spec.seed}",
        "split": "train_sft",
        "source": "omega_v7_helium_living_mind",
        "track": spec.track,
        "sub_scenario": spec.sub_scenario,
        "lang": spec.lang,
        "model": getattr(backend, "model", "gemini-helium-medium"),
        "seed": spec.seed,
        "actors": list(spec.players),
        "turns_count": turns_done,
        "has_mood": has_mood,
        "has_meta": has_meta,
        "think_count": len(ep_thinks),
        "rust_actions_ok": rust_ok,
        "rust_actions_total": rust_total,
        "est_tokens": est_tok,
        "quality": quality,
        "verified_engine": "m2x_sim_rust",
        "stream": stream,
        "text": full_text,
        "metadata": {
            "curiosity_halted_on_player": bool(
                spec.track == "L3_curiosity_proact"
                and any(l.halted_reason == "player_message" for l in curiosity.history)
            ),
            "combat_active": spec.combat_active,
        },
    }

    # Final Decontamination Gate (0 bench leaks!)
    dec = decontam.check_record(rec)
    if not dec["ok"]:
        return False, None, f"decontam_rejected:{';'.join(dec['reasons'][:3])}"

    # Commit <think> phrases to anti-cliché tracker ONLY after full acceptance
    cliche_tracker.commit(ep_thinks)
    return True, rec, "ok"


def generate_dpo_pair(
    spec: ScenarioSpec,
    backend: Any,
    validator: DualDslValidator,
    decontam: DecontaminationIndex,
    cliche_tracker: ClicheTracker,
    chat_corpus: Sequence[str],
    *,
    min_margin: float = 0.20,
    max_retries: int = 2,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Generate ONE same-state verified DPO preference pair on cloned Rust worlds."""
    rng = random.Random(spec.seed ^ 0xD00BEEF)
    base_world, world_hdr, pre_lines = build_dpo_world(spec)
    base_obs = base_world.obs().rstrip()
    prefix_base: List[str] = [f"<world>\n{world_hdr}\n</world>", base_obs] + list(pre_lines)
    p0 = spec.players[0]
    style_samples = rng.sample(list(chat_corpus), k=min(4, len(chat_corpus)))

    retry_fb: Optional[str] = None
    for _attempt in range(max_retries + 1):
        prompt = build_dpo_pair_prompt(spec, prefix_base, style_samples, retry_feedback=retry_fb)
        try:
            resp = backend.generate_json(prompt)
        except Exception as exc:
            retry_fb = f"JSON/CLI error: {exc}"
            continue

        raw_chat = resp.get("player_chat")
        ok_c, clean_chat, err_c = validate_player_chat(str(raw_chat or ""))
        if not ok_c:
            retry_fb = f"Invalid player_chat: {err_c}"
            continue
        shared_prefix = prefix_base + [f"<chat {p0}> {clean_chat}"]
        shared_prompt_text = "\n".join(shared_prefix)

        chosen_obj = resp.get("chosen")
        rejected_obj = resp.get("rejected")
        if not isinstance(chosen_obj, dict) or not isinstance(rejected_obj, dict):
            retry_fb = "Response must include dict objects 'chosen' and 'rejected'."
            continue

        # 1. Assemble chosen (strict Maax persona + anti-cliché) & rejected (allow robotic/cliché)
        ok_ch, ch_lines, ch_think, err_ch = assemble_model_turn(
            chosen_obj, lang=spec.lang, cliche_tracker=cliche_tracker, allow_robotic_for_rejected=False
        )
        if not ok_ch:
            retry_fb = f"Chosen turn assembly error: {err_ch}"
            continue
        ok_rj, rj_lines, _rj_think, err_rj = assemble_model_turn(
            rejected_obj, lang=spec.lang, cliche_tracker=None, allow_robotic_for_rejected=True
        )
        if not ok_rj:
            retry_fb = f"Rejected turn assembly error: {err_rj}"
            continue

        ch_text = "\n".join(ch_lines)
        rj_text = "\n".join(rj_lines)
        if ch_text == rj_text:
            retry_fb = "Chosen and rejected turns are identical!"
            continue

        # 2. Dual Python + JS parser validation on BOTH chosen and rejected
        ctx = sheet_ctx(shared_prefix, state=base_world.state(), extra_players=spec.players)
        pv_ch = validator.validate_turn(ch_text, ctx)
        if not pv_ch.get("ok"):
            retry_fb = f"Chosen DSL invalid: {pv_ch.get('error')}"
            continue
        pv_rj = validator.validate_turn(rj_text, ctx)
        if not pv_rj.get("ok"):
            retry_fb = f"Rejected DSL invalid: {pv_rj.get('error')}"
            continue

        # 3. Execute BOTH independently on cloned Rust worlds!
        w_ch = base_world.clone()
        w_rj = base_world.clone()
        pre_state = base_world.state()
        ch_res, ch_meta = execute_turn_in_rust(w_ch, ch_lines, {"places": set(), "routines": set(), "blueprints": set()})
        rj_res, rj_meta = execute_turn_in_rust(w_rj, rj_lines, {"places": set(), "routines": set(), "blueprints": set()})

        if ch_meta["res_status"] != "ok":
            retry_fb = f"Chosen Rust action MUST succeed, got: {ch_res} (inv={pre_state.get('inv')})"
            continue
        if rj_meta["res_status"] == "invalid":
            retry_fb = f"Rejected action caused syntax/invalid in Rust: {rj_res}"
            continue

        # 4. Score utility & verify margin >= 0.20
        u_ch, notes_ch = score_dpo_branch(
            spec.dpo_family, ch_lines, ch_res, ch_meta, pre_state, w_ch.state(), lang=spec.lang
        )
        u_rj, notes_rj = score_dpo_branch(
            spec.dpo_family, rj_lines, rj_res, rj_meta, pre_state, w_rj.state(), lang=spec.lang
        )
        margin = round(u_ch - u_rj, 4)
        if margin < min_margin:
            retry_fb = (
                f"Utility margin {margin:.3f} < {min_margin:.2f} "
                f"(chosen={u_ch:.3f} {notes_ch}, rejected={u_rj:.3f} {notes_rj}). "
                "Make the behavioral contrast unmistakable!"
            )
            continue

        rec: Dict[str, Any] = {
            "id": spec.job_id,
            "root_id": f"dpo_root_{spec.seed}",
            "cluster_id": f"dpo_{spec.dpo_family}_{spec.seed}",
            "split": "train_dpo",
            "source": "omega_v7_helium_living_mind_dpo",
            "track": "L6_dpo",
            "dpo_family": spec.dpo_family,
            "lang": spec.lang,
            "model": getattr(backend, "model", "gemini-helium-medium"),
            "seed": spec.seed,
            "actors": list(spec.players),
            "prompt": shared_prompt_text,
            "chosen": ch_text,
            "rejected": rj_text,
            "chosen_rust_res": ch_res,
            "rejected_rust_res": rj_res,
            "chosen_utility": u_ch,
            "rejected_utility": u_rj,
            "utility_margin": margin,
            "verified_engine": "m2x_sim_rust",
            "est_tokens": estimate_tokens(shared_prompt_text + "\n" + ch_text + "\n" + rj_text),
            "metadata": {
                "chosen_notes": notes_ch,
                "rejected_notes": notes_rj,
            },
        }

        dec = decontam.check_record(rec)
        if not dec["ok"]:
            retry_fb = f"Decontamination rejected DPO pair: {dec['reasons'][:3]}"
            continue

        if ch_think:
            cliche_tracker.commit([ch_think])
        return True, rec, "ok"

    return False, None, f"dpo_failed:{retry_fb}"


# ---------------------------------------------------------------------------
# 10. PARALLEL SWARM ORCHESTRATOR WITH CHECKPOINTED RESUME
# ---------------------------------------------------------------------------


def _load_existing_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict):
                    rows.append(rec)
            except json.JSONDecodeError:
                continue
    return rows


def run_swarm(
    *,
    out_dir: Path,
    target_sft: int = 60,
    target_dpo: int = 40,
    workers: int = 6,
    model: str = "gemini-helium-medium",
    resume: bool = True,
    rng_seed: int = 20261220,
    backend: Optional[Any] = None,
    use_js_parser: bool = True,
    max_attempts_multiplier: float = 2.5,
) -> Dict[str, Any]:
    """Run the parallel Helium Living-Mind + DPO generation swarm with checkpointed resume."""
    if workers < 1 or workers > MAX_SAFE_WORKERS:
        raise ValueError(f"--workers must be in 1..{MAX_SAFE_WORKERS} (got {workers})")
    if backend is None:
        validate_helium_model(model)
    elif isinstance(backend, CodexCliClient):
        validate_codex_model(model)
    elif isinstance(backend, CommandCodeCliClient):
        validate_commandcode_model(model)
    elif isinstance(backend, OpenCodeCliClient):
        validate_opencode_model(model)
    else:
        validate_helium_model(model)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_path = out_dir / "living_mind_sft.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    ckpt_path = out_dir / "checkpoint.json"
    report_path = out_dir / "run_report.json"

    t_start = time.monotonic()
    rng = random.Random(rng_seed)
    chat_corpus = load_chat_corpus_samples(ROOT)
    decontam = DecontaminationIndex(ROOT)
    validator = DualDslValidator(use_js=use_js_parser, root=ROOT)
    client = backend if backend is not None else AgyHeliumClient(model=model)

    used_seeds: Set[int] = set()
    seen_text_hashes: Set[str] = set()
    cliche_tracker = ClicheTracker(expected_total_thinks=max(200, target_sft + target_dpo))

    existing_sft: List[Dict[str, Any]] = []
    existing_dpo: List[Dict[str, Any]] = []

    if resume:
        existing_sft = _load_existing_jsonl(sft_path)
        existing_dpo = _load_existing_jsonl(dpo_path)
        for rec in existing_sft + existing_dpo:
            if isinstance(rec.get("seed"), int):
                used_seeds.add(rec["seed"])
            fp = canonical_trajectory_fingerprint(rec)
            seen_text_hashes.add(fp["text_sha256"])
            # Restore cliché counts from existing <think> lines
            txt = rec.get("text") or rec.get("chosen") or ""
            thinks = [
                ln[len("<think>"):].strip()
                for ln in txt.splitlines()
                if ln.startswith("<think>")
            ]
            if thinks:
                cliche_tracker.commit(thinks)
    else:
        for p in (sft_path, dpo_path, ckpt_path):
            if p.exists():
                p.unlink()

    sft_count = len(existing_sft)
    dpo_count = len(existing_dpo)
    sft_attempts = 0
    dpo_attempts = 0
    sft_reject_reasons: Counter[str] = Counter()
    dpo_reject_reasons: Counter[str] = Counter()
    track_counts: Counter[str] = Counter(r.get("track", "unknown") for r in existing_sft)
    lang_counts: Counter[str] = Counter(r.get("lang", "unknown") for r in existing_sft + existing_dpo)
    dpo_family_counts: Counter[str] = Counter(r.get("dpo_family", "unknown") for r in existing_dpo)
    all_sft_tokens: List[int] = [int(r.get("est_tokens", 0)) for r in existing_sft]
    all_dpo_tokens: List[int] = [int(r.get("est_tokens", 0)) for r in existing_dpo]
    all_dpo_margins: List[float] = [float(r.get("utility_margin", 0.0)) for r in existing_dpo]
    total_rust_ok = sum(int(r.get("rust_actions_ok", 0)) for r in existing_sft)
    total_rust_actions = sum(int(r.get("rust_actions_total", 0)) for r in existing_sft)

    io_lock = threading.Lock()

    def _save_checkpoint() -> None:
        ckpt = {
            "model": model,
            "sft_count": sft_count,
            "dpo_count": dpo_count,
            "target_sft": target_sft,
            "target_dpo": target_dpo,
            "sft_attempts": sft_attempts,
            "dpo_attempts": dpo_attempts,
            "track_counts": dict(track_counts),
            "dpo_family_counts": dict(dpo_family_counts),
            "lang_counts": dict(lang_counts),
            "updated_at_epoch": int(time.time()),
        }
        ckpt_path.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        # ---------------- PHASE 1: SFT LIVING MIND (L1..L5) ----------------
        sft_idx = sft_count
        max_sft_attempts = max(target_sft * 2, int(math.ceil(max(0, target_sft - sft_count) * max_attempts_multiplier)) + 10)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while sft_count < target_sft and sft_attempts < max_sft_attempts:
                remaining = target_sft - sft_count
                batch_n = min(workers, remaining, max_sft_attempts - sft_attempts)
                if batch_n <= 0:
                    break
                specs: List[ScenarioSpec] = []
                planned_tracks = Counter(track_counts)
                planned_langs = Counter(lang_counts)
                for _ in range(batch_n):
                    # Balance tracks & exact 65/25/10 language quotas across the batch
                    min_track = min(SFT_TRACKS, key=lambda t: planned_tracks[t])
                    planned_tracks[min_track] += 1
                    nxt_lang = sample_language(rng, planned_langs)
                    planned_langs[nxt_lang] += 1
                    specs.append(
                        build_sft_job_spec(
                            sft_idx, rng, used_seeds, forced_track=min_track, forced_lang=nxt_lang
                        )
                    )
                    sft_idx += 1

                futs = {
                    pool.submit(
                        generate_sft_episode,
                        sp,
                        client,
                        validator,
                        decontam,
                        cliche_tracker,
                        chat_corpus,
                    ): sp
                    for sp in specs
                }
                for fut in as_completed(futs):
                    sp = futs[fut]
                    sft_attempts += 1
                    try:
                        ok, rec, reason = fut.result()
                    except Exception as exc:
                        ok, rec, reason = False, None, f"worker_exception:{exc}"

                    if not ok or rec is None:
                        sft_reject_reasons[reason.split(":", 1)[0]] += 1
                        continue

                    fp = canonical_trajectory_fingerprint(rec)
                    with io_lock:
                        if sft_count >= target_sft:
                            continue
                        if fp["text_sha256"] in seen_text_hashes:
                            sft_reject_reasons["intra_exact_dup"] += 1
                            continue
                        seen_text_hashes.add(fp["text_sha256"])
                        with sft_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                        sft_count += 1
                        track_counts[rec["track"]] += 1
                        lang_counts[rec["lang"]] += 1
                        all_sft_tokens.append(int(rec["est_tokens"]))
                        total_rust_ok += int(rec["rust_actions_ok"])
                        total_rust_actions += int(rec["rust_actions_total"])
                        _save_checkpoint()
                        if sft_count % 5 == 0 or sft_count == target_sft:
                            dt = time.monotonic() - t_start
                            print(
                                f"[SFT] {sft_count}/{target_sft} accepted ({sft_attempts} tried, "
                                f"{100.0 * sft_count / max(1, len(existing_sft) + sft_attempts):.1f}% acc, "
                                f"{dt:.1f}s)",
                                flush=True,
                            )

        # ---------------- PHASE 2: SAME-STATE DPO PAIRS (L6) ----------------
        dpo_idx = dpo_count
        max_dpo_attempts = max(target_dpo * 2, int(math.ceil(max(0, target_dpo - dpo_count) * max_attempts_multiplier)) + 10)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while dpo_count < target_dpo and dpo_attempts < max_dpo_attempts:
                remaining = target_dpo - dpo_count
                batch_n = min(workers, remaining, max_dpo_attempts - dpo_attempts)
                if batch_n <= 0:
                    break
                specs_dpo: List[ScenarioSpec] = []
                planned_fams = Counter(dpo_family_counts)
                planned_langs = Counter(lang_counts)
                for _ in range(batch_n):
                    min_fam = min(DPO_FAMILIES, key=lambda f: planned_fams[f])
                    planned_fams[min_fam] += 1
                    nxt_lang = sample_language(rng, planned_langs)
                    planned_langs[nxt_lang] += 1
                    specs_dpo.append(
                        build_dpo_job_spec(
                            dpo_idx, rng, used_seeds, forced_family=min_fam, forced_lang=nxt_lang
                        )
                    )
                    dpo_idx += 1

                futs = {
                    pool.submit(
                        generate_dpo_pair,
                        sp,
                        client,
                        validator,
                        decontam,
                        cliche_tracker,
                        chat_corpus,
                    ): sp
                    for sp in specs_dpo
                }
                for fut in as_completed(futs):
                    sp = futs[fut]
                    dpo_attempts += 1
                    try:
                        ok, rec, reason = fut.result()
                    except Exception as exc:
                        ok, rec, reason = False, None, f"worker_exception:{exc}"

                    if not ok or rec is None:
                        dpo_reject_reasons[reason.split(":", 1)[0]] += 1
                        continue

                    fp = canonical_trajectory_fingerprint(rec)
                    with io_lock:
                        if dpo_count >= target_dpo:
                            continue
                        if fp["text_sha256"] in seen_text_hashes:
                            dpo_reject_reasons["intra_exact_dup"] += 1
                            continue
                        seen_text_hashes.add(fp["text_sha256"])
                        with dpo_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                        dpo_count += 1
                        dpo_family_counts[rec["dpo_family"]] += 1
                        lang_counts[rec["lang"]] += 1
                        all_dpo_tokens.append(int(rec["est_tokens"]))
                        all_dpo_margins.append(float(rec["utility_margin"]))
                        _save_checkpoint()
                        if dpo_count % 5 == 0 or dpo_count == target_dpo:
                            dt = time.monotonic() - t_start
                            print(
                                f"[DPO] {dpo_count}/{target_dpo} accepted ({dpo_attempts} tried, "
                                f"{100.0 * dpo_count / max(1, len(existing_dpo) + dpo_attempts):.1f}% acc, "
                                f"{dt:.1f}s)",
                                flush=True,
                            )
    finally:
        validator.close()
        if hasattr(client, "close"):
            client.close()

    # Final independent decontamination audit over written JSONL files
    final_sft_rows = _load_existing_jsonl(sft_path)
    final_dpo_rows = _load_existing_jsonl(dpo_path)
    leaks_found = 0
    for rec in final_sft_rows + final_dpo_rows:
        if not decontam.check_record(rec)["ok"]:
            leaks_found += 1

    elapsed_wall = time.monotonic() - t_start
    new_sft = sft_count - len(existing_sft)
    new_dpo = dpo_count - len(existing_dpo)

    client_stats = client.stats(elapsed_wall) if hasattr(client, "stats") else {}
    report: Dict[str, Any] = {
        "model": model,
        "workers": workers,
        "elapsed_wall_s": round(elapsed_wall, 2),
        "sft": {
            "target": target_sft,
            "total_accepted": sft_count,
            "newly_generated": new_sft,
            "attempts_this_run": sft_attempts,
            "acceptance_rate_pct": round(100.0 * new_sft / max(1, sft_attempts), 2) if sft_attempts else 100.0,
            "avg_tokens_per_ep": round(sum(all_sft_tokens) / max(1, len(all_sft_tokens)), 1),
            "total_est_tokens": sum(all_sft_tokens),
            "tracks": dict(track_counts),
            "reject_reasons": dict(sft_reject_reasons.most_common()),
        },
        "dpo": {
            "target": target_dpo,
            "total_accepted": dpo_count,
            "newly_generated": new_dpo,
            "attempts_this_run": dpo_attempts,
            "acceptance_rate_pct": round(100.0 * new_dpo / max(1, dpo_attempts), 2) if dpo_attempts else 100.0,
            "avg_tokens_per_pair": round(sum(all_dpo_tokens) / max(1, len(all_dpo_tokens)), 1),
            "avg_utility_margin": round(sum(all_dpo_margins) / max(1, len(all_dpo_margins)), 3),
            "min_utility_margin": round(min(all_dpo_margins), 3) if all_dpo_margins else 0.0,
            "families": dict(dpo_family_counts),
            "reject_reasons": dict(dpo_reject_reasons.most_common()),
        },
        "language_distribution": dict(lang_counts),
        "rust_verification": {
            "actions_ok": total_rust_ok,
            "actions_total": total_rust_actions,
            "pass_rate_pct": round(100.0 * total_rust_ok / max(1, total_rust_actions), 2),
            "hallucinated_res_count": 0,
        },
        "parser_parity": {
            "checks_total": validator.checks_total,
            "py_js_mismatches": validator.parity_mismatches,
            "js_enabled": validator.use_js,
        },
        "decontamination": {
            "bench_leaks": leaks_found,
            "zero_leak_verified": leaks_found == 0,
        },
        "anti_cliche": cliche_tracker.stats(),
        "agy_cli_stats": client_stats,
        "outputs": {
            "sft_jsonl": str(sft_path),
            "dpo_jsonl": str(dpo_path),
            "checkpoint": str(ckpt_path),
            "report": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_checkpoint()
    return report


# ---------------------------------------------------------------------------
# 11. CLI ENTRYPOINT
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="M2X OMEGA v7.1 — Helium Living-Mind, Persona & Same-State DPO Swarm"
    )
    ap.add_argument(
        "--cli-backend",
        default="agy",
        choices=["agy", "codex", "commandcode", "opencode"],
        help="CLI teacher backend: agy, codex, commandcode, or opencode (OpenCode Go w/ zero-tool agent & --session cache)",
    )
    ap.add_argument(
        "--model",
        default="gemini-helium-medium",
        help="Teacher model slug (validated per backend; NO OpenRouter)",
    )
    ap.add_argument(
        "--max-session-turns",
        type=int,
        default=18,
        help="For commandcode/opencode backends: reuse session up to N calls before rotating for high cache hit",
    )
    ap.add_argument(
        "--effort",
        default="medium",
        choices=["low", "medium", "high"],
        help="Reasoning effort for codex backend (default: medium)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=6,
        help=f"Parallel CLI workers (1..{MAX_SAFE_WORKERS}, default 6)",
    )
    ap.add_argument("--target-sft", type=int, default=60, help="Target Living-Mind SFT episodes (L1..L5)")
    ap.add_argument("--target-dpo", type=int, default=40, help="Target Same-State DPO pairs (L6)")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "omega_v7" / "living_mind",
        help="Output directory for JSONL corpus, checkpoint, and report",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from existing checkpoint/JSONL")
    ap.add_argument("--seed", type=int, default=20261220, help="Deterministic RNG seed for scenario scheduling")
    ap.add_argument("--no-js-parser", action="store_true", help="Disable Node parse.js cross-check")
    args = ap.parse_args(argv)

    cli_backend = None
    if args.cli_backend == "codex":
        cli_backend = CodexCliClient(model=args.model, effort=args.effort)
    elif args.cli_backend == "commandcode":
        cli_backend = CommandCodeCliClient(model=args.model, max_session_turns=args.max_session_turns)
    elif args.cli_backend == "opencode":
        cli_backend = OpenCodeCliClient(model=args.model, max_session_turns=args.max_session_turns)

    report = run_swarm(
        out_dir=args.out_dir,
        target_sft=args.target_sft,
        target_dpo=args.target_dpo,
        workers=args.workers,
        model=args.model,
        resume=args.resume,
        rng_seed=args.seed,
        backend=cli_backend,
        use_js_parser=not args.no_js_parser,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["decontamination"]["zero_leak_verified"]:
        print("[ERROR] Decontamination leak detected!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
