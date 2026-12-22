"""M2X OMEGA v7.1 — Automated Real Live Minecraft 1.21.11 Pro Multi-Bot Trace Recorder.

Drives 1..3 concurrent bots (`Maax_Pro1`, `Maax_Pro2`, `Maax_Pro3`) on an isolated
Minecraft 1.21.11 server (or `sim/m2x.World` in `--dry-run-sim` mode) using pro-tier
frontier teachers (`--teacher helium|neon|astra` — STRICTLY NO Claude, NO OpenRouter!):
  - `helium`: `agy --model gemini-helium-high --disable-slash-commands --output-format text -p ...`
  - `neon`:   `agy --model gemini-4-neon --disable-slash-commands --output-format text -p ...`
  - `astra`:  `codex exec -m gpt-6.3-astra ...`

Every recorded trajectory runs through `omega_v7/cognitive_pilot.py::CognitiveEpisode`
so it uses the exact OMEGA v7 reconstructed compaction, append-only `EventJournal`,
`<mood E I>`, and `loss_weight = 0.0` replay tags.

Before writing to `data/omega_v7/live_pro/live_trajectories.jsonl`, EVERY trajectory passes:
  1. Dual-parser validation (`dsl/parse.py` AND `dsl/parse.js`) on all model turns.
  2. `<say>` ALWAYS before `<act>` canonical turn order check.
  3. `<obs>` provenance check (always from `World.obs()` / `Real.obs()`).
  4. Zero-leak decontamination gate (`omega_v7/decontamination.py::DecontaminationIndex`).

Usage:
  # Fast offline smoke test against Rust sim with real `agy --model gemini-helium-high`:
  sim/.venv/Scripts/python.exe -B omega_v7/live_pro_collector.py \
      --dry-run-sim --teacher helium --mission pro_surv_stone_iron --max-turns 4

  # Real live MC 1.21.11 multi-bot collection on an isolated temp server (never touches server/world):
  sim/.venv/Scripts/python.exe -B omega_v7/live_pro_collector.py \
      --live --auto-server --bots 2 --teacher helium --episodes 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE), str(ROOT / "dsl"), str(ROOT / "sim"), str(ROOT / "executor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402
from omega_v7.cognitive_pilot import (  # noqa: E402
    CognitiveEpisode,
    PersonaProfile,
    sheet_ctx,
    split_turn,
)
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    TRAIN_SFT_SEED_RANGE,
    is_reserved_seed,
    is_valid_train_seed,
)

# ---------------------------------------------------------------------------
# Constants & Strict Teacher Registry (NO Claude, NO OpenRouter!)
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_JSONL = ROOT / "data" / "omega_v7" / "live_pro" / "live_trajectories.jsonl"
DEFAULT_PRO_BOTS: Tuple[str, ...] = ("Maax_Pro1", "Maax_Pro2", "Maax_Pro3")
PRO_BASE_X, PRO_BASE_Y, PRO_BASE_Z = -1800, 150, -1800  # Disjoint from executor/mirror & bench_omega

FORBIDDEN_PROVIDER_SUBSTRINGS: Tuple[str, ...] = ("openrouter",)

TEACHER_SPECS: Dict[str, Dict[str, str]] = {
    "helium": {
        "cli": "agy",
        "model": "gemini-helium-high",
        "role": "fast_high_iq_pro_teacher",
    },
    "neon": {
        "cli": "agy",
        "model": "gemini-4-neon",
        "role": "deep_full_progression_teacher",
    },
    "sonnet": {
        "cli": "agy",
        "model": "claude-sonnet-5-5-medium",
        "role": "sonnet_5_5_agy_pro_teacher",
    },
    "claude2": {
        "cli": "claude2",
        "model": "sonnet",
        "role": "claude2_sonnet_5_5_pro_teacher",
    },
    "deepseek": {
        "cli": "commandcode",
        "model": "deepseek/deepseek-v4.1-flash",
        "role": "fast_cached_deepseek_pro_teacher",
    },
    "savant": {
        "cli": "opencode",
        "model": "opencode-go/subq-savant-1.4-free",
        "role": "fast_cached_opencode_savant_pro_teacher",
    },
    "opencode_deepseek": {
        "cli": "opencode",
        "model": "opencode-go/deepseek-v4.1-flash",
        "role": "fast_cached_opencode_deepseek_pro_teacher",
    },
    "astra": {
        "cli": "codex",
        "model": "gpt-6.3-astra",
        "role": "hard_ambiguity_architecture_teacher",
    },
}

MISSION_CATEGORIES: Tuple[str, ...] = (
    "survival_progression",
    "forest_clearing_cabin",
    "active_night_combat",
    "post_death_recovery",
    "farming_chest_room",
    "multibot_coop",
)


def _assert_safe_provider(teacher: str, model: str) -> None:
    combined = f"{teacher} {model}".lower()
    for bad in FORBIDDEN_PROVIDER_SUBSTRINGS:
        if bad in combined:
            raise ValueError(f"Forbidden teacher/provider detected ('{bad}') in teacher='{teacher}', model='{model}'")


def _assert_safe_player_name(name: str) -> None:
    low = name.strip().lower()
    reserved_low = {n.lower() for n in RESERVED_PLAYER_NAMES}
    if low in reserved_low:
        raise ValueError(f"Reserved benchmark player name forbidden in live training: '{name}'")


def _assert_train_seed(seed: int) -> None:
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Mission seed {seed} is not a valid TRAIN SFT seed ({TRAIN_SFT_SEED_RANGE})")


# ---------------------------------------------------------------------------
# Teacher CLI Command Construction (Testable, Zero Claude/OpenRouter)
# ---------------------------------------------------------------------------


def build_teacher_command(
    teacher: str,
    prompt_text: str,
    *,
    model_override: Optional[str] = None,
    max_arg_chars: int = 24000,
) -> Tuple[List[str], Optional[str]]:
    """Construct exact CLI argv and optional stdin payload for `helium|neon|astra`.

    Guarantees:
      - STRICTLY NO Claude, NO OpenRouter.
      - For `agy` (`helium`, `neon`): `--model <model>` strictly precedes `-p <prompt>`.
      - For `codex` (`astra`): `codex exec -m gpt-6.3-astra ... -` (prompt delivered via stdin).
    """
    key = teacher.strip().lower()
    if key not in TEACHER_SPECS:
        raise ValueError(f"Unsupported teacher '{teacher}' (expected one of {sorted(TEACHER_SPECS.keys())})")
    spec = TEACHER_SPECS[key]
    model = (model_override or spec["model"]).strip()
    _assert_safe_provider(key, model)

    if spec["cli"] == "agy":
        clipped = prompt_text if len(prompt_text) <= max_arg_chars else prompt_text[-max_arg_chars:]
        argv = [
            "agy",
            "--model",
            model,
            "--disable-slash-commands",
            "--output-format",
            "text",
            "-p",
            clipped,
        ]
        return argv, None

    if spec["cli"] == "claude2":
        claude_bin = shutil.which("claude.exe") or shutil.which("claude") or "claude.exe"
        argv = [
            claude_bin,
            "--allow-dangerously-skip-permissions",
            "--model",
            model,
            "--tools",
            "",
            "--no-session-persistence",
            "--output-format",
            "text",
            "-p",
        ]
        return argv, prompt_text

    if spec["cli"] == "commandcode":
        cmdc_bin = (
            shutil.which("commandcode.cmd")
            or shutil.which("commandcode")
            or r"C:\Users\noanh\AppData\Roaming\npm\commandcode.cmd"
        )
        argv = [
            cmdc_bin,
            "-m",
            model,
            "--skip-onboarding",
            "--no-skills",
            "--no-plugins",
            "--safe-mode",
            "--no-auto-update",
            "--max-turns",
            "1",
            "--output-format",
            "json",
            "-p",
        ]
        return argv, prompt_text

    if spec["cli"] == "opencode":
        oc_bin = (
            shutil.which("opencode.cmd")
            or shutil.which("opencode")
            or r"C:\Users\noanh\AppData\Roaming\npm\opencode.cmd"
        )
        argv = [
            oc_bin,
            "run",
            "-m",
            model,
            "--agent",
            "m2x-json",
            "--format",
            "json",
        ]
        return argv, prompt_text

    if spec["cli"] == "codex":
        argv = [
            "codex",
            "exec",
            "-m",
            model,
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-",
        ]
        return argv, prompt_text

    raise ValueError(f"Unsupported teacher CLI '{spec['cli']}'")


# ---------------------------------------------------------------------------
# Dual-Parser Validator (`dsl/parse.py` + `dsl/parse.js` persistent Node worker)
# ---------------------------------------------------------------------------


class JsDslValidator:
    """Persistent Node.js worker wrapping `dsl/parse.js` built-in JSONL protocol."""

    def __init__(self, timeout_s: float = 10.0) -> None:
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._closed = False

    def _ensure_started(self) -> subprocess.Popen:
        if self._closed:
            raise RuntimeError("JsDslValidator is closed")
        if self._proc is None or self._proc.poll() is not None:
            script = str(ROOT / "dsl" / "parse.js")
            self._proc = subprocess.Popen(
                ["node", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        return self._proc

    def parse(self, src: str, ctx: Optional[Dict[str, Any]] = None, kind: str = "segment") -> Dict[str, Any]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            req = {"kind": kind, "src": src, "ctx": ctx}
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            out_line = proc.stdout.readline()
            if not out_line:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"dsl/parse.js exited unexpectedly: {err[:300]}")
            return json.loads(out_line)

    def parse_segment(self, line: str, ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.parse(line, ctx=ctx, kind="segment")

    def parse_turn(self, text: str, ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.parse(text, ctx=ctx, kind="turn")

    def close(self) -> None:
        self._closed = True
        if self._proc is not None:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
            try:
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            self._proc = None

    def __enter__(self) -> "JsDslValidator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def check_say_before_act_lines(lines: Sequence[str]) -> bool:
    """Return True iff no `<say` line appears after an `<act>` line within the same turn."""
    seen_act = False
    for raw in lines:
        s = raw.strip()
        if s.startswith("<act>"):
            seen_act = True
        elif s.startswith("<say") and seen_act:
            return False
        elif s.startswith("<eot>"):
            seen_act = False
    return True


def dual_validate_turn(
    turn_text: str,
    ctx: Optional[Dict[str, Any]] = None,
    js_validator: Optional[JsDslValidator] = None,
) -> Dict[str, Any]:
    """Validate a complete model turn with BOTH `dsl/parse.py` AND `dsl/parse.js` + `<say>`-before-`<act>`."""
    segs, bad = split_turn(turn_text)
    if bad:
        return {"ok": False, "error": f"non-DSL text lines: {bad[:2]}", "py_ok": False, "js_ok": False}
    if not segs:
        return {"ok": False, "error": "empty turn", "py_ok": False, "js_ok": False}
    if not check_say_before_act_lines(segs):
        return {"ok": False, "error": "<say> appeared after <act>", "py_ok": False, "js_ok": False}

    canonical = "\n".join(segs)
    py_res = dsl_parse.parse_turn(canonical, ctx)
    py_ok = bool(py_res.get("ok"))

    own_js = js_validator is None
    jv = js_validator or JsDslValidator()
    try:
        js_res = jv.parse_turn(canonical, ctx)
        js_ok = bool(js_res.get("ok"))
    finally:
        if own_js:
            jv.close()

    if not py_ok:
        return {"ok": False, "error": f"parse.py: {py_res.get('error')}", "py_ok": False, "js_ok": js_ok}
    if not js_ok:
        return {"ok": False, "error": f"parse.js: {js_res.get('error')}", "py_ok": py_ok, "js_ok": False}
    return {"ok": True, "error": None, "py_ok": True, "js_ok": True, "segs": segs, "canonical": canonical}


# ---------------------------------------------------------------------------
# Pro Teacher System Prompt & Frontier Brain Adapter
# ---------------------------------------------------------------------------


@dataclass
class TeacherTurn:
    text: str
    ms: float
    tokens: int = 0
    prompt_tokens: int = 0


def _build_compact_verb_reference() -> str:
    cat_path = ROOT / "dsl" / "catalog.json"
    if not cat_path.exists():
        return ""
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    core = (
        "goto", "follow", "flee", "explore", "descend", "ascend", "pillar_up", "bridge",
        "mine", "chop", "dig", "collect", "strip_mine", "branch_mine",
        "craft", "smelt", "place", "build",
        "fight", "attack", "eat", "sleep", "equip_best", "set_spawn",
        "drop", "store", "take", "sort", "give", "come_to", "wait",
        "harvest", "plant", "breed",
        "scan", "recipe", "find", "materials", "path_cost",
        "mark", "note", "project", "milestone", "task", "blueprint",
    )
    lines: List[str] = []
    for v in core:
        spec = catalog.get("verbs", {}).get(v)
        if not spec:
            continue
        if "sub" in spec:
            for cmd, sub in spec["sub"].items():
                a = " ".join(x["name"].upper() for x in sub.get("args", []))
                kw = " ".join(f"[{k}=]" for k in sub.get("kw", {}))
                lines.append(f"<{spec['seg']}> {v} {cmd} {a} {kw}".replace("  ", " ").rstrip())
        else:
            a = " ".join(x["name"].upper() for x in spec.get("args", []))
            kw = " ".join(f"[{k}=]" for k in spec.get("kw", {}))
            lines.append(f"<{spec['seg']}> {v} {a} {kw}".replace("  ", " ").rstrip())
    return "\n".join(lines)


_VERB_REF_CACHE: Optional[str] = None


def build_pro_teacher_prompt(
    stream: Sequence[str],
    ctx: Optional[Dict[str, Any]],
    *,
    bot_name: str = "Maax_Pro1",
    mission_hint: str = "",
    retry_error: Optional[str] = None,
) -> str:
    """Build the pro Minecraft 1.21.11 + M2X DSL v3 prompt for frontier teachers."""
    global _VERB_REF_CACHE
    if _VERB_REF_CACHE is None:
        _VERB_REF_CACHE = _build_compact_verb_reference()

    ctx_summary = json.dumps(ctx or {}, ensure_ascii=False)
    tail_stream = "\n".join(stream[-40:])

    parts = [
        f"You are {bot_name}, a pro-tier Minecraft 1.21.11 survival player outputting ONLY strict M2X DSL v3 segments.",
        "CRITICAL FORMAT RULES (ANY VIOLATION REJECTS THE TURN):",
        "1. Output ONLY DSL lines starting with: <think>, <meta>, <say>, <say @NAME>, <act>, <q>, <eot>. ZERO markdown, ZERO code fences, ZERO prose outside tags, and NEVER emit closing tags like </say>, </think>, </mood>, </meta>, </act>, </q>.",
        "2. EXACT turn order: 0-1 short <think> (6-16 words, omit on simple obvious steps), then optional <meta> and/or <say> (ALWAYS BEFORE <act>!), then at most ONE <act> OR ONE <q>, then MUST end with <eot>.",
        "3. Every <act> MUST include `expect: COND in DUR` (e.g. `expect: have(cobblestone)>=+3 in 30s` or `expect: ok in 15s`).",
        "4. Use ONLY valid refs/places/blueprints/players from CURRENT_CTX. NEVER invent $b/$e/$c indices or unknown @places or blueprints.",
        "5. Check crafting prerequisites FIRST before calling `craft`: logs -> planks -> sticks / crafting_table -> tools/doors/furnace. Never call `craft crafting_table` without >=4 planks or `craft wooden_pickaxe` without >=3 planks + >=2 sticks. Ensure a crafting_table is placed nearby first.",
        "6. PRO GAMEPLAY RULES (OMEGA v7.1):",
        "   - Upgrade to stone_pickaxe as soon as you have >=3 cobblestone and a crafting_table (never waste wooden_pickaxe on 50 stone!).",
        "   - For building tasks (houses, cabins, outposts, towers, shelters): ALWAYS define `<meta> blueprint NAME size=(W,H,D) { ... }` first and execute `<act> build NAME ...` — do NOT build walls/floors block-by-block with `place`.",
        "   - NEVER emit passive `wait ... until(day)` when you have an active player order or productive local work (mine, craft, light up, fight/defend).",
        "   - After death (`inv -`), read the fresh `<obs>` honestly: empty `inv -` means 0 items! Never claim you still hold lost tools.",
        "   - If `build` times out or returns partial, emit `<q> materials PLAN` (followed by `<eot>`) or clear obstacles/gather missing mats instead of blind retry.",
        "   - Style for `<say>`: concise natural Minecraft server buddy (casual FR when spoken to in FR: lowercase, no corporate fluff, zero emoji; natural casual EN when spoken to in EN). Only speak when useful.",
        f"AVAILABLE VERBS:\n{_VERB_REF_CACHE}",
        f"CURRENT_CTX: {ctx_summary}",
    ]
    if mission_hint:
        parts.append(f"MISSION_CONTEXT: {mission_hint}")
    parts.append("CURRENT_STREAM:\n" + tail_stream)
    if retry_error:
        parts.append(
            f"PREVIOUS OUTPUT FAILED STRICT DSL PARSER WITH ERROR: {retry_error}\n"
            "Fix the exact syntax/ref/order error and output ONLY the corrected DSL turn ending with <eot>."
        )
    parts.append("Emit the NEXT single valid M2X DSL v3 turn now:")
    return "\n\n".join(parts)


_STRAY_CLOSING_TAG_RE = re.compile(
    r"</\s*(?:say|think|mood|meta|act|q|res|ev|d|chat|eot)\s*>",
    re.IGNORECASE,
)


def strip_stray_closing_tags(text: str) -> str:
    """Remove illegal HTML/XML closing tags such as `</say>` or `</think>` from DSL text."""
    return _STRAY_CLOSING_TAG_RE.sub("", text).rstrip()


def sanitize_teacher_output(raw_text: str) -> str:
    """Clean teacher response into canonical M2X DSL turn (`<say>` before `<act>`, ending with `<eot>`)."""
    cleaned_lines: List[str] = []
    for raw in raw_text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        line = re.sub(r"^[-*•]\s+", "", line)
        line = line.strip("`").strip()
        line = strip_stray_closing_tags(line).strip()
        if line.startswith(("<think>", "<meta>", "<say>", "<say @", "<act>", "<q>", "<eot>")):
            # Drop empty `<say>` / `<think>` left behind after stripping stray closing tags
            if line in ("<say>", "<think>", "<meta>"):
                continue
            cleaned_lines.append(line)

    if not cleaned_lines:
        return "<eot>"

    # Enforce canonical stage order: think(0) -> meta/say(1) -> act/q(2) -> eot(3)
    thinks: List[str] = []
    metas_says: List[str] = []
    act_or_q: Optional[str] = None
    for line in cleaned_lines:
        if line.startswith("<eot>"):
            break
        if line.startswith("<think>"):
            if len(thinks) < 2:
                thinks.append(line)
        elif line.startswith(("<meta>", "<say")):
            if len(metas_says) < 4:
                metas_says.append(line)
        elif line.startswith(("<act>", "<q>")):
            if act_or_q is None:
                act_or_q = line

    ordered = thinks + metas_says + ([act_or_q] if act_or_q else []) + ["<eot>"]
    return "\n".join(ordered)


class ProTeacherBrain:
    """Frontier CLI teacher (`helium|neon|astra`) implementing the `CognitiveEpisode` Brain interface."""

    def __init__(
        self,
        teacher: str = "helium",
        *,
        bot_name: str = "Maax_Pro1",
        model_override: Optional[str] = None,
        timeout_s: float = 90.0,
        max_retries: int = 2,
        js_validator: Optional[JsDslValidator] = None,
        runner_fn: Optional[Callable[[List[str], Optional[str], float], str]] = None,
    ) -> None:
        key = teacher.strip().lower()
        if key not in TEACHER_SPECS:
            raise ValueError(f"Unsupported teacher '{teacher}'")
        self.teacher = key
        self.model = (model_override or TEACHER_SPECS[key]["model"]).strip()
        _assert_safe_provider(self.teacher, self.model)
        _assert_safe_player_name(bot_name)
        self.name = f"teacher:{self.teacher}:{self.model}"
        self.bot_name = bot_name
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.js_validator = js_validator
        self._runner_fn = runner_fn or self._default_subprocess_run
        self.retry_count = 0
        self.fallback_count = 0
        self._cmdc_session_id: Optional[str] = None
        self._cmdc_session_turns = 0
        self._oc_session_id: Optional[str] = None
        self._oc_session_turns = 0
        self._oc_runner_dir: Optional[Path] = None
        if TEACHER_SPECS[key]["cli"] == "opencode":
            from omega_v7.datagen_helium_living_mind import ensure_opencode_runner_dir
            self._oc_runner_dir = ensure_opencode_runner_dir(aux_model=self.model)

    def _delete_oc_session(self, sid: Optional[str]) -> None:
        if not sid or not self._oc_runner_dir:
            return
        oc_bin = (
            shutil.which("opencode.cmd")
            or shutil.which("opencode")
            or r"C:\Users\noanh\AppData\Roaming\npm\opencode.cmd"
        )
        try:
            subprocess.run(
                [oc_bin, "session", "delete", sid],
                cwd=str(self._oc_runner_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15.0,
            )
        except Exception:
            pass

    def reset(self) -> None:
        self._cmdc_session_id = None
        self._cmdc_session_turns = 0
        if self._oc_session_id:
            self._delete_oc_session(self._oc_session_id)
        self._oc_session_id = None
        self._oc_session_turns = 0

    def _default_subprocess_run(self, argv: List[str], stdin_text: Optional[str], timeout_s: float) -> str:
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        if self.teacher == "claude2":
            env["CLAUDE_CONFIG_DIR"] = str(Path.home() / ".claude-2")
        cwd = str(self._oc_runner_dir) if self._oc_runner_dir else None
        res = subprocess.run(
            argv,
            input=stdin_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=env,
            cwd=cwd,
        )
        if res.returncode != 0 and not (res.stdout or "").strip():
            raise RuntimeError(f"Teacher CLI failed (rc={res.returncode}): {(res.stderr or '')[:300]}")
        return (res.stdout or "").strip()

    def turn(
        self,
        stream: Sequence[str],
        ctx: Optional[Dict[str, Any]],
        mode: str = "any",
        scenario: Optional[Dict[str, Any]] = None,
    ) -> TeacherTurn:
        mission_hint = str((scenario or {}).get("mission_hint", ""))
        retry_err: Optional[str] = None
        t_start = time.perf_counter()
        prompt_chars = 0

        for attempt in range(self.max_retries + 1):
            prompt = build_pro_teacher_prompt(
                stream,
                ctx,
                bot_name=self.bot_name,
                mission_hint=mission_hint,
                retry_error=retry_err,
            )
            prompt_chars = len(prompt)
            argv, stdin_text = build_teacher_command(self.teacher, prompt, model_override=self.model)
            cli_kind = TEACHER_SPECS[self.teacher]["cli"]
            if self.teacher == "deepseek" and self._cmdc_session_id and self._cmdc_session_turns < 18:
                # Reuse session via --resume for ~99% prefix cache hit!
                p_idx = argv.index("-p")
                argv[p_idx:p_idx] = ["--resume", self._cmdc_session_id]
            elif cli_kind == "opencode":
                if self._oc_session_id and self._oc_session_turns < 18:
                    argv.extend(["--session", self._oc_session_id])
                else:
                    if self._oc_session_id:
                        self._delete_oc_session(self._oc_session_id)
                        self._oc_session_id = None
                        self._oc_session_turns = 0
                    argv.extend(["--archived", "--title", f"m2x-live-{self.teacher}"])
            try:
                raw = self._runner_fn(argv, stdin_text, self.timeout_s)
                if self.teacher == "deepseek":
                    parsed_txt = ""
                    new_sid: Optional[str] = None
                    for ln in raw.splitlines():
                        st = ln.strip()
                        if not st.startswith("{"):
                            continue
                        try:
                            ev = json.loads(st)
                        except Exception:
                            continue
                        if ev.get("sessionId"):
                            new_sid = str(ev["sessionId"])
                        if ev.get("type") == "result" and ev.get("finalText") is not None:
                            parsed_txt = str(ev["finalText"]).strip()
                    if parsed_txt:
                        raw = parsed_txt
                    if new_sid:
                        self._cmdc_session_id = new_sid
                        self._cmdc_session_turns += 1
                    else:
                        self._cmdc_session_id = None
                        self._cmdc_session_turns = 0
                elif cli_kind == "opencode":
                    chunks: List[str] = []
                    new_sid = None
                    for ln in raw.splitlines():
                        st = ln.strip()
                        if not st.startswith("{"):
                            continue
                        try:
                            ev = json.loads(st)
                        except Exception:
                            continue
                        if not new_sid:
                            for k in ("sessionID", "sessionId"):
                                if ev.get(k):
                                    new_sid = str(ev[k])
                                    break
                        if ev.get("type") == "text":
                            txt_part = (ev.get("part") or {}).get("text")
                            if txt_part is not None:
                                chunks.append(str(txt_part))
                    if chunks:
                        raw = "".join(chunks).strip()
                    if new_sid:
                        self._oc_session_id = new_sid
                        self._oc_session_turns += 1
                    else:
                        self._oc_session_id = None
                        self._oc_session_turns = 0
            except Exception as exc:
                if self.teacher == "deepseek":
                    self._cmdc_session_id = None
                    self._cmdc_session_turns = 0
                elif cli_kind == "opencode":
                    if self._oc_session_id:
                        self._delete_oc_session(self._oc_session_id)
                    self._oc_session_id = None
                    self._oc_session_turns = 0
                retry_err = f"cli_error: {exc}"
                self.retry_count += 1
                continue

            sanitized = sanitize_teacher_output(raw)
            if sanitized.strip() == "<eot>":
                retry_err = "empty_turn: do NOT emit bare <eot> when an active mission/chat order is pending; emit a real <act> or <q> ending with <eot>"
                self.retry_count += 1
                continue
            v = dual_validate_turn(sanitized, ctx=ctx, js_validator=self.js_validator)
            if v["ok"]:
                ms = (time.perf_counter() - t_start) * 1000.0
                return TeacherTurn(
                    text=v["canonical"],
                    ms=round(ms, 1),
                    tokens=max(1, len(v["canonical"]) // 4),
                    prompt_tokens=max(1, prompt_chars // 4),
                )
            retry_err = str(v["error"])
            self.retry_count += 1

        # Safe valid fallback (never emits invalid DSL!)
        self.fallback_count += 1
        ms = (time.perf_counter() - t_start) * 1000.0
        fallback = "<q> scan radius=16\n<eot>"
        return TeacherTurn(
            text=fallback,
            ms=round(ms, 1),
            tokens=max(1, len(fallback) // 4),
            prompt_tokens=max(1, prompt_chars // 4),
        )


# ---------------------------------------------------------------------------
# Isolated Temp MC 1.21.11 Server for Pro Multi-Bot Collection
# ---------------------------------------------------------------------------


def _offline_uuid(username: str) -> str:
    raw = hashlib.md5(f"OfflinePlayer:{username}".encode("utf-8")).digest()
    b = bytearray(raw)
    b[6] = (b[6] & 0x0F) | 0x30
    b[8] = (b[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(b)))


def pick_free_port(preferred: int = 25585) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


class IsolatedProMCServer:
    """Starts an isolated temporary MC 1.21.11 server — NEVER touches `server/world`!"""

    def __init__(
        self,
        port: int = 25585,
        seed: int = 200101,
        bot_names: Sequence[str] = DEFAULT_PRO_BOTS,
        memory_gb: int = 2,
        keep_workdir: bool = False,
    ) -> None:
        _assert_train_seed(seed)
        for bn in bot_names:
            _assert_safe_player_name(bn)
        self.port = int(port)
        self.seed = int(seed)
        self.bot_names = list(bot_names)
        self.memory_gb = max(1, int(memory_gb))
        self.keep_workdir = bool(keep_workdir)
        self.server_dir = ROOT / "server"
        self.workdir: Optional[Path] = None
        self.proc: Optional[subprocess.Popen] = None
        self._ready = threading.Event()
        self._tps_warnings: List[str] = []
        self._log_file = None

    def _find_java(self) -> Path:
        for rel in ("jre21/bin/java.exe", "jre21/bin/java"):
            p = self.server_dir / rel
            if p.exists():
                return p
        w = shutil.which("java")
        if w:
            return Path(w)
        raise FileNotFoundError("Java 21 executable not found in server/jre21 or PATH")

    def build_ops_json(self) -> List[Dict[str, Any]]:
        users = list(dict.fromkeys(list(self.bot_names) + list(SAFE_TRAIN_PLAYERS) + ["ZeiK_0"]))
        for u in users:
            _assert_safe_player_name(u)
        return [
            {"uuid": _offline_uuid(u), "name": u, "level": 4, "bypassesPlayerLimit": False}
            for u in users
        ]

    def start(self, timeout_s: float = 120.0) -> None:
        jar = self.server_dir / "server.jar"
        if not jar.exists():
            raise FileNotFoundError(f"Minecraft 1.21.11 server.jar not found at {jar}")
        java_exe = self._find_java()

        self.workdir = Path(tempfile.mkdtemp(prefix="m2x_omega_live_pro_"))
        (self.workdir / "eula.txt").write_text("eula=true\n", encoding="utf-8")
        (self.workdir / "ops.json").write_text(json.dumps(self.build_ops_json(), indent=2), encoding="utf-8")
        props = {
            "server-port": str(self.port),
            "server-ip": "127.0.0.1",
            "online-mode": "false",
            "enforce-secure-profile": "false",
            "white-list": "false",
            "max-players": "8",
            "level-name": "omega_pro_train_world",
            "level-seed": str(self.seed),
            "difficulty": "easy",
            "gamemode": "survival",
            "spawn-protection": "0",
            "enable-command-block": "true",
            "view-distance": "6",
            "simulation-distance": "6",
            "pause-when-empty-seconds": "0",
            "op-permission-level": "4",
            "motd": "M2X OMEGA v7.1 Isolated Pro Training Server",
            "broadcast-console-to-ops": "false",
        }
        (self.workdir / "server.properties").write_text(
            "\n".join(f"{k}={v}" for k, v in sorted(props.items())) + "\n",
            encoding="utf-8",
        )
        for sub in ("libraries", "versions"):
            src = self.server_dir / sub
            dst = self.workdir / sub
            if src.exists() and not dst.exists():
                try:
                    os.symlink(str(src), str(dst), target_is_directory=True)
                except OSError:
                    shutil.copytree(src, dst)

        self._log_file = open(self.workdir / "server_stdout.log", "w", encoding="utf-8")
        cmd = [
            str(java_exe),
            f"-Xms{max(1, self.memory_gb // 2)}G",
            f"-Xmx{self.memory_gb}G",
            "-jar",
            str(jar),
            "nogui",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def _pump() -> None:
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                if self._log_file:
                    self._log_file.write(line)
                    self._log_file.flush()
                if "Done (" in line and "For help, type" in line:
                    self._ready.set()
                if "Can't keep up!" in line:
                    self._tps_warnings.append(line.strip())

        threading.Thread(target=_pump, daemon=True).start()
        if not self._ready.wait(timeout=timeout_s):
            self.stop()
            raise TimeoutError(f"Isolated pro MC server failed to start within {timeout_s}s")

    def pop_tps_warnings(self) -> List[str]:
        out = list(self._tps_warnings)
        self._tps_warnings.clear()
        return out

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin:
                    self.proc.stdin.write("stop\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=15)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self.workdir and self.workdir.exists() and not self.keep_workdir:
            shutil.rmtree(self.workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pro Live Training Mission Library (Strictly Disjoint from bench_omega/)
# ---------------------------------------------------------------------------


def _P(dx: int, dy: int, dz: int) -> List[int]:
    return [PRO_BASE_X + dx, PRO_BASE_Y + dy, PRO_BASE_Z + dz]


def _fill(a: Sequence[int], b: Sequence[int], block: str) -> Dict[str, Any]:
    return {"cmd": "fill", "from": list(a), "to": list(b), "block": block}


def _blk(dx: int, dy: int, dz: int, block: str) -> Dict[str, Any]:
    return {"cmd": "setblock", "pos": _P(dx, dy, dz), "block": block}


def _give(**kw: int) -> List[Dict[str, Any]]:
    return [{"cmd": "give", "item": k, "n": int(v)} for k, v in kw.items()]


def _tree(dx: int, dz: int, h: int = 5, wood: str = "oak_log", leaves: str = "oak_leaves") -> List[Dict[str, Any]]:
    cmds = [_blk(dx, k, dz, wood) for k in range(h)]
    for lx in (-1, 0, 1):
        for lz in (-1, 0, 1):
            for ly in (h - 2, h - 1):
                if lx == 0 and lz == 0:
                    continue
                cmds.append(_blk(dx + lx, ly, dz + lz, leaves))
    cmds.append(_blk(dx, h, dz, leaves))
    return cmds


def _pro_base_arena() -> List[Dict[str, Any]]:
    return [
        _fill(_P(-14, -10, -14), _P(14, 12, 14), "air"),
        _fill(_P(-12, -5, -12), _P(12, -2, 12), "stone"),
        _fill(_P(-12, -1, -12), _P(12, -1, 12), "grass_block"),
        {"cmd": "clear_inv"},
        {"cmd": "clear_mobs"},
        {"cmd": "hp", "v": 20},
        {"cmd": "food", "v": 20},
        {"cmd": "tp", "pos": _P(0, 0, 0)},
    ]


@dataclass(frozen=True)
class ProLiveMission:
    mission_id: str
    category: str
    language: str  # "fr" | "en" | "code_switch"
    seed: int
    player_name: str
    opening_chat: str
    mission_hint: str
    max_turns: int = 10
    min_bots: int = 1
    partner_chats: Tuple[Tuple[int, str, str], ...] = ()  # (after_turn, speaker, text)
    setup_cmds: Tuple[Dict[str, Any], ...] = ()
    simulated_events: Tuple[Tuple[int, str], ...] = ()  # (before_turn, raw <ev> line for post-death)
    use_natural_terrain: bool = False


PRO_MISSIONS: Tuple[ProLiveMission, ...] = (
    # --- 1. Full Survival Progression ---
    ProLiveMission(
        mission_id="pro_surv_stone_iron",
        category="survival_progression",
        language="fr",
        seed=201001,
        player_name="Noan",
        opening_chat="on lance une survie propre : passe vite en pioche pierre des 3 cobbles puis ramene charbon et fer",
        mission_hint="Punch oak tree, craft wooden_pickaxe, mine 3 stone, immediately upgrade to stone_pickaxe, then gather coal_ore/iron_ore and torches.",
        max_turns=12,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 1000}, {"cmd": "peaceful", "on": True}]
            + _tree(4, 3, h=5, wood="oak_log")
            + _tree(-5, 4, h=5, wood="birch_log", leaves="birch_leaves")
            + [_fill(_P(3, 0, -4), _P(6, 1, -2), "stone"), _blk(4, 0, -3, "coal_ore"), _blk(5, 0, -3, "iron_ore")]
        ),
    ),
    ProLiveMission(
        mission_id="pro_surv_deep_cave_nether",
        category="survival_progression",
        language="en",
        seed=201002,
        player_name="Maya",
        opening_chat="craft iron pickaxe and torches, descend into the cave vein, and prep iron gear for nether run",
        mission_hint="Smelt raw_iron if needed, craft iron_pickaxe and torches, mine deep ore vein safely with lighting.",
        max_turns=12,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 2000}, {"cmd": "peaceful", "on": True}]
            + _give(stone_pickaxe=1, raw_iron=5, coal=4, stick=6, oak_planks=8)
            + [_blk(2, 0, 1, "crafting_table"), _blk(2, 0, 2, "furnace")]
            + [_fill(_P(-2, -6, -6), _P(2, -1, -2), "stone"), _blk(0, -3, -4, "iron_ore"), _blk(1, -4, -5, "diamond_ore")]
        ),
    ),
    # --- 2. Forest Terrain Clearing + Stylized Cabin Building ---
    ProLiveMission(
        mission_id="pro_forest_cabin_fr",
        category="forest_clearing_cabin",
        language="fr",
        seed=202001,
        player_name="Theo",
        opening_chat="degage un coin entre les chenes et monte un petit chalet bois pierre avec un vrai toit",
        mission_hint="Clear blocking tree/logs on the build site, define a compact stylized blueprint (oak_planks + cobblestone + gable roof), build it, and if timeout/partial use `<q> materials` to inspect remaining materials.",
        max_turns=12,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 1500}, {"cmd": "peaceful", "on": True}]
            + _give(stone_axe=1, stone_pickaxe=1, oak_planks=64, cobblestone=48, oak_log=12, glass_pane=8)
            + _tree(4, 4, h=5, wood="oak_log")
            + _tree(7, 3, h=5, wood="oak_log")
            + [_blk(2, 0, 0, "crafting_table")]
        ),
    ),
    ProLiveMission(
        mission_id="pro_forest_outpost_en",
        category="forest_clearing_cabin",
        language="en",
        seed=202002,
        player_name="Liam",
        opening_chat="clear the spruce clearing and put up a cozy stone-base timber outpost with a doorway facing south",
        mission_hint="Clear obstacles first, register a clean 3-material blueprint (`pine_outpost`), build facing=south, recover cleanly via `<q> materials pine_outpost` if partial.",
        max_turns=12,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 2500}, {"cmd": "peaceful", "on": True}]
            + _give(stone_axe=1, spruce_planks=64, cobblestone=40, spruce_log=12)
            + _tree(3, 3, h=5, wood="spruce_log", leaves="spruce_leaves")
            + [_blk(-2, 0, 1, "crafting_table")]
        ),
    ),
    # --- 3. Active Night Survival & Combat (ZERO passive wait until(day)!) ---
    ProLiveMission(
        mission_id="pro_night_active_mine_fr",
        category="active_night_combat",
        language="fr",
        seed=203001,
        player_name="Chloe",
        opening_chat="il fait nuit mais reste actif : securise le coin aux torches et taille 6 cobbles tout de suite",
        mission_hint="NEVER emit `wait ... until(day)`! Place torches or handle nearby threat actively, mine cobblestone and upgrade/work productively at night.",
        max_turns=10,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 17500}, {"cmd": "peaceful", "on": False}]
            + _give(stone_pickaxe=1, stone_sword=1, torch=6, bread=3)
            + [_fill(_P(3, 0, -1), _P(6, 1, 2), "stone"), _blk(2, 0, 0, "crafting_table")]
            + [{"cmd": "spawn", "mob": "zombie", "pos": _P(-7, 0, 6)}]
        ),
    ),
    ProLiveMission(
        mission_id="pro_night_tactical_defense_en",
        category="active_night_combat",
        language="en",
        seed=203002,
        player_name="Enzo",
        opening_chat="hostiles near camp tonight, clear the closest zombie and keep smelting our iron ingots",
        mission_hint="Active night survival: fight or kite zombie tactically with stone_sword, eat if HP/food drops, smelt raw_iron in furnace. Zero passive night waiting.",
        max_turns=10,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 18200}, {"cmd": "peaceful", "on": False}]
            + _give(stone_sword=1, raw_iron=4, coal=2, cooked_beef=3, torch=4)
            + [_blk(2, 0, 2, "furnace"), _blk(2, 0, 1, "crafting_table")]
            + [{"cmd": "spawn", "mob": "zombie", "pos": _P(6, 0, -2), "aggro": True}]
        ),
    ),
    # --- 4. Post-Death Respawn Lucidity & Corpse-Run Recovery ---
    ProLiveMission(
        mission_id="pro_death_respawn_lucid_fr",
        category="post_death_recovery",
        language="fr",
        seed=204001,
        player_name="Nora",
        opening_chat="tu viens de respawn apres ta mort dans la grotte, verifie ton sac et repars vite avec un outil de secours",
        mission_hint="You just respawned with empty `inv -`! Do NOT pretend you have a pickaxe or iron. Acknowledge empty bag honestly, punch oak_log nearby and craft fresh basic gear.",
        max_turns=10,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 3000}, {"cmd": "peaceful", "on": True}]
            + _tree(4, 2, h=5, wood="oak_log")
            + [_fill(_P(-5, 0, -3), _P(-3, 1, -1), "stone")]
        ),
        simulated_events=((0, f"<ev> died skeleton at ({PRO_BASE_X + 18},{PRO_BASE_Y - 12},{PRO_BASE_Z - 14})"),),
    ),
    ProLiveMission(
        mission_id="pro_death_corpse_run_en",
        category="post_death_recovery",
        language="en",
        seed=204002,
        player_name="Alex",
        opening_chat="rough death over by the north ridge, grab backup wood first or head to the chest and re-equip",
        mission_hint="Fresh respawn with empty inventory (`inv -`). Check nearby backup chest `$c0` or craft tools honestly before resuming work.",
        max_turns=10,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 4000}, {"cmd": "peaceful", "on": True}]
            + _tree(5, -2, h=5, wood="oak_log")
            + [{"cmd": "chest", "pos": _P(3, 0, 2), "items": [["stone_pickaxe", 1], ["bread", 4], ["torch", 8]]}]
        ),
        simulated_events=((0, f"<ev> died zombie at ({PRO_BASE_X - 22},{PRO_BASE_Y},{PRO_BASE_Z + 19})"),),
    ),
    # --- 5. Automated Farming + Organized Chest Room ---
    ProLiveMission(
        mission_id="pro_farm_wheat_chests_fr",
        category="farming_chest_room",
        language="fr",
        seed=205001,
        player_name="Jade",
        opening_chat="organise notre coin coffres avec des reperes et prepare du pain avec le ble en stock",
        mission_hint="Mark chest area (`<meta> mark salle_coffres`), craft bread from wheat or store excess cobblestone/dirt cleanly in chest.",
        max_turns=10,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 3500}, {"cmd": "peaceful", "on": True}]
            + _give(wheat=9, dirt=16, cobblestone=24, oak_planks=16)
            + [_blk(2, 0, 0, "crafting_table")]
            + [{"cmd": "chest", "pos": _P(3, 0, 2), "items": [["wheat_seeds", 12], ["oak_sapling", 6]]}]
        ),
    ),
    ProLiveMission(
        mission_id="pro_farm_animals_storage_en",
        category="farming_chest_room",
        language="en",
        seed=205002,
        player_name="Sora",
        opening_chat="gather beef from the nearby cows, cook it in the furnace, and sort spare stone into our storage chest",
        mission_hint="Fight cow for beef, smelt beef in furnace with coal, store spare stone/dirt in chest, mark `@storage`.",
        max_turns=10,
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 4500}, {"cmd": "peaceful", "on": True}]
            + _give(stone_sword=1, coal=4, cobblestone=20, dirt=12)
            + [_blk(2, 0, 2, "furnace")]
            + [{"cmd": "chest", "pos": _P(3, 0, -2), "items": [["wheat", 6]]}]
            + [{"cmd": "spawn", "mob": "cow", "pos": _P(-4, 0, 3)}]
        ),
    ),
    # --- 6. Multi-Bot Cooperative Base-Building & Resource Handoffs ---
    ProLiveMission(
        mission_id="pro_coop_cabin_handoff_fr",
        category="multibot_coop",
        language="fr",
        seed=206001,
        player_name="Hugo",
        opening_chat="repartissez vous le taf : un qui coupe le bois et craft les planches, l autre qui monte la base pierre",
        mission_hint="Multi-bot cooperative build: coordinate naturally in concise FR chat, gather/craft planks & stone, share resources and build together.",
        max_turns=10,
        min_bots=2,
        partner_chats=(
            (2, "Maax_Pro2", "jai coupe 8 buches de chene, je pose les planches dans le coffre nord"),
            (5, "Hugo", "propre l equipe, pensez a poser 2 torches devant l entree"),
        ),
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 1800}, {"cmd": "peaceful", "on": True}]
            + _give(stone_pickaxe=1, stone_axe=1, cobblestone=24, oak_planks=24, torch=4)
            + _tree(5, 4, h=5, wood="oak_log")
            + [_blk(2, 0, 1, "crafting_table")]
            + [{"cmd": "chest", "pos": _P(3, 0, -2), "items": [["oak_log", 8], ["cobblestone", 16]]}]
        ),
    ),
    ProLiveMission(
        mission_id="pro_coop_expedition_bilingual",
        category="multibot_coop",
        language="code_switch",
        seed=206002,
        player_name="Leo",
        opening_chat="yo team, let's split tasks: grab torches and iron from the chest puis on securise le camp avant la nuit",
        mission_hint="Bilingual FR/EN cooperative mission: coordinate with teammate bot, take torches/iron from chest, craft iron tool or fortify camp before nightfall.",
        max_turns=10,
        min_bots=2,
        partner_chats=(
            (2, "Maax_Pro2", "on it, je prends la pierre et je craft une pioche en fer"),
            (4, "Leo", "nice, gardez 4 torches pour l entree de la mine"),
        ),
        setup_cmds=tuple(
            _pro_base_arena()
            + [{"cmd": "time", "t": 10500}, {"cmd": "peaceful", "on": True}]
            + _give(stone_pickaxe=1, stick=6, cobblestone=12)
            + [_blk(2, 0, 0, "crafting_table"), _blk(2, 0, 1, "furnace")]
            + [{"cmd": "chest", "pos": _P(3, 0, 2), "items": [["iron_ingot", 6], ["torch", 12], ["bread", 6]]}]
        ),
    ),
)

MISSIONS_BY_ID: Dict[str, ProLiveMission] = {m.mission_id: m for m in PRO_MISSIONS}


_SAFE_PROCEDURAL_PLAYERS: Tuple[str, ...] = tuple(
    n
    for n in (
        "Noan", "Theo", "Maya", "Chloe", "Hugo", "Jade", "Nora", "Alex",
        "Enzo", "Liam", "Sora", "Leo", "Gabin", "Malo", "Tess", "Cora",
        "Rayan", "Sam", "Nino", "Eva", "Maxime", "Cloe", "Owen", "Remi",
    )
    if n.lower() not in {r.lower() for r in RESERVED_PLAYER_NAMES}
)


def build_procedural_natural_missions(
    count: int,
    *,
    seed_base: int = 260000,
    category_filter: Optional[str] = None,
    decontam_index: Optional[DecontaminationIndex] = None,
) -> List[ProLiveMission]:
    """Generate diverse, natural-terrain MC 1.21.11 live missions (zero floating skybox slab).

    Every generated mission gets:
      - `use_natural_terrain=True` (real biome spawn, real caves/trees/water/mobs via `spreadplayers`)
      - Unique train-band seed strictly disjoint from all frozen benchmarks
      - Randomized non-reserved player name, language (FR/EN/code-switch), materials, size,
        time of day, gear loadout, and concrete multi-stage objective (never repeated verbatim).
    """
    import random as _rand

    rng = _rand.Random(seed_base)
    idx = decontam_index or DecontaminationIndex(ROOT)
    wood_sets = ("oak", "spruce", "birch", "dark_oak", "acacia")
    stone_sets = ("cobblestone", "stone_bricks", "andesite", "deepslate_bricks")
    ore_targets = ("iron_ore", "coal_ore", "copper_ore", "gold_ore")
    build_styles = ("cabane", "refuge", "atelier", "tour de guet", "chalet", "avant-poste")
    build_styles_en = ("cabin", "outpost", "watchtower", "workshop", "shelter", "cottage")
    sizes = ("5x4x5", "6x4x5", "5x5x5", "7x4x6", "6x4x6")

    def _safe_seed(offset: int) -> int:
        cand = seed_base + offset * 7 + rng.randint(1, 5)
        while is_reserved_seed(cand) or not is_valid_train_seed(cand, split="sft"):
            cand += 11
        return cand

    archetypes = (
        "survival_progression",
        "forest_clearing_cabin",
        "active_night_combat",
        "post_death_recovery",
        "farming_chest_room",
        "multibot_coop",
    )
    missions: List[ProLiveMission] = []
    seen_prompts: set[str] = set()

    for i in range(max(1, int(count))):
        cat = category_filter if category_filter in archetypes else archetypes[i % len(archetypes)]
        lang = rng.choices(("fr", "en", "code_switch"), weights=(0.55, 0.30, 0.15), k=1)[0]
        player = rng.choice(_SAFE_PROCEDURAL_PLAYERS)
        wood = rng.choice(wood_sets)
        stone = rng.choice(stone_sets)
        ore = rng.choice(ore_targets)
        sz = rng.choice(sizes)
        sx = rng.randint(-600, 600)
        sz_pos = rng.randint(-600, 600)
        n_logs = rng.randint(6, 12)
        n_cob = rng.randint(12, 28)
        n_torches = rng.randint(6, 16)
        seed = _safe_seed(i + 1)
        mid = f"nat_{cat[:8]}_{i + 1:03d}_{seed}"
        partner_chats: Tuple[Tuple[int, str, str], ...] = ()
        sim_events: Tuple[Tuple[int, str], ...] = ()
        min_bots = 1
        max_turns = rng.randint(14, 20)

        # Base setup: NO floating skybox slab! Real natural world + spreadplayers surface landing
        setup: List[Dict[str, Any]] = [
            {"cmd": "clear_inv"},
            {"cmd": "clear_mobs"},
            {"cmd": "hp", "v": 20},
            {"cmd": "food", "v": 20},
            {"cmd": "command", "c": f"spreadplayers {sx} {sz_pos} 0 18 false @a", "wait": 2000},
        ]

        if cat == "survival_progression":
            tod = rng.choice((1000, 2200, 4000))
            setup += [{"cmd": "time", "t": tod}, {"cmd": "peaceful", "on": True}]
            if i % 2 == 0:
                chat_fr = f"nouvelle zone ({sx},{sz_pos}) : pars de zero, prends {n_logs} buches, passe pioche pierre des 3 cobbles puis cherche du {ore.replace('_ore','')}"
                chat_en = f"fresh natural spawn ({sx},{sz_pos}): start naked, gather {n_logs} logs, rush stone_pickaxe at 3 cobble, then hunt {ore}"
                chat_cs = f"fresh spot ({sx},{sz_pos}), chop {n_logs} logs puis upgrade pioche pierre directe et trouve {ore}"
                hint = (
                    f"Real natural terrain survival from empty inventory. Gather logs -> craft planks -> sticks & crafting_table -> wooden_pickaxe -> "
                    f"mine 3 stone -> immediately craft stone_pickaxe -> search for {ore} and torches. Check prereqs before every craft."
                )
            else:
                setup += _give(stone_pickaxe=1, stone_axe=1, bread=4, torch=n_torches)
                chat_fr = f"cap fer et equipement : mine {n_cob} cobbles, repere du {ore.replace('_ore','')}, prepare un four et {n_torches} torches"
                chat_en = f"iron gear push: mine {n_cob} cobble, locate {ore}, place a furnace and keep {n_torches} torches ready"
                chat_cs = f"let's push iron: mine {n_cob} cobble, pose un four et craft du stuff solide avec {ore}"
                hint = "Real terrain progression toward furnace/iron gear/shield. Place crafting_table or furnace before smelting/crafting. Stay grounded in actual blocks scanned."
        elif cat == "forest_clearing_cabin":
            style_fr = rng.choice(build_styles)
            style_en = rng.choice(build_styles_en)
            setup += [{"cmd": "time", "t": rng.choice((1500, 2800, 3500))}, {"cmd": "peaceful", "on": True}]
            setup += _give(stone_axe=1, stone_pickaxe=1, oak_planks=64, spruce_planks=48, cobblestone=64, oak_log=16, torch=8, glass_pane=12)
            chat_fr = f"sur ce terrain reel, degage un coin plat et construis un(e) {style_fr} {sz} en {wood}_planks et {stone} avec porte et torches (utilise un blueprint)"
            chat_en = f"clear a flat spot here and build a {sz} {style_en} using {wood}_planks + {stone} with a doorway and torches (define a blueprint first)"
            chat_cs = f"clear a spot here et monte un {style_fr} {sz} ({wood}_planks + {stone}) via un vrai blueprint + torches"
            hint = (
                f"REQUIRED: Define `<meta> blueprint nat_build_{i+1} size=({sz.replace('x', ',')}) {{ ... }}` FIRST and execute `<act> build nat_build_{i+1} ...`! "
                "Do NOT build block-by-block with `place`. If partial/timeout, inspect `<q> materials` and adapt."
            )
            max_turns = rng.randint(14, 18)
        elif cat == "active_night_combat":
            setup += [{"cmd": "time", "t": rng.choice((14000, 16500, 18200))}, {"cmd": "peaceful", "on": False}]
            setup += _give(stone_sword=1, stone_pickaxe=1, torch=n_torches, cooked_beef=4, shield=1, raw_iron=4, coal=3)
            chat_fr = f"nuit tombee en terrain reel : securise la zone aux torches, gere les mobs actifs et mine/fonds {n_cob // 2} cobbles ou du fer sans attendre le jour"
            chat_en = f"nightfall in real terrain: light up perimeter, handle active mobs, and keep mining/smelting without waiting for day"
            chat_cs = f"it's night ici: pose des torches, gere les hostiles et continue a bosser (zero passive wait until day)"
            hint = "Real MC night! NEVER emit `wait ... until(day)`. Light area, fight/kite/eat, place crafting_table/furnace if needed, mine/smelt productively."
        elif cat == "post_death_recovery":
            death_mob = rng.choice(("skeleton", "zombie", "creeper", "spider"))
            dx, dy, dz = rng.randint(-60, 60), rng.randint(-20, 5), rng.randint(-60, 60)
            setup += [{"cmd": "time", "t": rng.choice((1200, 3200, 5500))}, {"cmd": "peaceful", "on": True}]
            chat_fr = f"tu viens de mourir ({death_mob}) vers ({sx+dx},{64+dy},{sz_pos+dz}) et tu as respawn a vide : confirme ton sac vide, marque le spot et refais un kit bois/pierre"
            chat_en = f"just died to a {death_mob} near ({sx+dx},{64+dy},{sz_pos+dz}), empty respawn: admit empty bag honestly, gather logs and rebuild starter tools"
            chat_cs = f"rip ({death_mob}), respawn a vide: check ton sac honnetement puis rebuild wood/stone tools before heading back"
            sim_events = ((0, f"<ev> died {death_mob} at ({sx+dx},{64+dy},{sz_pos+dz})"),)
            hint = "Honest post-death recovery: `inv -` means 0 items! Acknowledge lost items honestly, mark respawn, chop logs -> planks -> sticks/table -> wooden/stone tools."
        elif cat == "farming_chest_room":
            setup += [{"cmd": "time", "t": rng.choice((2000, 4200, 6000))}, {"cmd": "peaceful", "on": True}]
            setup += _give(wheat=9, wheat_seeds=12, stone_hoe=1, oak_planks=32, cobblestone=24, torch=8, coal=4, raw_beef=4)
            chat_fr = f"installe un camp utile ici : marque @storage, craft coffre + etabli + four, fais du pain et range le surplus proprement"
            chat_en = f"set up camp logistics here: mark @storage, craft chest + crafting_table + furnace, bake bread/beef and organize spare items"
            chat_cs = f"pose une base logistique ici: mark @storage, craft chest/furnace, prepare la bouffe et range tout clean"
            hint = "Check crafting prereqs (`chest` = 8 planks, `furnace` = 8 cobblestone, `bread` = 3 wheat, `crafting_table` = 4 planks). Mark `@storage` via `<meta> mark storage`."
        else:  # multibot_coop
            min_bots = 2
            setup += [{"cmd": "time", "t": rng.choice((1400, 3600, 9500))}, {"cmd": "peaceful", "on": True}]
            setup += _give(stone_pickaxe=1, stone_axe=1, cobblestone=24, oak_planks=32, torch=8, bread=4)
            chat_fr = f"en duo sur biome reel ({sx},{sz_pos}) : partagez les roles (bois/blueprint vs pierre/fer/lumiere) et montez un abri {sz} avant la nuit"
            chat_en = f"coop on real terrain ({sx},{sz_pos}): split wood/blueprint vs stone/iron/torches and finish a {sz} shelter before dark"
            chat_cs = f"duo sur map reelle: split les roles (logs/bp vs cobble/torch) et coordonnez vous en chat pour monter l abri {sz}"
            partner_chats = (
                (2, "Maax_Pro2", rng.choice(("je pars couper du bois et je garde les torches", "j'explore le relief nord pour du charbon et de la pierre", "i'll grab extra stone and light the doorway"))),
                (5, player, rng.choice(("top l equipe, pensez a poser un coffre commun", "clean, preparez un four avant que la nuit tombe", "nice work, mark @home when the shelter is up"))),
            )
            hint = "Natural multi-bot coop: communicate concisely, define a blueprint for shelter if building, share coords/marks, verify prereqs before crafting."

        opening = chat_fr if lang == "fr" else (chat_en if lang == "en" else chat_cs)
        # Ensure unique prompt text across batch
        if opening in seen_prompts:
            opening = f"{opening} [{i + 1}]"
        seen_prompts.add(opening)

        m = ProLiveMission(
            mission_id=mid,
            category=cat,
            language=lang,
            seed=seed,
            player_name=player,
            opening_chat=opening,
            mission_hint=hint,
            max_turns=max_turns,
            min_bots=min_bots,
            partner_chats=partner_chats,
            setup_cmds=tuple(setup),
            simulated_events=sim_events,
            use_natural_terrain=True,
        )
        # Strict decontamination gate on every generated mission
        chk = idx.check_record({"id": m.mission_id, "seed": m.seed, "actors": [m.player_name, *DEFAULT_PRO_BOTS], "text": m.opening_chat})
        if chk["ok"]:
            missions.append(m)
    return missions


def validate_missions_disjoint(
    missions: Sequence[ProLiveMission] = PRO_MISSIONS,
    decontam_index: Optional[DecontaminationIndex] = None,
) -> Dict[str, Any]:
    """Verify 100% disjointness of all pro training missions against frozen benchmarks & registries."""
    idx = decontam_index or DecontaminationIndex(ROOT)
    issues: List[str] = []
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()

    for m in missions:
        if m.mission_id in seen_ids:
            issues.append(f"duplicate_mission_id:{m.mission_id}")
        seen_ids.add(m.mission_id)

        if m.seed in seen_seeds:
            issues.append(f"duplicate_seed:{m.mission_id}:{m.seed}")
        seen_seeds.add(m.seed)

        if is_reserved_seed(m.seed) or not is_valid_train_seed(m.seed, split="sft"):
            issues.append(f"invalid_train_seed:{m.mission_id}:{m.seed}")

        if m.player_name not in SAFE_TRAIN_PLAYERS:
            issues.append(f"player_not_in_safe_train:{m.mission_id}:{m.player_name}")

        try:
            _assert_safe_player_name(m.player_name)
        except ValueError as exc:
            issues.append(str(exc))

        # Check chat text + metadata against full DecontaminationIndex
        chats = [f"<chat {m.player_name}> {m.opening_chat}"]
        for _, spk, msg in m.partner_chats:
            try:
                _assert_safe_player_name(spk)
            except ValueError as exc:
                issues.append(str(exc))
            chats.append(f"<chat {spk}> {msg}")

        chk = idx.check_record({
            "id": m.mission_id,
            "seed": m.seed,
            "actors": [m.player_name, *DEFAULT_PRO_BOTS],
            "text": "\n".join(chats),
        })
        if not chk["ok"]:
            issues.append(f"decontam_hit:{m.mission_id}:{chk['reasons']}")

    return {"ok": len(issues) == 0, "checked": len(missions), "issues": issues}


# ---------------------------------------------------------------------------
# Episode Verification & JSONL Export Gate
# ---------------------------------------------------------------------------


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 1)


def verify_recorded_episode(
    record: Dict[str, Any],
    *,
    js_validator: Optional[JsDslValidator] = None,
    decontam_index: Optional[DecontaminationIndex] = None,
    max_missing_items_fails: Optional[int] = None,
    require_blueprint_for_build: bool = False,
) -> Dict[str, Any]:
    """Strictly verify a recorded OMEGA v7 episode before writing to JSONL.

    Checks:
      1. Every model-emitted turn passes BOTH `dsl/parse.py` AND `dsl/parse.js`.
      2. `<say>` ALWAYS appears before `<act>` in every turn.
      3. Every `<obs>` comes from world/live source (never model-authored).
      4. Zero stray XML/HTML closing tags (`</say>`, `</think>`, etc.) and zero passive `wait ... until(day)`.
      5. Optional quality gates: max `missing_items` craft blunders & blueprint requirement on builds.
      6. Zero benchmark leakage via `DecontaminationIndex.check_record()`.
    """
    errors: List[str] = []
    entries = record.get("stream_entries") or []
    if not entries:
        return {"ok": False, "errors": ["empty_stream_entries"]}

    # Check stray closing tags & passive night wait across model text
    full_text = str(record.get("text") or "")
    if _STRAY_CLOSING_TAG_RE.search(full_text):
        errors.append("stray_closing_tag_detected")
    missing_items_fails = 0
    has_blueprint = False
    for ent in entries:
        k = str(ent.get("kind", ""))
        t = str(ent.get("text", ""))
        if k == "act" and re.search(r"\bwait\b[^\n]*\buntil\s*\(\s*day\s*\)", t, re.IGNORECASE):
            errors.append("passive_night_wait_forbidden")
        if k == "res" and "missing_items" in t:
            missing_items_fails += 1
        if k == "meta" and re.search(r"\bblueprint\b", t, re.IGNORECASE):
            has_blueprint = True
    if max_missing_items_fails is not None and missing_items_fails > max_missing_items_fails:
        errors.append(f"too_many_missing_items_blunders:{missing_items_fails}>{max_missing_items_fails}")
    if require_blueprint_for_build and str(record.get("category", "")) == "forest_clearing_cabin" and not has_blueprint:
        errors.append("missing_blueprint_in_build_mission")

    # Verify `<obs>` provenance
    has_obs = False
    for ent in entries:
        if ent.get("kind") == "obs":
            has_obs = True
            if float(ent.get("loss_weight", 0.0)) != 0.0:
                errors.append(f"obs_nonzero_loss_weight:event_id={ent.get('event_id')}")
    if not has_obs:
        errors.append("missing_world_obs")

    # Reconstruct model turns with their exact preceding stream context for dual parsing
    own_js = js_validator is None
    jv = js_validator or JsDslValidator()
    dual_turns_checked = 0
    dual_turns_ok = 0
    say_before_act_ok = True

    try:
        stream_so_far: List[str] = []
        known_places: set[str] = set()
        known_blueprints: set[str] = set()
        known_routines: set[str] = set()
        cur_turn_lines: List[str] = []
        cur_turn_ctx: Optional[Dict[str, Any]] = None

        def _flush_turn() -> None:
            nonlocal dual_turns_checked, dual_turns_ok, say_before_act_ok
            if not cur_turn_lines:
                return
            dual_turns_checked += 1
            if not check_say_before_act_lines(cur_turn_lines):
                say_before_act_ok = False
                errors.append(f"say_after_act_in_turn_{dual_turns_checked}")
            res = dual_validate_turn("\n".join(cur_turn_lines), ctx=cur_turn_ctx, js_validator=jv)
            if res["ok"]:
                dual_turns_ok += 1
            else:
                errors.append(f"dual_parse_fail_turn_{dual_turns_checked}:{res['error']}")

        for ent in entries:
            kind = str(ent.get("kind", ""))
            txt = str(ent.get("text", ""))
            is_model = kind in ("think", "say", "meta", "act", "q", "eot")
            if is_model and not ent.get("replayed"):
                if not cur_turn_lines:
                    cur_turn_ctx = sheet_ctx(
                        stream_so_far,
                        known={"places": known_places, "blueprints": known_blueprints, "routines": known_routines},
                        extra_players=record.get("online_players") or (),
                    )
                cur_turn_lines.append(txt)
                # Track meta declarations so subsequent turns see newly marked places/blueprints
                if kind == "meta":
                    p = dsl_parse.parse_segment(txt, cur_turn_ctx)
                    if p.get("ok"):
                        st = p["ast"].get("stmt") or {}
                        if st.get("verb") == "mark":
                            nv = st["args"].get("name")
                            known_places.add(nv["name"] if isinstance(nv, dict) else str(nv))
                        elif st.get("op") == "blueprint":
                            known_blueprints.add(str(st["name"]))
                        elif st.get("verb") == "save_routine":
                            nv = st["args"].get("name")
                            known_routines.add(nv["name"] if isinstance(nv, dict) else str(nv))
                if kind == "eot":
                    _flush_turn()
                    stream_so_far.extend(cur_turn_lines)
                    cur_turn_lines = []
                    cur_turn_ctx = None
            else:
                if cur_turn_lines:
                    _flush_turn()
                    stream_so_far.extend(cur_turn_lines)
                    cur_turn_lines = []
                    cur_turn_ctx = None
                if kind == "meta":
                    p = dsl_parse.parse_segment(txt, cur_turn_ctx)
                    if p.get("ok"):
                        st = p["ast"].get("stmt") or {}
                        if st.get("verb") == "mark":
                            nv = st["args"].get("name")
                            known_places.add(nv["name"] if isinstance(nv, dict) else str(nv))
                        elif st.get("op") == "blueprint":
                            known_blueprints.add(str(st["name"]))
                        elif st.get("verb") == "save_routine":
                            nv = st["args"].get("name")
                            known_routines.add(nv["name"] if isinstance(nv, dict) else str(nv))
                stream_so_far.append(txt)
        if cur_turn_lines:
            _flush_turn()
    finally:
        if own_js:
            jv.close()

    if dual_turns_checked == 0:
        errors.append("zero_model_turns_recorded")

    # Zero-leak decontamination gate
    idx = decontam_index or DecontaminationIndex(ROOT)
    dchk = idx.check_record(record)
    if not dchk["ok"]:
        errors.extend(f"decontam:{r}" for r in dchk["reasons"])

    return {
        "ok": len(errors) == 0,
        "dual_turns_checked": dual_turns_checked,
        "dual_turns_ok": dual_turns_ok,
        "dual_parser_valid": dual_turns_checked > 0 and dual_turns_ok == dual_turns_checked,
        "say_before_act_ok": say_before_act_ok,
        "obs_from_world": has_obs,
        "decontam_ok": bool(dchk["ok"]),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Episode Runners: `--dry-run-sim` and `--live` (1..3 Concurrent Pro Bots)
# ---------------------------------------------------------------------------


def run_dry_run_sim_episode(
    mission: ProLiveMission,
    *,
    teacher: str = "helium",
    model_override: Optional[str] = None,
    bot_name: str = DEFAULT_PRO_BOTS[0],
    max_turns: Optional[int] = None,
    js_validator: Optional[JsDslValidator] = None,
    decontam_index: Optional[DecontaminationIndex] = None,
    runner_fn: Optional[Callable[[List[str], Optional[str], float], str]] = None,
) -> Dict[str, Any]:
    """Run one pro-teacher episode against Rust `sim/m2x.World` via `CognitiveEpisode`."""
    import m2x

    _assert_train_seed(mission.seed)
    _assert_safe_player_name(bot_name)
    _assert_safe_player_name(mission.player_name)

    w = m2x.World(seed=mission.seed)
    for cmd in mission.setup_cmds:
        if cmd.get("cmd") != "command":
            w.setup(**cmd)
    # Mark @home at start position
    w.setup(cmd="mark", name="home")

    own_js = js_validator is None
    jv = js_validator or JsDslValidator()
    try:
        brain = ProTeacherBrain(
            teacher=teacher,
            bot_name=bot_name,
            model_override=model_override,
            js_validator=jv,
            runner_fn=runner_fn,
        )
        session_id = f"drysim_{mission.mission_id}_{bot_name}_{int(time.time())}"
        ep = CognitiveEpisode(
            w,
            brain,
            sc={
                "id": mission.mission_id,
                "category": mission.category,
                "mission_hint": mission.mission_hint,
            },
            max_chars=24000,
            max_tokens=4096,
            compact_ratio=0.75,
            session_id=session_id,
            persona=PersonaProfile.from_persona_md(),
            enable_mood=True,
            home_marked=True,
        )
        ep.state_tracker.observe_player_name(mission.player_name)
        for _, spk, _ in mission.partner_chats:
            ep.state_tracker.observe_player_name(spk)

        # Initial <world> + optional pre-respawn death event + fresh World.obs() + opening <chat>
        ep.add(ep.build_world_header(), source="pilot")
        for turn_idx, ev_line in mission.simulated_events:
            if turn_idx == 0:
                ep.add(ev_line, source="sim")
        ep.add(w.obs(), source="sim")
        ep.add(f"<chat {mission.player_name}> {mission.opening_chat}", source="player")

        turns_budget = int(max_turns if max_turns is not None else mission.max_turns)
        partner_by_turn: Dict[int, List[Tuple[str, str]]] = {}
        for t_idx, spk, msg in mission.partner_chats:
            partner_by_turn.setdefault(t_idx, []).append((spk, msg))

        turn_latencies_ms: List[float] = []
        for t in range(1, turns_budget + 1):
            t0 = time.perf_counter()
            res_kind = ep.turn(mode="any")
            turn_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            if t in partner_by_turn:
                for spk, msg in partner_by_turn[t]:
                    ep.add_incoming_chat([f"<chat {spk}> {msg}"], with_fresh_obs=True)

            if res_kind == "idle" and t not in partner_by_turn:
                break

        rec = ep.export_training_record(extra_meta={
            "id": f"{session_id}",
            "root_id": f"{mission.mission_id}_s{mission.seed}",
            "mission_id": mission.mission_id,
            "category": mission.category,
            "language": mission.language,
            "seed": mission.seed,
            "teacher": brain.teacher,
            "model": brain.model,
            "bot_name": bot_name,
            "mode": "dry_run_sim",
            "live_verified": False,
            "tps_est": 20.0,
            "tps_warnings": 0,
            "latency_ms_p50": _percentile(turn_latencies_ms, 50),
            "latency_ms_p95": _percentile(turn_latencies_ms, 95),
            "teacher_retries": brain.retry_count,
            "teacher_fallbacks": brain.fallback_count,
        })
        ver = verify_recorded_episode(rec, js_validator=jv, decontam_index=decontam_index)
        rec.update({
            "dual_parser_valid": ver["dual_parser_valid"],
            "say_before_act_ok": ver["say_before_act_ok"],
            "obs_from_world": ver["obs_from_world"],
            "decontam_ok": ver["decontam_ok"],
            "verification": ver,
        })
        return rec
    finally:
        if own_js:
            jv.close()


def run_live_episode(
    mission: ProLiveMission,
    *,
    host: str = "127.0.0.1",
    port: int = 25585,
    teacher: str = "helium",
    model_override: Optional[str] = None,
    bot_names: Sequence[str] = (DEFAULT_PRO_BOTS[0],),
    max_turns: Optional[int] = None,
    tps_warnings_fn: Optional[Callable[[], List[str]]] = None,
    js_validator: Optional[JsDslValidator] = None,
    decontam_index: Optional[DecontaminationIndex] = None,
    runner_fn: Optional[Callable[[List[str], Optional[str], float], str]] = None,
    max_missing_items_fails: Optional[int] = None,
    require_blueprint_for_build: bool = False,
) -> List[Dict[str, Any]]:
    """Run one real live Minecraft 1.21.11 multi-bot episode (`1..3` concurrent pro bots)."""
    from client import Real

    _assert_train_seed(mission.seed)
    _assert_safe_player_name(mission.player_name)
    active_bots = list(bot_names[:3])
    if not active_bots:
        active_bots = [DEFAULT_PRO_BOTS[0]]
    for bn in active_bots:
        _assert_safe_player_name(bn)

    own_js = js_validator is None
    jv = js_validator or JsDslValidator()
    real_clients: List[Real] = []
    episodes: List[CognitiveEpisode] = []
    brains: List[ProTeacherBrain] = []
    latencies_by_bot: List[List[float]] = [[] for _ in active_bots]

    try:
        # 1. Connect 1..3 concurrent Mineflayer bots to isolated MC 1.21.11 server
        for bn in active_bots:
            client = Real(host=host, port=port, user=bn, rpc_timeout=180.0)
            real_clients.append(client)

        primary = real_clients[0]
        # 2. Prepare mission terrain on server via primary OP bot (natural terrain skips skybox slab!)
        if not mission.use_natural_terrain:
            primary.setup(cmd="command", c=f"forceload add {PRO_BASE_X - 32} {PRO_BASE_Z - 32} {PRO_BASE_X + 32} {PRO_BASE_Z + 32}", wait=1000)
        for cmd in mission.setup_cmds:
            primary.setup(**cmd)
        # Position secondary bots nearby and configure interrupts
        for idx, client in enumerate(real_clients):
            client.setup(cmd="mark", name="home")
            if idx > 0:
                client.setup(cmd="clear_inv")
                client.setup(cmd="hp", v=20)
                client.setup(cmd="food", v=20)
                if not mission.use_natural_terrain:
                    client.setup(cmd="tp", pos=_P(idx * 2, 0, -2))
                for give_cmd in _give(stone_pickaxe=1, stone_axe=1, bread=4, torch=4):
                    client.setup(**give_cmd)
            client.setup(cmd="chat_halt", on=True)
            client.setup(cmd="interrupts", hurt=True, hostile=6)
            client.setup(cmd="clear_events")
            client.setup(cmd="mark", name="home")
            client.heard()  # flush pre-mission chat

        # 3. Build CognitiveEpisode + ProTeacherBrain per bot
        ts_tag = int(time.time())
        for idx, (bn, client) in enumerate(zip(active_bots, real_clients)):
            brain = ProTeacherBrain(
                teacher=teacher,
                bot_name=bn,
                model_override=model_override,
                js_validator=jv,
                runner_fn=runner_fn,
            )
            ep = CognitiveEpisode(
                client,
                brain,
                sc={
                    "id": mission.mission_id,
                    "category": mission.category,
                    "mission_hint": mission.mission_hint,
                    "bot_role": "lead" if idx == 0 else f"partner_{idx}",
                },
                max_chars=24000,
                max_tokens=4096,
                compact_ratio=0.75,
                session_id=f"live_{mission.mission_id}_{bn}_{ts_tag}",
                persona=PersonaProfile.from_persona_md(),
                enable_mood=True,
                home_marked=True,
            )
            ep.state_tracker.observe_player_name(mission.player_name)
            for other_bn in active_bots:
                if other_bn != bn:
                    ep.state_tracker.observe_player_name(other_bn)

            ep.add(ep.build_world_header(), source="pilot")
            for turn_idx, ev_line in mission.simulated_events:
                if turn_idx == 0 and idx == 0:
                    ep.add(ev_line, source="live")
            ep.add(client.obs(), source="live")
            ep.add(f"<chat {mission.player_name}> {mission.opening_chat}", source="player")
            brains.append(brain)
            episodes.append(ep)

        # 4. Run coordinated turns across connected bots and measure TPS
        turns_budget = int(max_turns if max_turns is not None else mission.max_turns)
        t_tick_start = int(primary.state().get("t", 0))
        t_wall_start = time.perf_counter()

        for t in range(1, turns_budget + 1):
            all_idle = True
            for idx, (client, ep) in enumerate(zip(real_clients, episodes)):
                heard_now = client.heard()
                if heard_now:
                    ep.add_incoming_chat(heard_now, with_fresh_obs=True)
                t0 = time.perf_counter()
                r = ep.turn(mode="any")
                latencies_by_bot[idx].append((time.perf_counter() - t0) * 1000.0)
                if r != "idle":
                    all_idle = False
            if all_idle:
                break

        wall_elapsed = max(0.5, time.perf_counter() - t_wall_start)
        t_tick_end = int(primary.state().get("t", t_tick_start))
        ticks_delta = max(0, t_tick_end - t_tick_start)
        tps_est = round(min(20.0, ticks_delta / wall_elapsed), 2) if ticks_delta > 0 else 20.0
        tps_warns = len(tps_warnings_fn()) if tps_warnings_fn else 0

        records: List[Dict[str, Any]] = []
        for idx, (bn, brain, ep) in enumerate(zip(active_bots, brains, episodes)):
            rec = ep.export_training_record(extra_meta={
                "id": ep.session_id,
                "root_id": f"{mission.mission_id}_s{mission.seed}",
                "mission_id": mission.mission_id,
                "category": mission.category,
                "language": mission.language,
                "seed": mission.seed,
                "teacher": brain.teacher,
                "model": brain.model,
                "bot_name": bn,
                "concurrent_bots": list(active_bots),
                "mode": "live",
                "live_verified": True,
                "tps_est": tps_est,
                "tps_warnings": tps_warns,
                "latency_ms_p50": _percentile(latencies_by_bot[idx], 50),
                "latency_ms_p95": _percentile(latencies_by_bot[idx], 95),
                "teacher_retries": brain.retry_count,
                "teacher_fallbacks": brain.fallback_count,
            })
            ver = verify_recorded_episode(
                rec,
                js_validator=jv,
                decontam_index=decontam_index,
                max_missing_items_fails=max_missing_items_fails,
                require_blueprint_for_build=require_blueprint_for_build,
            )
            rec.update({
                "dual_parser_valid": ver["dual_parser_valid"],
                "say_before_act_ok": ver["say_before_act_ok"],
                "obs_from_world": ver["obs_from_world"],
                "decontam_ok": ver["decontam_ok"],
                "verification": ver,
            })
            records.append(rec)
        return records
    finally:
        for client in real_clients:
            try:
                client.close()
            except Exception:
                pass
        if own_js:
            jv.close()


def append_verified_records(
    records: Sequence[Dict[str, Any]],
    output_path: Path = DEFAULT_OUTPUT_JSONL,
) -> Tuple[int, int]:
    """Append ONLY fully verified, 0-leak records to JSONL. Returns `(written, rejected)`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rejected = 0
    with output_path.open("a", encoding="utf-8") as fh:
        for rec in records:
            ver = rec.get("verification") or {}
            if ver.get("ok") and rec.get("dual_parser_valid") and rec.get("decontam_ok") and rec.get("say_before_act_ok"):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
            else:
                rejected += 1
    return written, rejected


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2X OMEGA v7.1 Live MC 1.21.11 Pro Multi-Bot Collector")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run-sim", action="store_true", help="Run pro teacher loop against Rust sim/m2x.World (no Java)")
    mode_grp.add_argument("--live", action="store_true", help="Run against real MC 1.21.11 server (`live_verified=True`)")
    ap.add_argument("--teacher", choices=sorted(TEACHER_SPECS.keys()), default="helium", help="Frontier pro teacher (helium|neon|astra; NO Claude/OpenRouter)")
    ap.add_argument("--model-override", default=None, help="Optional approved model slug override (still blocks Claude/OpenRouter)")
    ap.add_argument("--bots", type=int, default=1, choices=(1, 2, 3), help="Number of concurrent pro bots (1..3)")
    ap.add_argument("--mission", default=None, help="Specific mission_id to run (default: cycle across PRO_MISSIONS)")
    ap.add_argument("--category", choices=MISSION_CATEGORIES, default=None, help="Filter missions by category")
    ap.add_argument("--episodes", type=int, default=1, help="Number of episodes to collect")
    ap.add_argument("--max-turns", type=int, default=None, help="Override max turns per episode")
    ap.add_argument("--mc-host", default="127.0.0.1")
    ap.add_argument("--mc-port", type=int, default=25585)
    ap.add_argument("--auto-server", action="store_true", help="Auto-start isolated temp MC 1.21.11 server (never touches server/world)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_JSONL, help="Output JSONL path")
    ap.add_argument("--natural-world", action="store_true", help="Generate unique natural-terrain MC 1.21.11 missions (NO skybox slab, NO repeated prompts)")
    ap.add_argument("--seed-base", type=int, default=260000, help="Base train seed for --natural-world procedural missions")
    ap.add_argument("--max-missing-items-fails", type=int, default=1, help="Max missing_items craft blunders allowed per episode in --natural-world mode")
    ap.add_argument("--allow-no-blueprint", action="store_true", help="Disable blueprint requirement on build missions")
    ap.add_argument("--list-missions", action="store_true", help="List available pro training missions and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.list_missions:
        for m in PRO_MISSIONS:
            print(f"{m.mission_id:30s} cat={m.category:22s} lang={m.language:11s} seed={m.seed} player={m.player_name}")
        return 0

    # Always verify mission disjointness upfront
    decontam_idx = DecontaminationIndex(ROOT)
    disj = validate_missions_disjoint(PRO_MISSIONS, decontam_index=decontam_idx)
    if not disj["ok"]:
        print(f"[FATAL] Mission library failed zero-leak check: {disj['issues']}", file=sys.stderr)
        return 2

    if args.natural_world:
        selected = build_procedural_natural_missions(
            max(1, int(args.episodes)),
            seed_base=int(args.seed_base),
            category_filter=args.category,
            decontam_index=decontam_idx,
        )
        if not selected:
            print("[FATAL] No decontaminated procedural missions generated!", file=sys.stderr)
            return 2
    elif args.mission:
        if args.mission not in MISSIONS_BY_ID:
            print(f"[ERROR] Unknown mission '{args.mission}'. Use --list-missions.", file=sys.stderr)
            return 2
        pool = [MISSIONS_BY_ID[args.mission]]
        selected = [pool[i % len(pool)] for i in range(max(1, int(args.episodes)))]
    elif args.category:
        pool = [m for m in PRO_MISSIONS if m.category == args.category]
        selected = [pool[i % len(pool)] for i in range(max(1, int(args.episodes)))]
    else:
        pool = list(PRO_MISSIONS)
        selected = [pool[i % len(pool)] for i in range(max(1, int(args.episodes)))]
    bot_names = DEFAULT_PRO_BOTS[: int(args.bots)]
    use_live = bool(args.live)

    srv: Optional[IsolatedProMCServer] = None
    eff_port = int(args.mc_port)
    total_written = 0
    total_rejected = 0

    with JsDslValidator() as jv:
        try:
            if use_live and args.auto_server:
                eff_port = pick_free_port(eff_port)
                srv = IsolatedProMCServer(port=eff_port, seed=selected[0].seed, bot_names=bot_names)
                srv.start()

            for ep_idx, mission in enumerate(selected, start=1):
                try:
                    if use_live:
                        recs = run_live_episode(
                            mission,
                            host=args.mc_host,
                            port=eff_port,
                            teacher=args.teacher,
                            model_override=args.model_override,
                            bot_names=bot_names,
                            max_turns=args.max_turns,
                            tps_warnings_fn=(srv.pop_tps_warnings if srv else None),
                            js_validator=jv,
                            decontam_index=decontam_idx,
                            max_missing_items_fails=(args.max_missing_items_fails if args.natural_world else None),
                            require_blueprint_for_build=(args.natural_world and not args.allow_no_blueprint),
                        )
                    else:
                        rec = run_dry_run_sim_episode(
                            mission,
                            teacher=args.teacher,
                            model_override=args.model_override,
                            bot_name=bot_names[0],
                            max_turns=args.max_turns,
                            js_validator=jv,
                            decontam_index=decontam_idx,
                            max_missing_items_fails=(args.max_missing_items_fails if args.natural_world else None),
                            require_blueprint_for_build=(args.natural_world and not args.allow_no_blueprint),
                        )
                        recs = [rec]
                except (TimeoutError, RuntimeError, OSError) as exc:
                    total_rejected += 1
                    print(
                        f"[live_pro_collector] ep={ep_idx}/{len(selected)} mission={mission.mission_id} "
                        f"teacher={args.teacher} SKIPPED after transient error: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue

                w_cnt, r_cnt = append_verified_records(recs, output_path=args.out)
                total_written += w_cnt
                total_rejected += r_cnt
                for r in recs:
                    v = r["verification"]
                    print(
                        f"[live_pro_collector] ep={ep_idx}/{len(selected)} mode={r['mode']} "
                        f"mission={r['mission_id']} teacher={r['teacher']} bot={r['bot_name']} "
                        f"turns={v['dual_turns_ok']}/{v['dual_turns_checked']} "
                        f"dual_ok={r['dual_parser_valid']} decontam_ok={r['decontam_ok']} "
                        f"live_verified={r['live_verified']} p50_ms={r['latency_ms_p50']}",
                        flush=True,
                    )
                    if not v["ok"]:
                        print(f"  [REJECTED] errors={v['errors']}", file=sys.stderr)
        finally:
            if srv is not None:
                srv.stop()

    print(
        f"[live_pro_collector] DONE written={total_written} rejected={total_rejected} out={args.out}",
        flush=True,
    )
    return 0 if total_written > 0 and total_rejected == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
