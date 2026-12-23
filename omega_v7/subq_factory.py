"""M2X OMEGA v9 — Rock-Solid Zero-Leak `opencode-go/subq-savant-1.4-free` Data Factory.

Fixes the `.opencode_runner/opencode.json` aux-model leak (`title/summary/compaction/explore`
previously pointed to `opencode-go/deepseek-v4.1-flash`) by isolating a dedicated runner dir
that pins every agent slot to `opencode-go/subq-savant-1.4-free` with a zero-tool `m2x-json`
primary agent.

Features:
  - Isolated per-model runner dir + `verify_no_aux_model_leaks()`
  - `cmd /c opencode run --archived -m opencode-go/subq-savant-1.4-free --format json`
    with `stdin=subprocess.DEVNULL` and `--session <sid>` reuse (~90% prompt-cache hit)
  - Adaptive semaphore (`init=6, min=2, max=12`)
  - 429/timeout exponential backoff + jitter (`2 -> 4 -> 8 -> 16 -> 32s`, max_retries=5)
  - Circuit breaker (opens 60s after 5 consecutive failures)
  - Append-only shard JSONL checkpoint/resume (zero duplicates via `id` + trajectory SHA-256)
  - 3-stage deterministic gate:
      1. Batched Node `dsl/parse.js` (`parseSegment` / `parseTurn`)
      2. Real Rust `sim/m2x.World.do()` execution check
      3. `DecontaminationIndex` (`--fail-on-leak`, exact + OPMH LSH dedup preserving `cluster_id` twins)

CLI smoke test:
    sim/.venv/Scripts/python.exe -B omega_v7/subq_factory.py --smoke 5 --out-dir runs/subq_smoke_v9
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from decontamination import (  # noqa: E402
    DecontaminationIndex,
    SAFE_TRAIN_PLAYERS,
    canonical_trajectory_fingerprint,
    is_reserved_seed,
    is_valid_train_seed,
)

DEFAULT_MODEL = "opencode-go/subq-savant-1.4-free"
DEFAULT_RUNNER_DIR = ROOT / "data" / "omega_v7" / ".opencode_runner_subq"
AUX_AGENTS = ("title", "summary", "compaction", "explore")
BACKOFF_SCHEDULE_S = (2.0, 4.0, 8.0, 16.0, 32.0)

_RATE_LIMIT_RE = re.compile(
    r"(?:\b429\b|rate[ _-]?limit|too many requests|throttl|quota|overloaded|temporarily unavailable|timeout|timed out)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Isolated Runner Directory (zero aux-model leaks)
# ---------------------------------------------------------------------------


def ensure_subq_runner_dir(
    runner_dir: Optional[Path] = None,
    *,
    model: str = DEFAULT_MODEL,
) -> Path:
    """Create an isolated zero-tool OpenCode config dir pinning ALL aux agents to `model`."""
    clean_model = str(model).strip().split("#", 1)[0]
    if "/" not in clean_model:
        raise ValueError(f"Expected provider/model format, got: {model!r}")
    low = clean_model.lower()
    if any(bad in low for bad in ("openrouter", "anthropic/", "claude-opus")):
        raise ValueError(f"Forbidden model for subq factory: {model!r}")
    provider_id, model_id = clean_model.split("/", 1)

    target = Path(runner_dir) if runner_dir is not None else DEFAULT_RUNNER_DIR
    target.mkdir(parents=True, exist_ok=True)
    cfg = {
        "default_agent": "m2x-json",
        "compaction": {"auto": False},
        "agents": {
            "m2x-json": {
                "mode": "primary",
                "description": "Zero-tool JSON/DSL generator for M2X v9 subq data factory",
                "system": (
                    "Follow the user prompt exactly. Never call any tools. "
                    "Treat each new user message as an independent task and ignore "
                    "facts/names from earlier turns unless explicitly asked to continue. "
                    "Output ONLY the requested JSON object or DSL lines."
                ),
                "permissions": [{"action": "*", "resource": "*", "effect": "deny"}],
            },
            **{
                slot: {"model": {"providerID": provider_id, "model": model_id}}
                for slot in AUX_AGENTS
            },
        },
    }
    cfg_path = target / "opencode.json"
    rendered = json.dumps(cfg, indent=2) + "\n"
    if not cfg_path.exists() or cfg_path.read_text(encoding="utf-8") != rendered:
        cfg_path.write_text(rendered, encoding="utf-8")
    verify_no_aux_model_leaks(target, expected_model=clean_model)
    return target


def verify_no_aux_model_leaks(runner_dir: Path, *, expected_model: str = DEFAULT_MODEL) -> Dict[str, Any]:
    """Assert every aux agent slot in `runner_dir/opencode.json` matches `expected_model`."""
    cfg_path = Path(runner_dir) / "opencode.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing runner config: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp_prov, exp_model = expected_model.split("#", 1)[0].split("/", 1)
    agents = cfg.get("agents") or {}
    leaks: List[str] = []
    for slot in AUX_AGENTS:
        m = (agents.get(slot) or {}).get("model") or {}
        if m.get("providerID") != exp_prov or m.get("model") != exp_model:
            leaks.append(f"{slot}={m.get('providerID')}/{m.get('model')}")
    if leaks:
        raise RuntimeError(f"Aux-model leak detected in {cfg_path}: {leaks} (expected {expected_model})")
    if cfg.get("default_agent") != "m2x-json":
        raise RuntimeError(f"Expected default_agent=m2x-json in {cfg_path}, got {cfg.get('default_agent')!r}")
    return {"ok": True, "runner_dir": str(runner_dir), "expected_model": expected_model, "leaks": []}


# ---------------------------------------------------------------------------
# 2. Adaptive Semaphore & Circuit Breaker
# ---------------------------------------------------------------------------


class AdaptiveSemaphore:
    """Thread-safe adaptive concurrency gate (`init=6, min=2, max=12`)."""

    def __init__(self, init: int = 6, min_limit: int = 2, max_limit: int = 12, grow_after: int = 10) -> None:
        self.min_limit = max(1, int(min_limit))
        self.max_limit = max(self.min_limit, int(max_limit))
        self.limit = max(self.min_limit, min(self.max_limit, int(init)))
        self.grow_after = max(1, int(grow_after))
        self._in_flight = 0
        self._ok_streak = 0
        self._cond = threading.Condition()
        self.shrink_events = 0
        self.grow_events = 0

    def acquire(self) -> None:
        with self._cond:
            while self._in_flight >= self.limit:
                self._cond.wait()
            self._in_flight += 1

    def release(self) -> None:
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self._cond.notify_all()

    def record_success(self) -> None:
        with self._cond:
            self._ok_streak += 1
            if self._ok_streak >= self.grow_after and self.limit < self.max_limit:
                self.limit += 1
                self._ok_streak = 0
                self.grow_events += 1
                self._cond.notify_all()

    def record_throttle(self) -> None:
        with self._cond:
            self._ok_streak = 0
            if self.limit > self.min_limit:
                self.limit = max(self.min_limit, self.limit - 1)
                self.shrink_events += 1

    def snapshot(self) -> Dict[str, int]:
        with self._cond:
            return {
                "limit": self.limit,
                "min_limit": self.min_limit,
                "max_limit": self.max_limit,
                "in_flight": self._in_flight,
                "shrink_events": self.shrink_events,
                "grow_events": self.grow_events,
            }


class CircuitBreaker:
    """Stops request storms for `cooldown_s` after `threshold` consecutive failures."""

    def __init__(self, threshold: int = 5, cooldown_s: float = 60.0) -> None:
        self.threshold = max(1, int(threshold))
        self.cooldown_s = float(cooldown_s)
        self._lock = threading.Lock()
        self._consec_failures = 0
        self._open_until = 0.0
        self.trips = 0

    def wait_if_open(self) -> None:
        while True:
            with self._lock:
                rem = self._open_until - time.monotonic()
            if rem <= 0:
                return
            time.sleep(min(rem, 1.0))

    def record_success(self) -> None:
        with self._lock:
            self._consec_failures = 0

    def record_failure(self) -> bool:
        """Return True if this failure tripped the breaker."""
        with self._lock:
            self._consec_failures += 1
            if self._consec_failures >= self.threshold:
                self._open_until = time.monotonic() + self.cooldown_s
                self._consec_failures = 0
                self.trips += 1
                return True
            return False


# ---------------------------------------------------------------------------
# 3. JSON Extraction & NDJSON Event Parser
# ---------------------------------------------------------------------------


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from model text (strips optional markdown fences)."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty model response")
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Balanced brace fallback
    start = raw.find("{")
    if start < 0:
        raise ValueError(f"No JSON object found in response: {raw[:200]!r}")
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(raw)):
        ch = raw[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                obj = json.loads(raw[start : idx + 1])
                if isinstance(obj, dict):
                    return obj
                raise ValueError("Parsed top-level JSON is not an object")
    raise ValueError(f"Unterminated JSON object in response: {raw[:200]!r}")


def parse_opencode_ndjson(stdout: str, *, expected_model: str = DEFAULT_MODEL) -> Tuple[str, Optional[str], Dict[str, Any], List[str]]:
    """Parse `opencode run --format json` NDJSON output and flag any unexpected model IDs."""
    chunks: List[str] = []
    session_id: Optional[str] = None
    tokens: Dict[str, Any] = {}
    exp_short = expected_model.split("#", 1)[0].split("/", 1)[-1]
    seen_other_models: List[str] = []

    for line in (stdout or "").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if not session_id:
            sid = ev.get("sessionID") or ev.get("session_id") or ev.get("sessionId")
            if isinstance(sid, str) and sid:
                session_id = sid
        # Check for any aux-model leakage reported in NDJSON metadata
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        for cand in (ev.get("model"), ev.get("modelID"), part.get("model"), part.get("modelID")):
            if isinstance(cand, str) and cand:
                c_short = cand.split("#", 1)[0].split("/", 1)[-1]
                if c_short != exp_short and cand not in seen_other_models:
                    seen_other_models.append(cand)
        if ev.get("type") == "text":
            txt = part.get("text") if isinstance(part.get("text"), str) else ev.get("text")
            if isinstance(txt, str):
                chunks.append(txt)
        if isinstance(part.get("tokens"), dict):
            tokens = part["tokens"]
        elif isinstance(ev.get("tokens"), dict):
            tokens = ev["tokens"]
        # Error payloads inside JSON stream
        if ev.get("type") == "error":
            err = ev.get("error") or part.get("error") or ev
            raise RuntimeError(f"opencode_json_error: {json.dumps(err, ensure_ascii=False)[:240]}")

    return "".join(chunks).strip(), session_id, tokens, seen_other_models


# ---------------------------------------------------------------------------
# 4. Thread-Safe `SubqClient` (`cmd /c opencode run --archived ...`)
# ---------------------------------------------------------------------------


def validate_server_url(server_url: Optional[str]) -> Optional[str]:
    """Validate optional shared `opencode serve` URL (e.g. http://127.0.0.1:4096)."""
    if server_url is None:
        return None
    clean = str(server_url).strip().rstrip("/")
    if not clean:
        return None
    if not clean.startswith(("http://", "https://")):
        raise ValueError(f"--server URL must start with http:// or https://, got: {server_url!r}")
    return clean


def build_opencode_server_args(server_url: Optional[str]) -> List[str]:
    """Return `['--server', url]` when `server_url` is set, else `[]` (backward compatible)."""
    clean = validate_server_url(server_url)
    return ["--server", clean] if clean else []


class SubqClient:
    """Thread-safe `opencode-go/subq-savant-1.4-free` wrapper with `--session` caching."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        runner_dir: Optional[Path] = None,
        server_url: Optional[str] = None,
        max_session_turns: int = 18,
        init_concurrency: int = 6,
        min_concurrency: int = 2,
        max_concurrency: int = 12,
        timeout_s: float = 90.0,
        max_retries: int = 5,
        breaker_threshold: int = 5,
        breaker_cooldown_s: float = 60.0,
        delete_old_sessions: bool = True,
        rng_seed: int = 20260909,
        _runner_fn: Optional[Callable[..., subprocess.CompletedProcess[str]]] = None,
    ) -> None:
        self.model = str(model).strip()
        self.server_url = validate_server_url(server_url)
        self.runner_dir = ensure_subq_runner_dir(runner_dir, model=self.model)
        self.max_session_turns = max(1, int(max_session_turns))
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.delete_old_sessions = bool(delete_old_sessions)
        self._runner_fn = _runner_fn or subprocess.run

        self.semaphore = AdaptiveSemaphore(
            init=init_concurrency, min_limit=min_concurrency, max_limit=max_concurrency
        )
        self.breaker = CircuitBreaker(threshold=breaker_threshold, cooldown_s=breaker_cooldown_s)

        self._tls = threading.local()
        self._lock = threading.Lock()
        self._rng = random.Random(rng_seed)
        self._active_sessions: Set[str] = set()

        self.calls_total = 0
        self.calls_ok = 0
        self.calls_failed = 0
        self.rate_limit_hits = 0
        self.sessions_created = 0
        self.aux_model_leaks: List[str] = []
        self.latencies_s: List[float] = []
        self.total_input_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_write_tokens = 0
        self.total_output_tokens = 0

    def _delete_session(self, sid: Optional[str]) -> None:
        if not sid:
            return
        with self._lock:
            self._active_sessions.discard(sid)
        if not self.delete_old_sessions:
            return
        try:
            self._runner_fn(
                ["cmd", "/c", "opencode", "session", "delete", sid],
                cwd=str(self.runner_dir),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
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

    def _backoff_delay(self, attempt: int) -> float:
        base = BACKOFF_SCHEDULE_S[min(attempt, len(BACKOFF_SCHEDULE_S) - 1)]
        with self._lock:
            jitter = self._rng.uniform(0.5, 1.0)
        return round(base * jitter, 3)

    def _build_cmd(self, prompt: str, sid: Optional[str]) -> Tuple[List[str], Optional[Path]]:
        cmd = [
            "cmd", "/c", "opencode", "run",
            "--archived",
            "-m", self.model,
            "--format", "json",
        ]
        cmd.extend(build_opencode_server_args(self.server_url))
        if sid:
            cmd.extend(["--session", sid])
        # Use --file for multiline or very long prompts so `cmd /c` never truncates argv
        temp_file: Optional[Path] = None
        if "\n" in prompt or len(prompt) > 3500:
            fd, tmp_name = tempfile.mkstemp(prefix="m2x_subq_", suffix=".txt", dir=str(self.runner_dir))
            temp_file = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(prompt)
            cmd.extend(["--file", str(temp_file), "Follow the instructions in the attached file exactly. Output ONLY the requested JSON object."])
        else:
            cmd.append(prompt)
        return cmd, temp_file

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        """Call `subq-savant-1.4-free` with session caching, adaptive throttling, and backoff."""
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self.breaker.wait_if_open()
            self.semaphore.acquire()
            temp_file: Optional[Path] = None
            try:
                sid, turns = self._get_session()
                cmd, temp_file = self._build_cmd(prompt, sid)
                t0 = time.monotonic()
                proc = self._runner_fn(
                    cmd,
                    cwd=str(self.runner_dir),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                )
                dt = time.monotonic() - t0
                final_text, new_sid, tokens, other_models = parse_opencode_ndjson(
                    proc.stdout, expected_model=self.model
                )
                cache_obj = tokens.get("cache") or {}
                uncached_in = int(tokens.get("input") or 0)
                cache_read = int(cache_obj.get("read") or 0)
                cache_write = int(cache_obj.get("write") or 0)
                out_tok = int(tokens.get("output") or 0)

                with self._lock:
                    self.calls_total += 1
                    self.latencies_s.append(dt)
                    if not sid:
                        self.sessions_created += 1
                    self.total_input_tokens += uncached_in + cache_read
                    self.total_cache_read_tokens += cache_read
                    self.total_cache_write_tokens += cache_write
                    self.total_output_tokens += out_tok
                    for om in other_models:
                        if om not in self.aux_model_leaks:
                            self.aux_model_leaks.append(om)

                if other_models:
                    raise RuntimeError(f"aux_model_leak_detected: {other_models}")

                if proc.returncode != 0 and not final_text:
                    old_sid = sid or new_sid
                    self._tls.session_id = None
                    self._tls.session_turns = 0
                    self._delete_session(old_sid)
                    err_msg = (proc.stderr or proc.stdout or "").strip()[:280]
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
                self.semaphore.record_success()
                self.breaker.record_success()
                return parsed
            except Exception as exc:
                last_err = exc
                is_throttle = isinstance(exc, subprocess.TimeoutExpired) or bool(_RATE_LIMIT_RE.search(str(exc)))
                with self._lock:
                    self.calls_failed += 1
                    if is_throttle:
                        self.rate_limit_hits += 1
                if is_throttle:
                    self.semaphore.record_throttle()
                self.breaker.record_failure()
                if attempt < self.max_retries:
                    delay = self._backoff_delay(attempt)
                    time.sleep(delay)
            finally:
                self.semaphore.release()
                if temp_file is not None:
                    try:
                        temp_file.unlink(missing_ok=True)
                    except OSError:
                        pass
        raise RuntimeError(f"SubqClient failed after {self.max_retries + 1} attempts: {last_err}")

    def stats(self, elapsed_wall_s: float) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_s)
            inp = self.total_input_tokens
            cread = self.total_cache_read_tokens
            p50 = round(statistics.median(lats), 3) if lats else 0.0
            p95 = round(lats[min(len(lats) - 1, int(math.ceil(0.95 * len(lats))) - 1)], 3) if lats else 0.0
            return {
                "model": self.model,
                "runner_dir": str(self.runner_dir),
                "server_url": self.server_url,
                "calls_total": self.calls_total,
                "calls_ok": self.calls_ok,
                "calls_failed": self.calls_failed,
                "rate_limit_hits": self.rate_limit_hits,
                "sessions_created": self.sessions_created,
                "aux_model_leaks": list(self.aux_model_leaks),
                "input_tokens": inp,
                "cache_read_tokens": cread,
                "cache_write_tokens": self.total_cache_write_tokens,
                "output_tokens": self.total_output_tokens,
                "cache_hit_pct": round(100.0 * cread / max(1, inp), 2) if inp else 0.0,
                "latency_p50_s": p50,
                "latency_p95_s": p95,
                "wall_s": round(max(0.001, elapsed_wall_s), 3),
                "semaphore": self.semaphore.snapshot(),
                "breaker_trips": self.breaker.trips,
            }


# ---------------------------------------------------------------------------
# 5. Append-Only Shard JSONL Checkpoint / Resume
# ---------------------------------------------------------------------------


class ShardWriter:
    """Append-only shard JSONL writer with zero-duplicate resume on `id` + trajectory SHA-256."""

    def __init__(self, out_dir: Path, shard_id: int = 0) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_path = self.out_dir / f"shard_{int(shard_id):03d}.jsonl"
        self._lock = threading.Lock()
        self.seen_ids: Set[str] = set()
        self.seen_traj_fps: Set[str] = set()
        self.reloaded_count = 0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.shard_path.exists():
            return
        with self.shard_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                rid = rec.get("id")
                if rid:
                    self.seen_ids.add(str(rid))
                fp = canonical_trajectory_fingerprint(rec)["trajectory_sha256"]
                self.seen_traj_fps.add(fp)
                self.reloaded_count += 1

    def has_id(self, rec_id: str) -> bool:
        with self._lock:
            return str(rec_id) in self.seen_ids

    def append(self, rec: Dict[str, Any]) -> bool:
        """Append `rec` if neither `id` nor trajectory SHA-256 was already written. Flushes immediately."""
        rid = str(rec.get("id") or "")
        fp = canonical_trajectory_fingerprint(rec)["trajectory_sha256"]
        with self._lock:
            if (rid and rid in self.seen_ids) or fp in self.seen_traj_fps:
                return False
            with self.shard_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if rid:
                self.seen_ids.add(rid)
            self.seen_traj_fps.add(fp)
            return True

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.shard_path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.shard_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
        return rows


# ---------------------------------------------------------------------------
# 6. 3-Stage Deterministic Hard Gate (`parse.js` + `World.do` + Decontam)
# ---------------------------------------------------------------------------


def validate_dsl_js_batch(segments: Sequence[str], *, root: Path = ROOT) -> Tuple[List[bool], List[str]]:
    """Batch-validate DSL segment lines with Node `dsl/parse.js::parseSegment`."""
    if not segments:
        return [], []
    js_code = r"""
const fs = require('fs');
const { parseSegment } = require('./dsl/parse.js');
const lines = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = lines.map(l => {
  const p = parseSegment(l, null);
  return { ok: !!p.ok, error: p.ok ? '' : String(p.error || 'parse_error') };
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", js_code],
        cwd=str(root),
        input=json.dumps(list(segments), ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"dsl/parse.js batch check failed: {proc.stderr or proc.stdout}")
    results = json.loads(proc.stdout)
    return [bool(r["ok"]) for r in results], [str(r["error"]) for r in results]


def _extract_dsl_segments(rec: Dict[str, Any]) -> List[str]:
    if isinstance(rec.get("act_line"), str) and rec["act_line"].strip():
        return [rec["act_line"].strip()]
    texts: List[str] = []
    if isinstance(rec.get("stream"), list):
        texts.extend(str(x) for x in rec["stream"])
    elif isinstance(rec.get("text"), str):
        texts.extend(rec["text"].splitlines())
    elif isinstance(rec.get("chosen"), str):
        texts.extend(rec["chosen"].splitlines())
    return [
        line.strip()
        for line in texts
        if line.strip().startswith(("<act>", "<meta>", "<q>"))
    ]


def verify_rust_world_record(
    rec: Dict[str, Any],
    *,
    forbidden_causes: Sequence[str] = ("invalid", "tool_too_weak", "place_missing_item", "give_missing_item"),
) -> Tuple[bool, str]:
    """Execute a record's `world_setup` + DSL segment(s) in real Rust `sim/m2x.World.do()`."""
    from m2x import World  # local import so pure-mock tests stay fast

    seed = int(rec.get("seed", 453050))
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        return False, f"invalid_train_seed:{seed}"
    w = World(seed=seed)
    for cmd in rec.get("world_setup") or []:
        if isinstance(cmd, dict) and "cmd" in cmd:
            if cmd["cmd"] == "setblock_rel":
                px, py, pz = w.state()["pos"]
                dx, dy, dz = cmd["offset"]
                w.setup(cmd="setblock", pos=[px + dx, py + dy, pz + dz], block=cmd["block"])
            else:
                w.setup(**cmd)
    segs = _extract_dsl_segments(rec)
    if not segs:
        return False, "no_dsl_segments"
    bad_causes = {c.lower() for c in forbidden_causes}
    for seg in segs:
        res_lines = w.do(seg)
        res_head = res_lines[0] if res_lines else ""
        if res_head.startswith("<res> invalid"):
            return False, f"rust_invalid:{res_head}"
        low = res_head.lower()
        for bc in bad_causes:
            if bc in low and res_head.startswith(("<res> failed", "<res> partial")):
                return False, f"rust_forbidden_cause:{bc}:{res_head}"
    return True, "ok"


def run_three_stage_gate(
    records: Sequence[Dict[str, Any]],
    *,
    index: Optional[DecontaminationIndex] = None,
    fail_on_leak: bool = True,
    deduplicate: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run Node `parse.js` -> Rust `World.do` -> `DecontaminationIndex` gate."""
    idx = index if index is not None else DecontaminationIndex(root=ROOT)
    stage_reasons: Counter[str] = Counter()

    # Stage 1: Node dsl/parse.js batch check
    seg_owners: List[Tuple[int, str]] = []
    for i, rec in enumerate(records):
        segs = _extract_dsl_segments(rec)
        if not segs:
            stage_reasons["stage1_no_dsl"] += 1
        for s in segs:
            seg_owners.append((i, s))
    oks, errs = validate_dsl_js_batch([s for _, s in seg_owners]) if seg_owners else ([], [])
    bad_stage1: Set[int] = set()
    for (rec_idx, _seg), ok, err in zip(seg_owners, oks, errs):
        if not ok:
            bad_stage1.add(rec_idx)
            stage_reasons[f"stage1_parse_js:{err[:40]}"] += 1
    after_s1 = [r for i, r in enumerate(records) if i not in bad_stage1 and _extract_dsl_segments(r)]

    # Stage 2: Real Rust World.do execution
    after_s2: List[Dict[str, Any]] = []
    for rec in after_s1:
        ok, msg = verify_rust_world_record(rec)
        if not ok:
            stage_reasons[f"stage2_{msg.split(':', 1)[0]}"] += 1
            continue
        after_s2.append(rec)

    # Stage 3: DecontaminationIndex + dedup
    accepted, quarantined, decontam_report = idx.admit_corpus(after_s2, deduplicate=deduplicate)
    bench_leaks = sum(
        cnt for reason, cnt in decontam_report["reason_counts"].items() if not reason.startswith("intra_corpus_")
    )
    report = {
        "input_count": len(records),
        "after_stage1_parse_js": len(after_s1),
        "after_stage2_rust_world": len(after_s2),
        "after_stage3_decontam": len(accepted),
        "quarantined_stage3": len(quarantined),
        "bench_leaks": bench_leaks,
        "stage_reasons": dict(stage_reasons.most_common()),
        "decontam_reason_counts": decontam_report["reason_counts"],
    }
    if fail_on_leak and bench_leaks > 0:
        raise RuntimeError(f"Decontamination gate FAILED with {bench_leaks} bench leaks: {decontam_report['reason_counts']}")
    return accepted, report


# ---------------------------------------------------------------------------
# 7. Smoke Test Builder (5 tiny grounded pre-check tasks on unused SFT seeds)
# ---------------------------------------------------------------------------


SYSTEM_PREFIX = (
    "You are generating ONE grounded Minecraft 1.21.11 assistant micro-turn in strict JSON. "
    "Rules: (1) Only reference items present in the given inventory. "
    "(2) Output ONLY a JSON object with keys {\"think\": \"...\", \"say\": \"...\", \"act\": \"<act> ...\"}. "
    "(3) Keep think <= 18 words, say <= 14 words, and copy the exact valid DSL action provided."
)


def build_smoke_tasks(n: int = 5, seed_base: int = 453050) -> List[Dict[str, Any]]:
    specs = [
        ("oak_log", 4, "oak_planks", 4, "<act> craft oak_planks n=4 expect: have(oak_planks)>=+4 in 10s"),
        ("cobblestone", 8, "stone_pickaxe", 1, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 12s"),
        ("oak_planks", 6, "stick", 4, "<act> craft stick n=4 expect: have(stick)>=+4 in 10s"),
        ("raw_iron", 3, "iron_ingot", 3, "<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 35s"),
        ("cobblestone", 4, "furnace", 1, "<act> craft furnace expect: have(furnace)>=+1 in 12s"),
    ]
    tasks: List[Dict[str, Any]] = []
    for i in range(n):
        seed = seed_base + i
        if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
            raise ValueError(f"Smoke seed invalid: {seed}")
        player = SAFE_TRAIN_PLAYERS[i % len(SAFE_TRAIN_PLAYERS)]
        mat, mat_n, out_item, out_n, act_line = specs[i % len(specs)]
        setup = [
            {"cmd": "spawning", "on": False},
            {"cmd": "time", "t": 2000 + i * 200},
            {"cmd": "give", "item": mat, "n": max(mat_n, 8)},
            {"cmd": "give", "item": "stick", "n": 4},
            {"cmd": "give", "item": "coal", "n": 4},
            {"cmd": "give", "item": "crafting_table", "n": 1},
            {"cmd": "give", "item": "furnace", "n": 1},
        ]
        # Note: crafting_table / furnace must be placed in world for table craft / smelt
        if out_item in ("stone_pickaxe", "furnace"):
            setup.append({"cmd": "setblock_rel", "offset": [1, 0, 0], "block": "crafting_table"})
        if out_item == "iron_ingot":
            setup.append({"cmd": "setblock_rel", "offset": [1, 0, 0], "block": "furnace"})
        prompt = (
            f"{SYSTEM_PREFIX}\n"
            f"TASK: player={player}, have {mat}={max(mat_n, 8)}, stick=4, coal=4. "
            f"Goal: produce {out_n} {out_item}. Required DSL: {act_line}"
        )
        tasks.append({
            "id": f"subq_smoke_{seed}",
            "seed": seed,
            "cluster_id": f"smoke_{out_item}_{seed}",
            "player": player,
            "world_setup": setup,
            "act_line": act_line,
            "prompt": prompt,
        })
    return tasks


def run_factory(
    tasks: Sequence[Dict[str, Any]],
    *,
    out_dir: Path,
    shard_id: int = 0,
    workers: int = 2,
    model: str = DEFAULT_MODEL,
    runner_dir: Optional[Path] = None,
    server_url: Optional[str] = None,
    resume: bool = True,
    fail_on_leak: bool = True,
) -> Dict[str, Any]:
    """Execute tasks with checkpoint/resume, `SubqClient`, and 3-stage deterministic gate."""
    out_dir = Path(out_dir)
    writer = ShardWriter(out_dir, shard_id=shard_id)
    pending = [t for t in tasks if not (resume and writer.has_id(t["id"]))]
    skipped_resume = len(tasks) - len(pending)

    t0 = time.monotonic()
    client = SubqClient(
        model=model,
        runner_dir=runner_dir,
        server_url=server_url,
        init_concurrency=min(6, max(2, workers)),
    )
    produced = 0
    errors: List[str] = []

    def _work(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        obj = client.generate_json(task["prompt"])
        think = str(obj.get("think", "")).strip()
        say = str(obj.get("say", "")).strip()
        act = str(obj.get("act", "")).strip() or task["act_line"]
        if not act.startswith("<act>"):
            act = task["act_line"]
        stream = [
            f"<chat {task['player']}> prepare {task['id'].split('_')[-1]}",
            f"<think> {think}" if think else "<think> inventaire verifie",
            f"<say> {say}" if say else "<say> Je lance ca.",
            act,
            "<eot>",
        ]
        rec = {
            "id": task["id"],
            "seed": task["seed"],
            "cluster_id": task["cluster_id"],
            "actors": [task["player"]],
            "world_setup": task["world_setup"],
            "act_line": act,
            "stream": stream,
            "source": "subq_factory_v9",
        }
        return rec

    try:
        if workers <= 1:
            for t in pending:
                try:
                    rec = _work(t)
                    if rec and writer.append(rec):
                        produced += 1
                except Exception as exc:
                    errors.append(f"{t['id']}: {exc}")
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_work, t): t for t in pending}
                for fut in concurrent.futures.as_completed(futs):
                    t = futs[fut]
                    try:
                        rec = fut.result()
                        if rec and writer.append(rec):
                            produced += 1
                    except Exception as exc:
                        errors.append(f"{t['id']}: {exc}")
    finally:
        elapsed = time.monotonic() - t0
        client.close()

    all_rows = writer.read_all()
    accepted, gate_report = run_three_stage_gate(all_rows, fail_on_leak=fail_on_leak, deduplicate=True)
    clean_path = out_dir / f"shard_{int(shard_id):03d}.accepted.jsonl"
    with clean_path.open("w", encoding="utf-8") as fh:
        for r in accepted:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    runner_check = verify_no_aux_model_leaks(client.runner_dir, expected_model=model)
    summary = {
        "shard_path": str(writer.shard_path),
        "accepted_path": str(clean_path),
        "tasks_total": len(tasks),
        "skipped_resume": skipped_resume,
        "reloaded_existing": writer.reloaded_count,
        "produced_new": produced,
        "errors_count": len(errors),
        "errors_sample": errors[:5],
        "runner_check": runner_check,
        "client_stats": client.stats(elapsed),
        "gate_report": gate_report,
    }
    report_path = out_dir / f"shard_{int(shard_id):03d}.report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v9 subq-savant-1.4-free Data Factory")
    ap.add_argument("--smoke", type=int, default=0, help="Run N synthetic smoke tasks")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "subq_smoke_v9")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="Workers (use 1 in smoke to maximize single-session cache hit)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--runner-dir", type=Path, default=DEFAULT_RUNNER_DIR)
    ap.add_argument("--server", default=None, help="Optional shared `opencode serve` URL (e.g. http://127.0.0.1:4096)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--fail-on-leak", action="store_true", default=True)
    ap.add_argument("--gate-only", type=Path, default=None, help="Run 3-stage gate on an existing JSONL file")
    args = ap.parse_args(argv)

    if args.gate_only is not None:
        rows = [json.loads(l) for l in args.gate_only.read_text(encoding="utf-8").splitlines() if l.strip()]
        _, rep = run_three_stage_gate(rows, fail_on_leak=args.fail_on_leak)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.smoke > 0:
        tasks = build_smoke_tasks(args.smoke)
        summary = run_factory(
            tasks,
            out_dir=args.out_dir,
            shard_id=args.shard,
            workers=args.workers,
            model=args.model,
            runner_dir=args.runner_dir,
            server_url=args.server,
            resume=not args.no_resume,
            fail_on_leak=args.fail_on_leak,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary["errors_count"] == 0 and summary["gate_report"]["bench_leaks"] == 0 else 1

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
