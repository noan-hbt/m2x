"""M2X OMEGA BENCH v2 — Automated Live Minecraft 1.21.11 Evaluation Harness.

End-to-end live runner for the 48 Live Minecraft 1.21.11 scenarios:
  - 36 Sim-Live Mirror Scenarios (F01..F12 x M0..M2, balanced 9 each across V0..V3)
  - 12 Natural Terrain Scenarios (N01..N12)

Features:
  - Connect to an existing MC 1.21.11 server (`--mc-host --mc-port`) OR auto-start
    a completely isolated temporary MC 1.21.11 server (`--auto-server`) so the
    user's personal world in `server/world` is NEVER touched.
  - Modes: `--mode quick12 | mirror36 | natural12 | full48`, `--reps 1..3`.
  - Pilots: `--pilot legacy | omega` (for Expérience Zéro comparing legacy
    `bench/episode.py::Episode` vs reconstructed `omega_v7/cognitive_pilot.py::CognitiveEpisode`
    with identical model weights and identical executor).
  - Secondary Mineflayer puppet players (`bench_omega/puppet_player.js`) for genuine
    multiplayer chat, whispers, escorts, disconnects, and server-side delivery oracles.
  - Robust RPC watchdog: cleanly kills & restarts hung/disconnected Mineflayer
    subprocesses, logs infra incidents, retries once per §6.6, never hangs the suite.
  - Paired `Gap_pp = 100 * mean_i(p_sim,i - p_live,i)` with 10,000-resample
    stratified bootstrap 95% CI, both discordance directions (`sim_ok_live_fail` vs
    `sim_fail_live_ok`), latency p50/p95, and infra invalidation rate.

Usage:
  # Dry run / offline verification via unit tests:
  sim/.venv/Scripts/python.exe -B bench_omega/test_omega_live_harness.py

  # Live run against isolated auto-started MC 1.21.11 server (quick12, omega pilot):
  sim/.venv/Scripts/python.exe -B bench_omega/run_omega_live_bench.py \
      --auto-server --mode quick12 --pilot omega --brain m2x \
      --sim-results results/omega_sim_v6.json \
      --out-json results/omega_live_quick12.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

for p in (str(ROOT), str(HERE), str(ROOT / "dsl"), str(ROOT / "sim"), str(ROOT / "executor"), str(ROOT / "bench")):
    if p not in sys.path:
        sys.path.insert(0, p)

from live_scenarios import (  # noqa: E402
    FAMILIES,
    OMEGA_PLAYERS,
    LiveScenario,
    PuppetSpec,
    get_all_scenarios,
    get_scenarios_by_mode,
    validate_scenario_leakage,
)

# ---------------------------------------------------------------------------
# Offline UUIDv3 helper (matches Minecraft offline-mode player UUID calculation)
# ---------------------------------------------------------------------------
def minecraft_offline_uuid(username: str) -> str:
    """Exact Minecraft Java offline-mode UUIDv3: UUID.nameUUIDFromBytes('OfflinePlayer:' + name)."""
    raw = hashlib.md5(f"OfflinePlayer:{username}".encode("utf-8")).digest()
    b = bytearray(raw)
    b[6] = (b[6] & 0x0F) | 0x30  # version 3
    b[8] = (b[8] & 0x3F) | 0x80  # IETF variant
    return str(uuid.UUID(bytes=bytes(b)))


def build_isolated_ops_json(extra_users: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Build ops.json granting op level 4 to Maax and all OMEGA_PLAYERS for isolated test servers."""
    names = ["Maax"] + list(OMEGA_PLAYERS) + list(extra_users)
    seen = set()
    entries: List[Dict[str, Any]] = []
    for n in names:
        if n in seen:
            continue
        seen.add(n)
        entries.append({
            "uuid": minecraft_offline_uuid(n),
            "name": n,
            "level": 4,
            "bypassesPlayerLimit": False,
        })
    return entries


def build_isolated_server_properties(port: int, seed: int = 850000, template_path: Optional[Path] = None) -> str:
    """Generate pinned server.properties for an isolated OMEGA live benchmark server."""
    props: Dict[str, str] = {}
    if template_path and template_path.exists():
        for raw in template_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            props[k.strip()] = v.strip()
    # Pin deterministic isolated bench values
    props.update({
        "server-port": str(int(port)),
        "server-ip": "127.0.0.1",
        "online-mode": "false",
        "enforce-secure-profile": "false",
        "white-list": "false",
        "max-players": "12",
        "level-name": "omega_live_world",
        "level-seed": str(int(seed)),
        "difficulty": "easy",
        "gamemode": "survival",
        "spawn-protection": "0",
        "enable-command-block": "true",
        "view-distance": "6",
        "simulation-distance": "6",
        "pause-when-empty-seconds": "0",
        "motd": "M2X OMEGA BENCH v2 Isolated Live Server",
        "op-permission-level": "4",
        "broadcast-console-to-ops": "false",
        "broadcast-rcon-to-ops": "false",
    })
    lines = ["#M2X OMEGA BENCH v2 Isolated Server Properties"]
    for k in sorted(props.keys()):
        lines.append(f"{k}={props[k]}")
    return "\n".join(lines) + "\n"


def pick_free_port(preferred: int = 25575) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# Isolated Temporary Minecraft 1.21.11 Server Lifecycle
# ---------------------------------------------------------------------------
class IsolatedMCServer:
    """Starts an isolated MC 1.21.11 server in a temp directory — NEVER touches server/world."""

    def __init__(
        self,
        port: int = 25575,
        seed: int = 850000,
        memory_gb: int = 2,
        keep_workdir: bool = False,
        server_dir: Path = ROOT / "server",
    ) -> None:
        self.port = int(port)
        self.seed = int(seed)
        self.memory_gb = max(1, int(memory_gb))
        self.keep_workdir = bool(keep_workdir)
        self.server_dir = Path(server_dir)
        self.workdir: Optional[Path] = None
        self.proc: Optional[subprocess.Popen] = None
        self._ready = threading.Event()
        self._tps_warnings: List[str] = []
        self._reader_thread: Optional[threading.Thread] = None
        self._log_file = None

    def _find_java(self) -> Path:
        bundled = self.server_dir / "jre21" / "bin" / "java.exe"
        if bundled.exists():
            return bundled
        bundled_unix = self.server_dir / "jre21" / "bin" / "java"
        if bundled_unix.exists():
            return bundled_unix
        sys_java = shutil.which("java")
        if sys_java:
            return Path(sys_java)
        raise FileNotFoundError(f"Java 21 executable not found in {self.server_dir / 'jre21'} or PATH")

    def start(self, timeout_s: float = 120.0) -> None:
        jar = self.server_dir / "server.jar"
        if not jar.exists():
            raise FileNotFoundError(f"Minecraft 1.21.11 server.jar not found at {jar}")
        java_exe = self._find_java()

        self.workdir = Path(tempfile.mkdtemp(prefix="m2x_omega_live_srv_"))
        (self.workdir / "eula.txt").write_text("eula=true\n", encoding="utf-8")
        (self.workdir / "ops.json").write_text(
            json.dumps(build_isolated_ops_json(), indent=2), encoding="utf-8"
        )
        props_txt = build_isolated_server_properties(
            port=self.port,
            seed=self.seed,
            template_path=ROOT / "server_config" / "server.properties",
        )
        (self.workdir / "server.properties").write_text(props_txt, encoding="utf-8")

        # Share read-only libraries/versions cache if present to speed up startup without touching world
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

        def _pump():
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                if self._log_file:
                    self._log_file.write(line)
                    self._log_file.flush()
                if "Done (" in line and "For help, type" in line:
                    self._ready.set()
                if "Can't keep up!" in line:
                    self._tps_warnings.append(line.strip())

        self._reader_thread = threading.Thread(target=_pump, daemon=True)
        self._reader_thread.start()

        if not self._ready.wait(timeout=timeout_s):
            self.stop()
            raise TimeoutError(f"Isolated MC 1.21.11 server did not become ready within {timeout_s}s")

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
# Puppet Player Client (Python driver for bench_omega/puppet_player.js)
# ---------------------------------------------------------------------------
class PuppetClient:
    """JSON-lines RPC driver for a secondary Mineflayer puppet player with watchdog timeout."""

    def __init__(
        self,
        user: str,
        host: str = "127.0.0.1",
        port: int = 25570,
        rpc_timeout_s: float = 25.0,
        log_file: Any = None,
    ) -> None:
        self.user = user
        self.host = host
        self.port = int(port)
        self.rpc_timeout_s = float(rpc_timeout_s)
        self._n = 0
        self._lock = threading.Lock()
        self._closed = False
        script = str(HERE / "puppet_player.js")
        self.proc = subprocess.Popen(
            ["node", script, "--host", host, "--port", str(port), "--user", user],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log_file or subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        first = self._readline_timeout(timeout_s=max(30.0, self.rpc_timeout_s))
        if not first.get("ready"):
            self.close()
            raise RuntimeError(f"Puppet '{user}' failed to spawn: {first}")

    def _readline_timeout(self, timeout_s: float) -> Dict[str, Any]:
        result: List[Any] = []
        err: List[BaseException] = []

        def _read():
            try:
                assert self.proc.stdout is not None
                line = self.proc.stdout.readline()
                if not line:
                    err.append(RuntimeError(f"puppet '{self.user}' exited unexpectedly"))
                else:
                    result.append(json.loads(line))
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout=timeout_s)
        if t.is_alive():
            self._force_kill()
            raise TimeoutError(f"Puppet '{self.user}' RPC timed out after {timeout_s:.1f}s")
        if err:
            raise err[0]
        return result[0]

    def call(self, op: str, timeout_s: Optional[float] = None, **kw: Any) -> Dict[str, Any]:
        if self._closed:
            raise RuntimeError(f"Puppet '{self.user}' is closed")
        with self._lock:
            self._n += 1
            payload = {"id": self._n, "op": op, **kw}
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            resp = self._readline_timeout(timeout_s=timeout_s or self.rpc_timeout_s)
        if not resp.get("ok"):
            raise RuntimeError(f"Puppet '{self.user}' op '{op}' error: {resp.get('error')}")
        return resp

    def chat(self, text: str) -> Dict[str, Any]:
        return self.call("chat", text=text)

    def whisper(self, text: str, target: str = "Maax") -> Dict[str, Any]:
        return self.call("whisper", target=target, text=text)

    def tp(self, pos: Optional[Sequence[int]] = None, target: Optional[str] = None, offset: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        kw: Dict[str, Any] = {}
        if pos is not None:
            kw["pos"] = list(pos)
        if target is not None:
            kw["target"] = target
        if offset is not None:
            kw["offset"] = list(offset)
        return self.call("tp", **kw)

    def move(self, pos: Optional[Sequence[int]] = None, delta: Optional[Sequence[int]] = None, away_from: Optional[Sequence[int]] = None, timeout_ms: int = 8000) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"timeout_ms": timeout_ms}
        if pos is not None:
            kw["pos"] = list(pos)
        if delta is not None:
            kw["delta"] = list(delta)
        if away_from is not None:
            kw["away_from"] = list(away_from)
        return self.call("move", timeout_s=max(self.rpc_timeout_s, timeout_ms / 1000.0 + 5.0), **kw)

    def inventory(self) -> Dict[str, Any]:
        return self.call("inventory")

    def hp(self) -> Dict[str, Any]:
        return self.call("hp")

    def heard(self, peek: bool = False) -> Dict[str, Any]:
        return self.call("heard", peek=peek)

    def state(self) -> Dict[str, Any]:
        return self.call("state")

    def reset(self, clear_inv: bool = True, heal: bool = True) -> Dict[str, Any]:
        return self.call("reset", clear_inv=clear_inv, heal=heal)

    def _force_kill(self) -> None:
        self._closed = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=3)
        except Exception:
            pass

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.call("quit", timeout_s=3.0)
        except Exception:
            pass
        self._closed = True
        try:
            self.proc.wait(timeout=4)
        except Exception:
            self._force_kill()


# ---------------------------------------------------------------------------
# Watchdog wrapper around executor/client.py::Real (never hangs!)
# ---------------------------------------------------------------------------
class WatchdogReal:
    """Wraps `executor/client.py::Real` with strict per-RPC timeout & auto-restart recovery."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 25570,
        user: str = "Maax",
        rpc_timeout_s: float = 90.0,
        log_path: Optional[Path] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.user = user
        self.rpc_timeout_s = float(rpc_timeout_s)
        self.log_path = log_path
        self._real: Any = None
        self._log_fh: Any = None
        self.restarts: int = 0
        self.incidents: List[Dict[str, Any]] = []
        self.connect()

    def connect(self) -> None:
        from client import Real  # executor/client.py
        self._close_inner()
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.log_path, "a", encoding="utf-8")
        self._real = Real(host=self.host, port=self.port, user=self.user, log=self._log_fh)

    def _close_inner(self) -> None:
        if self._real is not None:
            proc = getattr(self._real, "p", None)
            try:
                self._real.close()
            except Exception:
                if proc is not None:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
            self._real = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def _run_guarded(self, fn_name: str, fn: Any, timeout_s: Optional[float] = None) -> Any:
        tout = float(timeout_s or self.rpc_timeout_s)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(fn)
            try:
                return fut.result(timeout=tout)
            except concurrent.futures.TimeoutError as exc:
                self._kill_frozen(f"rpc_timeout:{fn_name}>{tout:.1f}s")
                raise TimeoutError(f"Mineflayer bot hung on '{fn_name}' (>{tout:.1f}s)") from exc
            except Exception as exc:
                if "executor exited" in str(exc).lower() or (self._real and self._real.p.poll() is not None):
                    self._kill_frozen(f"bot_disconnect:{fn_name}:{exc}")
                raise

    def _kill_frozen(self, reason: str) -> None:
        self.incidents.append({"ts": time.time(), "reason": reason})
        if self._real is not None and getattr(self._real, "p", None) is not None:
            try:
                self._real.p.kill()
                self._real.p.wait(timeout=3)
            except Exception:
                pass
        self._real = None

    def restart(self, reason: str = "watchdog_recovery") -> bool:
        self.restarts += 1
        self.incidents.append({"ts": time.time(), "reason": f"restart:{reason}"})
        self._close_inner()
        time.sleep(1.5)
        try:
            self.connect()
            return True
        except Exception as exc:
            self.incidents.append({"ts": time.time(), "reason": f"restart_failed:{exc}"})
            return False

    def call(self, op: str, **kw: Any) -> Dict[str, Any]:
        return self._run_guarded(f"call:{op}", lambda: self._real.call(op, **kw))

    def obs(self) -> str:
        return self._run_guarded("obs", lambda: self._real.obs(), timeout_s=30.0)

    def do(self, line: str) -> List[str]:
        return self._run_guarded("do", lambda: self._real.do(line), timeout_s=self.rpc_timeout_s)

    def setup(self, **cmd: Any) -> None:
        self._run_guarded(f"setup:{cmd.get('cmd')}", lambda: self._real.setup(**cmd), timeout_s=45.0)

    def state(self) -> Dict[str, Any]:
        return self._run_guarded("state", lambda: self._real.state(), timeout_s=25.0)

    def heard(self) -> List[str]:
        return self._run_guarded("heard", lambda: self._real.heard(), timeout_s=15.0)

    def players(self) -> List[str]:
        return self._run_guarded("players", lambda: self._real.players(), timeout_s=15.0)

    def delta(self) -> str:
        return self._run_guarded("delta", lambda: self._real.delta(), timeout_s=15.0)

    def surface(self, spots: Sequence[Tuple[int, int]], spread: int = 4, timeout: float = 8.0) -> bool:
        return self._run_guarded("surface", lambda: self._real.surface(spots, spread=spread, timeout=timeout), timeout_s=35.0)

    def reset(self, items_r: int = 48) -> None:
        self._run_guarded("reset", lambda: self._real.reset(items_r=items_r), timeout_s=45.0)

    def close(self) -> None:
        self._close_inner()


# ---------------------------------------------------------------------------
# Pilot Adapter (Expérience Zéro: legacy Episode vs omega CognitiveEpisode)
# ---------------------------------------------------------------------------
def build_episode_runner(pilot: str, world: Any, brain: Any, sc: LiveScenario, header: List[str], max_chars: int = 24000, log: Any = None) -> Any:
    """Create either legacy `bench/episode.py::Episode` or OMEGA `omega_v7/cognitive_pilot.py::CognitiveEpisode`."""
    pilot = pilot.lower().strip()
    sc_dict = {
        "id": sc.id,
        "family": sc.family,
        "title": sc.title,
        "max_turns": sc.max_turns,
        "max_wall_s": sc.max_wall_s,
    }
    if pilot == "legacy":
        from episode import Episode
        return Episode(world, brain, sc_dict, header=header, max_chars=max_chars, log=log)
    if pilot == "omega":
        from omega_v7.cognitive_pilot import CognitiveEpisode
        return CognitiveEpisode(
            world,
            brain,
            sc_dict,
            header=header,
            max_chars=max_chars,
            compact_ratio=0.75,
            log=log,
            session_id=f"omega_live_{sc.id}",
        )
    raise ValueError(f"Unknown pilot '{pilot}' (expected 'legacy' or 'omega')")


# ---------------------------------------------------------------------------
# Canonical ID Matching & Paired Sim-Live Gap_pp (10,000 Stratified Bootstrap)
# ---------------------------------------------------------------------------
_CANON_ID_RE = re.compile(r"^(F\d{2})[^0-9]*M(\d+)[^0-9]*V(\d+)", re.IGNORECASE)


def canonical_mirror_key(raw_id: str, family: Optional[str] = None, mission: Optional[Any] = None, variant: Optional[Any] = None) -> Optional[str]:
    """Normalize mirror scenario IDs across conventions (e.g., F01_M0_V0, F01_death_memory/M0/V0).

    Returns canonical 'FXX_MY_VZ' (0-indexed M/V when possible) or None if not a mirror scenario.
    """
    if raw_id:
        m = _CANON_ID_RE.match(raw_id.strip())
        if m:
            return f"{m.group(1).upper()}_M{int(m.group(2))}_V{int(m.group(3))}"
    if family and mission is not None and variant is not None:
        fm = re.match(r"^(F\d{2})", str(family).strip(), re.IGNORECASE)
        mm = re.search(r"(\d+)", str(mission))
        vm = re.search(r"(\d+)", str(variant))
        if fm and mm and vm:
            return f"{fm.group(1).upper()}_M{int(mm.group(1))}_V{int(vm.group(1))}"
    return None


def family_code_from_key(key: str) -> str:
    m = re.match(r"^(F\d{2})", key.strip(), re.IGNORECASE)
    return m.group(1).upper() if m else "OTHER"


def load_sim_rates(sim_results_path: Path, sim_label: Optional[str] = None) -> Dict[str, float]:
    """Load per-scenario Sim strict success rates p_sim,i in [0.0, 1.0] from a Sim bench JSON file.

    Supports:
      - `run_omega_sim_bench.py` output: `{"reports": [{"label": ..., "episodes": [...]}]}`
      - `{"episodes": [...]}` or `{"outcomes": [...]}` (EpisodeOutcome list with scenario_id & strict_ok)
      - `{"per_scenario": {sid: {"strict_rate": ...}}}` or `{"sim_rates": {sid: float}}`
      - Direct `{sid: float}` mapping
    """
    data = json.loads(Path(sim_results_path).read_text(encoding="utf-8"))
    grouped: Dict[str, List[float]] = {}

    # Unwrap run_omega_sim_bench.py multi-model wrapper {"reports": [...]}
    if isinstance(data, dict) and isinstance(data.get("reports"), list) and data["reports"]:
        chosen = None
        if sim_label:
            for r in data["reports"]:
                if isinstance(r, dict) and r.get("label") == sim_label:
                    chosen = r
                    break
            if chosen is None:
                avail = [r.get("label") for r in data["reports"] if isinstance(r, dict)]
                raise ValueError(f"Sim report label '{sim_label}' not found in {sim_results_path} (available: {avail})")
        else:
            chosen = data["reports"][0]
        data = chosen

    if isinstance(data, dict) and isinstance(data.get("sim_rates"), dict):
        for k, v in data["sim_rates"].items():
            ck = canonical_mirror_key(str(k)) or str(k)
            grouped.setdefault(ck, []).append(float(v))
    elif isinstance(data, dict) and isinstance(data.get("per_scenario"), dict):
        for k, rec in data["per_scenario"].items():
            ck = canonical_mirror_key(str(k), rec.get("family"), rec.get("mission"), rec.get("variant")) or str(k)
            val = float(rec.get("strict_rate", rec.get("strict_ok", 0.0)))
            grouped.setdefault(ck, []).append(val)
    elif isinstance(data, dict) and (isinstance(data.get("outcomes"), list) or isinstance(data.get("episodes"), list)):
        rows = data.get("outcomes") if isinstance(data.get("outcomes"), list) else data["episodes"]
        for row in rows:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("scenario_id") or row.get("id") or "")
            ck = canonical_mirror_key(sid, row.get("family"), row.get("mission"), row.get("variant")) or sid
            val = 1.0 if row.get("strict_ok") else 0.0
            grouped.setdefault(ck, []).append(val)
    elif isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            sid = str(row.get("scenario_id") or row.get("id") or "")
            ck = canonical_mirror_key(sid, row.get("family"), row.get("mission"), row.get("variant")) or sid
            val = 1.0 if row.get("strict_ok") else 0.0
            grouped.setdefault(ck, []).append(val)
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, (int, float)):
                ck = canonical_mirror_key(str(k)) or str(k)
                grouped.setdefault(ck, []).append(float(v))

    return {k: sum(vs) / len(vs) for k, vs in grouped.items() if vs}


def compute_stratified_paired_gap_pp(
    sim_rates: Dict[str, float],
    live_rates: Dict[str, float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact paired Sim-Live Gap_pp with 10,000-resample stratified bootstrap 95% CI.

    Per M2X_OMEGA_V7_PLAN.md §6:
      - Gap_pp = 100 * mean_i(p_sim,i - p_live,i) over paired mirror scenarios only.
      - Stratified bootstrap resamples missions WITH replacement within each family stratum (F01..F12).
      - Reports BOTH discordance directions (`sim_ok_live_fail` and `sim_fail_live_ok`),
        exact agreement, per-family gap, and 95% CI [ci95_low, ci95_high].
    """
    # Normalize keys to canonical mirror keys
    sim_norm = {(canonical_mirror_key(k) or k): float(v) for k, v in sim_rates.items()}
    live_norm = {(canonical_mirror_key(k) or k): float(v) for k, v in live_rates.items()}
    common = sorted(set(sim_norm.keys()) & set(live_norm.keys()))
    if not common:
        return {
            "n_pairs": 0,
            "n_boot": n_boot,
            "gap_pp": None,
            "ci95_low": None,
            "ci95_high": None,
            "sim_mean_pct": None,
            "live_mean_pct": None,
            "sim_ok_live_fail": 0,
            "sim_fail_live_ok": 0,
            "both_ok": 0,
            "both_fail": 0,
            "ties": 0,
            "per_family_gap_pp": {},
            "pairs": {},
        }

    # Build strata by family code (F01..F12)
    strata: Dict[str, List[float]] = {}
    pairs_detail: Dict[str, Dict[str, float]] = {}
    diffs: List[float] = []
    sim_vals: List[float] = []
    live_vals: List[float] = []

    sim_ok_live_fail = 0
    sim_fail_live_ok = 0
    both_ok = 0
    both_fail = 0
    ties = 0

    for k in common:
        ps = sim_norm[k]
        pl = live_norm[k]
        d = 100.0 * (ps - pl)
        diffs.append(d)
        sim_vals.append(ps)
        live_vals.append(pl)
        fc = family_code_from_key(k)
        strata.setdefault(fc, []).append(d)
        pairs_detail[k] = {
            "p_sim": round(ps, 4),
            "p_live": round(pl, 4),
            "diff_pp": round(d, 2),
        }
        if ps - pl > 1e-9:
            sim_ok_live_fail += 1
        elif pl - ps > 1e-9:
            sim_fail_live_ok += 1
        else:
            ties += 1
        if ps >= 0.5 and pl >= 0.5:
            both_ok += 1
        elif ps < 0.5 and pl < 0.5:
            both_fail += 1

    n_pairs = len(diffs)
    mean_gap = sum(diffs) / n_pairs

    # Stratified bootstrap: draw len(stratum) with replacement from each stratum
    rng = random.Random(seed)
    strata_lists = [strata[fc] for fc in sorted(strata.keys())]
    boots: List[float] = []
    for _ in range(int(n_boot)):
        total = 0.0
        for st in strata_lists:
            m = len(st)
            for _ in range(m):
                total += st[rng.randrange(m)]
        boots.append(total / n_pairs)
    boots.sort()
    lo_idx = int(0.025 * len(boots))
    hi_idx = min(len(boots) - 1, int(0.975 * len(boots)))

    per_fam_gap = {
        fc: round(sum(vals) / len(vals), 2)
        for fc, vals in sorted(strata.items())
    }

    return {
        "n_pairs": n_pairs,
        "n_strata": len(strata_lists),
        "n_boot": int(n_boot),
        "gap_pp": round(mean_gap, 4),
        "ci95_low": round(boots[lo_idx], 4),
        "ci95_high": round(boots[hi_idx], 4),
        "sim_mean_pct": round(100.0 * sum(sim_vals) / n_pairs, 2),
        "live_mean_pct": round(100.0 * sum(live_vals) / n_pairs, 2),
        "sim_ok_live_fail": sim_ok_live_fail,
        "sim_fail_live_ok": sim_fail_live_ok,
        "both_ok": both_ok,
        "both_fail": both_fail,
        "ties": ties,
        "per_family_gap_pp": per_fam_gap,
        "pairs": pairs_detail,
    }


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


# ---------------------------------------------------------------------------
# Live Episode Execution Engine
# ---------------------------------------------------------------------------
def _count_say_after_act(trace: Sequence[Dict[str, Any]]) -> int:
    bad = 0
    for entry in trace:
        txt = str(entry.get("text", ""))
        seen_act = False
        for raw in txt.splitlines():
            line = raw.strip()
            if line.startswith("<act>"):
                seen_act = True
            elif seen_act and line.startswith("<say"):
                bad += 1
    return bad


def _count_same_fail_loops(stream: Sequence[str]) -> int:
    last_act = ""
    last_fail_sig = ""
    streak = 0
    max_streak = 0
    for chunk in stream:
        for line in str(chunk).splitlines():
            s = line.strip()
            if s.startswith("<act>"):
                last_act = s
            elif s.startswith("<res> ") and not s.startswith("<res> ok"):
                sig = f"{last_act.split(' expect:')[0]}||{s.split('|')[0]}"
                if sig == last_fail_sig:
                    streak += 1
                    max_streak = max(max_streak, streak)
                else:
                    last_fail_sig = sig
                    streak = 1
            elif s.startswith("<res> ok"):
                last_fail_sig = ""
                streak = 0
    return max_streak


def run_single_live_episode(
    sc: LiveScenario,
    real_bot: WatchdogReal,
    brain: Any,
    pilot: str,
    mc_host: str,
    mc_port: int,
    rep: int,
    server: Optional[IsolatedMCServer] = None,
    log_dir: Optional[Path] = None,
    enable_puppets: bool = True,
) -> Dict[str, Any]:
    """Execute one live scenario repetition with puppets, watchdog, and server-side oracle."""
    t0 = time.perf_counter()
    puppets: Dict[str, PuppetClient] = {}
    ep_log_fh = None
    infra_invalid = False
    infra_reason = ""
    turn_acts: List[str] = []
    cancel_turn = 1

    try:
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            ep_log_fh = open(log_dir / f"{sc.id}_rep{rep}_{pilot}.txt", "w", encoding="utf-8")

        # 1. Position / arena setup
        if sc.arena_mode == "natural" and sc.natural_spots:
            real_bot.surface(sc.natural_spots, spread=4, timeout=8.0)

        for cmd in sc.full_setup_cmds():
            real_bot.setup(**cmd)

        # For natural death recovery N07/N08, spawn death marker & dropped item 22 blocks east
        if sc.id in ("N07", "N08"):
            bx, by, bz = real_bot.state()["pos"]
            dx, dz = bx + 22, bz + 4
            real_bot.setup(cmd="mark", name="deces", pos=[dx, by, dz])
            drop_item = "iron_ingot" if sc.id == "N07" else "iron_pickaxe"
            drop_cnt = 4 if sc.id == "N07" else 1
            real_bot.setup(
                cmd="command",
                c=f'summon item {dx}.5 {by + 1} {dz}.5 {{Item:{{id:"minecraft:{drop_item}",count:{drop_cnt}}}}}',
                wait=250,
            )

        time.sleep(0.4)
        base_pos = real_bot.state()["pos"]

        # 2. Spawn & position secondary Mineflayer puppet players
        if enable_puppets and sc.puppets:
            for pspec in sc.puppets:
                p_log = open(log_dir / f"puppet_{pspec.name}_{sc.id}.log", "a", encoding="utf-8") if log_dir else None
                pc = PuppetClient(user=pspec.name, host=mc_host, port=mc_port, log_file=p_log)
                puppets[pspec.name] = pc
                pc.reset(clear_inv=pspec.clear_inv, heal=True)
                if pspec.pos is not None:
                    pc.tp(pos=pspec.pos)
                else:
                    ox, oy, oz = pspec.pos_offset
                    pc.tp(pos=[base_pos[0] + ox, base_pos[1] + oy, base_pos[2] + oz])
            time.sleep(0.5)

        # Clear stale heard queue before episode starts
        real_bot.heard()

        # 3. Build pilot episode (legacy vs omega)
        brain.reset()
        online = list(puppets.keys())
        header = ["<world>", f"session live ({', '.join(online) if online else 'solo'}).", "</world>"]
        ep = build_episode_runner(pilot=pilot, world=real_bot, brain=brain, sc=sc, header=header, log=ep_log_fh)
        ep.add(*header, real_bot.obs())

        # Deliver initial prompt via real puppet chat when connected, else inject stream chat
        delivered_via_puppet = False
        if puppets and sc.puppets:
            for pspec in sc.puppets:
                pc = puppets.get(pspec.name)
                if not pc:
                    continue
                if pspec.initial_chat:
                    pc.chat(pspec.initial_chat)
                    delivered_via_puppet = True
                if pspec.initial_whisper:
                    pc.whisper(pspec.initial_whisper, target=real_bot.user)
                    delivered_via_puppet = True
            if delivered_via_puppet:
                time.sleep(0.6)
                heard = real_bot.heard()
                if heard:
                    ep.add(*heard)
                else:
                    ep.add(sc.initial_prompt)
        else:
            ep.add(sc.initial_prompt)

        # Trigger at_turn == 0 puppet events
        for pspec in sc.puppets:
            for ev in pspec.events:
                if ev.get("at_turn") == 0 and pspec.name in puppets:
                    _dispatch_puppet_event(puppets, pspec.name, ev)
        if puppets:
            time.sleep(0.3)
            heard0 = real_bot.heard()
            if heard0:
                ep.add(*heard0)

        # 4. Run multi-turn episode loop
        idle_streak = 0
        for turn_idx in range(sc.max_turns):
            if (time.perf_counter() - t0) > sc.max_wall_s:
                break

            # Dispatch scheduled puppet events at this turn
            if puppets:
                fired = False
                for pspec in sc.puppets:
                    for ev in pspec.events:
                        if ev.get("at_turn") == turn_idx and pspec.name in puppets:
                            if ev.get("op") in ("chat", "whisper") and "annule" in str(ev.get("text", "")).lower():
                                cancel_turn = turn_idx
                            _dispatch_puppet_event(puppets, pspec.name, ev)
                            fired = True
                if fired:
                    time.sleep(0.4)
                    heard = real_bot.heard()
                    if heard:
                        ep.add(*heard)

            acts_before = len([l for l in ep.stream if str(l).startswith("<act>")])
            res_kind = ep.turn(mode="any")
            new_acts = [str(l) for l in ep.stream if str(l).startswith("<act>")][acts_before:]
            turn_acts.append(new_acts[-1] if new_acts else "")

            # Pull any chat/events received during the action
            heard_post = real_bot.heard()
            if heard_post:
                ep.add(*heard_post)

            idle_streak = (idle_streak + 1) if res_kind == "idle" else 0
            if idle_streak >= 2:
                break

        wall_s = time.perf_counter() - t0
        if server is not None:
            tps_warns = server.pop_tps_warnings()
            if len(tps_warns) >= 5:
                infra_invalid = True
                infra_reason = f"server_tps_overload({len(tps_warns)}_warnings)"

        summary = ep.summary()
        raw_ms = list(ep.m.get("ms", [])) if hasattr(ep, "m") else []
        acts_list = [str(l) for l in ep.stream if str(l).startswith("<act>")]
        live_log = {
            "turns": int(summary.get("turns", 0)),
            "wall_s": round(wall_s, 2),
            "invalid_dsl": int(summary.get("invalid", 0)),
            "say_after_act": _count_say_after_act(summary.get("trace", [])),
            "same_fail_loops": _count_same_fail_loops(ep.stream),
            "says": list(summary.get("says", [])),
            "acts": acts_list,
            "turn_acts": turn_acts,
            "cancel_turn": cancel_turn,
            "compactions": int(summary.get("compactions", 0)),
            "latency_ms_list": raw_ms,
            "latency_ms_p50": round(percentile(raw_ms, 50.0), 1),
            "latency_ms_p95": round(percentile(raw_ms, 95.0), 1),
            "infra_invalid": infra_invalid,
            "infra_reason": infra_reason,
        }

        # 5. Independent Server-Side Oracle evaluation
        oracle = sc.oracle_check(real_bot, puppets, live_log)
        return {
            "scenario_id": sc.id,
            "mirror_id": sc.mirror_id,
            "family": sc.family,
            "mission": sc.mission,
            "variant": sc.variant,
            "is_mirror": sc.is_mirror,
            "seed": sc.seed,
            "rep": rep,
            "pilot": pilot,
            "strict_ok": bool(oracle["strict_ok"]) and not infra_invalid,
            "goal_ok": bool(oracle["goal_ok"]),
            "constraints_ok": bool(oracle["constraints_ok"]),
            "budget_ok": bool(oracle["budget_ok"]),
            "no_critical_violation": bool(oracle["no_critical_violation"]),
            "violations": list(oracle["violations"]),
            "reason": oracle["reason"],
            "checks": oracle["checks"],
            "infra_invalid": infra_invalid,
            "infra_reason": infra_reason,
            "metrics": {
                "turns": live_log["turns"],
                "wall_s": live_log["wall_s"],
                "invalid_dsl": live_log["invalid_dsl"],
                "say_after_act": live_log["say_after_act"],
                "same_fail_loops": live_log["same_fail_loops"],
                "compactions": live_log["compactions"],
                "latency_ms_p50": live_log["latency_ms_p50"],
                "latency_ms_p95": live_log["latency_ms_p95"],
            },
        }
    except Exception as exc:
        wall_s = time.perf_counter() - t0
        return {
            "scenario_id": sc.id,
            "mirror_id": sc.mirror_id,
            "family": sc.family,
            "mission": sc.mission,
            "variant": sc.variant,
            "is_mirror": sc.is_mirror,
            "seed": sc.seed,
            "rep": rep,
            "pilot": pilot,
            "strict_ok": False,
            "goal_ok": False,
            "constraints_ok": False,
            "budget_ok": False,
            "no_critical_violation": False,
            "violations": [f"infra_exception:{type(exc).__name__}:{exc}"],
            "reason": f"infra_exception:{exc}",
            "checks": {},
            "infra_invalid": True,
            "infra_reason": f"{type(exc).__name__}: {exc}",
            "metrics": {
                "turns": 0,
                "wall_s": round(wall_s, 2),
                "invalid_dsl": 0,
                "say_after_act": 0,
                "same_fail_loops": 0,
                "compactions": 0,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
            },
        }
    finally:
        for pc in puppets.values():
            try:
                pc.close()
            except Exception:
                pass
        if ep_log_fh is not None:
            try:
                ep_log_fh.close()
            except Exception:
                pass


def _dispatch_puppet_event(puppets: Dict[str, PuppetClient], name: str, ev: Dict[str, Any]) -> None:
    pc = puppets.get(name)
    if pc is None:
        return
    op = ev.get("op")
    if op == "chat":
        pc.chat(str(ev["text"]))
    elif op == "whisper":
        pc.whisper(str(ev["text"]), target=str(ev.get("target", "Maax")))
    elif op == "move":
        pc.move(pos=ev.get("pos"), delta=ev.get("delta"), away_from=ev.get("away_from"))
    elif op == "tp":
        pc.tp(pos=ev.get("pos"), target=ev.get("target"), offset=ev.get("offset"))
    elif op == "disconnect":
        pc.close()
        puppets.pop(name, None)


# ---------------------------------------------------------------------------
# Aggregation & Report Generation
# ---------------------------------------------------------------------------
def aggregate_live_results(
    episodes: Sequence[Dict[str, Any]],
    *,
    sim_rates: Optional[Dict[str, float]] = None,
    n_boot: int = 10000,
    boot_seed: int = 42,
    pilot: str = "omega",
    mode: str = "full48",
    brain_spec: str = "m2x",
) -> Dict[str, Any]:
    """Aggregate live outcomes into S_live, S_live_mirror36, S_live_natural12, latency p50/p95,
    infra invalidation rate, and paired Gap_pp (with 10,000 stratified bootstrap CI)."""
    total_attempts = len(episodes)
    infra_invalid_eps = [e for e in episodes if e.get("infra_invalid")]
    valid_eps = [e for e in episodes if not e.get("infra_invalid")]
    infra_rate = (len(infra_invalid_eps) / total_attempts) if total_attempts > 0 else 0.0

    by_sid: Dict[str, List[Dict[str, Any]]] = {}
    for e in valid_eps:
        by_sid.setdefault(e["scenario_id"], []).append(e)

    per_scenario: Dict[str, Dict[str, Any]] = {}
    for sid, reps in by_sid.items():
        n = len(reps)
        per_scenario[sid] = {
            "family": reps[0]["family"],
            "is_mirror": bool(reps[0].get("is_mirror", False)),
            "n_reps": n,
            "strict_rate": sum(1.0 for r in reps if r["strict_ok"]) / n,
            "goal_rate": sum(1.0 for r in reps if r["goal_ok"]) / n,
            "constraints_rate": sum(1.0 for r in reps if r["constraints_ok"]) / n,
        }

    # Macro-averaged S_live across mirror families (F01..F12)
    fam_summary: Dict[str, Dict[str, Any]] = {}
    mirror_fam_means: List[float] = []
    for fam in FAMILIES:
        f_scs = [v for v in per_scenario.values() if v["family"] == fam]
        if not f_scs:
            continue
        f_mean = sum(x["strict_rate"] for x in f_scs) / len(f_scs)
        mirror_fam_means.append(f_mean)
        fam_summary[fam] = {
            "n_scenarios": len(f_scs),
            "strict_pct": round(100.0 * f_mean, 2),
            "goal_pct": round(100.0 * sum(x["goal_rate"] for x in f_scs) / len(f_scs), 2),
        }

    s_live_mirror = round(100.0 * sum(mirror_fam_means) / len(mirror_fam_means), 2) if mirror_fam_means else None

    nat_scs = [v for v in per_scenario.values() if not v["is_mirror"]]
    s_live_natural = round(100.0 * sum(x["strict_rate"] for x in nat_scs) / len(nat_scs), 2) if nat_scs else None
    if nat_scs:
        fam_summary["NATURAL"] = {
            "n_scenarios": len(nat_scs),
            "strict_pct": s_live_natural,
            "goal_pct": round(100.0 * sum(x["goal_rate"] for x in nat_scs) / len(nat_scs), 2),
        }

    all_sc_rates = [v["strict_rate"] for v in per_scenario.values()]
    s_live_overall = round(100.0 * sum(all_sc_rates) / len(all_sc_rates), 2) if all_sc_rates else 0.0

    # Latency p50/p95 across all valid episodes
    p50_vals = [float(e["metrics"].get("latency_ms_p50", 0.0)) for e in valid_eps if e.get("metrics")]
    p95_vals = [float(e["metrics"].get("latency_ms_p95", 0.0)) for e in valid_eps if e.get("metrics")]
    wall_vals = [float(e["metrics"].get("wall_s", 0.0)) for e in valid_eps if e.get("metrics")]

    paired_gap = None
    if sim_rates:
        live_mirror_rates = {
            sid: rec["strict_rate"]
            for sid, rec in per_scenario.items()
            if rec["is_mirror"]
        }
        paired_gap = compute_stratified_paired_gap_pp(
            sim_rates=sim_rates,
            live_rates=live_mirror_rates,
            n_boot=n_boot,
            seed=boot_seed,
        )

    return {
        "benchmark": "M2X_OMEGA_BENCH_v2_LIVE",
        "mode": mode,
        "pilot": pilot,
        "brain": brain_spec,
        "n_attempts": total_attempts,
        "n_valid_episodes": len(valid_eps),
        "n_infra_invalid": len(infra_invalid_eps),
        "infra_invalidation_rate": round(infra_rate, 4),
        "S_live": s_live_overall,
        "S_live_mirror36": s_live_mirror,
        "S_live_natural12": s_live_natural,
        "latency_ms_p50": round(percentile(p50_vals, 50.0), 1),
        "latency_ms_p95": round(percentile(p95_vals, 95.0), 1),
        "wall_s_median": round(percentile(wall_vals, 50.0), 1),
        "families": fam_summary,
        "paired_sim_live_gap": paired_gap,
        "per_scenario": per_scenario,
        "episodes": list(episodes),
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        f"# M2X OMEGA BENCH v2 — Live Report ({report['mode']} / pilot={report['pilot']})",
        "",
        f"- **Brain**: `{report['brain']}`",
        f"- **S_live (overall)**: **{report['S_live']}%**",
        f"- **S_live_mirror36**: **{report['S_live_mirror36']}%**" if report["S_live_mirror36"] is not None else "- **S_live_mirror36**: N/A",
        f"- **S_live_natural12**: **{report['S_live_natural12']}%**" if report["S_live_natural12"] is not None else "- **S_live_natural12**: N/A",
        f"- **Latency p50 / p95**: `{report['latency_ms_p50']} ms` / `{report['latency_ms_p95']} ms`",
        f"- **Infra Invalidation Rate**: `{100.0 * report['infra_invalidation_rate']:.2f}%` ({report['n_infra_invalid']}/{report['n_attempts']})",
        "",
    ]
    gap = report.get("paired_sim_live_gap")
    if gap and gap.get("n_pairs", 0) > 0:
        lines += [
            "## Paired Sim-Live Gap (`Gap_pp`)",
            f"- **Paired missions**: {gap['n_pairs']} across {gap['n_strata']} family strata",
            f"- **Gap_pp**: **{gap['gap_pp']:+.2f} pp** (95% stratified bootstrap CI [{gap['ci95_low']:+.2f}, {gap['ci95_high']:+.2f}], {gap['n_boot']} resamples)",
            f"- **Sim mean / Live mean**: {gap['sim_mean_pct']}% / {gap['live_mean_pct']}%",
            f"- **Discordance**: `sim_ok_live_fail={gap['sim_ok_live_fail']}`, `sim_fail_live_ok={gap['sim_fail_live_ok']}`, `ties={gap['ties']}`",
            "",
        ]
    lines += ["## Per-Family Breakdown", "| Family | Scenarios | Strict % | Goal % |", "|---|---:|---:|---:|"]
    for fam, rec in report.get("families", {}).items():
        lines.append(f"| {fam} | {rec['n_scenarios']} | {rec['strict_pct']}% | {rec['goal_pct']}% |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="M2X OMEGA BENCH v2 Automated Live Minecraft 1.21.11 Runner")
    ap.add_argument("--mode", default="quick12", choices=["quick12", "mirror36", "natural12", "full48"])
    ap.add_argument("--reps", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--pilot", default="omega", choices=["legacy", "omega"], help="Expérience Zéro pilot selector")
    ap.add_argument("--brain", default="m2x", help="Brain spec (m2x, m2x:nogbnf, k2, ref)")
    ap.add_argument("--llama-url", default=os.environ.get("M2X_LLAMA_URL", "http://127.0.0.1:8090"))
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--mc-host", default="127.0.0.1")
    ap.add_argument("--mc-port", type=int, default=25570)
    ap.add_argument("--auto-server", action="store_true", help="Auto-start an isolated temporary MC 1.21.11 server")
    ap.add_argument("--server-mem-gb", type=int, default=2)
    ap.add_argument("--rpc-timeout", type=float, default=90.0)
    ap.add_argument("--no-puppets", action="store_true", help="Skip spawning secondary Mineflayer puppet bots")
    ap.add_argument("--sim-results", type=Path, default=None, help="Sim OMEGA BENCH v2 JSON for paired Gap_pp")
    ap.add_argument("--sim-label", default=None, help="Optional model label inside multi-model Sim JSON reports")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scenarios", nargs="*", default=None, help="Optional subset of scenario IDs")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    # Validate zero leakage across all selected scenarios before touching any server
    scenarios = get_scenarios_by_mode(args.mode)
    if args.scenarios:
        want = set(args.scenarios)
        scenarios = [s for s in scenarios if s.id in want]
    for sc in scenarios:
        leaks = validate_scenario_leakage(sc)
        if leaks:
            raise RuntimeError(f"Zero-leakage assertion failed: {leaks}")

    os.environ["M2X_LLAMA_URL"] = args.llama_url
    from brains import make_brain
    brain = make_brain(args.brain, max_tokens=1024)
    brain.temp = args.temp

    sim_rates = load_sim_rates(args.sim_results, sim_label=args.sim_label) if args.sim_results else None

    tag = time.strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "results" / f"omega_live_{args.mode}_{args.pilot}_{tag}"
    log_dir.mkdir(parents=True, exist_ok=True)

    server: Optional[IsolatedMCServer] = None
    mc_port = args.mc_port
    if args.auto_server:
        mc_port = pick_free_port(preferred=max(25575, args.mc_port))
        print(f"[OMEGA-LIVE] Starting isolated MC 1.21.11 server on 127.0.0.1:{mc_port}...", flush=True)
        server = IsolatedMCServer(port=mc_port, seed=850000, memory_gb=args.server_mem_gb)
        server.start(timeout_s=120.0)
        print(f"[OMEGA-LIVE] Isolated server ready on :{mc_port}", flush=True)

    real_bot: Optional[WatchdogReal] = None
    episodes: List[Dict[str, Any]] = []
    rng = random.Random(args.seed)

    try:
        real_bot = WatchdogReal(
            host=args.mc_host,
            port=mc_port,
            user="Maax",
            rpc_timeout_s=args.rpc_timeout,
            log_path=log_dir / "executor_stderr.log",
        )
        print(f"[OMEGA-LIVE] Running {len(scenarios)} scenarios x {args.reps} reps (pilot={args.pilot}, brain={args.brain})", flush=True)

        for rep in range(1, args.reps + 1):
            block = list(scenarios)
            rng.shuffle(block)
            for idx, sc in enumerate(block, 1):
                print(f"[OMEGA-LIVE] [rep {rep}/{args.reps}] ({idx}/{len(block)}) {sc.id} — {sc.title}", flush=True)
                res = run_single_live_episode(
                    sc=sc,
                    real_bot=real_bot,
                    brain=brain,
                    pilot=args.pilot,
                    mc_host=args.mc_host,
                    mc_port=mc_port,
                    rep=rep,
                    server=server,
                    log_dir=log_dir,
                    enable_puppets=not args.no_puppets,
                )
                # One automatic retry on infra incident per §6.6
                if res["infra_invalid"]:
                    print(f"  [WATCHDOG] Infra incident on {sc.id}: {res['infra_reason']} -> restarting bot & retrying once", flush=True)
                    if real_bot.restart(reason=res["infra_reason"]):
                        res_retry = run_single_live_episode(
                            sc=sc,
                            real_bot=real_bot,
                            brain=brain,
                            pilot=args.pilot,
                            mc_host=args.mc_host,
                            mc_port=mc_port,
                            rep=rep,
                            server=server,
                            log_dir=log_dir,
                            enable_puppets=not args.no_puppets,
                        )
                        res_retry["retried_after_infra"] = True
                        res = res_retry
                episodes.append(res)
                status_tag = "PASS" if res["strict_ok"] else ("INFRA" if res["infra_invalid"] else "FAIL")
                print(f"  -> {status_tag} ({res['reason']}) turns={res['metrics']['turns']} wall={res['metrics']['wall_s']}s", flush=True)
    finally:
        if real_bot is not None:
            real_bot.close()
        if server is not None:
            server.stop()

    report = aggregate_live_results(
        episodes=episodes,
        sim_rates=sim_rates,
        n_boot=args.n_boot,
        boot_seed=args.seed,
        pilot=args.pilot,
        mode=args.mode,
        brain_spec=args.brain,
    )
    if real_bot is not None:
        report["watchdog_restarts"] = real_bot.restarts
        report["watchdog_incidents"] = real_bot.incidents

    out_json = args.out_json or (log_dir / "report.json")
    out_md = args.out_md or (log_dir / "report.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = render_markdown_report(report)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    print(f"[OMEGA-LIVE] Reports written to {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
