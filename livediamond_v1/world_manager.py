"""Isolated random-seed Minecraft 1.21.11 server.

Each run gets a new temporary folder holding copies of `server.jar`, `libraries/` and
`versions/`, a fresh `server.properties` and a fresh world. The repository's `server/` folder
is only read (the jar, the library cache and the bundled JRE). Nothing under it is ever
written, and `server/world/` is never opened.
"""
from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT / "server"
SANDBOX_PREFIX = "livediamond_srv_"
SANDBOX_MARKER = ".livediamond_sandbox"
LEVEL_NAME = "livediamond_world"
SEED_MIN, SEED_MAX = -(2 ** 63), 2 ** 63 - 1
LIVEDIAMOND_SEED_RANGE: Tuple[int, int] = (830000, 839999)

# Training shards + other benchmark tiers that LiveDiamond v1 must NEVER collide with.
_FORBIDDEN_SEED_RANGES: Tuple[Tuple[int, int], ...] = (
    (100000, 599999),          # train SFT
    (600000, 749999),          # train RL / PAIRED
    (1000000, 1999999),        # train SFT extended
    (2000000, 3999999),        # omni train shard
    (750000, 759999),          # bench_hard
    (800000, 809999),          # EndBench
    (810000, 819999),          # eval_m2x_comprehensive
    (820000, 829999),          # LiveNether v1
    (840000, 849999),          # EndSim v1
    (850000, 859999),          # bench_omega
    (860000, 869999),          # bench_omega_v3
    (870000, 879999),          # bench_omega_v4
    (880000, 889999),          # bench_omega_v5
    (890000, 899999),          # DiamondBench v1
    (900000, 999999),          # frozen bench/
    (3918172127, 3918172127),  # omega_v7/demo.py
)


class UnsafeWorldError(RuntimeError):
    """Raised before any write or delete that could touch a world that is not ours."""


def is_forbidden_seed(value: int) -> bool:
    """Return True if `value` is 0 or collides with training or other-tier reserved ranges."""
    if value == 0:
        return True
    if LIVEDIAMOND_SEED_RANGE[0] <= value <= LIVEDIAMOND_SEED_RANGE[1]:
        return False
    return any(lo <= value <= hi for lo, hi in _FORBIDDEN_SEED_RANGES)


def random_seed() -> int:
    value = 0
    while is_forbidden_seed(value):
        value = secrets.randbits(64) - 2 ** 63
    return value


def resolve_seed(spec: Union[str, int, None]) -> int:
    """`random` (or None) draws a new seed; otherwise an integer in Minecraft's 64-bit range."""
    if spec is None or str(spec).strip().lower() == "random":
        return random_seed()
    try:
        value = int(str(spec).strip())
    except ValueError:
        raise ValueError(f"--seed must be 'random' or an integer, got {spec!r}") from None
    if not SEED_MIN <= value <= SEED_MAX:
        raise ValueError(f"seed {value} is outside the signed 64-bit range")
    if value != 0 and is_forbidden_seed(value):
        raise ValueError(f"seed {value} collides with a training or other-tier reserved seed range")
    return value


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def assert_isolated(path: Path, server_dir: Path = SERVER_DIR) -> Path:
    """Return the resolved path, or raise if it overlaps the repository or its server folder."""
    resolved = Path(path).resolve()
    for protected in (ROOT.resolve(), Path(server_dir).resolve(), SERVER_DIR.resolve()):
        if resolved == protected or _is_within(resolved, protected) or _is_within(protected, resolved):
            raise UnsafeWorldError(f"refusing to use {resolved}: it overlaps {protected}")
    return resolved


@dataclass
class IsolatedWorldConfig:
    seed: int
    port: int
    server_dir: Path = SERVER_DIR
    sandbox_root: Optional[Path] = None
    memory_gb: int = 2
    view_distance: int = 6
    simulation_distance: int = 6
    difficulty: str = "normal"
    gamemode: str = "survival"
    max_players: int = 4
    level_name: str = LEVEL_NAME
    workdir: Optional[Path] = field(default=None, init=False)

    @classmethod
    def create(cls, seed: Union[str, int, None] = "random", port: Optional[int] = None, **kwargs) -> "IsolatedWorldConfig":
        return cls(seed=resolve_seed(seed), port=port or pick_free_port(), **kwargs)

    def server_properties(self) -> str:
        if self.level_name.lower() == "world" or "/" in self.level_name or "\\" in self.level_name or ".." in self.level_name:
            raise UnsafeWorldError(f"unsafe level-name {self.level_name!r}")
        props = {
            "allow-flight": "false",
            "difficulty": self.difficulty,
            "enable-command-block": "false",
            "enable-query": "false",
            "enable-rcon": "false",
            "enforce-secure-profile": "false",
            "force-gamemode": "true",
            "gamemode": self.gamemode,
            "generate-structures": "true",
            "hardcore": "false",
            "level-name": self.level_name,
            "level-seed": str(self.seed),
            "level-type": "minecraft\\:normal",
            "management-server-enabled": "false",
            "max-players": str(self.max_players),
            "motd": "LiveDiamond v1 isolated world",
            "online-mode": "false",
            "pause-when-empty-seconds": "0",
            "server-ip": "127.0.0.1",
            "server-port": str(int(self.port)),
            "simulation-distance": str(self.simulation_distance),
            "spawn-protection": "0",
            "sync-chunk-writes": "true",
            "view-distance": str(self.view_distance),
            "white-list": "false",
        }
        lines = ["#LiveDiamond v1 isolated server"] + [f"{k}={v}" for k, v in sorted(props.items())]
        return "\n".join(lines) + "\n"

    def java_executable(self) -> Path:
        for candidate in ("jre21/bin/java.exe", "jre21/bin/java"):
            path = Path(self.server_dir) / candidate
            if path.is_file():
                return path
        found = shutil.which("java")
        if found:
            return Path(found)
        raise FileNotFoundError(f"Java 21 not found in {Path(self.server_dir) / 'jre21'} or on PATH")

    def server_command(self, java: Path) -> List[str]:
        if self.workdir is None:
            raise RuntimeError("call prepare() first")
        return [str(java), f"-Xms{max(1, self.memory_gb // 2)}G", f"-Xmx{max(1, self.memory_gb)}G",
                "-jar", str(self.workdir / "server.jar"), "nogui"]

    def prepare(self) -> Path:
        """Create the sandbox folder with copies of the server files and a fresh configuration."""
        jar = Path(self.server_dir) / "server.jar"
        if not jar.is_file():
            raise FileNotFoundError(f"server.jar not found at {jar}")
        # Checked before anything is created, so a bad --sandbox root leaves no trace in the repository.
        base = Path(self.sandbox_root or tempfile.gettempdir())
        assert_isolated(base / f"{SANDBOX_PREFIX}probe", self.server_dir)
        workdir = Path(tempfile.mkdtemp(prefix=SANDBOX_PREFIX, dir=base))
        try:
            workdir = assert_isolated(workdir, self.server_dir)
            (workdir / SANDBOX_MARKER).write_text("created by livediamond_v1\n", encoding="utf-8")
            shutil.copy2(jar, workdir / "server.jar")
            for sub in ("libraries", "versions"):  # copied, not linked: the server must not write upstream
                source = Path(self.server_dir) / sub
                if source.is_dir():
                    shutil.copytree(source, workdir / sub)
            (workdir / "eula.txt").write_text("eula=true\n", encoding="utf-8")
            (workdir / "ops.json").write_text("[]\n", encoding="utf-8")  # no operator: no cheating
            (workdir / "server.properties").write_text(self.server_properties(), encoding="utf-8")
        except BaseException:
            _remove_sandbox(workdir)
            raise
        self.workdir = workdir
        return workdir

    def cleanup(self) -> None:
        if self.workdir is not None:
            _remove_sandbox(self.workdir)
            self.workdir = None


def _remove_sandbox(path: Path) -> None:
    """Delete only folders that this module created."""
    path = Path(path)
    if not path.exists():
        return
    assert_isolated(path)
    if not path.name.startswith(SANDBOX_PREFIX):
        raise UnsafeWorldError(f"refusing to delete {path}: not a LiveDiamond sandbox")
    shutil.rmtree(path, ignore_errors=True)


class IsolatedServer:
    """Run the server of an `IsolatedWorldConfig` and tear everything down afterwards."""

    def __init__(self, config: IsolatedWorldConfig, keep_world: bool = False,
                 log_copy_to: Optional[Path] = None) -> None:
        self.config = config
        self.keep_world = keep_world
        self.log_copy_to = log_copy_to  # also used when start() fails and removes the sandbox
        self.proc: Optional[subprocess.Popen] = None
        self.tps_warnings = 0
        self._ready = threading.Event()
        self._log = None
        self._pump_thread: Optional[threading.Thread] = None

    def start(self, timeout_s: float = 180.0) -> None:
        java = self.config.java_executable()
        workdir = self.config.prepare()
        try:
            self._log = open(workdir / "server_stdout.log", "w", encoding="utf-8")
            kwargs = {}
            if os.name == "nt":  # keep Ctrl-C for the runner, which stops the server cleanly
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            self.proc = subprocess.Popen(self.config.server_command(java), cwd=str(workdir), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1, **kwargs)
            self._pump_thread = threading.Thread(target=self._pump, name="ld-server-log", daemon=True)
            self._pump_thread.start()
            waited = 0.0
            while not self._ready.wait(0.5):
                waited += 0.5
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Minecraft server exited early (code {self.proc.returncode})")
                if waited >= timeout_s:
                    raise TimeoutError(f"Minecraft server not ready within {timeout_s:.0f}s")
        except BaseException:
            self.stop()
            raise

    def _pump(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                if self._log and not self._log.closed:
                    self._log.write(line)
            except ValueError:
                pass
            if "Done (" in line and "For help, type" in line:
                self._ready.set()
            elif "Can't keep up!" in line:
                self.tps_warnings += 1

    def stop(self, save_log_to: Optional[Path] = None) -> None:
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write("stop\n")
                proc.stdin.flush()
                proc.wait(timeout=30)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        pump, self._pump_thread = self._pump_thread, None
        if pump is not None:
            pump.join(timeout=5)  # let the last server lines reach the log before it is closed and copied
        if proc is not None and (pump is None or not pump.is_alive()):
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        if self._log is not None:
            self._log.close()
            self._log = None
        workdir = self.config.workdir
        save_log_to = save_log_to or self.log_copy_to
        if workdir is not None and save_log_to is not None and (workdir / "server_stdout.log").is_file():
            Path(save_log_to).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workdir / "server_stdout.log", save_log_to)
        if not self.keep_world:
            self.config.cleanup()
