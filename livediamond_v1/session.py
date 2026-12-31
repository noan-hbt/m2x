"""The live quest loop: cognitive pilot + Mineflayer executor + LLM endpoint + telemetry.

The loop reuses `omega_v7/cognitive_pilot.py::CognitiveEpisode` (context, compaction, loop
detection) and the turn policy of `omega_v7/live_pilot.py`. World, brain and clock are injected,
so the same loop runs offline against fakes in the unit tests.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .quests import QuestSpec
from .scoring import score_run, write_scorecard_json
from .telemetry import RunRecorder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BRIDGE_JS = HERE / "bridge_serve.js"


def use_repo_modules() -> None:
    """Make the repository's pilot, brain and executor client importable, read only."""
    sys.dont_write_bytecode = True  # no __pycache__ outside livediamond_v1
    for folder in ("omega_v7", "bench", "executor", "dsl"):
        path = str(ROOT / folder)
        if path not in sys.path:
            sys.path.append(path)


# ---------------------------------------------------------------------------
# LLM endpoint
# ---------------------------------------------------------------------------
class BrainUnavailable(RuntimeError):
    """The LLM endpoint failed several times in a row; the run cannot be judged."""


def make_llm_brain(url: str, *, api: str = "raw", grammar: str = "off", max_tokens: int = 1024,
                   temp: float = 0.0, timeout_s: float = 120.0, model: str = "",
                   api_key: str = "") -> Any:
    """Brain for a llama-server raw `/completion` (M2X) or an OpenAI-compatible chat endpoint.

    grammar: "off", "typed" (per turn GBNF from dsl/gbnf.py) or the path of a GBNF file.
    """
    use_repo_modules()
    from brains import LlamaBrain, M2XBrain, Turn

    if api not in ("raw", "chat"):
        raise ValueError("api must be 'raw' or 'chat'")
    static_grammar = None
    if grammar not in ("off", "typed"):
        static_grammar = Path(grammar).read_text(encoding="utf-8")

    def post(endpoint: str, body: Dict[str, Any]) -> Dict[str, Any]:
        headers = {"content-type": "application/json"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(url.rstrip("/") + endpoint, json.dumps(body).encode("utf-8"), headers)
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.load(response)

    class RawBrain(M2XBrain):
        def turn(self, stream, ctx, mode="any", scenario=None):
            temperature = self.temp
            body = {"prompt": "\n".join(stream) + "\n", "n_predict": self.max_tokens, "temperature": temperature,
                    "top_k": 1 if temperature <= 0 else 40, "seed": 0 if temperature <= 0 else -1,
                    "cache_prompt": True, "stop": ["<eot>"]}
            if grammar != "off":
                body["grammar"] = static_grammar or self._grammar(ctx, mode)
            start = time.perf_counter()
            reply = post("/completion", body)
            ms = (time.perf_counter() - start) * 1000
            text = reply.get("content") or ""
            if reply.get("stop_type") == "word" or reply.get("stopping_word") == "<eot>":
                text = text.rstrip("\n") + "\n<eot>"
            return Turn(text.strip(), ms, reply.get("tokens_predicted", 0), reply.get("tokens_evaluated", 0))

    class ChatBrain(LlamaBrain):
        def turn(self, stream, ctx, mode="any", scenario=None):
            from prompt import user_message

            body: Dict[str, Any] = {
                "messages": [{"role": "system", "content": self.system},
                             {"role": "user", "content": user_message(stream)}],
                "max_tokens": self.max_tokens, "temperature": self.temp,
            }
            if model:
                body["model"] = model
            if grammar != "off":
                body["grammar"] = static_grammar or self._grammar(ctx, mode)
            start = time.perf_counter()
            reply = post("/v1/chat/completions", body)
            ms = (time.perf_counter() - start) * 1000
            text = (reply["choices"][0]["message"].get("content") or "").strip()
            usage = reply.get("usage", {})
            return Turn(text, ms, usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0))

    cls = RawBrain if api == "raw" else ChatBrain
    brain = cls(name="m2x" if api == "raw" else "chat", url=url, grammar=grammar != "off", max_tokens=max_tokens)
    brain.temp = temp
    return brain


def endpoint_ready(url: str, api_key: str = "", timeout_s: float = 90.0,
                   sleep: Callable[[float], None] = time.sleep) -> bool:
    """Wait for `/health` (llama-server) or `/v1/models` (OpenAI-compatible).

    A 503 on `/health` means llama-server is still loading the model: `/v1/models` is not asked
    then, because it may already answer while completions would still fail.
    """
    deadline = time.monotonic() + timeout_s
    headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
    while True:
        for path in ("/health", "/v1/models"):
            try:
                request = urllib.request.Request(url.rstrip("/") + path, headers=headers)
                with urllib.request.urlopen(request, timeout=4) as response:
                    if response.status == 200:
                        return True
            except urllib.error.HTTPError as exc:
                if exc.code == 503:
                    break
            except Exception:  # not up yet
                pass
        if time.monotonic() >= deadline:
            return False
        sleep(1.5)


def build_llama_server_cmd(binary: str, gguf: str, port: int, ctx_size: int = 8192,
                           gpu_layers: int = 99) -> List[str]:
    return [binary, "-m", str(gguf), "--host", "127.0.0.1", "--port", str(int(port)),
            "-c", str(int(ctx_size)), "-ngl", str(int(gpu_layers))]


class LlamaServer:
    """A llama-server owned by the run (only used with --gguf)."""

    def __init__(self, gguf: str, port: int, log_path: Path, binary: str = "", ctx_size: int = 8192,
                 gpu_layers: int = 99) -> None:
        if not Path(gguf).is_file():
            raise FileNotFoundError(f"GGUF not found: {gguf}")
        binary = binary or shutil.which("llama-server") or ""
        if not binary:
            raise FileNotFoundError("llama-server not found on PATH (use --llama-server-bin)")
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = build_llama_server_cmd(binary, gguf, port, ctx_size, gpu_layers)
        self.log_path = Path(log_path)
        self.proc: Optional[subprocess.Popen] = None
        self._log = None

    def start(self, timeout_s: float = 300.0) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout_s
        while not endpoint_ready(self.url, timeout_s=0):
            if self.proc.poll() is not None or time.monotonic() >= deadline:
                self.stop()
                raise RuntimeError(f"llama-server did not become ready, see {self.log_path}")
            time.sleep(1.5)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None


class InstrumentedBrain:
    """Records latency and failures of every LLM call; a failed call yields an empty turn."""

    def __init__(self, inner: Any, recorder: RunRecorder, elapsed: Callable[[], float],
                 sleep: Callable[[float], None] = time.sleep, max_consecutive_errors: int = 5) -> None:
        self.inner = inner
        self.recorder = recorder
        self.elapsed = elapsed
        self.sleep = sleep
        self.max_consecutive_errors = max_consecutive_errors
        self.consecutive_errors = 0
        self.last_failed = False

    @property
    def temp(self) -> float:
        return getattr(self.inner, "temp", 0.0)

    @temp.setter
    def temp(self, value: float) -> None:
        self.inner.temp = value

    def reset(self) -> None:
        self.inner.reset()

    def turn(self, stream, ctx, mode="any", scenario=None):
        start = time.perf_counter()
        try:
            turn = self.inner.turn(stream, ctx, mode=mode, scenario=scenario)
        except Exception as exc:  # network, HTTP or decoding failure
            ms = (time.perf_counter() - start) * 1000
            text = f"{type(exc).__name__}: {exc}"
            self.recorder.on_llm(self.elapsed(), ms, ok=False, timeout="timed out" in text.lower()
                                 or isinstance(exc, TimeoutError), error=text)
            self.consecutive_errors += 1
            self.last_failed = True
            if self.consecutive_errors >= self.max_consecutive_errors:
                raise BrainUnavailable(text) from exc
            self.sleep(min(30.0, 2.0 ** self.consecutive_errors))
            use_repo_modules()
            from brains import Turn

            return Turn("<eot>", ms)
        self.consecutive_errors = 0
        self.last_failed = False
        self.recorder.on_llm(self.elapsed(), turn.ms, prompt_tokens=turn.prompt_tokens)
        return turn


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
def telemetry_real_class():
    """`executor/client.py::Real` extended with the pushed telemetry of the bridge."""
    use_repo_modules()
    from client import Real

    class TelemetryReal(Real):
        HEARTBEAT_S = 45.0

        def __init__(self, *args, on_telemetry=None, on_log=None, **kwargs):
            self._on_telemetry = on_telemetry
            self._on_log = on_log
            self.abort_event = threading.Event()
            self.last_push: Optional[float] = None
            try:
                super().__init__(*args, **kwargs)
            except BaseException:  # do not leave a node process (and its bot) behind
                process = getattr(self, "p", None)
                if process is not None and process.poll() is None:
                    process.kill()
                raise

        def close(self):
            super().close()
            self._reader.join(timeout=5)
            for pipe in (self.p.stdin, self.p.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass

        def _reader_loop(self):
            try:
                while True:
                    line = self.p.stdout.readline()
                    if not line:
                        self._q.put(("eof", None))
                        return
                    if line.startswith('{"id":-1,'):
                        self._push(line)
                        continue
                    self._q.put(("line", line))
            except Exception as exc:  # surfaced to the caller by _read
                self._q.put(("err", exc))

        def _push(self, line: str) -> None:
            self.last_push = time.monotonic()
            try:
                message = json.loads(line)
                if "tele" in message and self._on_telemetry:
                    self._on_telemetry(message["tele"])
                elif "log" in message and self._on_log:
                    self._on_log(message["log"])
            except Exception as exc:  # telemetry must never break the RPC channel
                print(f"[livediamond] telemetry dropped: {exc}", file=sys.stderr)

        def _read(self, timeout=None):
            # Short waits keep Ctrl-C and the deadline responsive (also on Windows).
            limit = self.rpc_timeout if timeout is None else float(timeout)
            deadline = time.monotonic() + limit
            while True:
                if self.abort_event.is_set():
                    raise RuntimeError("run aborted")
                if self.last_push is not None and time.monotonic() - self.last_push > self.HEARTBEAT_S:
                    raise TimeoutError("executor bridge stopped sending telemetry")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"executor RPC timed out after {limit:.0f}s")
                try:
                    kind, payload = self._q.get(timeout=min(0.5, remaining))
                except queue.Empty:
                    continue
                if kind == "eof":
                    raise RuntimeError("executor exited")
                if kind == "err":
                    raise RuntimeError(f"executor reader error: {payload}")
                return json.loads(payload)

    return TelemetryReal


def connect_world(host: str, port: int, user: str, *, on_telemetry, on_log, stderr_log: Any = None,
                  bridge_js: Path = BRIDGE_JS, rpc_timeout_s: float = 1300.0,
                  connect_timeout_s: float = 120.0) -> Any:
    """Start the Node bridge and wait until the bot has spawned."""
    cls = telemetry_real_class()
    previous = os.environ.get("M2X_SERVE_JS")
    os.environ["M2X_SERVE_JS"] = str(bridge_js)  # documented override of executor/client.py
    try:
        world = cls(host=host, port=port, user=user, log=stderr_log, rpc_timeout=connect_timeout_s,
                    on_telemetry=on_telemetry, on_log=on_log)
    finally:
        if previous is None:
            os.environ.pop("M2X_SERVE_JS", None)
        else:
            os.environ["M2X_SERVE_JS"] = previous
    world.rpc_timeout = rpc_timeout_s  # actions may legitimately last up to 20 minutes
    return world


class TelemetryWorld:
    """Proxy that records every segment sent to the world. Other calls pass straight through."""

    def __init__(self, inner: Any, recorder: RunRecorder, elapsed: Callable[[], float]) -> None:
        self._inner = inner
        self._recorder = recorder
        self._elapsed = elapsed

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def do(self, line: str) -> List[str]:
        segment = line.lstrip()
        if segment.startswith("<act>"):
            self._recorder.on_action(segment, self._elapsed())
        elif segment.startswith("<say"):
            self._recorder.on_say(segment, self._elapsed())
        lines = self._inner.do(line)
        if segment.startswith("<act>"):
            self._recorder.on_result(lines, self._elapsed())
        elif segment.startswith(("<q>", "<meta>")):
            self._recorder.on_call(segment, lines, self._elapsed())
        return lines


# ---------------------------------------------------------------------------
# Quest loop
# ---------------------------------------------------------------------------
@dataclass
class SessionOptions:
    order_speaker: str = "Celandine"
    context_tokens: int = 4096
    max_chars: int = 24000
    compact_ratio: float = 0.75
    temp: float = 0.0
    max_fails: int = 6
    obs_every: int = 5
    idle_turns_before_nudge: int = 2
    idle_pause_s: float = 2.0
    checkpoint_every_s: float = 30.0
    max_reconnects: int = 3
    max_executor_errors: int = 5     # failed calls in a row on a live bot before reconnecting anyway
    require_clean_start: bool = True


class DirtyStart(Exception):
    """The bot already holds items, so the world is not a fresh one."""


class QuestSession:
    def __init__(self, quest: QuestSpec, world_factory: Callable[["QuestSession"], Any], brain: Any,
                 recorder: RunRecorder, meta: Dict[str, Any], out_dir: Path,
                 options: Optional[SessionOptions] = None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, stream_log: Any = None) -> None:
        self.quest = quest
        self.world_factory = world_factory
        self.recorder = recorder
        self.meta = dict(meta)
        self.out_dir = Path(out_dir)
        self.options = options or SessionOptions()
        self.clock = clock
        self.sleep = sleep
        self.stream_log = stream_log
        self.limit_s = recorder.time_limit_s
        self.brain = InstrumentedBrain(brain, recorder, self.elapsed, sleep)

        self.world: Any = None
        self.proxy: Optional[TelemetryWorld] = None
        self.episode: Any = None
        self.stop_requested = False
        self.reconnects = 0
        self.checkpoints = 0
        self._t0: Optional[float] = None
        self._last_checkpoint = 0.0
        self._write_lock = threading.Lock()
        self._pending: List[str] = []
        self._idle = 0
        self._fails = 0
        self._loop_streak = 0
        self._temp_boost = 0
        self._acts_since_obs = 0

    # ------------------------------------------------------------ plumbing
    def elapsed(self) -> float:
        return 0.0 if self._t0 is None else self.clock() - self._t0

    def on_telemetry(self, snapshot: Dict[str, Any]) -> None:
        """Called from the bridge reader thread every couple of seconds."""
        if self._t0 is not None:
            self.recorder.on_snapshot(snapshot, self.elapsed())

    def on_bridge_log(self, entry: Dict[str, Any]) -> None:
        if self._t0 is not None and isinstance(entry, dict):
            self.recorder.on_bridge_log(entry, self.elapsed())

    def request_stop(self) -> None:
        """Ctrl-C: unblock the pending RPC and let the loop finish."""
        self.stop_requested = True
        self.abort_world()

    def abort_world(self) -> None:
        event = getattr(self.world, "abort_event", None)
        if event is not None:
            event.set()

    def _connect(self) -> None:
        self.world = self.world_factory(self)
        self.proxy = TelemetryWorld(self.world, self.recorder, self.elapsed)
        home = dict(cmd="mark", name="home")
        if self.recorder.spawn is not None:  # reconnect: the new executor must keep the original home
            home["pos"] = list(self.recorder.spawn)
        for command in (dict(cmd="chat_halt", on=True), dict(cmd="interrupts", hurt=True, hostile=6),
                        dict(cmd="clear_events"), home):
            try:
                self.world.setup(**command)
            except (RuntimeError, TimeoutError) as exc:
                self.recorder.on_infra(self.elapsed(), f"setup {command['cmd']} failed: {exc}")

    def _poll(self) -> None:
        self.recorder.on_snapshot(self.world.state(), self.elapsed())

    def checkpoint(self, end_reason: str = "running", status: str = "running") -> Dict[str, Any]:
        with self._write_lock:
            card = score_run(self.recorder, self.meta, elapsed_s=min(self.elapsed(), self.limit_s),
                             end_reason=end_reason, status=status)
            write_scorecard_json(card, self.out_dir)
            self.checkpoints += 1
            self._last_checkpoint = self.elapsed()
            return card

    def maybe_checkpoint(self) -> None:
        if self.elapsed() - self._last_checkpoint >= self.options.checkpoint_every_s:
            self.checkpoint()

    # ------------------------------------------------------------ loop
    def start(self) -> None:
        use_repo_modules()
        from cognitive_pilot import CognitiveEpisode

        self._connect()
        baseline = self.world.state()
        if self.recorder.set_baseline(baseline) and self.options.require_clean_start:
            raise DirtyStart(f"bot already holds {self.recorder.tracker.baseline_items}")
        self._t0 = self.clock()  # the clock starts once the bot is in the world
        self.recorder.on_snapshot(baseline, 0.0)
        self.brain.reset()
        self.episode = CognitiveEpisode(
            self.proxy, self.brain, sc={"name": self.quest.id}, max_chars=self.options.max_chars,
            max_tokens=self.options.context_tokens, compact_ratio=self.options.compact_ratio,
            log=self.stream_log, session_id=f"livediamond-{self.quest.id}", home_marked=True,
        )
        self.episode.add(self.episode.build_world_header(), self.proxy.obs(), source="pilot")
        self.world.heard()  # drop chat from before the quest
        order = self.quest.order_text.replace(  # tell the model the real budget when it was overridden
            f"tu as {self.quest.time_limit_s / 60:.0f} minutes", f"tu as {self.limit_s / 60:g} minutes")
        self.episode.add(f"<chat {self.options.order_speaker}> {order}")

    def step(self) -> Optional[str]:
        """One turn of the model. Returns the end reason once the run is over."""
        use_repo_modules()
        from live_pilot import should_auto_obs

        if self.recorder.tracker.completed:
            return "goal_reached"
        if self.stop_requested:
            return "interrupted"
        if self.elapsed() >= self.limit_s:
            return "time_limit"
        ep = self.episode
        if self._pending:
            if any(line.startswith("<chat ") for line in self._pending):
                ep.add_incoming_chat(self._pending)
                self._loop_streak = 0
            else:
                ep.add(*self._pending)
            self._pending = []
        if self._temp_boost > 0:
            self._temp_boost -= 1
        else:
            self.brain.temp = self.options.temp

        previous_blocks, previous_obs = ep.m["loop_blocks"], ep.state_tracker.obs_id
        outcome = ep.turn(mode="any")
        self.recorder.on_parse_counters(ep.m["invalid"], ep.m["format_err"], self.elapsed())
        self._pending.extend(self.world.heard())
        self._poll()

        last_act = next((x for x in reversed(ep.stream) if x.startswith("<act>")), "")
        last_res = next((x for x in reversed(ep.stream) if x.startswith("<res>")), "")
        if outcome == "act":
            self._idle = 0
            if ep.state_tracker.obs_id != previous_obs:
                self._acts_since_obs = 0
            else:
                self._acts_since_obs += 1
                if should_auto_obs(last_act, last_res, self._acts_since_obs, self.options.obs_every,
                                   rupture_pending=ep.state_tracker.needs_fresh_obs):
                    ep.add(self.proxy.obs())
                    self._acts_since_obs = 0
            failed = last_res.startswith(("<res> failed", "<res> partial", "<res> invalid"))
            self._fails = self._fails + 1 if failed else 0
            if last_res.startswith("<res> ok"):
                self._loop_streak = 0
        elif not self.brain.last_failed:
            self._idle += 1
            if self._idle >= self.options.idle_turns_before_nudge and not self.recorder.tracker.completed:
                self.recorder.on_nudge(self.elapsed())
                ep.add(self.proxy.obs())
                ep.add(f"<chat {self.options.order_speaker}> {self.quest.continue_text}")
                self._idle = 0
            else:
                self.sleep(self.options.idle_pause_s)

        if ep.m["loop_blocks"] > previous_blocks:
            self._loop_streak += 1
            ep.compact(reason="loop_break")
            self._temp_boost = 1
            self.brain.temp = max(self.options.temp, 0.80 if self._loop_streak < 3 else 0.90)
            self._acts_since_obs = 0
        elif self._fails >= self.options.max_fails:
            self._fails = 0
            ep.compact(reason="loop_retry")
            self._temp_boost = 1
            self.brain.temp = max(self.options.temp, 0.90)
            self._acts_since_obs = 0
        self.maybe_checkpoint()
        return None

    def _world_answers(self) -> bool:
        try:
            self.world.state(timeout=15.0)
            return True
        except (RuntimeError, TimeoutError, OSError):
            return False

    def _reconnect(self, reason: str) -> bool:
        if self.reconnects >= self.options.max_reconnects:
            return False
        self.reconnects += 1
        self.recorder.on_infra(self.elapsed(), f"bot lost ({reason}); reconnect {self.reconnects}")
        try:
            self.world.close()
        except Exception:
            pass
        try:
            self.sleep(3.0)
            self._connect()
            self.episode.w = self.proxy
            self.episode.compact(reason="rupture:reconnect")
            return True
        except (RuntimeError, TimeoutError, OSError) as exc:
            self.recorder.on_infra(self.elapsed(), f"reconnect failed: {exc}")
            return False

    def run(self) -> str:
        """Run until the quest is done, time is up or the run breaks. Returns the end reason."""
        try:
            self.start()
            errors = 0
            while True:
                try:
                    reason = self.step()
                    if reason:
                        return reason
                    errors = 0
                except BrainUnavailable:
                    raise
                except (RuntimeError, TimeoutError, OSError) as exc:
                    if self.stop_requested:
                        return "interrupted"
                    if self.recorder.tracker.completed:
                        return "goal_reached"
                    if self.elapsed() >= self.limit_s:
                        return "time_limit"
                    message = f"{type(exc).__name__}: {exc}"
                    errors += 1
                    # One rejected call is not a lost bot: reconnect only if it stopped answering.
                    if (errors <= self.options.max_executor_errors and not isinstance(exc, TimeoutError)
                            and self._world_answers()):
                        self.recorder.on_infra(self.elapsed(), f"executor error, run continues: {message}")
                        self.sleep(1.0)
                        self.episode.state_tracker.needs_fresh_obs = True  # rebuild the context next turn
                        continue
                    if not self._reconnect(message):
                        return "world_lost"
                    errors = 0
        except KeyboardInterrupt:
            return "interrupted"
        except DirtyStart as exc:
            self.recorder.on_infra(0.0, f"refusing to start: {exc}")
            return "dirty_start"
        except BrainUnavailable as exc:
            self.recorder.on_infra(self.elapsed(), f"LLM endpoint unavailable: {exc}")
            return "llm_unavailable"
        except (RuntimeError, TimeoutError, OSError) as exc:
            self.recorder.on_infra(self.elapsed(), f"run failed to start: {exc}")
            return "error"
        except Exception as exc:  # harness or pilot bug: keep the evidence, mark the run invalid
            traceback.print_exc()
            self.recorder.on_infra(self.elapsed(), f"harness error: {type(exc).__name__}: {exc}")
            return "error"

    def close(self) -> None:
        if self.world is not None:
            try:
                self.world.close()
            except Exception:
                pass


class RunMonitor(threading.Thread):
    """Side thread of a live run: it keeps working while the loop waits for a long action.

    Writes scorecard.json every `interval_s`, announces new milestones, and aborts the pending
    action shortly after the deadline.
    """

    DEADLINE_GRACE_S = 5.0

    def __init__(self, session: QuestSession, interval_s: float = 30.0, tick_s: float = 1.0,
                 announce: Callable[[str], None] = print) -> None:
        super().__init__(name="ld-monitor", daemon=True)
        self.session = session
        self.interval_s = interval_s
        self.tick_s = tick_s
        self.announce = announce
        self._announced = 0
        self._last = time.monotonic()
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.wait(self.tick_s):
            try:
                self.tick()
            except Exception as exc:  # a missed checkpoint must not stop the run
                print(f"[livediamond] monitor: {exc}", file=sys.stderr)

    def tick(self) -> None:
        session = self.session
        if session._t0 is None:
            return
        tracker = session.recorder.tracker
        with session.recorder.lock:
            fresh = [tracker.splits[i] for i in tracker.split_order[self._announced:]]
        for split in fresh:
            self.announce(f"[livediamond] {split.milestone_id} at {split.elapsed_s:.0f}s (par {split.par_s:.0f}s)")
        self._announced += len(fresh)
        if session.elapsed() > session.limit_s + self.DEADLINE_GRACE_S:
            session.abort_world()
        if time.monotonic() - self._last >= self.interval_s:
            self._last = time.monotonic()
            session.checkpoint()

    def stop(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout=10)
