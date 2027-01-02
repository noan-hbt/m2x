"""Multi-instance Live Minecraft 1.21.11 Bot Runner (drives `executor/serve.js`).

Connects one M2X bot (e.g. `Maax_v11`, `Maax_R1`, `Maax_R2`, `Maax_MoE`) to a live
Minecraft 1.21.11 server and queries ANY `/completion` HTTP endpoint (`llama-server`,
`lumen_hf_server.py`, `lumen_hf_pool.py`, or `moe_upcycle.py`).

P0 Reliability Features:
  - Per-op timeout + out-of-band `abort` + watchdog restart on `_Bridge.call()`
    (never deadlocks on `stdout.readline()` or full `stderr` pipe).
  - Properly consumes `res.get("lines", [])` for prompt history and `res.get("out")`
    for structured outcome status/cause/death inspection.
  - Aborts remaining `<act>` lines in a multi-line turn immediately on non-`ok` or death.
  - Prepends pinned `<mem v=1>` persistent memory block right before `<obs>` every turn
    (never evicted by `--history-lines`).
  - Hard anti-loop circuit-breaker: after 2 identical failing `(verb, target)` actions,
    injects `<ev> repeated_failure <verb> <target> -> pivot` and passes `blocked_verbs`
    + `blocked_pairs` into Dynamic GBNF v2 for the next turn.
  - Passes live `places`, `routines`, `blueprints`, `inventory`, `blocked_verbs`, and
    `blocked_pairs` into `_build_grammar()`.
  - Supports `--max-turns`, deduplicates unchanged `<obs>`, and uses stage-aware nudges.

Usage:
    python3 -B -u executor/live_bot_runner.py \
        --user Maax_v11 --server http://127.0.0.1:8081 \
        --mc-host 127.0.0.1 --mc-port 25570 \
        --use-gbnf --dynamic-gbnf --max-turns 0
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dsl"))

import gbnf as static_gbnf  # noqa: E402
import parse as dsl_parse  # noqa: E402
from lumen.mem_schema import (  # noqa: E402
    active_blocked_pairs,
    active_blocked_verbs,
    build_mem_state_from_executor,
    is_circuit_broken,
    render_mem_block,
    update_fail_ledger,
)

try:
    from lumen.dynamic_gbnf import build_dynamic_gbnf
    HAS_DYNAMIC_GBNF = True
except Exception:
    HAS_DYNAMIC_GBNF = False

try:
    from diamondbench_v2.format_v2 import format_world_header as _format_v2_world_header
except Exception:
    _format_v2_world_header = None  # type: ignore[assignment]


def _normalize_mc_dim(raw_dim: Any) -> str:
    s = str(raw_dim or "overworld").strip().lower()
    if "nether" in s:
        return "nether"
    if "end" in s:
        return "end"
    return "overworld"


def _format_live_world_header(
    state: Dict[str, Any],
    players: Sequence[str],
    *,
    bot_user: str,
    owners: Sequence[str] = (),
) -> str:
    """Emit the exact canonical 1.21.11 `<world>...</world>` header matching Phase B / B.5 / v2."""
    dim = _normalize_mc_dim(state.get("dimension") or state.get("dim"))
    biome = str(state.get("biome") or "plains").strip().lower().replace("minecraft:", "") or "plains"
    structure = str(state.get("structure") or "none").strip().lower() or "none"

    other_players = [str(p).strip() for p in players if str(p).strip() and str(p).strip() != bot_user]
    owner_list = [str(o).strip() for o in owners if str(o).strip()]
    if other_players:
        mode = "coop"
        online = list(dict.fromkeys(owner_list + other_players))
        owner = owner_list[0] if owner_list else online[0]
    else:
        mode = "solo"
        online = [bot_user]
        owner = owner_list[0] if owner_list else bot_user

    if _format_v2_world_header is not None:
        return _format_v2_world_header(
            mode=mode,
            dim=dim,
            biome=biome,
            structure=structure,
            online=online,
            owner=owner,
        )
    return (
        "<world>\n"
        f"mode={mode} ; dim={dim} ; biome={biome} ; structure={structure} ; "
        f"mc=1.21.11 ; online={', '.join(online)} ; owner={owner}\n"
        "</world>"
    )


def _state_progress_signature(state: Dict[str, Any]) -> Tuple[Tuple[int, int, int], Tuple[Tuple[str, int], ...]]:
    """Coarse `(pos_2m_grid, sorted_inv)` signature used to detect zero-progress idle loops."""
    pos_raw = state.get("pos") or [0, 0, 0]
    try:
        pos_key = (
            int(float(pos_raw[0]) // 2),
            int(float(pos_raw[1]) // 2),
            int(float(pos_raw[2]) // 2),
        )
    except Exception:
        pos_key = (0, 0, 0)
    inv_raw = state.get("inventory") if isinstance(state.get("inventory"), dict) else state.get("inv")
    inv_sig: List[Tuple[str, int]] = []
    if isinstance(inv_raw, dict):
        for k, v in sorted(inv_raw.items()):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) > 0:
                inv_sig.append((str(k), int(v)))
    return pos_key, tuple(inv_sig)


_STAGE_NUDGES: Dict[str, str] = {
    "wood": "passe a l'action : coupe du bois (chop), craft une crafting_table et une wooden_pickaxe.",
    "stone": "passe a l'action : mine de la pierre (stone/cobblestone) et craft des outils en pierre + un furnace.",
    "iron": "passe a l'action : mine du fer (iron_ore) et du charbon, fais fondre (smelt raw_iron) et craft une iron_pickaxe et un shield.",
    "diamond": "passe a l'action : descends miner (descend to_y=-54) pour trouver des diamants et craft une diamond_pickaxe + water_bucket.",
    "nether": "passe a l'action : recupere de l'obsidienne + flint_and_steel, construis et traverse un nether_portal.",
    "fortress": "passe a l'action : explore le Nether pour trouver une forteresse (blaze_rod) et des ender_pearls (barter/endermen).",
    "stronghold": "passe a l'action : lance un ender_eye (use ender_eye) pour trianguler le stronghold et remplir le portail de l'End.",
    "end": "passe a l'action : detruis les end_crystal a l'arc (shoot) puis combats l'Ender Dragon.",
    "dragon_done": "explore, securise la base ou reponds aux joueurs.",
}

_ACT_VERB_RE = re.compile(r"^<act>\s+(?:seq\[\s*|repeat\(\d+\)\s+|if\([^)]*\)\s+)?([a-z_][a-z0-9_]*)(?:\s+([^\s;\]=]+))?")


def _extract_verb_target(act_line: str) -> Tuple[str, str]:
    """Extract canonical `(verb, target)` from an `<act>` DSL line for the circuit-breaker."""
    try:
        parsed = dsl_parse.parse_segment(act_line, None)
        if parsed.get("ok"):
            ast = parsed.get("ast") or {}
            stmt = ast.get("stmt")
            # Walk down to first call
            while isinstance(stmt, dict) and stmt.get("op") != "call":
                op = stmt.get("op")
                if op == "seq" and stmt.get("body"):
                    stmt = stmt["body"][0]
                elif op == "repeat":
                    stmt = stmt.get("body")
                elif op == "if":
                    stmt = stmt.get("then")
                else:
                    break
            if isinstance(stmt, dict) and stmt.get("op") == "call":
                verb = str(stmt.get("verb") or "").lower()
                args = stmt.get("args") or {}
                for k in ("block", "item", "target", "food", "crop", "species", "input", "plan", "from", "to", "on"):
                    v = args.get(k)
                    if isinstance(v, dict):
                        if "name" in v:
                            return verb, str(v["name"]).lower()
                        if "tag" in v:
                            return verb, f"tag:{v['tag']}".lower()
                        if "place" in v:
                            return verb, f"@{v['place']}".lower()
                        if "entity" in v:
                            ref = v.get("ref")
                            return verb, (f"#{v['entity']}.{ref}" if ref else f"#{v['entity']}").lower()
                        if "ref" in v and "i" in v:
                            return verb, f"${v['ref']}{v['i']}".lower()
                    elif isinstance(v, str) and v.strip():
                        return verb, v.strip().lower()
                return verb, "*"
    except Exception:
        pass
    m = _ACT_VERB_RE.match(act_line.strip())
    if m:
        verb = m.group(1).lower()
        tgt = (m.group(2) or "*").lower()
        if tgt == "expect:":
            tgt = "*"
        return verb, tgt
    return "unknown", "*"


def _normalize_obs_for_dedup(obs_line: str) -> str:
    """Strip clock minute ticks so unchanged `<obs>` frames deduplicate cleanly."""
    if not obs_line:
        return ""
    return re.sub(r"^t\s+\d+d\s+\d+:\d+", "t _d __:__", obs_line, flags=re.M)


class _Bridge:
    """Non-blocking, timeout-guarded JSON-lines bridge to `executor/serve.js`."""

    FAST_OPS = frozenset({"obs", "delta", "events", "heard", "players", "state", "status", "abort", "quit", "save_state"})

    def __init__(
        self,
        mc_host: str,
        mc_port: int,
        user: str,
        *,
        state_file: Optional[str] = None,
        ready_timeout_s: float = 45.0,
        default_op_timeout_s: float = 180.0,
    ) -> None:
        cmd = [
            "node",
            str(ROOT / "executor" / "serve.js"),
            "--host", mc_host,
            "--port", str(mc_port),
            "--user", user,
        ]
        if state_file:
            cmd.extend(["--state-file", state_file])
        self.default_op_timeout_s = float(default_op_timeout_s)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=str(ROOT),
        )
        self._id = 0
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: Dict[int, "queue.Queue[Optional[Dict[str, Any]]]"] = {}
        self._ready_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=4)
        self._stderr_tail: Deque[str] = collections.deque(maxlen=40)
        self._closed = False

        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            msg = self._ready_q.get(timeout=ready_timeout_s)
        except queue.Empty as exc:
            self.kill()
            raise TimeoutError(
                f"serve.js did not become ready within {ready_timeout_s}s; stderr={self.stderr_summary()}"
            ) from exc
        if not msg or not msg.get("ready"):
            self.kill()
            raise RuntimeError(f"serve.js exited before ready: msg={msg} stderr={self.stderr_summary()}")

    def stderr_summary(self) -> str:
        return " | ".join(list(self._stderr_tail)[-6:])[:400]

    def is_alive(self) -> bool:
        return (not self._closed) and (self.proc.poll() is None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for ln in self.proc.stderr:
                s = ln.strip()
                if s:
                    self._stderr_tail.append(s)
        except Exception:
            pass

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:
                s = raw.strip()
                if not s:
                    continue
                try:
                    msg = json.loads(s)
                except Exception:
                    continue
                if msg.get("ready"):
                    try:
                        self._ready_q.put_nowait(msg)
                    except queue.Full:
                        pass
                    continue
                mid = msg.get("id")
                if isinstance(mid, int):
                    with self._pending_lock:
                        q = self._pending.get(mid)
                    if q is not None:
                        q.put(msg)
        finally:
            self._closed = True
            try:
                self._ready_q.put_nowait(None)
            except queue.Full:
                pass
            with self._pending_lock:
                for q in self._pending.values():
                    try:
                        q.put_nowait(None)
                    except Exception:
                        pass

    def _send_raw(self, req: Dict[str, Any]) -> None:
        if not self.is_alive() or self.proc.stdin is None:
            raise RuntimeError(f"serve.js is not running ({self.stderr_summary()})")
        with self._write_lock:
            self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()

    def call(self, op: str, *, timeout_s: Optional[float] = None, **kw: Any) -> Dict[str, Any]:
        eff_timeout = float(timeout_s) if timeout_s is not None else (
            15.0 if op in self.FAST_OPS else self.default_op_timeout_s
        )
        with self._pending_lock:
            self._id += 1
            req_id = self._id
            resp_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=2)
            self._pending[req_id] = resp_q
        try:
            self._send_raw({"id": req_id, "op": op, **kw})
            try:
                msg = resp_q.get(timeout=eff_timeout)
            except queue.Empty as exc:
                # Watchdog: attempt out-of-band abort first for stuck long actions before killing process
                if op not in ("abort", "quit") and self.is_alive():
                    try:
                        self._send_raw({"id": -req_id, "op": "abort"})
                        msg_after = resp_q.get(timeout=3.0)
                        if msg_after is not None:
                            return msg_after
                    except Exception:
                        pass
                self.kill()
                raise TimeoutError(
                    f"serve.js op={op} timed out after {eff_timeout:.1f}s (watchdog killed bridge; stderr={self.stderr_summary()})"
                ) from exc
            if msg is None:
                raise RuntimeError(f"serve.js closed stdout during op={op} ({self.stderr_summary()})")
            return msg
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def kill(self) -> None:
        self._closed = True
        try:
            self.proc.kill()
        except Exception:
            pass

    def close(self) -> None:
        if not self._closed and self.proc.poll() is None:
            try:
                self.call("quit", timeout_s=3.0)
            except Exception:
                pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            self.kill()
        self._closed = True


def _post_completion(
    url: str,
    prompt: str,
    *,
    n_predict: int,
    temp: float,
    grammar: Optional[str],
    slot_id: int = -1,
) -> Tuple[str, Dict[str, Any]]:
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "n_predict": int(n_predict),
        "temperature": float(temp),
        "top_k": 1 if temp <= 0.0 else 40,
        "cache_prompt": True,
        "stop": ["<eot>"],
    }
    if int(slot_id) >= 0:
        payload["id_slot"] = int(slot_id)
    if grammar:
        payload["grammar"] = grammar
    req = urllib.request.Request(
        url.rstrip("/") + "/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    txt = str(body.get("content") or "").rstrip()
    if not txt.endswith("<eot>"):
        txt = txt + "\n<eot>"
    return txt.strip(), body


def _build_grammar(
    state: Dict[str, Any],
    players: List[str],
    *,
    dynamic: bool,
    blocked_verbs: Optional[Sequence[str]] = None,
    blocked_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    authorized_players: Optional[Sequence[str]] = None,
) -> Optional[str]:
    inv_raw = state.get("inventory") if isinstance(state.get("inventory"), dict) else state.get("inv")
    inv = {str(k): int(v) for k, v in inv_raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0} if isinstance(inv_raw, dict) else {}
    owned = sorted(inv.keys())

    raw_places = state.get("places") or []
    places = sorted({
        str(p[0]) for p in raw_places
        if isinstance(p, (list, tuple)) and p and isinstance(p[0], str)
    })
    routines = [str(r) for r in (state.get("routines") or []) if str(r).strip()]
    blueprints = [str(b) for b in (state.get("blueprints") or []) if str(b).strip()]
    auth = list(authorized_players) if authorized_players else []

    if dynamic and HAS_DYNAMIC_GBNF:
        try:
            g_state: Dict[str, Any] = {
                "inventory": inv,
                "owned_items": owned,
                "nearby_players": players,
                "authorized_players": auth,
                "strict_authority": bool(auth),
                "refs": {"b": 16, "e": 12, "c": 8},
                "places": places,
                "known_places": places,
                "routines": routines,
                "blueprints": blueprints,
                "blocked_verbs": list(blocked_verbs or ()),
                "blocked_pairs": list(blocked_pairs or ()),
            }
            return build_dynamic_gbnf(g_state).grammar
        except Exception:
            pass
    try:
        return static_gbnf.turn_grammar({
            "refs": {"b": 16, "e": 12, "c": 8},
            "players": players,
            "places": places,
            "routines": routines,
            "blueprints": blueprints,
        })
    except Exception:
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--mc-host", default="127.0.0.1")
    ap.add_argument("--mc-port", type=int, default=25570)
    ap.add_argument("--temp", type=float, default=0.2)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--use-gbnf", action="store_true")
    ap.add_argument("--dynamic-gbnf", action="store_true")
    ap.add_argument("--sleep-s", type=float, default=1.5)
    ap.add_argument("--history-lines", type=int, default=80)
    ap.add_argument("--max-turns", type=int, default=0, help="Stop cleanly after N turns (0 = run forever)")
    ap.add_argument("--op-timeout", type=float, default=180.0, help="Per-action bridge watchdog timeout in seconds")
    ap.add_argument("--state-file", default=None, help="Optional persistent executor snapshot path")
    ap.add_argument("--slot-id", type=int, default=-1, help="Fixed llama-server KV-cache slot id (>=0) for multi-bot prefix reuse")
    ap.add_argument("--owner", action="append", default=[], help="Optional authorized owner player name(s)")
    ap.add_argument(
        "--goal",
        default="Recolte du bois, craft une crafting_table, fabrique une pioche en bois puis en pierre, mine du charbon et du fer, trouve a manger et construis un abri.",
    )
    args = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] [{args.user}] {msg}", flush=True)

    turns_completed = 0
    fail_ledger: List[Dict[str, Any]] = []

    while True:
        br: Optional[_Bridge] = None
        try:
            log(f"connecting to MC {args.mc_host}:{args.mc_port} -> LLM {args.server}")
            br = _Bridge(
                args.mc_host,
                args.mc_port,
                args.user,
                state_file=args.state_file,
                default_op_timeout_s=args.op_timeout,
            )
            log("spawned and ready!")
            history: List[str] = []
            last_reply = ""
            last_obs_norm = ""
            last_progress_sig: Optional[Tuple[Tuple[int, int, int], Tuple[Tuple[str, int], ...]]] = None
            idle_streak = 0
            no_progress_streak = 0
            pending_blocked_verbs: List[str] = []
            pending_blocked_pairs: List[Tuple[str, str]] = []

            while True:
                if args.max_turns > 0 and turns_completed >= args.max_turns:
                    log(f"reached --max-turns={args.max_turns}; shutting down cleanly")
                    br.close()
                    return 0

                obs_r = br.call("obs")
                evs_r = br.call("events")
                heard_r = br.call("heard")
                players_r = br.call("players")
                st_r = br.call("state")

                obs_line = str(obs_r.get("obs") or "").strip()
                players = list(players_r.get("players") or [])
                heard = list(heard_r.get("lines") or [])
                events = list(evs_r.get("events") or [])
                state = st_r.get("state") or {}

                # Canonical dynamic 1.21.11 `<world>...</world>` header (tracks dim/biome/players live!)
                goal_speaker = args.owner[0] if args.owner else args.user
                header_lines: List[str] = [
                    _format_live_world_header(state, players, bot_user=args.user, owners=args.owner),
                    f"<chat {goal_speaker}> {args.goal}",
                ]

                for e in events:
                    history.append(str(e))
                for h in heard:
                    history.append(str(h))

                # Build canonical pinned `<mem v=1>` block (always prepended before current `<obs>`, never evicted!)
                now_ts = time.time()
                mem_state = build_mem_state_from_executor(state, ledger=fail_ledger, now=now_ts)
                mem_block = render_mem_block(mem_state, now=now_ts)
                cur_phase = str((mem_state.get("dag") or {}).get("phase") or "wood")

                # Track zero-progress idle loops (e.g. repeated stop/wait or stuck pos+inv)
                prog_sig = _state_progress_signature(state)
                if last_progress_sig is not None and prog_sig == last_progress_sig:
                    no_progress_streak += 1
                else:
                    no_progress_streak = 0
                last_progress_sig = prog_sig

                if no_progress_streak >= 2:
                    ev_idle = "<ev> idle_no_progress -> pivot"
                    if not history or history[-1] != ev_idle:
                        history.append(ev_idle)
                    log(f"  [NO-PROGRESS-BREAKER] {ev_idle} (blocking stop/wait)")
                    for v_idle in ("wait", "stop"):
                        if v_idle not in pending_blocked_verbs:
                            pending_blocked_verbs.append(v_idle)
                    no_progress_streak = 0

                # Deduplicate unchanged `<obs>` in rolling history while always presenting current `<obs>` after `<mem>`
                obs_norm = _normalize_obs_for_dedup(obs_line)
                obs_changed = bool(obs_line and obs_norm != last_obs_norm)
                if obs_changed:
                    last_obs_norm = obs_norm

                if idle_streak >= 2:
                    nudge_txt = _STAGE_NUDGES.get(cur_phase, _STAGE_NUDGES["wood"])
                    history.append(f"<chat {goal_speaker}> {args.user}, {nudge_txt}")
                    idle_streak = 0

                # Trim ONLY rolling history; header_lines and pinned `<mem v=1>` are NEVER evicted.
                max_roll = max(10, int(args.history_lines) - len(header_lines))
                if len(history) > max_roll:
                    history = history[-max_roll:]

                prompt_parts = list(header_lines) + list(history) + [mem_block]
                if obs_line:
                    prompt_parts.append(obs_line)
                prompt = "\n".join(prompt_parts) + "\n"

                # Active circuit-breaker blocks for this turn
                eff_blocked_verbs = sorted(set(pending_blocked_verbs) | set(active_blocked_verbs(fail_ledger, threshold=2, now=now_ts)))
                eff_blocked_pairs = list(dict.fromkeys(list(pending_blocked_pairs) + active_blocked_pairs(fail_ledger, threshold=2, now=now_ts)))
                pending_blocked_verbs = []
                pending_blocked_pairs = []

                gram = (
                    _build_grammar(
                        state,
                        players,
                        dynamic=bool(args.dynamic_gbnf),
                        blocked_verbs=eff_blocked_verbs,
                        blocked_pairs=eff_blocked_pairs,
                        authorized_players=args.owner,
                    )
                    if (args.use_gbnf or args.dynamic_gbnf)
                    else None
                )

                t0 = time.perf_counter()
                reply, resp_meta = _post_completion(
                    args.server,
                    prompt,
                    n_predict=args.n_predict,
                    temp=args.temp,
                    grammar=gram,
                    slot_id=args.slot_id,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                if resp_meta.get("gbnf_error"):
                    log(f"WARN gbnf_error={resp_meta.get('gbnf_error_detail')} ({ms:.0f}ms)")
                timings = resp_meta.get("timings") if isinstance(resp_meta.get("timings"), dict) else {}
                cache_n = int(timings.get("cache_n", 0) or 0)
                cache_tag = f" cache={cache_n}" if cache_n > 0 else ""
                log(f"[T{turns_completed + 1} phase={cur_phase}] ({ms:.0f}ms{cache_tag}) {reply.replace(chr(10), ' | ')}")

                # Append current `<obs>` once to rolling history ONLY if it changed
                if obs_changed and obs_line:
                    history.append(obs_line)

                act_lines_in_reply = [ln.strip() for ln in reply.splitlines() if ln.strip().startswith("<act>")]
                has_act = bool(act_lines_in_reply)
                only_idle_act = has_act and all(
                    _extract_verb_target(al)[0] in ("wait", "stop") for al in act_lines_in_reply
                )
                is_duplicate_reply = bool(reply.strip() and reply.strip() == last_reply.strip())
                if (not has_act) or only_idle_act or is_duplicate_reply:
                    idle_streak += 1
                    if only_idle_act:
                        no_progress_streak += 1
                else:
                    idle_streak = 0
                last_reply = reply

                # Anti-poisoning dedup: avoid pushing identical repeated replies into rolling context
                if is_duplicate_reply:
                    ev_dup = "<ev> repeated_reply -> pivot"
                    if not history or history[-1] != ev_dup:
                        history.append(ev_dup)
                    log(f"  [HISTORY-DEDUP] suppressed duplicate reply from context")

                aborted_turn = False
                for ln in reply.splitlines():
                    s = ln.strip()
                    if not s:
                        continue
                    if aborted_turn and s.startswith("<act>"):
                        log(f"  [abort-turn] skipping remaining <act>: {s}")
                        continue
                    if not is_duplicate_reply:
                        history.append(s)
                    if s.startswith(("<say", "<act>", "<q>", "<meta>")):
                        res = br.call("do", line=s)
                        if not res.get("ok", True):
                            err_s = str(res.get("error") or "bridge_error")
                            history.append(f"<res> failed 0s | {err_s}")
                            log(f"  -> bridge error: {err_s}")
                            if s.startswith("<act>"):
                                aborted_turn = True
                            continue

                        # Properly consume `res.get("lines", [])` (NEVER raw dict `res.get("out")`!)
                        out_lines = res.get("lines") or []
                        if isinstance(out_lines, list):
                            for ol in out_lines:
                                ol_s = str(ol).strip()
                                if ol_s:
                                    history.append(ol_s)
                                    if ol_s.startswith(("<res>", "<ev>")):
                                        log(f"  -> {ol_s}")
                        elif out_lines:
                            history.append(str(out_lines))

                        # Inspect structured `out` for multi-line abort + circuit-breaker
                        if s.startswith("<act>"):
                            out_obj = res.get("out") if isinstance(res.get("out"), dict) else {}
                            status = str(out_obj.get("status") or ("ok" if any(str(x).startswith("<res> ok") for x in out_lines) else "failed"))
                            cause = str(out_obj.get("cause") or ("ok" if status == "ok" else "failed"))
                            died = (cause == "died") or any(str(x).startswith("<ev> died ") for x in out_lines)

                            verb, target = _extract_verb_target(s)
                            now_act = time.time()
                            fail_ledger = update_fail_ledger(
                                fail_ledger, verb, target, cause, ok=(status == "ok"), now=now_act
                            )

                            if status != "ok" or died:
                                aborted_turn = True
                                # Specific explore reflex when chopping/mining logs finds no trees nearby
                                joined_out = " ".join(str(x) for x in out_lines).lower()
                                if (verb == "chop" or (verb == "mine" and "log" in target)) and (
                                    "no_target_known" in cause.lower()
                                    or "no_target" in joined_out
                                    or "no_tree" in joined_out
                                    or "not_found" in joined_out
                                ):
                                    ev_tree = "<ev> no_trees_nearby -> explore"
                                    history.append(ev_tree)
                                    log(f"  [EXPLORE-REFLEX] {ev_tree}")
                                if is_circuit_broken(fail_ledger, verb, target, threshold=2, now=now_act):
                                    ev_msg = f"<ev> repeated_failure {verb} {target} -> pivot"
                                    history.append(ev_msg)
                                    log(f"  [CIRCUIT-BREAKER] {ev_msg}")
                                    if verb not in pending_blocked_verbs:
                                        pending_blocked_verbs.append(verb)
                                    if (verb, target) not in pending_blocked_pairs:
                                        pending_blocked_pairs.append((verb, target))

                turns_completed += 1
                time.sleep(max(0.2, args.sleep_s))
        except KeyboardInterrupt:
            if br:
                br.close()
            return 0
        except Exception as exc:
            log(f"ERR: {exc} (watchdog reconnecting in 5s)")
            if br:
                br.close()
            time.sleep(5.0)


if __name__ == "__main__":
    raise SystemExit(main())
