"""M2X OMEGA v7 — Standalone Live Gameplay Pilot (CognitiveEpisode + Real executor).

    sim/.venv/Scripts/python omega_v7/live_pilot.py --brain m2x
    sim/.venv/Scripts/python omega_v7/live_pilot.py --brain m2x --profile default --max-tokens 4096 --temp 0.0
    sim/.venv/Scripts/python omega_v7/live_pilot.py --brain m2x --view --log results/live_v7.txt --journal results/live_v7.json

Upgrades over `bench/live.py` (without touching frozen `bench/`):
- Reconstructed compaction at 75% of `--max-tokens` / `--max-chars` OR on rupture (death / ambiguous partial).
- Live dynamic refresh of online players in `<world>` (never frozen on startup).
- Append-only EventJournal with exact event_ids, death deduplication, and `export_training_record()`.
- Semantic LoopDetector (catches equivalent `seq[...]` failures across plank species/wording).
- Configurable RPC timeout watchdog (`--rpc-timeout`) for resilient Mineflayer execution.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT / "bench"), str(ROOT / "executor"), str(ROOT / "sim"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from brains import make_brain  # noqa: E402
from client import Real  # noqa: E402
from cognitive_pilot import (  # noqa: E402
    CognitiveEpisode,
    PersonaProfile,
    TURN_MAX_TOKENS,
)

try:
    from live_pilot_guardrail import LivePilotGuardrail  # noqa: E402
except Exception:  # pragma: no cover - graceful fallback if module unavailable
    LivePilotGuardrail = None  # type: ignore[assignment,misc]


class GuardrailTelemetry:
    """Lightweight telemetry tracker for pre-exec guardrail blocks & p95 latency."""

    def __init__(self) -> None:
        self.blocks: int = 0
        self.by_reason: dict[str, int] = {}
        self.latencies_ms: list[float] = []

    def record(self, decision: object) -> None:
        elapsed = float(getattr(decision, "elapsed_ms", 0.0) or 0.0)
        self.latencies_ms.append(elapsed)
        if not getattr(decision, "allowed", True):
            self.blocks += 1
            reason = str(getattr(decision, "primary_reason", "unknown") or "unknown")
            self.by_reason[reason] = self.by_reason.get(reason, 0) + 1

    def p95_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
        return round(ordered[idx], 4)

    def snapshot(self) -> dict[str, object]:
        return {
            "guardrail_blocks": self.blocks,
            "guardrail_by_reason": dict(self.by_reason),
            "guardrail_latency_ms_p95": self.p95_ms(),
        }


def apply_live_guardrail(
    guardrail: object | None,
    lines: list[str],
    world_state: dict[str, object],
    *,
    telemetry: GuardrailTelemetry | None = None,
    order_id: str = "default",
) -> tuple[bool, str]:
    """Check a proposed turn with `LivePilotGuardrail` and record telemetry.

    Returns `(allowed, synthetic_feedback)`. Never raises if `guardrail` is None.
    """
    if guardrail is None:
        return True, ""
    decision = guardrail.check_turn(lines, world_state, order_id=order_id)  # type: ignore[attr-defined]
    if telemetry is not None:
        telemetry.record(decision)
    return bool(decision.allowed), str(decision.feedback or "")


_MUTATING_ACT_RE = re.compile(r"\b(?:mine|craft|smelt|blast|smoke|place)\b")
_ITEM_DELTA_SEG_RE = re.compile(r"^[+-][a-z_][a-z0-9_]*\s+\d+")


def should_auto_obs(
    last_act: str,
    last_res: str,
    acts_since_obs: int,
    obs_every: int,
    *,
    enabled: bool = True,
    rupture_pending: bool = False,
) -> str | None:
    """Return auto-refresh reason when a fresh `w.obs()` should be injected, else None."""
    if not enabled or rupture_pending:
        return None
    if last_res.startswith(("<res> failed", "<res> partial")):
        return "fail_or_partial"
    if last_res.startswith("<res> ok"):
        act_head = last_act.split("expect:", 1)[0] if last_act else ""
        has_item_delta = any(_ITEM_DELTA_SEG_RE.match(seg.strip()) for seg in last_res.split("|")[1:])
        if _MUTATING_ACT_RE.search(act_head) and not has_item_delta:
            return "empty_delta"
    if obs_every > 0 and acts_since_obs >= obs_every:
        return f"every_{obs_every}"
    return None


class Tee:
    """Stream log: file + concise console output."""

    def __init__(self, path: str | Path, echo: bool = True):
        self.f = open(path, "a", encoding="utf-8")
        self.echo = echo

    def write(self, s: str) -> None:
        self.f.write(s)
        self.f.flush()
        if self.echo:
            lines = s.rstrip("\n").split("\n")
            is_obs = bool(lines and lines[0].startswith("<obs>"))
            suppressed = 0
            for l in lines:
                if l.startswith(("<obs>", "</obs>")):
                    continue
                if l.startswith("$"):
                    suppressed += 1
                    continue
                if is_obs and l in ("blocks", "entities", "chests"):
                    continue
                print("  " + l[:220], flush=True)
            if is_obs or suppressed:
                print(f"  [obs] {suppressed} refs ($b/$e/$c)", flush=True)

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass


def load_profile(profile_arg: str) -> PersonaProfile:
    """Resolve `--profile` preset name or file path into a `PersonaProfile`."""
    p = Path(profile_arg)
    if p.exists():
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            tastes = tuple(data.get("tastes", ("palette coherente", "toits a pente"))[:2])
            if len(tastes) < 2:
                tastes = (tastes[0] if tastes else "palette coherente", "fonctionnel d'abord")
            return PersonaProfile(
                name=str(data.get("name", "Maax")),
                tastes=tastes,  # type: ignore[arg-type]
                style=str(data.get("style", "pote de serveur concis FR/EN")),
            )
        return PersonaProfile.from_persona_md(p)

    key = profile_arg.strip().lower()
    if key == "builder":
        return PersonaProfile(
            name="Maax",
            tastes=("bois sombre + pierre + lanternes", "toits a pente et facades avec relief"),
            style="constructeur precis, concis FR/EN",
        )
    if key == "explorer":
        return PersonaProfile(
            name="Maax",
            tastes=("reperage efficace de filons et biomes", "bases legeres bien eclairees"),
            style="eclaireur rapide et concis FR/EN",
        )
    if key == "strict":
        return PersonaProfile(
            name="Maax",
            tastes=("fonctionnel d'abord", "zero gaspillage"),
            style="factuel et minimal",
        )
    return PersonaProfile.from_persona_md()


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="M2X OMEGA v7 Live Cognitive Pilot")
    ap.add_argument("--brain", default="m2x")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--user", default="Maax")
    ap.add_argument("--profile", default="default", help="persona profile preset (default|builder|explorer|strict) or file")
    ap.add_argument("--max-tokens", type=int, default=4096, help="context window token budget (compaction at 75%%)")
    ap.add_argument("--turn-max-tokens", type=int, default=TURN_MAX_TOKENS, help="max tokens per model turn")
    ap.add_argument("--max-chars", type=int, default=24000, help="context char ceiling before compaction")
    ap.add_argument("--compact-ratio", type=float, default=0.75, help="compaction trigger fraction (default 0.75)")
    ap.add_argument("--rpc-timeout", type=float, default=90.0, help="executor RPC timeout in seconds")
    ap.add_argument("--idle-wake", type=float, default=30.0, help="s without news before waking an idle bot")
    ap.add_argument("--hostile", type=int, default=6, help="halt running action when hostile is closer (0 = never)")
    ap.add_argument("--no-chat-halt", action="store_true", help="messages wait for the end of running action")
    ap.add_argument("--no-home", action="store_true", help="do not mark @home at start position")
    ap.add_argument("--view", action="store_true", help="thoughts / actions / results in action bar")
    ap.add_argument("--verbose-chat", action="store_true", help="with --view: mirror everything to chat")
    ap.add_argument("--near", default=None, help="teleport bot next to this player at start")
    ap.add_argument("--clear", action="store_true", help="empty bot inventory at start")
    ap.add_argument("--surface", action="store_true", help="spreadplayers to open surface at start")
    ap.add_argument("--log", default=None, help="stream log file path")
    ap.add_argument("--journal", default=None, help="export CognitiveEpisode training/audit JSON on exit")
    ap.add_argument("--max-fails", type=int, default=6, help="consecutive failed results before pausing wakeups")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (0 = greedy)")
    ap.add_argument("--no-obs-on-chat", action="store_true", help="do not prepend fresh <obs> before incoming player chat")
    ap.add_argument("--no-auto-obs", action="store_true", help="disable periodic/failure fresh <obs> auto-refresh")
    ap.add_argument("--no-guardrail", action="store_true", help="disable pre-exec deterministic live_pilot_guardrail")
    ap.add_argument("--obs-every", type=int, default=5, help="inject fresh <obs> every N actions (default 5)")
    ap.add_argument("--mood", action="store_true", help="enable <mood E I> emission on significant state changes")
    ap.add_argument("--dash", type=int, default=8765, help="dashboard port (0 = off)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    ts = time.strftime("%Y%m%d-%H%M%S")
    log_path = args.log or str(ROOT / "results" / f"omega_live_{ts}.txt")
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    tee = Tee(log_path)
    print(f"log : {log_path}", flush=True)

    dash = None
    stream_log = tee
    if args.dash:
        from dash import Dash, DashLog, DashBrain  # noqa: E402
        dash = Dash(port=args.dash)
        print(f"tableau de bord : {dash.serve()}", flush=True)
        stream_log = DashLog(tee, dash)

    persona = load_profile(args.profile)
    w = Real(host=args.host, port=args.port, user=args.user, rpc_timeout=args.rpc_timeout)

    if args.near:
        w.setup(cmd="command", c=f"tp {w.user} {args.near}", wait=1500)
        time.sleep(5)
    if args.clear:
        w.setup(cmd="command", c=f"clear {w.user}", wait=800)
    if args.surface:
        x, _, z = (int(v) for v in w.state()["pos"])
        print("surface:", w.surface([(x, z), (x + 24, z), (x, z + 24), (x - 24, z), (x, z - 24)]), flush=True)

    w.setup(cmd="chat_halt", on=not args.no_chat_halt)
    w.setup(cmd="interrupts", hurt=True, hostile=args.hostile)
    w.setup(cmd="clear_events")
    if not args.no_home:
        w.setup(cmd="mark", name="home")

    brain = make_brain(args.brain, max_tokens=args.turn_max_tokens)
    brain.temp = args.temp
    if args.view:
        from viewer import View, ViewBrain  # noqa: E402
        view = View(echo=False, quiet=not args.verbose_chat)
        view.live_start(w)
        brain = ViewBrain(brain, view)
    if dash:
        from dash import DashBrain  # noqa: E402
        brain = DashBrain(brain, dash)

    def show_state() -> None:
        if dash:
            try:
                dash.push("state", s=w.state())
            except Exception:
                pass

    brain.reset()
    ep = CognitiveEpisode(
        w,
        brain,
        sc={"name": "omega_live", "profile": args.profile},
        max_chars=args.max_chars,
        max_tokens=args.max_tokens,
        compact_ratio=args.compact_ratio,
        log=stream_log,
        session_id=f"live-{ts}",
        persona=persona,
        enable_mood=args.mood,
        home_marked=not args.no_home,
    )

    players = ep.refresh_online_players()
    if dash:
        dash.push("meta", brain=args.brain, players=players, log=os.path.relpath(log_path, ROOT))
        show_state()

    # Initial reconstructed <world> + fresh <obs>
    guardrail = None if (args.no_guardrail or LivePilotGuardrail is None) else LivePilotGuardrail()
    guardrail_telemetry = GuardrailTelemetry()
    if guardrail is not None:
        setattr(ep, "guardrail", guardrail)
        setattr(ep, "guardrail_telemetry", guardrail_telemetry)
    ep.add(ep.build_world_header(), w.obs(), source="pilot")
    w.heard()  # discard pre-session chat
    auto_obs_label = "off" if args.no_auto_obs else f"every {args.obs_every}"
    print(f"pret (profile={args.profile}, max_tokens={args.max_tokens}, auto_obs={auto_obs_label}) : parle-lui dans le chat (Ctrl+C pour arreter)", flush=True)

    try:
        pending: list[str] = []
        fails = 0
        consec_loops = 0
        temp_boost_turns = 0
        paused_retry = False
        acts_since_obs = 0
        while True:
            if pending:
                if any(l.startswith("<chat ") for l in pending):
                    # Always put fresh <obs> BEFORE new pending <chat> (never bury incoming order!)
                    ep.add_incoming_chat(pending, with_fresh_obs=not args.no_obs_on_chat)
                    if not args.no_obs_on_chat:
                        acts_since_obs = 0
                    consec_loops = 0
                    paused_retry = False
                else:
                    ep.add(*pending)
                pending = []

            if temp_boost_turns > 0:
                temp_boost_turns -= 1
            else:
                brain.temp = args.temp
            paused_retry = False
            prev_blocks = ep.m["loop_blocks"]
            prev_obs_id = ep.state_tracker.obs_id
            r = ep.turn(mode="any")
            heard_now = w.heard()
            pending.extend(heard_now)
            show_state()

            last_act = next((l for l in reversed(ep.stream) if l.startswith("<act>")), "")
            last_res = next((l for l in reversed(ep.stream) if l.startswith("<res>")), "")
            if ep.state_tracker.obs_id != prev_obs_id:
                acts_since_obs = 0
            elif r == "act":
                acts_since_obs += 1
                chat_will_refresh = not args.no_obs_on_chat and any(l.startswith("<chat ") for l in pending)
                if not chat_will_refresh and should_auto_obs(
                    last_act,
                    last_res,
                    acts_since_obs,
                    args.obs_every,
                    enabled=not args.no_auto_obs,
                    rupture_pending=ep.state_tracker.needs_fresh_obs,
                ):
                    ep.add(w.obs())
                    acts_since_obs = 0
                    show_state()

            is_fail = r == "act" and last_res.startswith(("<res> failed", "<res> partial", "<res> invalid"))
            fails = fails + 1 if is_fail else 0
            loop_just_blocked = ep.m["loop_blocks"] > prev_blocks

            if (loop_just_blocked and not heard_now):
                fails = 0
                consec_loops += 1
                if consec_loops < 3:
                    ep.compact(reason="loop_break")
                    acts_since_obs = 0
                    show_state()
                    temp_boost_turns = 1
                    brain.temp = max(args.temp, 0.80)
                    if dash:
                        dash.push(
                            "warn",
                            kind="loop_break",
                            text=f"boucle bloquee ({consec_loops}/3) : compaction + nouvelle idee (temp={brain.temp:.2f})",
                        )
                    continue
                if dash:
                    dash.push("warn", kind="pause", text="boucle semantique persistante : pause courte puis nouvel essai")
                paused_retry = True
            elif r == "act" and (heard_now or fails < args.max_fails):
                if last_res.startswith("<res> ok"):
                    consec_loops = 0
                continue
            elif r == "act":
                fails = 0
                paused_retry = True
                if dash:
                    dash.push(
                        "warn",
                        kind="pause",
                        text=f"{args.max_fails} echecs d'affilee : pause {int(args.idle_wake)} s puis nouvel essai",
                    )

            t0 = time.time()
            players_online = ep.refresh_online_players()
            wait_limit = min(args.idle_wake, 8.0) if (r == "idle" and not paused_retry and not players_online) else args.idle_wake
            if dash:
                dash.push("status", s="idle", text="pause courte" if paused_retry else "attend un message")
            while not pending:
                time.sleep(0.4)
                pending.extend(w.heard())
                if not pending and time.time() - t0 > wait_limit:
                    ep.curiosity.record_free_time(time.time() - t0)
                    t0 = time.time()
                    players_online = ep.refresh_online_players()
                    d = w.delta()
                    show_state()
                    if d:
                        pending.append(d)
                    elif paused_retry:
                        ep.compact(reason="loop_retry")
                        acts_since_obs = 0
                        consec_loops = 0
                        temp_boost_turns = 1
                        brain.temp = max(args.temp, 0.90)
                        paused_retry = False
                        break
                    elif r == "idle" and not players_online:
                        ep.add(w.obs(), source="pilot")
                        acts_since_obs = 0
                        break
    except KeyboardInterrupt:
        print("\narret", flush=True)
    except TimeoutError as exc:
        print(f"\n[watchdog] {exc}", flush=True)
    finally:
        m = ep.summary()
        m.pop("trace", None)
        g_stats = guardrail_telemetry.snapshot()
        print(
            f"tours {m['turns']}, actions {m['acts']} (ok {m['act_ok']}), invalides {m['invalid']}, "
            f"compactions {m['compactions']}, boucles {m['loop_blocks']}, "
            f"guardrail_blocks {g_stats['guardrail_blocks']} (p95 {g_stats['guardrail_latency_ms_p95']}ms), "
            f"messages {len(m['says'])}, ms med {m['ms_med']}",
            flush=True,
        )
        if args.journal:
            jpath = Path(args.journal)
            jpath.parent.mkdir(parents=True, exist_ok=True)
            rec = ep.export_training_record()
            rec["guardrail_telemetry"] = g_stats
            jpath.write_text(
                json.dumps(rec, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"journal : {jpath}", flush=True)
        tee.close()
        try:
            w.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
