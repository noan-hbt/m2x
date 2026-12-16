"""Live play on the real server: talk to the bot in the game chat, it plays on its own between orders.

    sim/.venv/Scripts/python bench/live.py --brain m2x                 # llama-server :8090 and the MC server first
    sim/.venv/Scripts/python bench/live.py --brain m2x --view          # + thoughts / actions in the action bar
    sim/.venv/Scripts/python bench/live.py --brain m2x --view --verbose-chat   # everything in the chat (bench style)

Same stream and loop as the bench (bench/episode.py), with real players instead of scripted orders:
- players' messages (public chat and /msg) reach the stream as `<chat NAME> text` after the current result;
  a message halts the running action (`<res> interrupted`) so the bot answers at once, not after a 4-minute dig;
- the bot is woken after each result (no wake head yet); when it yields (`<eot>` without an action), the code
  waits for a message, up to --idle-wake seconds, then wakes it again with what changed (`<d>`), so it can go
  on by itself;
- hurt / a hostile closer than --hostile blocks halts the action too (like the reflex suite);
- the whole stream goes to results/live_<time>.txt (read it afterwards) and to the console;
- dashboard on http://127.0.0.1:8765 (bench/dash.py, --dash 0 to turn off): current thought / action, body and
  inventory, turns grouped (thought -> action -> result, repeats folded), chat, loop / ignored-message alerts;
- --view: in game, bossbar = current action and its result, action bar = thought, chat = real messages only
  (admin command feedback turned off, it used to flood the ops' chat).
Ctrl+C stops the bot.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "executor"))
sys.path.insert(0, os.path.join(ROOT, "sim"))
from brains import make_brain  # noqa: E402
from episode import Episode, TURN_MAX_TOKENS  # noqa: E402
from client import Real  # noqa: E402
sys.path.insert(0, ROOT)
from runtime_guards import M2XRuntimeGuards  # noqa: E402
from heads.wake_vpc_v2 import AdaptiveWakeControllerV2  # noqa: E402
from memory_rag_v3 import build_mem_block  # noqa: E402


class Tee:
    """Stream log: file + console."""

    def __init__(self, path, echo=True):
        self.f = open(path, "a", encoding="utf-8")
        self.echo = echo

    def write(self, s):
        self.f.write(s)
        self.f.flush()
        if self.echo:
            for l in s.rstrip("\n").split("\n"):
                if not l.startswith(("<obs>", "</obs>")) and not l[:1] in ("$",):
                    print("  " + l[:220], flush=True)


def header(players, home):
    who = ", ".join(players)
    intro = f"session serveur ({who} en ligne)." if players else "personne de connecte, tu joues seul."
    L = ["<world>", intro]
    if home:
        L.append("base @home.")
    L.append("</world>")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brain", default="m2x")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=25570)
    ap.add_argument("--idle-wake", type=float, default=30.0, help="s without news before waking an idle bot")
    ap.add_argument("--hostile", type=int, default=6, help="halt the action when a hostile is closer (0 = never)")
    ap.add_argument("--no-chat-halt", action="store_true", help="messages wait for the end of the running action")
    ap.add_argument("--no-home", action="store_true", help="do not mark @home at the start position")
    ap.add_argument("--max-chars", type=int, default=24000, help="context size before compaction (chars)")
    ap.add_argument("--view", action="store_true", help="thoughts / actions / results in the action bar")
    ap.add_argument("--verbose-chat", action="store_true", help="with --view: everything in the chat")
    ap.add_argument("--near", default=None, help="teleport the bot next to this player at start")
    ap.add_argument("--clear", action="store_true", help="empty the bot's inventory at start")
    ap.add_argument("--surface", action="store_true", help="put the bot on the ground (spreadplayers) at start")
    ap.add_argument("--log", default=None)
    ap.add_argument("--max-fails", type=int, default=6,
                    help="after N failed results in a row, stop waking it at once: wait for a message / --idle-wake")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (0 = greedy, like the bench)")
    ap.add_argument("--no-obs-on-chat", action="store_true",
                    help="do not put a fresh <obs> before a player's message (training data: 0/545 messages after an "
                         "interruption got an answer, ~22%% after an <obs> or a result)")
    ap.add_argument("--dash", type=int, default=8765, help="dashboard port (0 = off)")
    ap.add_argument("--no-guards", action="store_true", help="disable M2/M4/B2/F10 runtime guards")
    args = ap.parse_args()

    log_path = args.log or os.path.join(ROOT, "results", f"live_{time.strftime('%Y%m%d-%H%M%S')}.txt")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    tee = Tee(log_path)
    print(f"log : {log_path}", flush=True)
    dash = None
    if args.dash:
        from dash import Dash, DashLog, DashBrain
        dash = Dash(port=args.dash)
        print(f"tableau de bord : {dash.serve()}", flush=True)
        tee = DashLog(tee, dash)

    w = Real(host=args.host, port=args.port)
    if args.near:
        w.setup(cmd="command", c=f"tp {w.user} {args.near}", wait=1500)
        time.sleep(5)                            # chunks around the new spot (else an empty first <obs>)
    if args.clear:                               # empty inventory (leftovers of old test runs fill it)
        w.setup(cmd="command", c=f"clear {w.user}", wait=800)
    if args.surface:                             # start in the open, not in a cave / an old base
        x, _, z = (int(v) for v in w.state()["pos"])
        print("surface:", w.surface([(x, z), (x + 24, z), (x, z + 24), (x - 24, z), (x, z - 24)]), flush=True)
    w.setup(cmd="chat_halt", on=not args.no_chat_halt)
    w.setup(cmd="interrupts", hurt=True, hostile=args.hostile)
    w.setup(cmd="clear_events")
    if not args.no_home:
        w.setup(cmd="mark", name="home")
    brain = make_brain(args.brain, max_tokens=TURN_MAX_TOKENS)
    brain.temp = args.temp
    if args.view:
        from viewer import View, ViewBrain
        view = View(echo=False, quiet=not args.verbose_chat)
        view.live_start(w)
        brain = ViewBrain(brain, view)
    if dash:
        brain = DashBrain(brain, dash)

    def show_state():
        if dash:
            try:
                dash.push("state", s=w.state())
            except Exception:
                pass
    brain.reset()

    players = w.players()
    guards = None if args.no_guards else M2XRuntimeGuards(os.path.join(ROOT, "results", "live_guards"))
    wake_ctrl = None if args.no_guards else AdaptiveWakeControllerV2()
    hdr = header(players, not args.no_home)
    # Note: do NOT inject raw `[M4 COMMITMENT]` / `<mem>` / `<ev> m2_switch` / `<ev> f10_drive`
    # tags into the LLM prompt (out-of-distribution tags cause copy-loops & override player chat).
    if dash:
        dash.push("meta", brain=args.brain, players=players, log=os.path.relpath(log_path, ROOT))
        show_state()
    ep = Episode(w, brain, {"name": "live"}, header=hdr, max_chars=args.max_chars, log=tee)
    ep.add(*hdr, w.obs())
    w.heard()                                    # drop what was said before the start
    print("pret : parle-lui dans le chat (Ctrl+C pour arreter)", flush=True)
    try:
        pending = []
        fails = 0
        while True:
            if not args.no_obs_on_chat and any(l.startswith("<chat ") for l in pending):
                # fresh sheet (inventory, surroundings) right before the message, the layout the data answers
                pending = [l for l in pending if not l.startswith("<d>")]
                pending.insert(next(i for i, l in enumerate(pending) if l.startswith("<chat ")), w.obs())
            ep.add(*pending)
            if guards is not None:
                for line in pending:
                    if line.startswith("<chat "):
                        guards.on_player_chat(line)
            pending = []
            r = ep.turn(mode="any")
            heard_now = w.heard()
            pending += heard_now                 # messages that arrived during the turn / halted the action
            show_state()
            last_res = next((l for l in reversed(ep.stream) if l.startswith("<res>")), "")
            last_act = next((l for l in reversed(ep.stream) if l.startswith("<act>")), "")
            last_obs = next((l for l in reversed(ep.stream) if l.startswith("<obs>")), "")
            if guards is not None and r == "act" and last_res:
                # Track M4/B2/M2 state silently without injecting out-of-distribution prompt tags
                guards.on_turn_result(last_act, last_res, last_obs=last_obs)
            is_fail = r == "act" and last_res.startswith(("<res> failed", "<res> partial", "<res> invalid"))
            fails = fails + 1 if is_fail else 0
            acts = [l for l in ep.stream[-40:] if l.startswith("<act>")]
            same_3 = r == "act" and len(acts) >= 3 and acts[-1] == acts[-2] == acts[-3]
            same_2_fail = is_fail and len(acts) >= 2 and acts[-1] == acts[-2]
            if same_2_fail and not heard_now:
                # Hard loop-breaker: exact same action failed twice in a row -> stop immediately & wait!
                fails = 0
                if dash:
                    dash.push("warn", kind="pause", text="même action échouée 2× : boucle bloquée, attend un message")
            elif r == "act" and not heard_now and same_3:
                # same action 3x in a row -> stop immediate wake-ups
                fails = 0
                if dash:
                    dash.push("warn", kind="pause", text="même action 3× d'affilée : plus de réveil immédiat")
            elif r == "act" and (heard_now or fails < args.max_fails):
                continue
            elif r == "act":
                # failing in a loop -> stop immediate wake-ups
                fails = 0
                if dash:
                    dash.push("warn", kind="pause", text=f"{args.max_fails} échecs d'affilée : plus de réveil immédiat, "
                              f"attend un message ou {int(args.idle_wake)} s")
            # yielded: wake on a message; every --idle-wake s, also on what changed (<d>), so it can go on alone.
            # Nothing new at all: keep waiting (waking it on an unchanged stream only makes it repeat itself).
            t0 = time.time()
            if dash:
                dash.push("status", s="idle", text="attend un message")
            while not pending:
                time.sleep(0.4)
                pending += w.heard()
                if not pending and time.time() - t0 > args.idle_wake:
                    t0 = time.time()
                    d = w.delta()
                    show_state()
                    if d:
                        pending.append(d)
    except KeyboardInterrupt:
        print("\narret", flush=True)
    finally:
        m = ep.summary()
        m.pop("trace", None)
        print(f"tours {m['turns']}, actions {m['acts']} (ok {m['act_ok']}), invalides {m['invalid']}, "
              f"messages {len(m['says'])}, ms med {m['ms_med']}", flush=True)
        try:
            if guards is not None:
                guards.close()
        except Exception:
            pass
        try:
            w.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
