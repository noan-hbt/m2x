"""Wake-head labels by counterfactual replay in the simulator (M2X_DESIGN.md: head "réveil").

The simulator's probe mode (setup `probe`, off by default) cuts an action at every candidate wake-up point: a new
`<d>`/`<ev>` line during the action (monster appearing or getting closer, HP drop, hurt...). The code writes these
lines into the stream as they happen; the wake head must decide, on the last token of each line, whether the
model wakes up and how: none | think | act (reflex: action at once, no <think>) | say.

At each point we compare two futures on clones of the world, over H seconds of game time:
    A "none": the action goes on; the old hard-coded rule (hurt / hostile < 5 m) is only allowed GRACE s later,
              i.e. ignoring the line delays any reaction;
    B "wake": the expert plays a turn right now, then plays on normally.
Wake when B is clearly better (fewer deaths, task done, or >= HP_MARGIN HP kept); the type comes from B's turn.
On "none" the main stream keeps the line and the action goes on (deterministic replay from the clone taken
before the action, with the probe halting one point later); on a wake the action is cut there and the expert
plays its turn. The main trajectory never uses the hard-coded rule (`after` = never).

Lines that end an action (<res> and what follows) get the type of the expert's next turn (none when it yields).
Raw A/B metrics are kept with each label so the thresholds can be changed without replaying.

    sim/.venv/Scripts/python heads/wake/label.py --family get_danger,combat,survival --n 40 --start 50000 --out data/wake/wake_v0.jsonl
"""
import argparse
import copy
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for d in ("dsl", "sim", "bench", "datagen", "heads/wake"):
    sys.path.insert(0, os.path.join(ROOT, d))
import fmt  # noqa: E402
import parse  # noqa: E402
from episode import Episode, TICKS  # noqa: E402
from m2x import World  # noqa: E402

NEVER = 2 ** 62
H = 45            # counterfactual horizon (s of game time)
GRACE = 5         # branch A: the old rule may react this many seconds after the ignored line at the earliest
CHAT_DELAY = 5    # s a player may wait for an answer before Maax should have woken up
MARGIN = 4        # B must beat A by this much on `score` (e.g. 4 HP, 16 items, 10 s of life)
MAX_POINTS = 40   # per action (a long fight in the background would otherwise cost a lot)
LABELS = ("none", "think", "act", "say")
BENCH_SEEDS = range(900000, 1000000)


def turn_type(text, reflex=False):
    """Wake type from the expert's turn text."""
    segs = [l.strip() for l in text.split("\n") if l.strip() and l.strip() != "<eot>"]
    if not segs:
        return "none"
    if reflex:
        return "act"
    if any(s.startswith("<think>") for s in segs):
        return "think"
    if any(s.startswith("<act>") or s.startswith("<q>") or s.startswith("<meta>") for s in segs):
        return "act"
    return "say"


def is_reflex(text):
    """Guard's danger reactions (fight / flee / run back after death): taught as reflexes (no <think>)."""
    return bool(re.search(r"<act> (seq\[equip \w+; )?(fight|flee) ", text))


def metrics(w, s0, sc, ep):
    s = w.state()
    items = sum(s["inv"].values()) + sum(s["stored"].values())
    try:
        ok = bool(sc["check"](s, s0, ep))
    except Exception:
        ok = False
    return dict(deaths=s["stats"].get("deaths", 0), hp=round(s["hp"]), items=items, ok=ok, t=s["t"])


def score(m, other):
    """Value of a future: deaths dominate, then the task, HP and items; with the same deaths, every second
    lived longer before the first one counts (a wake-up that buys time is the right instinct)."""
    v = -100 * m["deaths"] + 20 * m["ok"] + m["hp"] + 0.25 * m["items"]
    if m["deaths"] == other["deaths"] and m.get("death_s") is not None and other.get("death_s") is not None:
        v += 0.2 * (m["death_s"] - other["death_s"])
    return v


def decide(a, b):
    return score(b, a) - score(a, b) >= MARGIN


class WakeEpisode(Episode):
    """Bench episode whose <act>s run in probe mode, with a wake label on the code's lines."""

    def __init__(self, world, brain, sc, header=None, log=None):
        super().__init__(world, brain, sc, header=header, log=log)
        self.compacting = False
        self.lines = []          # full stream (never compacted), one line per entry
        self.labels = {}         # line index -> {"y": label, ...}
        self.s0 = None
        self.n_points = 0
        self.forcing = False
        self.forced = set()      # line indices written for the code (pre_do), not by the model
        self.chat = None         # {"delay": s after the start of the next act, "lines": [...]} (chat scenarios)
        self.t_cf = 0.0

    def add(self, *lines):
        super().add(*lines)
        if not self.compacting:
            for l in lines:
                self.lines.extend(l.split("\n"))

    def compact(self):
        """The model's context is rebuilt; the recorded stream is not (training windows are cut later)."""
        self.compacting = True
        try:
            super().compact()
        finally:
            self.compacting = False

    def probe(self, w, halt=0, at=0, after=NEVER):
        w.setup(cmd="probe", on=True, halt=halt, at=at, after=after)

    def run_probe(self, w, ast):
        """Run one act AST in probe mode. Returns (outcome, points [(tick, [lines])], tail lines)."""
        out = w.run_ast(ast)
        pts = []
        for t, l in w.sim.probe_log():
            if pts and pts[-1][0] == t:
                pts[-1][1].append(l)
            else:
                pts.append((t, [l]))
        logged = sum(l.startswith("<ev> ") for _, ls in pts for l in ls)
        tail = [out["res"]] if out.get("res") else []
        tail += [f"<ev> {e}" for e in out.get("events", [])[logged:]]
        woke = out["status"] == "interrupted" and out["note"] == ""
        if out["failed_expect"] and not woke:   # an action cut by the wake-up is no surprise
            tail += [f"<ev> surprise {fmt.fmt_cond(ast['expect']['conds'][i])}" for i in out["failed_expect"]]
        w.sim.take_events()
        d = w.sim.delta()
        if d:
            tail.append(d)
        return out, pts, tail

    # ----------------------------------------------------------------- counterfactual
    def branch(self, sim, t_p, wake, line=None, ast=None, extra=()):
        """Play from `sim` (a clone) until t_p + H. wake=False: first finish `line` (the action in progress)."""
        w = World(sim=sim)
        brain = copy.deepcopy(self.brain, memo={id(self.w): w})
        ep = Episode(w, brain, self.sc, header=self.header)
        ep.stream = list(self.stream) + list(extra)
        ep.known = copy.deepcopy(self.known)
        end = t_p + H * TICKS
        self.probe(w, at=end, after=0 if wake else t_p + GRACE * TICKS)
        first = None
        d0 = w.state()["stats"].get("deaths", 0)
        death = [None]

        def died():                              # an action stops at the death: the clock is the death time
            if death[0] is None and w.state()["stats"].get("deaths", 0) > d0:
                death[0] = round((w.sim.t - t_p) / TICKS, 1)
        if not wake:
            ep.add(*w.do(line))
            died()
        n = 0
        while w.sim.t < end and n < 30:
            n += 1
            r = ep.turn(mode=self.sc.get("mode", "any"))
            died()
            if first is None:
                first = ep.m["trace"][-1]["text"] if ep.m["trace"] else ""
            if r == "idle":
                left = max(1, (end - w.sim.t) // TICKS)
                ep.add(*w.do(f"<act> wait {min(left, 30)}s expect: ok in {min(left, 30)}s"))
                died()
        m = metrics(w, self.s0, self.sc, ep)
        m["death_s"] = death[0]
        return m, first or ""

    def counterfactual(self, S0, W, t_p, line, pts_lines):
        t0 = time.time()
        a, _ = self.branch(S0.clone(), t_p, False, line=line)
        b, text = self.branch(W.clone(), t_p, True, extra=pts_lines)
        self.t_cf += time.time() - t0
        reflex = is_reflex(text)
        y = turn_type(text, reflex) if decide(a, b) else "none"
        return dict(y=y, src="cf", A=a, B=b, reflex=reflex)

    def chat_counterfactual(self, S0, W, t_c, line, extra):
        """A message during an action. A: the action goes on, the expert answers after it (delay = time until its
        first non-empty turn, H when none); B: the expert answers now. Wake when A makes the player wait more
        than CHAT_DELAY s and the expert has something to do or say."""
        t0 = time.time()
        end = t_c + H * TICKS
        w = World(sim=S0.clone())
        brain = copy.deepcopy(self.brain, memo={id(self.w): w})
        ep = Episode(w, brain, self.sc, header=self.header)
        ep.stream = list(self.stream) + list(extra)
        ep.known = copy.deepcopy(self.known)
        self.probe(w, at=end, after=NEVER)
        ep.add(*w.do(line))
        delay = H
        if w.sim.t < end:                        # the action ended within the horizon: the expert's next turn
            t1 = w.sim.t
            ep.turn(mode=self.sc.get("mode", "any"))
            if turn_type(ep.m["trace"][-1]["text"] if ep.m["trace"] else "") != "none":
                delay = max(0.0, (t1 - t_c) / TICKS)
        _, text = self.branch(W.clone(), t_c, True, extra=extra)
        self.t_cf += time.time() - t0
        y = turn_type(text) if delay > CHAT_DELAY else "none"
        return dict(y=y, src="cf", kind="chat", A=dict(delay=round(delay, 1)), B=dict(text=text[:200]))

    # ----------------------------------------------------------------- one segment
    def run_seg(self, line, ctx):
        if not line.startswith("<act>"):
            return super().run_seg(line, ctx)
        p = parse.parse_segment(line, ctx)
        if not p["ok"]:
            return super().run_seg(line, ctx)
        self.m["segs"] += 1
        self.add(line, "<eot>")
        if self.forcing:                         # background action started by the code, not a model turn
            self.forced.update((len(self.lines) - 2, len(self.lines) - 1))
        ast = p["ast"]
        w = self.w
        S0 = w.sim.clone()
        if self.chat and "at" not in self.chat:
            self.chat["at"] = w.sim.t + int(self.chat["delay"] * TICKS)
        k = 1
        while True:
            w.sim.restore(S0)
            chat_at = self.chat["at"] if self.chat and not self.chat.get("sent") else 0
            self.probe(w, halt=k if k <= MAX_POINTS else 0, at=chat_at)
            out, pts, tail = self.run_probe(w, ast)
            woke = out["status"] == "interrupted" and out["note"] == ""
            if woke and chat_at and w.sim.t >= chat_at:     # a player's message arrives during the action
                for _, ls in pts[k - 1:]:
                    self.add(*ls)
                t_c = w.sim.t
                self.chat["sent"] = True
                lines = self.chat["lines"]
                lab = self.chat_counterfactual(S0, w.sim.clone(), t_c, line, [l for _, x in pts for l in x] + lines)
                self.add(*lines)
                self.labels[len(self.lines) - 1] = lab
                if lab["y"] == "none":
                    k = len(pts) + 1
                    continue
                self.add(*tail)
                if tail:
                    self.labels[len(self.lines) - 1] = dict(lab, src="cut")
                break
            cut = woke and len(pts) >= k
            if not cut:                          # the action ended on its own: last points (beyond the cap), result
                for _, ls in pts[k - 1:]:
                    self.add(*ls)
                self.add(*tail)
                break
            t_p, ls = pts[k - 1]
            self.n_points += 1
            lab = self.counterfactual(S0, w.sim.clone(), t_p, line, [l for _, x in pts for l in x])
            self.add(*ls)
            self.labels[len(self.lines) - 1] = lab
            if lab["y"] == "none":
                k += 1
                continue
            self.add(*tail)                      # the action is cut: its result, then the expert's turn
            if tail:                             # carries the wake type to the turn (not a training label)
                self.labels[len(self.lines) - 1] = dict(lab, src="cut")
            break
        self.m["acts"] += 1
        if tail and tail[0].startswith("<res> ok"):
            self.m["act_ok"] += 1
        self.m["surprises"] += sum(l.startswith("<ev> surprise") for l in tail)
        return p


def finish_labels(lines, labels, forced=()):
    """Label the code's last line before each model turn by that turn's type (unless a counterfactual already
    labelled it), drop yielded turns (the model would not have been woken) and the <think> of reflex turns.
    Returns (lines, labels) aligned; None = no label (not the end of a group of code lines)."""
    MODEL = ("<think>", "<act>", "<q>", "<meta>", "<say", "<eot>")
    out, ys = [], []
    i, n = 0, len(lines)
    while i < n:
        l = lines[i]
        if not l.startswith(MODEL) or i in forced:
            out.append(l)
            ys.append(labels.get(i))
            i += 1
            continue
        j = i                                    # one model turn: up to <eot>
        while j < n and not lines[j].startswith("<eot>"):
            j += 1
        turn = lines[i:j + 1]
        prev = labels.get(i - 1)
        if prev and prev["src"] in ("cf", "cut"):
            typ = prev["y"]
        else:
            typ = turn_type("\n".join(turn))
            if out and (not out[-1].startswith(MODEL) or i - 1 in forced):   # a code line woke the model
                ys[-1] = dict(y=typ, src="turn")
        i = j + 1
        if typ == "none":                        # bare <eot>: the model would not have been woken
            continue
        if prev and prev.get("reflex") and typ == "act":
            turn = [t for t in turn if not t.startswith("<think>")]
        out.extend(turn)
        ys.extend([None] * len(turn))
    ys = [None if y and y["src"] == "cut" else y for y in ys]
    return out, ys


def run_wake_task(world, brain, sc, log=None):
    """bench.episode.run_task with a WakeEpisode (no extra after-success turn)."""
    brain.reset()
    for cmd in sc.get("setup", []):
        cmd = dict(cmd)
        if "rel" in cmd:
            p = world.state()["pos"]
            cmd["pos"] = [a + b for a, b in zip(p, cmd.pop("rel"))]
        world.setup(**cmd)
    if sc.get("post_setup"):
        sc["post_setup"](world)
    s0 = world.state()
    ep = WakeEpisode(world, brain, sc, header=sc.get("header"), log=log)
    ep.s0 = s0
    world.setup(cmd="probe", on=True, halt=0, at=0, after=NEVER)
    ep.add(*(sc.get("header") or []), world.obs(), *sc.get("pre", []))
    if sc.get("chat"):
        ep.chat = dict(sc["chat"])
    ep.forcing = True
    for line in sc.get("pre_do", []):
        ep.run_seg(line, ep.ctx())
    ep.forcing = False
    if ep.chat and not ep.chat.get("sent"):      # the background action ended before the message
        ep.add(*ep.chat["lines"])
    ep.chat = None
    ep.add(*sc.get("prompt", []))
    ok, end, idle = False, "turns", 0
    while not ok:
        if ep.m["turns"] >= sc.get("max_turns", 8):
            break
        if (world.state()["t"] - s0["t"]) / TICKS > sc.get("max_sim_s", 600):
            end = "sim_time"
            break
        if sc.get("inject"):
            ep.add(*sc["inject"](ep, world))
        r = ep.turn(mode=sc.get("mode", "any"))
        idle = idle + 1 if r == "idle" else 0
        ok = sc["check"](world.state(), s0, ep)
        if idle >= sc.get("max_idle", 2):
            end = "yielded"
            break
    s1 = world.state()
    return dict(ok=bool(ok), end="success" if ok else end, sim_s=round((s1["t"] - s0["t"]) / TICKS, 1),
                deaths=s1["stats"].get("deaths", 0) - s0["stats"].get("deaths", 0), points=ep.n_points,
                cf_s=round(ep.t_cf, 2), turns=ep.m["turns"]), ep


def families():
    from families import FAMILIES
    import chat
    return dict(FAMILIES, wake_chat=chat.FAMILY)


def run_one(task):
    FAMILIES = families()
    assert task["seed"] not in BENCH_SEEDS
    w = World(task["seed"])
    _, _, make_sc, make_brain = FAMILIES[task["family"]]
    brain = make_brain(w, task, random.Random(task["seed"]))
    sc = make_sc(task)
    t0 = time.time()
    try:
        r, ep = run_wake_task(w, brain, sc)
    except Exception as e:
        import traceback
        return dict(ok=False, end=f"crash {type(e).__name__}: {e}", tb=traceback.format_exc()), None
    lines, ys = finish_labels(ep.lines, ep.labels, ep.forced)
    r["wall_s"] = round(time.time() - t0, 2)
    return r, dict(lines=lines, labels=ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=50000)
    ap.add_argument("--family", default="get_danger,combat,survival,wake_chat")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "wake", "wake_v0.jsonl"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    FAMILIES = families()
    fams = args.family.split(",")
    rng = random.Random(args.start)
    tasks = []
    for i in range(args.n):
        fam = rng.choices(fams, [FAMILIES[f][0] for f in fams])[0]
        tasks.append(FAMILIES[fam][1](rng, args.start + i))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    cnt, src, ends = Counter(), Counter(), Counter()
    walls, cfs = [], []
    with open(args.out, "a", encoding="utf-8") as f, Pool(args.jobs) as pool:
        for task, (r, data) in zip(tasks, pool.imap(run_one, tasks)):
            ends[f"{task['family']}: {r['end'][:60]}"] += 1
            if data is None:
                print("CRASH", task["seed"], r.get("tb", "")[-600:])
                continue
            walls.append(r["wall_s"])
            cfs.append(r["cf_s"])
            for y in data["labels"]:
                if y:
                    cnt[y["y"]] += 1
                    src[f"{y['src']}:{y['y']}"] += 1
            f.write(json.dumps(dict(task=task, result=r, **data), ensure_ascii=False) + "\n")
    tot = sum(cnt.values()) or 1
    print(f"{len(walls)}/{args.n} episodes in {time.time() - t0:.0f}s -> {args.out}")
    print("labels:", ", ".join(f"{k} {v} ({100 * v / tot:.0f}%)" for k, v in cnt.most_common()))
    print("by source:", dict(src.most_common()))
    if walls:
        print(f"wall/episode med {sorted(walls)[len(walls) // 2]:.1f}s, counterfactual share {sum(cfs) / max(1e-9, sum(walls)):.0%}")
    for k, v in ends.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
