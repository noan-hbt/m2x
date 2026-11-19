"""One bench episode: a world (simulator or real server), a brain, a scenario. The code side of the M2X stream.

The loop (v0, no wake head yet): the code wakes the brain after every result. A turn = the brain's lines up to
<eot>; <meta>/<say>/<q> run as they come, a <q> result re-wakes the brain at once, an <act> ends the turn.
Every line is validated with dsl/parse.py against the current context before it reaches the world.
"""
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "dsl"))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import parse  # noqa: E402

TAGS = ("<think>", "<act>", "<q>", "<meta>", "<say", "<eot>")
TICKS = 20
TURN_MAX_TOKENS = 1024   # per-turn generation budget (v1; 256 in v0 cut every long blueprint)


def sheet_ctx(stream, state=None, known=None):
    """Validation context from the stream: refs of the last <obs> + those added by later <d>, players, places."""
    lines = [l for chunk in stream for l in chunk.split("\n")]
    start = max((i for i, l in enumerate(lines) if l.startswith("<obs>")), default=0)
    refs = {"b": 0, "e": 0, "c": 0}
    players = set()
    for l in lines[start:]:
        m = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", l)
        if m:
            refs[m[1]] = max(refs[m[1]], int(m[2]) + 1)
            if m[3] == "player" and m[4]:
                players.add(m[4])
        if l.startswith("<d>"):
            for k, n in re.findall(r"\+\$([bec])(\d+)", l):
                refs[k] = max(refs[k], int(n) + 1)
            players.update(re.findall(r"\+\$e\d+ player (\w+)", l))
        m = re.match(r"<chat (\w+)>", l)
        if m:
            players.add(m[1])
    ctx = {"refs": refs, "players": sorted(players)}
    if state is not None:
        ctx["places"] = sorted({p[0] for p in state.get("places", [])} | set((known or {}).get("places", ())))
    if known is not None:
        for k in ("routines", "blueprints"):
            ctx[k] = sorted(known.get(k, ()))
    return ctx


def split_turn(text):
    """Model text -> (segment lines, format errors). Tolerant: strips fences/bullets, keeps tagged lines."""
    segs, bad = [], []
    for raw in text.replace("\r", "").split("\n"):
        l = raw.strip().strip("`").strip()
        l = re.sub(r"^[-*]\s+", "", l)
        if not l:
            continue
        if l.startswith(TAGS):
            segs.append(l)
        else:
            bad.append(l)
    return segs, bad


class Episode:
    def __init__(self, world, brain, sc, header=None, max_chars=24000, log=None):
        self.w, self.brain, self.sc = world, brain, sc
        self.header = header or []
        self.max_chars = max_chars
        self.log = log
        self.debt = 0.0          # thinking time not yet passed in the simulated world (s)
        self.stream = []
        self.known = {"places": set(), "routines": set(), "blueprints": set()}
        self.m = {"turns": 0, "calls": 0, "segs": 0, "invalid": 0, "format_err": 0, "acts": 0, "qs": 0, "says": [],
                  "ms": [], "tokens": [], "prompt_tokens": [], "act_ok": 0, "no_eot": 0, "idle_turns": 0,
                  "surprises": 0, "compactions": 0, "trace": []}

    # ----------------------------------------------------------------- stream
    def add(self, *lines):
        for l in lines:
            self.stream.append(l)
            if self.log:
                self.log.write(l + "\n")

    def state(self):
        return self.w.state()

    def compact(self):
        """Rebuild the context: header + recent lines (before the fresh sheet, their refs are stale) + new <obs>."""
        lines = [l for chunk in self.stream for l in chunk.split("\n")]
        last_obs_end = max((i for i, l in enumerate(lines) if l.startswith("</obs>")), default=-1)
        recent = [l for l in lines[last_obs_end + 1:] if not l.startswith("<world>")][-24:]
        self.stream = []
        self.add(*self.header, *recent, self.w.obs())
        self.m["compactions"] += 1

    def ctx(self):
        return sheet_ctx(self.stream, self.state(), self.known)

    # ----------------------------------------------------------------- one segment
    def run_seg(self, line, ctx):
        self.m["segs"] += 1
        kind = line.split(">", 1)[0] + ">"
        if kind in ("<think>", "<eot>"):
            self.add(line)
            return None
        p = parse.parse_segment(line, ctx)
        self.add(line)
        if kind in ("<act>", "<q>"):
            self.add("<eot>")                    # an act / query ends the model's turn; results follow
        if not p["ok"]:
            self.m["invalid"] += 1
            self.add(f"<res> invalid 0s | {p['error']}")
            return p
        ast = p["ast"]
        st = ast.get("stmt") or {}
        if ast["seg"] == "meta":
            if st.get("verb") == "mark":
                self.known["places"].add(st["args"]["name"]["name"] if isinstance(st["args"].get("name"), dict) else str(st["args"].get("name")))
            elif st.get("verb") == "save_routine":
                self.known["routines"].add(str(st["args"]["name"].get("name") if isinstance(st["args"]["name"], dict) else st["args"]["name"]))
            elif st.get("op") == "blueprint":
                self.known["blueprints"].add(st["name"])
        if ast["seg"] == "say":
            self.m["says"].append(ast["text"])
        out = self.w.do(line)
        self.add(*out)
        if ast["seg"] == "act":
            self.m["acts"] += 1
            if out and out[0].startswith("<res> ok"):
                self.m["act_ok"] += 1
            if any(l.startswith("<res> invalid") for l in out):
                self.m["invalid"] += 1
            self.m["surprises"] += sum(l.startswith("<ev> surprise") for l in out)
        elif ast["seg"] == "q":
            self.m["qs"] += 1
        return p

    def think_time(self, ms):
        """Real time: the world keeps going while the brain thinks. The measured latency is passed in the simulator
        (whole seconds, silent `wait`; its events and deltas still reach the stream). No-op on the real server."""
        if not hasattr(self.w, "sim"):
            return
        self.debt += ms / 1000
        if self.debt < 1:
            return
        n = int(self.debt)
        self.debt -= n
        out = self.w.do(f"<act> wait {n}s expect: ok in {n}s")
        self.add(*[l for l in out if not l.startswith(("<res>", "<ev> surprise"))])

    # ----------------------------------------------------------------- one turn
    def turn(self, mode="any", max_q=3):
        """One wake-up: brain call(s) until an <act>, a yield, or max_q queries. Returns 'act' | 'idle'."""
        self.m["turns"] += 1
        for _ in range(max_q + 1):
            if sum(len(c) for c in self.stream) > self.max_chars:
                self.compact()
            ctx = self.ctx()
            t = self.brain.turn(self.stream, ctx, mode=mode, scenario=self.sc)
            self.m["calls"] += 1
            self.m["ms"].append(t.ms)
            self.m["tokens"].append(t.tokens)
            self.m["prompt_tokens"].append(t.prompt_tokens)
            self.think_time(t.ms)
            segs, bad = split_turn(t.text)
            self.m["format_err"] += len(bad)
            if not any(s.startswith("<eot>") for s in segs):
                self.m["no_eot"] += 1
            self.m["trace"].append({"t": self.state()["t"], "text": t.text, "ms": round(t.ms), "tok": t.tokens})
            requery = False
            for s in segs:
                if s.startswith("<eot>"):
                    self.add("<eot>")
                    break
                self.run_seg(s, ctx)
                if s.startswith("<meta>"):
                    ctx = self.ctx()             # a place / routine / blueprint defined in this turn is known for the rest
                if s.startswith("<act>"):
                    return "act"
                if s.startswith("<q>"):
                    requery = True
                    break
            if not requery:
                self.m["idle_turns"] += 1
                return "idle"
        return "idle"

    def summary(self):
        m = dict(self.m)
        ms = m.pop("ms")
        tok = m.pop("tokens")
        ptok = m.pop("prompt_tokens")
        m["ms_med"] = round(statistics.median(ms)) if ms else 0
        m["ms_p90"] = round(sorted(ms)[int(0.9 * (len(ms) - 1))]) if ms else 0
        m["ms_first"] = round(ms[0]) if ms else 0
        m["tok_mean"] = round(statistics.mean(tok), 1) if tok else 0
        m["ptok_max"] = max(ptok) if ptok else 0
        return m


def run_task(world, brain, sc, log=None, after_success=True):
    """Short task: setup, <obs>, order in chat, turns until success / limits. One extra turn after success
    checks that the brain stops (no further <act>)."""
    brain.reset()
    for cmd in sc.get("setup", []):
        cmd = dict(cmd)
        if "rel" in cmd:
            p = world.state()["pos"]
            cmd["pos"] = [a + b for a, b in zip(p, cmd.pop("rel"))]
        world.setup(**cmd)
    if sc.get("post_setup"):                     # data engine only: setup that needs the world (spawn on the ground...)
        sc["post_setup"](world)
    s0 = world.state()
    ep = Episode(world, brain, sc, header=sc.get("header"), log=log)
    ep.add(*(sc.get("header") or []), world.obs(), *sc.get("pre", []))
    for line in sc.get("pre_do", []):           # background action before the brain wakes (reflex suite)
        ep.add(line)
        ep.add(*world.do(line))
    for cmd in sc.get("after_pre", []):          # e.g. the brain is now awake: no more simulated wake-up interrupts
        world.setup(**cmd)
    ep.add(*sc.get("prompt", []))
    t_start = time.time()
    ok = sc["check"](world.state(), s0, ep) if sc.get("check_at_start") else False
    idle = 0
    end = "turns"
    while not ok:
        if ep.m["turns"] >= sc.get("max_turns", 8):
            break
        if (world.state()["t"] - s0["t"]) / TICKS > sc.get("max_sim_s", 600):
            end = "sim_time"
            break
        if time.time() - t_start > sc.get("max_wall_s", 600):
            end = "wall_time"
            break
        if sc.get("inject"):                     # data engine only: lines arriving mid-episode (new orders...)
            ep.add(*sc["inject"](ep, world))
        r = ep.turn(mode=sc.get("mode", "any"))
        idle = idle + 1 if r == "idle" else 0
        ok = sc["check"](world.state(), s0, ep)
        if idle >= sc.get("max_idle", 2):
            end = "yielded"
            break
    if ok:
        end = "success"
    stopped = None
    if ok and after_success and sc.get("after_success", True):
        acts = ep.m["acts"]
        ep.turn(mode="any")
        stopped = ep.m["acts"] == acts
        ep.m["turns"] -= 1
    s1 = world.state()
    res = {"ok": bool(ok), "end": end, "stopped": stopped, "sim_s": round((s1["t"] - s0["t"]) / TICKS, 1),
           "deaths": s1["stats"].get("deaths", 0) - s0["stats"].get("deaths", 0), "hp_end": s1["hp"]}
    res.update(ep.summary())
    return res, ep
