"""Live dashboard for bench/live.py (and any Episode): what M2X reads, thinks, does and gets back, in a browser.

    sim/.venv/Scripts/python bench/live.py --brain m2x --view --near ZeiK_0     # dashboard on http://127.0.0.1:8765

Read-only: it listens to the stream (Episode log), wraps the brain to time its calls, and serves a page that
long-polls /ev. Nothing here changes what the brain sees.

Events (JSON, `i` = sequence number):
  meta {brain, log, players}      line {l}         one stream line (model lines too, in order)
  think_start {}                  turn {ms, tok, ptok, text}     one brain call
  state {s}                       status {s, text}               idle / waiting
  warn {text}                     loop / ignored message detectors
"""
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "dash.html")


class Dash:
    def __init__(self, port=8765, host="127.0.0.1", keep=6000):
        self.ev = []
        self.base = 0                       # sequence number of self.ev[0]
        self.keep = keep
        self.cv = threading.Condition()
        self.port, self.host = port, host
        self.recent = []                    # (act, res code) of the last results, loop detector
        self.last_act = None
        self.unanswered = []                # player messages since the last <say>
        self.turns_since_chat = 0
        self.warned = {}

    # ------------------------------------------------------------- bus
    def push(self, k, **d):
        with self.cv:
            d["k"], d["i"], d["t"] = k, self.base + len(self.ev), round(time.time(), 3)
            self.ev.append(d)
            if len(self.ev) > self.keep:
                cut = len(self.ev) - self.keep
                self.ev = self.ev[cut:]
                self.base += cut
            self.cv.notify_all()

    def since(self, i, wait=15.0):
        with self.cv:
            if self.base + len(self.ev) <= i:
                self.cv.wait(wait)
            j = max(0, i - self.base)
            return self.ev[j:], self.base + len(self.ev)

    # ------------------------------------------------------------- stream hooks
    def line(self, l):
        """Every line the Episode appends (the whole <obs> block arrives as one item)."""
        self.push("line", l=l)
        s = l.lstrip()
        if s.startswith("<act>"):
            self.last_act = re.sub(r"\s+expect:.*$", "", s[5:].strip())
        elif s.startswith("<res>") and self.last_act:
            m = re.match(r"<res>\s+(\w+)(?:\s+\S+)?(?:\s+(\w+))?", s)
            status, code = (m.group(1), m.group(2) or "") if m else ("?", "")
            self.check_loop(self.last_act, status, code, s)
            self.last_act = None
        elif s.startswith("<chat "):
            self.unanswered.append(s)
            self.turns_since_chat = 0
        elif s.startswith("<say"):
            self.unanswered = []

    def check_loop(self, act, status, code, res):
        if status == "interrupted":
            return
        self.recent.append((act, status, code))
        self.recent = self.recent[-12:]
        if status in ("failed", "partial"):
            n = sum(1 for a, s, c in self.recent if a == act and c == code)
            if n >= 3 and self.warned.get(("loop", act, code), 0) < n and n in (3, 5, 10, 20):
                self.warned[("loop", act, code)] = n
                detail = " | ".join(x.strip() for x in res.split("|")[1:] if not re.match(r"\s*[+-]\w+ \d+", x))
                self.push("warn", kind="loop", text=f"boucle : « {act} » a échoué {n}× sur les 12 dernières actions"
                          f" ({code}{' : ' + detail if detail else ''})")
        # same 2-3 action cycle repeated
        acts = [a for a, _, _ in self.recent]
        for p in (2, 3):
            if len(acts) >= 3 * p and acts[-p:] == acts[-2 * p:-p] == acts[-3 * p:-2 * p]:
                key = ("cycle",) + tuple(sorted(acts[-p:]))     # any rotation of the same cycle
                if not self.warned.get(key):
                    self.warned[key] = 1
                    self.push("warn", kind="cycle", text="cycle : " + " → ".join(acts[-p:]) + " (répété 3× d'affilée)")
                break

    def turn_done(self, t):
        if self.unanswered and "<say" not in t.text:
            self.turns_since_chat += 1
            if self.turns_since_chat == 2:
                msgs = " / ".join(m.partition(">")[2].strip() for m in self.unanswered[-2:])
                self.push("warn", kind="ignored", text=f"message sans réponse depuis 2 tours : « {msgs} »")
        elif "<say" in t.text:
            self.unanswered = []

    # ------------------------------------------------------------- server
    def serve(self):
        dash = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("content-type", ctype)
                self.send_header("cache-control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/?"):
                    with open(PAGE, "rb") as f:          # read each time: edit the page, reload the tab
                        return self.send(200, f.read(), "text/html; charset=utf-8")
                if self.path.startswith("/ev"):
                    m = re.search(r"since=(\d+)", self.path)
                    evs, nxt = dash.since(int(m.group(1)) if m else 0)
                    return self.send(200, json.dumps({"ev": evs, "next": nxt}, ensure_ascii=False).encode(),
                                     "application/json")
                self.send(404, b"not found", "text/plain")

        srv = ThreadingHTTPServer((self.host, self.port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return f"http://{self.host}:{self.port}/"


class DashLog:
    """Episode log: forwards each line to the dashboard, then to the wrapped log (file / console)."""

    def __init__(self, inner, dash):
        self.inner, self.dash = inner, dash

    def write(self, s):
        self.dash.line(s.rstrip("\n"))
        if self.inner:
            self.inner.write(s)


class DashBrain:
    """Wraps a brain: marks the start / end of each call (latency, tokens) on the dashboard."""

    def __init__(self, brain, dash):
        self.brain, self.dash = brain, dash

    def __getattr__(self, k):
        return getattr(self.brain, k)

    def turn(self, stream, ctx, mode="any", scenario=None):
        self.dash.push("think_start", ctx_chars=sum(len(c) for c in stream))
        t = self.brain.turn(stream, ctx, mode=mode, scenario=scenario)
        self.dash.push("turn", ms=round(t.ms), tok=t.tokens, ptok=t.prompt_tokens, text=t.text)
        self.dash.turn_done(t)
        return t


def replay(path, dash, delay=0.0):
    """Feeds a saved stream (results/live_*.txt, bench *_streams/*.txt) to the dashboard, turn by turn."""
    from types import SimpleNamespace
    lines = open(path, encoding="utf-8").read().split("\n")
    dash.push("meta", brain="relecture", players=[], log=os.path.relpath(path, os.path.dirname(HERE)))
    model = ("<think>", "<act>", "<say", "<q>", "<meta>")
    obs, in_obs, prev_model, text = [], False, False, []

    def flush():
        if text:
            t = SimpleNamespace(text="\n".join(text), ms=0, tokens=0, prompt_tokens=0)
            dash.push("turn", ms=0, tok=0, ptok=0, text=t.text)
            dash.turn_done(t)
            text.clear()

    for l in lines:
        if in_obs or l.startswith("<obs>"):
            obs.append(l)
            in_obs = not l.startswith("</obs>")
            if not in_obs:
                dash.line("\n".join(obs))
                obs = []
            continue
        is_model = l.startswith(model)
        if is_model and not prev_model:
            dash.push("think_start", ctx_chars=0)
            if delay:
                time.sleep(delay)
        if is_model or l.startswith("<eot>"):
            text.append(l)
        if l.startswith("<eot>") or (not is_model and prev_model):
            flush()
        prev_model = is_model
        if l.strip():
            dash.line(l)
    flush()
    dash.push("status", s="idle", text="relecture finie")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="replay a saved stream in the dashboard")
    ap.add_argument("path")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--delay", type=float, default=0.0, help="s between turns (0 = all at once)")
    a = ap.parse_args()
    d = Dash(port=a.port)
    print(f"tableau de bord : {d.serve()}  (Ctrl+C pour arreter)", flush=True)
    threading.Thread(target=replay, args=(a.path, d, a.delay), daemon=True).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
