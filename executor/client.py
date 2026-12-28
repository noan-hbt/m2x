"""Python handle on the real server, same interface as sim/m2x.py World: obs(), do(line), setup(**cmd), state(), ctx().

    from client import Real
    r = Real()                      # starts `node executor/serve.js`, waits for the bot to spawn
    print(r.obs())
    print(r.do("<act> chop expect: have(tag:logs)>=+4 in 1m"))
    r.close()
"""
import json, os, queue, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))


class Real:
    def __init__(self, host="127.0.0.1", port=25570, user="Maax", log=None, rpc_timeout=90.0):
        serve_js = os.environ.get("M2X_SERVE_JS") or os.path.join(HERE, "serve.js")
        self.p = subprocess.Popen(
            ["node", serve_js, "--host", host, "--port", str(port), "--user", user],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL, text=True, bufsize=1)
        self.user = user
        self.rpc_timeout = float(rpc_timeout)
        self.n = 0
        self.lock = threading.Lock()
        self._q = queue.Queue()
        self._reader = threading.Thread(target=self._reader_loop, name="m2x-rpc-reader", daemon=True)
        self._reader.start()
        self._refs = {"b": 0, "e": 0, "c": 0}
        self._known = {"places": set(), "routines": set(), "blueprints": set()}
        self._players = set()
        first = self._read(timeout=self.rpc_timeout)
        if not first.get("ready"):
            raise RuntimeError(f"executor did not start: {first}")
        self.last = None

    def _reader_loop(self):
        try:
            while True:
                line = self.p.stdout.readline()
                if not line:
                    self._q.put(("eof", None))
                    return
                self._q.put(("line", line))
        except Exception as exc:
            self._q.put(("err", exc))

    def _read(self, timeout=None):
        eff = self.rpc_timeout if timeout is None else float(timeout)
        try:
            kind, payload = self._q.get(timeout=eff)
        except queue.Empty:
            raise TimeoutError(f"executor RPC timed out after {eff:.1f}s") from None
        if kind == "eof":
            raise RuntimeError("executor exited")
        if kind == "err":
            raise RuntimeError(f"executor reader error: {payload}")
        return json.loads(payload)

    def _ingest_obs(self, obs_text):
        refs = {"b": 0, "e": 0, "c": 0}
        for l in obs_text.splitlines():
            m = re.match(r"\$([bec])(\d+) (\S+)(?: (\S+))?", l)
            if m:
                refs[m[1]] = max(refs[m[1]], int(m[2]) + 1)
                if m[3] == "player" and m[4]:
                    self._players.add(m[4])
        self._refs = refs

    def _ingest_delta(self, line):
        if not line or not line.startswith("<d>"):
            return
        for k, n in re.findall(r"\+\$([bec])(\d+)", line):
            self._refs[k] = max(self._refs[k], int(n) + 1)
        self._players.update(re.findall(r"\+\$e\d+ player (\w+)", line))

    def _ingest_meta_line(self, line):
        s = (line or "").strip()
        if not s.startswith("<meta>"):
            return
        body = s[6:].strip()
        m = re.match(r"^mark\s+([a-z0-9_]+)\b", body)
        if m:
            self._known["places"].add(m.group(1))
            return
        m = re.match(r"^save_routine\s+([a-z0-9_]+)\b", body)
        if m:
            self._known["routines"].add(m.group(1))
            return
        m = re.match(r"^blueprint\s+([a-z0-9_]+)\b", body)
        if m:
            self._known["blueprints"].add(m.group(1))
            return
        m = re.match(r"^forget\s+([a-z0-9_]+)\b", body)
        if m:
            key = m.group(1)
            for bucket in self._known.values():
                bucket.discard(key)

    def call(self, op, timeout=None, **kw):
        eff = self.rpc_timeout if timeout is None else float(timeout)
        with self.lock:
            self.n += 1
            req_id = self.n
            self.p.stdin.write(json.dumps({"id": req_id, "op": op, **kw}) + "\n")
            self.p.stdin.flush()
            deadline = time.monotonic() + eff
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"executor RPC '{op}' timed out after {eff:.1f}s")
                r = self._read(timeout=rem)
                if "id" not in r or r.get("id") == req_id:
                    break
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return r

    def obs(self, timeout=None):
        text = self.call("obs", timeout=timeout)["obs"]
        self._ingest_obs(text)
        return text

    def do(self, line, timeout=None):
        r = self.call("do", timeout=timeout, line=line)
        self.last = r["out"]
        lines = r["lines"]
        if not any(l.startswith("<res> invalid") for l in lines):
            self._ingest_meta_line(line)
        for l in lines:
            self._ingest_delta(l)
        return lines

    def setup(self, timeout=None, **cmd):
        if cmd.get("cmd") == "spawn" and cmd.get("mob") == "player":
            return  # a fake player cannot join the real server: the order still reaches the stream as <chat NAME>
        self.call("setup", timeout=timeout, cmd=cmd)
        if cmd.get("cmd") == "mark" and cmd.get("name"):
            self._known["places"].add(str(cmd["name"]))
        elif cmd.get("cmd") == "reset_memory":
            self._refs = {"b": 0, "e": 0, "c": 0}
            self._known = {"places": set(), "routines": set(), "blueprints": set()}
            self._players.clear()

    def state(self, timeout=None):
        return self.call("state", timeout=timeout)["state"]

    def heard(self, timeout=None):
        """Live play: `<chat NAME> msg` lines from real players since the last call."""
        lines = self.call("heard", timeout=timeout)["lines"]
        for l in lines:
            m = re.match(r"<chat (\w+)>", l)
            if m:
                self._players.add(m.group(1))
        return lines

    def players(self, timeout=None):
        pl = self.call("players", timeout=timeout)["players"]
        self._players.update(pl)
        return pl

    def delta(self, timeout=None):
        d = self.call("delta", timeout=timeout)["delta"] or ""
        self._ingest_delta(d)
        return d

    def ctx(self, timeout=None):
        """DSL validation context matching sim/m2x.World + dsl/SPEC.md §10."""
        places = set(self._known["places"])
        players = set(self._players)
        try:
            st = self.state(timeout=timeout)
            for p in st.get("places", []):
                if isinstance(p, (list, tuple)) and p:
                    places.add(str(p[0]))
                elif isinstance(p, str):
                    places.add(p)
        except Exception:
            pass
        try:
            players.update(self.players(timeout=timeout))
        except Exception:
            pass
        return {
            "refs": dict(self._refs),
            "places": sorted(places),
            "routines": sorted(self._known["routines"]),
            "blueprints": sorted(self._known["blueprints"]),
            "players": sorted(players),
        }

    def reset(self, items_r=48):
        """Bench on the real server: the world persists between episodes (inventory, loot on the ground, hunger,
        executor memory). The simulator starts each episode fresh; this brings the bot back to that state."""
        for cmd in (dict(cmd="clear_inv"), dict(cmd="hp", v=20), dict(cmd="food", v=20),
                    dict(cmd="clear_items", r=items_r), dict(cmd="reset_memory"), dict(cmd="clear_events"),
                    dict(cmd="interrupts", hurt=False, hostile=0), dict(cmd="command", c="weather clear", wait=200)):
            try:
                self.setup(**cmd)
            except (RuntimeError, TimeoutError):
                pass

    def surface(self, spots, spread=4, timeout=6):
        """Puts the bot on the ground at the first of `spots` [(x, z), ...] that works (`/spreadplayers` refuses
        water / unsafe columns, silently for us), waits until it is there and the chunks load. False if none works."""
        for x, z in spots:
            self.call("setup", cmd=dict(cmd="command", c=f"spreadplayers {x} {z} 0 {spread} false {self.user}", wait=800))
            t0 = time.time()
            while time.time() - t0 < timeout:
                p = self.state()["pos"]
                if abs(p[0] - x) <= spread + 2 and abs(p[2] - z) <= spread + 2:
                    time.sleep(2.5)   # chunks around the new spot
                    return True
                time.sleep(0.4)
        return False

    def probe_log(self):
        """Probe mode (setup cmd=probe): (tick, line) of the last action's candidate wake-up points."""
        return [tuple(x) for x in self.call("probe_log")["log"]]

    def events(self, timeout=10.0) -> list[str]:
        """Atomically drain queued `<ev> ...` events (including idle deaths/hurts)."""
        return list(self.call("events", timeout=timeout).get("events") or [])

    def close(self):
        try:
            self.call("quit", timeout=5.0)
        except Exception:
            pass
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                self.p.terminate()
                self.p.wait(timeout=3)
            except Exception:
                try:
                    self.p.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    # tiny REPL: segment lines, or ':obs', ':state', ':setup {json}'
    r = Real(log=sys.stderr)
    print(r.obs())
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == ":obs":
            print(r.obs())
        elif line == ":state":
            print(json.dumps(r.state()))
        elif line.startswith(":setup "):
            r.setup(**json.loads(line[7:]))
        else:
            print("\n".join(r.do(line)))
    r.close()
