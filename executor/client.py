"""Python handle on the real server, same interface as sim/m2x.py World: obs(), do(line), setup(**cmd), state().

    from client import Real
    r = Real()                      # starts `node executor/serve.js`, waits for the bot to spawn
    print(r.obs())
    print(r.do("<act> chop expect: have(tag:logs)>=+4 in 1m"))
    r.close()
"""
import json, os, subprocess, sys, threading

HERE = os.path.dirname(os.path.abspath(__file__))


class Real:
    def __init__(self, host="127.0.0.1", port=25570, user="Maax", log=None):
        self.p = subprocess.Popen(
            ["node", os.path.join(HERE, "serve.js"), "--host", host, "--port", str(port), "--user", user],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL, text=True, bufsize=1)
        self.user = user
        self.n = 0
        self.lock = threading.Lock()
        first = self._read()
        if not first.get("ready"):
            raise RuntimeError(f"executor did not start: {first}")
        self.last = None

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("executor exited")
        return json.loads(line)

    def call(self, op, **kw):
        with self.lock:
            self.n += 1
            self.p.stdin.write(json.dumps({"id": self.n, "op": op, **kw}) + "\n")
            self.p.stdin.flush()
            r = self._read()
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return r

    def obs(self):
        return self.call("obs")["obs"]

    def do(self, line):
        r = self.call("do", line=line)
        self.last = r["out"]
        return r["lines"]

    def setup(self, **cmd):
        if cmd.get("cmd") == "spawn" and cmd.get("mob") == "player":
            return  # a fake player cannot join the real server: the order still reaches the stream as <chat NAME>
        self.call("setup", cmd=cmd)

    def state(self):
        return self.call("state")["state"]

    def heard(self):
        """Live play: `<chat NAME> msg` lines from real players since the last call."""
        return self.call("heard")["lines"]

    def players(self):
        return self.call("players")["players"]

    def delta(self):
        return self.call("delta")["delta"] or ""

    def reset(self, items_r=48):
        """Bench on the real server: the world persists between episodes (inventory, loot on the ground, hunger,
        executor memory). The simulator starts each episode fresh; this brings the bot back to that state."""
        for cmd in (dict(cmd="clear_inv"), dict(cmd="hp", v=20), dict(cmd="food", v=20),
                    dict(cmd="clear_items", r=items_r), dict(cmd="reset_memory"), dict(cmd="clear_events"),
                    dict(cmd="interrupts", hurt=False, hostile=0), dict(cmd="command", c="weather clear", wait=200)):
            try:
                self.call("setup", cmd=cmd)
            except RuntimeError:
                pass

    def surface(self, spots, spread=4, timeout=6):
        """Puts the bot on the ground at the first of `spots` [(x, z), ...] that works (`/spreadplayers` refuses
        water / unsafe columns, silently for us), waits until it is there and the chunks load. False if none works."""
        import time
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

    def close(self):
        try:
            self.call("quit")
        except Exception:
            pass
        self.p.wait(timeout=5)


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
