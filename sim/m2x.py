"""Thin Python layer over the Rust simulator: DSL text in, stream text out.

    from m2x import World
    w = World(seed=1)
    print(w.obs())
    print(w.do("<act> chop expect: have(tag:logs)>=+4 in 40s"))
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dsl"))
import parse, fmt  # noqa: E402
import m2x_sim  # noqa: E402


class World:
    def __init__(self, seed=0, sim=None):
        self.sim = sim if sim is not None else m2x_sim.Sim(seed)

    def ctx(self):
        return None  # v0: refs checked by the simulator itself

    def obs(self):
        return self.sim.obs()

    def setup(self, **cmd):
        self.sim.setup(json.dumps(cmd))

    def state(self):
        return json.loads(self.sim.state())

    def run_ast(self, ast):
        return json.loads(self.sim.run(json.dumps(ast)))

    def do(self, line):
        """Run one segment line; returns the stream lines the code would append (<res>, <ev>, <d>)."""
        p = parse.parse_segment(line, self.ctx())
        if not p["ok"]:
            return [f"<res> invalid 0s | {p['error']}"]
        ast = p["ast"]
        out = self.run_ast(ast)
        lines = []
        if out.get("res"):
            lines.append(out["res"])
        for e in out.get("events", []):
            lines.append(f"<ev> {e}")
        if ast["seg"] == "act" and out["failed_expect"]:
            for i in out["failed_expect"]:
                lines.append(f"<ev> surprise {fmt.fmt_cond(ast['expect']['conds'][i])}")
        self.sim.take_events()
        d = self.sim.delta()
        if d:
            lines.append(d)
        return lines

    def clone(self):
        return World(sim=self.sim.clone())
