"""Throughput of the simulator: macro-actions per second (single world and VecSim)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dsl"))
import parse
import m2x_sim

LINES = [
    "<act> chop n=1 expect: have(tag:logs)>=+3 in 40s",
    "<act> craft tag:planks n=4 expect: ok in 5s",
    "<act> mine stone n=3 expect: ok in 30s",
    "<act> wait 20s expect: ok in 20s",
    "<act> explore radius=32 expect: ok in 1m",
    "<act> mine coal_ore n=2 expect: ok in 1m",
    "<act> eat expect: ok in 3s",
    "<act> goto @home expect: ok in 1m",
]
ASTS = [json.dumps(parse.parse_segment(l)["ast"]) for l in LINES]


def setup(s):
    for it, n in [("wooden_pickaxe", 1), ("bread", 10)]:
        s.setup(json.dumps({"cmd": "give", "item": it, "n": n}))
    s.setup(json.dumps({"cmd": "mark", "name": "home"}))


def single(n_worlds=20, rounds=10):
    t0 = time.perf_counter()
    sims = [m2x_sim.Sim(i) for i in range(n_worlds)]
    t_new = time.perf_counter() - t0
    for s in sims:
        setup(s)
    n, statuses = 0, {}
    t0 = time.perf_counter()
    for s in sims:
        for _ in range(rounds):
            for a in ASTS:
                o = json.loads(s.run(a))
                statuses[o["status"]] = statuses.get(o["status"], 0) + 1
                n += 1
    dt = time.perf_counter() - t0
    t1 = time.perf_counter()
    for s in sims:
        s.obs()
    t_obs = (time.perf_counter() - t1) / len(sims)
    print(f"single: {n} actions in {dt:.2f}s = {n/dt:,.0f}/s ; new world {t_new/n_worlds*1000:.1f} ms ; obs {t_obs*1000:.2f} ms ; {statuses}")


def vec(n_worlds=64, rounds=10):
    t0 = time.perf_counter()
    v = m2x_sim.VecSim(list(range(1000, 1000 + n_worlds)))
    t_new = time.perf_counter() - t0
    for i in range(n_worlds):
        v.setup(i, json.dumps({"cmd": "give", "item": "wooden_pickaxe", "n": 1}))
        v.setup(i, json.dumps({"cmd": "give", "item": "bread", "n": 10}))
        v.setup(i, json.dumps({"cmd": "mark", "name": "home"}))
    n = 0
    t0 = time.perf_counter()
    for _ in range(rounds):
        for a in ASTS:
            v.run([a] * n_worlds)
            n += n_worlds
    dt = time.perf_counter() - t0
    print(f"vec x{n_worlds}: {n} actions in {dt:.2f}s = {n/dt:,.0f}/s ; {n_worlds} worlds created in {t_new:.2f}s")


if __name__ == "__main__":
    single()
    vec()
