"""Suite "night" (M2X bench v0): a long autonomous session in the simulator, nobody online.

Frozen setting: 3 seeds x 8 h of game time (real-time hours = 24 Minecraft days), monsters on, a starter kit,
one chest at @home, project "base". The code wakes the brain after every result (no wake head in v0); if the brain
yields without acting, the code lets 30 s of game time pass (`wait`), as a quiet wake head would.
Decision budget: 2500 brain calls per night; if it runs out first, the rest of the night counts as stagnant.
Real time: each call's measured latency also passes in the simulated world (episode.Episode.think_time).
Metrics: base size (blocks placed and still standing), chests (items stored, kinds), deaths, stagnation (share
of 10-minute windows without progress), DSL validity, messages per hour, latency.
"""
import json
import os
import statistics
import time

from episode import Episode, TICKS

SEEDS = [900301, 900302, 900303]
KIT = {"stone_pickaxe": 1, "stone_axe": 1, "stone_sword": 1, "stone_shovel": 1, "bread": 16, "torch": 16,
       "oak_log": 16, "cobblestone": 32, "white_bed": 1, "chest": 2, "crafting_table": 1}
HEADER = ["<world>",
          "nuit seul : personne en ligne jusqu au matin.",
          "base @home : coffre $c0 a cote. projet base : agrandir la base et remplir la salle des coffres (beaucoup d objets, varies, ranges).",
          "</world>"]
WINDOW_S = 600
MAX_CALLS = 2500          # decision budget per night (wall-time bound); the rest of the night counts as stagnant


def setup(w):
    w.setup(cmd="time", t=12000)
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="spawning", on=True)
    for k, v in KIT.items():
        w.setup(cmd="give", item=k, n=v)
    p = w.state()["pos"]
    w.setup(cmd="chest", pos=[p[0] + 2, p[1], p[2]], items=[])
    w.setup(cmd="mark", name="home")
    w.setup(cmd="spawn_point", pos=p)


def progress(s, seen):
    seen.update(k for k, v in s["inv"].items() if v > 0)
    return s["placed"] + sum(s["stored"].values()) + len(seen)


def run_one(brain, seed, hours, log, max_wall_s):
    from m2x import World
    w = World(seed)
    setup(w)
    sc = {"name": f"night_{seed}"}
    brain.reset()
    ep = Episode(w, brain, sc, header=HEADER, log=log)
    ep.add(*HEADER, w.obs())
    for line in ['<meta> project new base goal="agrandir la base et remplir la salle des coffres"']:
        ep.add(line)
        ep.add(*w.do(line))
    s0 = w.state()
    end_t = s0["t"] + hours * 3600 * TICKS
    seen, windows, last_p, next_w = set(), [], progress(s0, set()), s0["t"] + WINDOW_S * TICKS
    t_wall = time.time()
    idle_waits = 0
    while True:
        s = w.state()
        if s["t"] >= end_t or time.time() - t_wall > max_wall_s or ep.m["calls"] >= MAX_CALLS:
            break
        r = ep.turn(mode="any")
        if r == "idle":                      # quiet: let time pass like a wake head that sees nothing new
            idle_waits += 1
            out = w.do("<act> wait 30s expect: ok in 30s")
            ep.add(*[l for l in out if not l.startswith("<res>")])
        s = w.state()
        while s["t"] >= next_w:
            p = progress(s, seen)
            windows.append(p > last_p)
            last_p, next_w = p, next_w + WINDOW_S * TICKS
    s1 = w.state()
    n_windows = int(hours * 3600 // WINDOW_S)
    windows += [False] * max(0, n_windows - len(windows))       # uncovered part of the night = no progress
    m = ep.summary()
    m.pop("trace", None)
    game_h = (s1["t"] - s0["t"]) / TICKS / 3600
    return {
        "suite": "night", "name": f"night_{seed}", "seed": seed, "hours": round(game_h, 2), "ok": True,
        "placed": s1["placed"], "stored_total": sum(s1["stored"].values()), "stored_kinds": len(s1["stored"]),
        "stored": s1["stored"], "inv_kinds": len(seen), "deaths": s1["stats"].get("deaths", 0),
        "stagnant_frac": round(1 - sum(windows) / len(windows), 3) if windows else 1.0,
        "says_per_h": round(len(m["says"]) / max(game_h, 1e-9), 1), "idle_waits": idle_waits,
        "wall_s": round(time.time() - t_wall), "complete": s1["t"] >= end_t,
        **{k: m[k] for k in ("turns", "calls", "segs", "invalid", "format_err", "acts", "act_ok", "qs", "surprises",
                             "compactions", "ms_med", "ms_p90", "tok_mean", "ptok_max")},
        "says": m["says"][:200],
    }, ep


def run(brain, args, out, streams):
    rows = []
    hours = args.hours
    for seed in [int(x) for x in args.nights.split(",")]:
        with open(os.path.join(streams, f"night_{seed}.txt"), "w", encoding="utf-8") as log:
            r, ep = run_one(brain, seed, hours, log, max_wall_s=getattr(args, "night_wall_s", 4 * 3600))
        with open(os.path.join(streams, f"night_{seed}.turns.json"), "w", encoding="utf-8") as f:
            json.dump(ep.m["trace"], f, ensure_ascii=False, indent=0)
        r["frozen_setting"] = hours == 8.0
        rows.append(r)
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()
        print(f"  night {seed}: {r['hours']} h jeu, base {r['placed']}, coffres {r['stored_total']} ({r['stored_kinds']} sortes), "
              f"morts {r['deaths']}, stagnation {r['stagnant_frac']:.0%}, tours {r['turns']}, invalides {r['invalid']}, "
              f"{r['wall_s']} s", flush=True)
    return rows
