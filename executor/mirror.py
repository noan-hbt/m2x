"""Mirror scenarios: the same setup + DSL lines in the simulator and on the real server, compared side by side.

    python executor/mirror.py                 # all scenarios
    python executor/mirror.py chop smelt      # some of them
    python executor/mirror.py --sim-only      # check the scenarios in the simulator only

Each scenario builds the same test platform in both worlds (smooth_stone floor 21x21 at y=149 around (X, Z), air
above, barrier ring), runs its lines and records, per line: status, cause, duration, inventory delta, hp delta.
Results: results/mirror_<tag>.json and a summary table (duration ratio real/sim = calibration of sim durations).
Requires the server on :25570 (see HANDOFF.md) and the simulator built in sim/.venv.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, HERE)

X, Y, Z = 3000, 150, 3000   # feet level on the platform; floor at Y-1


def P(dx, dy, dz):
    return [X + dx, Y + dy, Z + dz]


def fill(a, b, block):
    return dict(cmd="fill", **{"from": a, "to": b}, block=block)


BASE = [
    fill(P(-14, -12, -14), P(14, 10, 14), "air"),
    fill(P(-10, -3, -10), P(10, -2, 10), "stone"),
    fill(P(-10, -1, -10), P(10, -1, 10), "smooth_stone"),
    fill(P(-11, 0, -11), P(11, 1, -11), "barrier"),
    fill(P(-11, 0, 11), P(11, 1, 11), "barrier"),
    fill(P(-11, 0, -11), P(-11, 1, 11), "barrier"),
    fill(P(11, 0, -11), P(11, 1, 11), "barrier"),
    dict(cmd="clear_inv"),
    dict(cmd="time", t=1000),
    dict(cmd="peaceful", on=True),
    dict(cmd="spawning", on=False),
    dict(cmd="clear_mobs"),
]
# server only, before BASE
SERVER_PRE = [
    dict(cmd="command", c=f"forceload add {X - 32} {Z - 32} {X + 32} {Z + 32}", wait=1500),
    dict(cmd="command", c="gamerule spawn_mobs false"),
    dict(cmd="command", c="gamerule advance_time false"),
    dict(cmd="command", c="gamerule spawn_monsters false"),
    dict(cmd="command", c="effect clear @s"),
    dict(cmd="reset_memory"),
    dict(cmd="tp", pos=P(0, 0, 0)),
]
SERVER_POST = [
    dict(cmd="command", c="kill @e[type=item]"),
    dict(cmd="hp", v=20),
    dict(cmd="food", v=20),
    dict(cmd="tp", pos=P(0, 0, 0)),
]


def give(**kw):
    return [dict(cmd="give", item=k, n=v) for k, v in kw.items()]


def blk(dx, dy, dz, b):
    return dict(cmd="setblock", pos=P(dx, dy, dz), block=b)


def trunk(dx, dz, h=5, wood="oak_log"):
    return [blk(dx, k, dz, wood) for k in range(h)]


NIGHT_EASY = [dict(cmd="peaceful", on=False), dict(cmd="time", t=18000)]

SCENARIOS = [
    dict(name="walk", setup=[], lines=[
        f"<act> goto ({X + 8},{Y},{Z + 6}) expect: dist(({X + 8},{Y},{Z + 6}))<2 in 10s",
        f"<act> goto ({X - 8},{Y},{Z - 8}) expect: ok in 10s",
    ]),
    dict(name="chop", setup=trunk(4, 3) + trunk(-5, -4, 4), lines=[
        "<act> chop expect: have(oak_log)>=+5 in 30s",
        "<act> chop expect: have(oak_log)>=+4 in 30s",
        "<act> chop expect: ok in 10s",
    ]),
    dict(name="mine_floor", setup=give(wooden_pickaxe=1), lines=[
        "<act> mine smooth_stone n=3 expect: have(smooth_stone)>=+3 in 30s",
        "<act> mine smooth_stone n=10 until(have(smooth_stone)>=+2) expect: have(smooth_stone)>=+2 in 30s",
    ]),
    dict(name="tool_too_weak", setup=give(wooden_pickaxe=1) + [blk(3, 0, 0, "iron_ore")], lines=[
        "<act> mine iron_ore expect: have(raw_iron)>=+1 in 20s",
    ]),
    dict(name="craft_chain", setup=give(oak_log=4), lines=[
        "<act> craft oak_planks n=12 expect: have(oak_planks)>=+12 in 5s",
        "<act> craft crafting_table expect: have(crafting_table)>=1 in 5s",
        "<act> craft wooden_pickaxe expect: ok in 5s",
        "<act> place crafting_table expect: ok in 5s",
        "<act> craft stick n=4 expect: have(stick)>=4 in 5s",
        "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 10s",
    ]),
    dict(name="smelt", setup=give(raw_iron=3, coal=1) + [blk(2, 0, 2, "furnace")], lines=[
        "<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 40s",
    ]),
    dict(name="chest", setup=give(cobblestone=20, dirt=10, bread=3, stone_pickaxe=1) + [
        dict(cmd="chest", pos=P(3, 0, -3), items=[["iron_ingot", 5], ["coal", 8]])], lines=[
        "<act> take iron_ingot n=3 expect: have(iron_ingot)>=+3 in 10s",
        "<act> store expect: have(dirt)==0 in 10s",
        "<act> take diamond expect: ok in 5s",
    ]),
    dict(name="dig_place", setup=give(stone_shovel=1, cobblestone=8) + [fill(P(2, -1, 2), P(4, -1, 4), "dirt")], lines=[
        f"<act> dig (({X + 2},{Y - 1},{Z + 2}),({X + 4},{Y - 1},{Z + 4})) expect: have(dirt)>=+9 in 30s",
        f"<act> place cobblestone at=({X - 3},{Y},{Z - 3}) expect: ok in 5s",
        f"<act> place cobblestone at=[({X - 3},{Y + 1},{Z - 3}),({X - 4},{Y},{Z - 3})] expect: have(cobblestone)<=5 in 5s",
    ]),
    dict(name="pillar", setup=give(cobblestone=8), lines=[
        "<act> pillar_up 3 expect: y>=153 in 10s",
    ]),
    dict(name="bridge", setup=give(cobblestone=16) + [fill(P(-11, 0, -11), P(11, 1, -11), "air"), dict(cmd="tp", pos=P(0, 0, -10))], lines=[
        f"<act> bridge north 4 expect: dist(({X},{Y},{Z - 14}))<1 in 15s",
    ]),
    dict(name="strip_mine", setup=give(stone_pickaxe=1) + [fill(P(-1, 0, -9), P(1, 3, -2), "stone"), blk(1, 0, -5, "iron_ore"),
                                                          blk(-1, 1, -7, "coal_ore")], lines=[
        "<act> strip_mine north len=7 expect: have(cobblestone)>=+10 in 40s",
    ]),
    dict(name="descend", setup=give(stone_pickaxe=1) + [fill(P(-3, -9, -8), P(3, -1, 3), "stone")], lines=[
        f"<act> descend to_y={Y - 5} expect: y<={Y - 5} in 30s",
    ]),
    dict(name="eat", setup=give(bread=2, apple=2) + [dict(cmd="peaceful", on=False), dict(cmd="food", v=12)], lines=[
        "<act> eat expect: food>=+5 in 5s",
        "<act> eat expect: food>=17 in 5s",
    ]),
    dict(name="drop_collect", setup=give(dirt=5, cobblestone=3), lines=[
        "<act> drop dirt n=5 expect: have(dirt)==0 in 3s",
        "<act> goto (~,~,~3) expect: ok in 5s",
        "<act> collect dirt expect: have(dirt)>=5 in 10s",
    ]),
    dict(name="fight_cow", random=True, setup=give(stone_sword=1) + [dict(cmd="spawn", mob="cow", pos=P(5, 0, 2))], lines=[
        "<act> fight cow expect: near(cow)==0 in 20s",
    ]),
    dict(name="build", setup=give(oak_planks=40, cobblestone=20), lines=[
        "<meta> blueprint hut size=(3,3,3) { palette w=oak_planks c=cobblestone ; floor c ((0,0,0),(2,0,2)) ; hollow w ((0,1,0),(2,2,2)) ; clear ((1,1,0),(1,1,0)) }",
        f"<act> build hut at=({X + 3},{Y},{Z + 3}) facing=north expect: built(hut)>=100 in 1m",
    ]),
    dict(name="places_query", setup=[blk(-6, 0, 6, "crafting_table")], lines=[
        "<meta> mark spawn",
        "<q> find crafting_table",
        "<act> goto crafting_table expect: ok in 10s",
        "<act> goto @spawn expect: dist(@spawn)<2 in 10s",
        "<q> path_cost @spawn",
    ]),
    dict(name="no_path", setup=[fill(P(4, 0, -2), P(8, 3, 2), "barrier"), blk(6, 0, 0, "air")], lines=[
        f"<act> goto ({X + 6},{Y},{Z}) expect: ok in 10s",
    ]),
    dict(name="timeout_seq", setup=give(oak_log=2), lines=[
        "<act> seq[craft oak_planks n=4; wait 10s timeout=2s; craft stick n=4] expect: have(stick)>=4 in 5s",
        "<act> repeat(2) craft stick expect: have(stick)>=+8 in 5s",
    ]),
    dict(name="fight_zombie", random=True, setup=give(stone_sword=1) + NIGHT_EASY + [dict(cmd="spawn", mob="zombie", pos=P(6, 0, 0))], lines=[
        "<act> fight zombie expect: near(zombie)==0 in 30s",
    ]),
    dict(name="danger_interrupt", random=True, setup=NIGHT_EASY + [dict(cmd="interrupts", hostile=5),
                                                               dict(cmd="spawn", mob="zombie", pos=P(9, 0, 0), aggro=True)], lines=[
        "<act> wait 15s expect: ok in 20s",
    ]),
    dict(name="until_hostile", random=True, setup=give(wooden_pickaxe=1) + NIGHT_EASY + [dict(cmd="spawn", mob="zombie", pos=P(9, 0, 6), aggro=True)], lines=[
        "<act> mine smooth_stone n=40 until(hostile<5) expect: hostile<5 in 30s",
    ]),
    dict(name="death_fall", random=True, setup=give(dirt=5, stone_pickaxe=1) + [  # items scatter on death
        fill(P(-1, 24, -1), P(1, 24, 1), "stone"), dict(cmd="spawn_point", pos=P(5, 0, 5)), dict(cmd="tp", pos=P(0, 25, 0)), dict(cmd="hp", v=4)], lines=[
        f"<act> dig (({X},{Y + 24},{Z}),({X},{Y + 24},{Z})) expect: ok in 10s",
        f"<act> goto ({X},{Y},{Z}) expect: ok in 10s",
    ]),
    dict(name="sleep", setup=give(red_bed=1) + [dict(cmd="time", t=18000), dict(cmd="command", c="gamerule advance_time true")], lines=[
        f"<act> place red_bed at=({X + 3},{Y},{Z}) expect: ok in 5s",
        "<act> sleep expect: day in 20s",
    ]),
    dict(name="ascend", setup=give(stone_pickaxe=1, cobblestone=16) + [fill(P(-2, -12, -12), P(2, -2, 2), "stone"),
                                                                       fill(P(0, -10, 0), P(0, -9, 0), "air"), dict(cmd="tp", pos=P(0, -10, 0))], lines=[
        f"<act> ascend to_y={Y} expect: y>={Y} in 1m",
    ]),
    dict(name="branch_mine", setup=give(stone_pickaxe=1) + [fill(P(-9, 0, -10), P(9, 3, -1), "stone")], lines=[
        "<act> branch_mine len=6 spacing=3 expect: have(cobblestone)>=+20 in 2m",
    ]),
]


def fmt_out(out, line):
    if line.startswith("<act>"):
        return dict(status=out.get("status"), cause=out.get("cause"), dur=round(out.get("dur", 0), 1),
                    items=dict(out.get("items", [])), hp=out.get("hp", 0), failed_expect=out.get("failed_expect", []),
                    note=out.get("note", ""))
    return dict(status=out.get("status"), res=out.get("res", ""), note=out.get("note", ""))


def run_sim_raw(sc, seed=1):
    """Like run_sim but keeps the raw Outcome of each line."""
    import m2x
    w = m2x.World(seed)
    w.setup(cmd="tp", pos=P(0, 0, 0))
    for c in BASE + sc["setup"]:
        if c["cmd"] != "command":   # raw server commands have no simulator equivalent
            w.setup(**c)
    if not any(c["cmd"] == "tp" for c in sc["setup"]):
        w.setup(cmd="tp", pos=P(0, 0, 0))
    obs = w.obs()
    rows = []
    for line in sc["lines"]:
        p = m2x.parse.parse_segment(line, None)
        if not p["ok"]:
            rows.append(dict(line=line, out=dict(status="failed", cause="invalid", note=p["error"]), stream=[f"<res> invalid 0s | {p['error']}"]))
            continue
        out = w.run_ast(p["ast"])
        stream = [out["res"]] if out.get("res") else []
        stream += [f"<ev> {e}" for e in out.get("events", [])]
        if p["ast"]["seg"] == "act":
            stream += [f"<ev> surprise {m2x.fmt.fmt_cond(p['ast']['expect']['conds'][i])}" for i in out["failed_expect"]]
        w.sim.take_events()
        d = w.sim.delta()
        if d:
            stream.append(d)
        rows.append(dict(line=line, out=fmt_out(out, line), stream=stream))
    return rows, obs, w.state()


def run_real(r, sc):
    for c in SERVER_PRE + BASE + SERVER_POST + sc["setup"]:
        r.setup(**c)
    time.sleep(0.5)
    obs = r.obs()
    rows = []
    for line in sc["lines"]:
        t0 = time.time()
        stream = r.do(line)
        rows.append(dict(line=line, out=fmt_out(r.last, line), stream=stream, wall=round(time.time() - t0, 1)))
    return rows, obs, r.state()


def same(a, b, random=False):
    """Coarse agreement of two act outcomes: status, cause and inventory delta (not the delta for random drops)."""
    return a.get("status") == b.get("status") and a.get("cause") == b.get("cause") and (random or a.get("items") == b.get("items"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--port", type=int, default=25570)
    a = ap.parse_args()
    scs = [s for s in SCENARIOS if not a.names or s["name"] in a.names]
    real = None
    if not a.sim_only:
        from client import Real
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        real = Real(port=a.port, log=open(os.path.join(ROOT, "results", f"mirror_{a.tag}.log"), "w"))
    report = []
    try:
        for sc in scs:
            srows, sobs, sstate = run_sim_raw(sc)
            entry = dict(name=sc["name"], random=sc.get("random", False), sim=srows, sim_obs=sobs)
            print(f"=== {sc['name']}")
            if real:
                try:
                    rrows, robs, rstate = run_real(real, sc)
                except Exception as e:  # keep going: one broken scenario must not stop the bench
                    rrows, robs = [dict(line=l, out=dict(status="error", note=str(e)), stream=[]) for l in sc["lines"]], ""
                entry.update(real=rrows, real_obs=robs)
            for i, line in enumerate(sc["lines"]):
                s = srows[i]["out"]
                print(f"  {line[:90]}")
                print(f"    sim  {' | '.join(srows[i]['stream'])}")
                if real:
                    r = entry["real"][i]["out"]
                    agree = same(s, r, sc.get("random", False)) if line.startswith("<act>") else s.get("status") == r.get("status")
                    print(f"    real {' | '.join(entry['real'][i]['stream'])}   {'==' if agree else '!='}")
            report.append(entry)
    finally:
        if real:
            real.close()
    if real:
        with open(os.path.join(ROOT, "results", f"mirror_{a.tag}.json"), "w") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)
        acts = [(e["sim"][i]["out"], e["real"][i]["out"], e["random"]) for e in report for i, l in enumerate(e["sim"]) if l["line"].startswith("<act>")]
        agree = sum(same(s, r, rnd) for s, r, rnd in acts)
        st = sum(s.get("status") == r.get("status") for s, r, _ in acts)
        ratios = [r["dur"] / s["dur"] for s, r, _ in acts if s.get("dur", 0) >= 1 and r.get("dur") and s.get("status") == "ok" and r.get("status") == "ok"]
        print(f"\nact lines: {len(acts)}  same status {st}  same status+cause+items {agree}")
        if ratios:
            ratios.sort()
            print(f"duration real/sim (ok lines, sim>=1s): median {ratios[len(ratios) // 2]:.2f}  min {ratios[0]:.2f}  max {ratios[-1]:.2f}")


if __name__ == "__main__":
    main()
