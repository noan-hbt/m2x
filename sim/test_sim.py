"""Behaviour tests for the simulator (run: .venv/Scripts/python test_sim.py)."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2x import World  # noqa: E402

FAILS = []


def check(name, cond, info=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  -> {info}"))
    if not cond:
        FAILS.append(name)


def fresh(seed=3, peaceful=True, **give):
    w = World(seed)
    if peaceful:
        w.setup(cmd="peaceful", on=True)
    for k, v in give.items():
        w.setup(cmd="give", item=k, n=v)
    return w


def res(w, line):
    out = w.do(line)
    return out[0] if out else "", out


def inv(w):
    return w.state()["inv"]


# ---- determinism + snapshots
a, b = World(11), World(11)
check("same seed same obs", a.obs() == b.obs())
for w in (a, b):
    w.do("<act> chop n=2 expect: ok in 1m")
    w.do("<act> explore radius=32 expect: ok in 1m")
check("same seed same trajectory", a.state() == b.state(), (a.state()["pos"], b.state()["pos"]))
snap = a.clone()
before = snap.state()
a.do("<act> mine stone n=4 expect: ok in 1m")
check("snapshot isolated from later changes", snap.state() == before)
r1 = a.state()
snap.do("<act> mine stone n=4 expect: ok in 1m")
check("replay from snapshot is identical", snap.state() == r1)

# ---- tech chain
w = fresh(oak_log=6)
check("planks", res(w, "<act> craft oak_planks n=16 expect: have(oak_planks)>=+16 in 5s")[0].startswith("<res> ok"))
w.setup(cmd="give", item="stick", n=2)
r, _ = res(w, "<act> craft wooden_pickaxe expect: ok in 5s")
check("3x3 needs a table", "missing_tool" in r, r)
res(w, "<act> craft crafting_table expect: ok in 5s")
r, _ = res(w, "<act> place crafting_table expect: ok in 5s")
check("place without at", r.startswith("<res> ok"), r)
res(w, "<act> craft stick n=4 expect: ok in 5s")
r, _ = res(w, "<act> craft wooden_pickaxe expect: have(wooden_pickaxe)>=1 in 5s")
check("wooden pickaxe", inv(w).get("wooden_pickaxe") == 1, r)
r, _ = res(w, "<act> mine iron_ore expect: ok in 1m")
check("iron needs stone pickaxe", "tool_too_weak" in r and "stone_pickaxe" in r, r)
r, out = res(w, "<act> mine stone n=40 until(have(cobblestone)>=+5) expect: have(cobblestone)>=+5 in 1m")
check("until stops the action", r.startswith("<res> ok") and inv(w).get("cobblestone", 0) == 5, (r, inv(w)))
check("no surprise when expect holds", not any("surprise" in l for l in out), out)
r, out = res(w, "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=1, have(diamond)>=1 in 5s")
check("surprise on the failed expect only", [l for l in out if "surprise" in l] == ["<ev> surprise have(diamond)>=1"], out)

# ---- smelting
w = fresh(raw_iron=3, coal=1)
r, _ = res(w, "<act> smelt raw_iron n=3 expect: ok in 40s")
check("smelt needs a furnace", "missing_tool" in r, r)
w.setup(cmd="give", item="furnace", n=1)
res(w, "<act> place furnace expect: ok in 5s")
r, _ = res(w, "<act> smelt raw_iron n=3 expect: have(iron_ingot)>=+3 in 40s")
check("smelt 3 iron, 30s", inv(w).get("iron_ingot") == 3 and " 30s" in r, r)

# ---- chests
w = fresh(chest=1, cobblestone=64, bread=4)
res(w, "<act> place chest expect: chests>=1 in 5s")
w.do("<meta> mark base")
r, _ = res(w, "<act> store expect: stored(cobblestone)>=64 in 10s")
check("store all but food", inv(w).get("cobblestone") is None and inv(w).get("bread") == 4, (r, inv(w)))
r, _ = res(w, "<act> take cobblestone n=10 chest=@base expect: have(cobblestone)>=10 in 10s")
check("take from @base", inv(w).get("cobblestone") == 10, r)
check("obs lists the chest", '$c0 @base' in w.obs())

# ---- blueprint build
w = fresh(cobblestone=200)
w.do('<meta> blueprint hut size=(5,4,5) { palette c=cobblestone ; room c ((0,0,0),(4,3,4)) door=south roof=flat }')
check("materials query", "cobblestone" in w.do("<q> materials hut")[0])
x, y, z = w.state()["pos"]
r, out = res(w, f"<act> build hut at=({x+3},{y-1},{z}) expect: built(hut)>=100 in 5m")
check("build hut complete", r.startswith("<res> ok") and not any("surprise" in l for l in out), out)

# ---- combat / death
w = fresh(peaceful=False, iron_sword=1)
w.setup(cmd="time", t=14000)  # night: no burning in daylight
w.setup(cmd="spawn", mob="zombie", dist=3, aggro=True)
r, _ = res(w, "<act> fight zombie expect: near(zombie)==0 in 30s")
check("sword kills a zombie", r.startswith("<res> ok") and w.state()["stats"].get("kills") == 1, r)
w = fresh(peaceful=False, cobblestone=10)
w.setup(cmd="hp", v=4)
w.setup(cmd="spawn", mob="creeper", dist=2, aggro=True)
r, out = res(w, "<act> wait 10s expect: hp>=~0 in 10s")
check("creeper kills a weak bot", "died" in r and any(l.startswith("<ev> died creeper") for l in out), out)
check("respawn full hp, items dropped", w.state()["hp"] == 20 and not inv(w), w.state())
w = fresh(peaceful=False)
w.setup(cmd="interrupts", hurt=False, hostile=6)
w.setup(cmd="spawn", mob="zombie", dist=4, aggro=True)
r, out = res(w, "<act> wait 1m expect: ok in 1m")
check("interrupt on danger", r.startswith("<res> interrupted") and "danger" in r, r)
check("delta announces the zombie", any(l.startswith("<d>") and "zombie" in l for l in out) or "zombie" in w.obs(), out)

# ---- invalid / unsupported
w = fresh()
r, _ = res(w, "<act> brew healing expect: ok in 1m")
check("unsupported verb -> invalid", "invalid" in r, r)
r, _ = res(w, "<act> goto @nowhere expect: ok in 1m")
check("unknown place", "no_target_known" in r, r)

# ---- hunger
w = fresh(bread=3)
w.setup(cmd="food", v=10)
r, _ = res(w, "<act> eat expect: food>=+5 in 3s")
check("eat bread +5", w.state()["food"] == 15, r)

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
