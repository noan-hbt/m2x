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

# ---- invalid input
w = fresh()
r, _ = res(w, "<act> brew unlisted_potion expect: ok in 1m")
check("unknown brewing recipe -> invalid", "invalid" in r, r)
r, _ = res(w, "<act> goto @nowhere expect: ok in 1m")
check("unknown place", "no_target_known" in r, r)

# ---- hunger
w = fresh(bread=3)
w.setup(cmd="food", v=10)
r, _ = res(w, "<act> eat expect: food>=+5 in 3s")
check("eat bread +5", w.state()["food"] == 15, r)

# ---- farming, husbandry, ranged combat and stations
def arena(**give):
    w = fresh(seed=113, **give)
    w.setup(cmd="tp", pos=(0, 155, 0))
    w.setup(cmd="clear_mobs")
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="fill", block="air", **{"from": (-10, 155, -12), "to": (10, 179, 12)})
    w.setup(cmd="fill", block="grass_block", **{"from": (-10, 154, -12), "to": (10, 154, 12)})
    return w


def put(w, block, pos, **state):
    w.setup(cmd="setblock", block=block, pos=pos, **state)


def act(w, action, cause=None):
    line, detail = res(w, f"<act> {action} expect: ok in 15m")
    good = line.startswith("<res> ok ") if cause is None else cause in line and not line.startswith("<res> ok ")
    check(action + (f" ({cause})" if cause else ""), good, detail)
    return line


w = arena(wheat_seeds=2, bone_meal=6, bucket=1, flint_and_steel=1)
act(w, "use iron_hoe on=(2,154,0)", "missing_tool")
w.setup(cmd="give", item="iron_hoe")
act(w, "use iron_hoe on=(2,154,0)")
check("hoe makes farmland", w.sim.block(2, 154, 0) == "farmland")
act(w, "plant wheat_seeds at=(3,154,0)", "no_target_known")
act(w, "plant wheat_seeds at=(2,154,0)")
check("plant starts at age zero", "age 0/7" in w.obs())
act(w, "harvest wheat", "no_target_known")
act(w, "bonemeal (3,155,0)", "no_target_known")
act(w, "bonemeal (2,155,0)")
check("bone meal advances age and consumes one", "age 0/7" not in w.obs() and inv(w).get("bone_meal") == 5)
put(w, "wheat", (2, 155, 0), age=7)
check("ripe wheat is visible", "age 7/7" in w.obs())
act(w, "harvest wheat replant=yes")
check("harvest yields wheat and replants", inv(w).get("wheat") == 1 and "age 0/7" in w.obs())
put(w, "water", (3, 154, 0))
act(w, "wait 3m")
check("irrigated crop grows with elapsed play", "age 0/7" not in w.obs())
act(w, "use bucket on=(3,154,0)")
check("scooping water clears its source", inv(w).get("water_bucket") == 1 and w.sim.block(3, 154, 0) == "air")
act(w, "use water_bucket on=(4,154,0)")
check("water bucket places water and returns bucket", w.sim.block(4, 155, 0) == "water" and inv(w).get("bucket") == 1)
act(w, "use flint_and_steel on=(4,154,1)")
check("ignition creates fire", w.sim.block(4, 155, 1) == "fire")
put(w, "lava", (3, 154, 0))
act(w, "use bucket on=(3,154,0)")
check("bucket fills with lava", inv(w).get("lava_bucket") == 1)

w = arena(oak_sapling=1, sugar_cane=1, bone_meal=1)
put(w, "water", (2, 154, 0))
act(w, "plant sugar_cane at=(2,154,1)")
check("cane sits next to water", w.sim.block(2, 155, 1) == "sugar_cane")
act(w, "plant oak_sapling at=(3,154,1)")
act(w, "bonemeal (3,155,1)")
check("sapling becomes a tree", w.sim.block(3, 155, 1) == "oak_log")

w = arena(wheat=6, carrot=1, bucket=1, lead=1, bone=32)
w.setup(cmd="spawn", mob="cow", pos=(2, 155, 0))
act(w, "breed cow", "no_target_known")
act(w, "feed cow carrot", "invalid")
w.setup(cmd="spawn", mob="cow", pos=(3, 155, 0))
act(w, "breed cow")
check("breed consumes food and exposes a baby", inv(w).get("wheat") == 4 and "cow" in w.obs() and " baby" in w.obs())
act(w, "breed cow", "no_target_known")
act(w, "milk sheep", "no_target_known")
act(w, "milk cow")
check("milk bucket is in inventory", inv(w).get("milk_bucket") == 1)
act(w, "lead wolf", "no_target_known")
act(w, "lead cow")
check("lead is attached and consumed", inv(w).get("lead", 0) == 0 and "leashed" in w.obs())
act(w, "goto (0,155,6) dist=1")
act(w, "wait 2s")
check("led cow follows the player", "cow 2m" in w.obs())
act(w, "lead cow")
check("detaching returns the lead", inv(w).get("lead") == 1)
w.setup(cmd="spawn", mob="pig", pos=(1, 155, 6), baby=True)
act(w, "feed pig carrot")
check("feeding consumes appropriate food", not inv(w).get("carrot"))
act(w, "tame wolf", "no_target_known")
w.setup(cmd="spawn", mob="wolf", pos=(1, 155, 6))
act(w, "tame wolf")
check("tamed wolf appears on the sheet", " tamed" in w.obs() and inv(w).get("bone", 0) < 32)
act(w, "wait 10m")
act(w, "wait 10m")
check("babies become adults after twenty minutes", " baby" not in w.obs())

w = arena()
w.setup(cmd="spawn", mob="sheep", pos=(2, 155, 0))
act(w, "shear sheep", "missing_tool")
w.setup(cmd="give", item="shears")
act(w, "shear sheep")
check("shearing yields wool and updates the sheep", 1 <= inv(w).get("white_wool", 0) <= 3 and " shorn" in w.obs())
act(w, "shear sheep", "no_target_known")
act(w, "wait 40s")
check("sheep eats grass and regrows wool", " woolly" in w.obs() and w.sim.block(2, 154, 0) == "dirt")

w = arena(bow=1)
w.setup(cmd="spawn", mob="chicken", pos=(0, 155, -8))
act(w, "shoot chicken", "missing_items")
w.setup(cmd="give", item="arrow", n=2)
act(w, "shoot chicken n=2")
check("shot kills at range and uses one arrow", inv(w).get("arrow") == 1 and w.state()["stats"].get("kills") == 1)
act(w, "goto (0,155,-8) dist=1")
check("ranged kill grants experience when approached", w.state()["xp"] > 0)
w.setup(cmd="tp", pos=(0, 155, 0))
act(w, "shield dur=2s", "missing_tool")
w.setup(cmd="give", item="shield")
w.setup(cmd="peaceful", on=False)
w.setup(cmd="time", t=14000)
w.setup(cmd="food", v=10)
w.setup(cmd="spawn", mob="skeleton", pos=(0, 155, -7), aggro=True)
act(w, "shield dur=8s")
check("shield blocks frontal arrows", w.state()["hp"] == 20)

w = arena(water_bucket=1)
act(w, "water_bucket_save", "no_target_known")
w.setup(cmd="tp", pos=(0, 170, 0))
act(w, "water_bucket_save")
check("bucket landing avoids fall damage", w.state()["hp"] == 20 and w.state()["pos"] == [0, 155, 0] and inv(w).get("bucket") == 1)
w = arena(water_bucket=1)
act(w, "extinguish", "no_target_known")
w.setup(cmd="fire", seconds=8)
act(w, "extinguish")
check("extinguish removes fire and uses water", w.state()["fire"] == 0 and inv(w).get("bucket") == 1)

w = arena(stone=2, diamond_pickaxe=1, netherite_ingot=1, lapis_lazuli=1, iron_hoe=1, iron_ingot=1,
          potion=2, blaze_powder=1, nether_wart=1, glistering_melon_slice=1, wheat=20)
act(w, "stonecut stone stone_slab", "missing_tool")
put(w, "stonecutter", (-2, 155, 0))
act(w, "stonecut stone stone_slab n=2")
check("stonecutter returns two slabs per stone", inv(w).get("stone_slab") == 4 and not inv(w).get("stone"))
w.setup(cmd="give", item="stone")
partial = act(w, "stonecut stone stone_slab n=2", "missing_items")
check("stonecut reports partial progress when stone runs out", partial.startswith("<res> partial") and inv(w).get("stone_slab") == 6)
put(w, "smithing_table", (-2, 155, 1))
act(w, "smith diamond_pickaxe netherite_ingot", "missing_items")
w.setup(cmd="give", item="netherite_upgrade_smithing_template")
act(w, "smith diamond_pickaxe netherite_ingot")
check("smithing consumes template, gear and ingot", inv(w).get("netherite_pickaxe") == 1 and
      not any(inv(w).get(i) for i in ["netherite_upgrade_smithing_template", "diamond_pickaxe", "netherite_ingot"]))
put(w, "enchanting_table", (-2, 155, 2))
act(w, "enchant netherite_pickaxe level=1", "missing_items")
w.setup(cmd="xp", level=8)
act(w, "enchant netherite_pickaxe level=1")
check("enchanting consumes lapis and a level and records an enchantment", w.state()["level"] == 7 and
      not inv(w).get("lapis_lazuli") and any(it["enchantments"] for it in w.state()["item_traits"]))
put(w, "anvil", (-2, 155, -1))
act(w, "repair iron_hoe with=iron_ingot", "invalid")
act(w, "use iron_hoe on=(2,154,0)")
act(w, "repair iron_hoe with=iron_ingot")
check("anvil restores durability and costs a level", w.state()["level"] == 6 and not inv(w).get("iron_ingot") and
      all(it["item"] != "iron_hoe" for it in w.state()["item_traits"]))
act(w, "brew healing n=2", "missing_tool")
put(w, "brewing_stand", (-2, 155, -2))
act(w, "brew healing n=2")
check("brewing labels both potions and consumes inputs", [it["potion"] for it in w.state()["item_traits"]
      if it["item"] == "potion"] == ["healing", "healing"] and not inv(w).get("blaze_powder"))
w.setup(cmd="chest", pos=(2, 155, 2))
w.setup(cmd="mark", name="storage", pos=(2, 155, 2))
act(w, "store filter=potion chest=@storage")
check("both potion bottles moved into the chest", not inv(w).get("potion") and w.state()["stored"].get("potion") == 2)
act(w, "take potion n=2 chest=@storage")
act(w, "drop potion n=1")
act(w, "collect potion")
check("potions keep their type through storage, drop and pickup", sorted(
    it["potion"] for it in w.state()["item_traits"] if it["item"] == "potion") == ["healing", "healing"])
act(w, "trade #villager 0", "no_target_known")
w.setup(cmd="spawn", mob="villager", pos=(2, 155, 0), profession="farmer")
act(w, "trade #villager 0")
check("trade exchanges wheat for an emerald", inv(w).get("emerald") == 1 and not inv(w).get("wheat"))
act(w, "trade #villager 1")
check("trade exchanges emerald for bread", inv(w).get("bread") == 6)

w = arena()
act(w, "follow #player.Aster dist=2 timeout=10s", "no_target_known")
w.setup(cmd="spawn", mob="player", name="Aster", pos=(0, 155, 7))
act(w, "follow #player.Aster dist=2 timeout=12s until(dist(#player.Aster)<3)")
check("follow approaches before until stops it", w.state()["pos"][2] >= 5)


# ---- vanilla block drops and portal ignition
w = arena(bone=1, flint_and_steel=1)
put(w, "farmland", (2, 154, 0))
put(w, "wheat", (2, 155, 0), age=0)
act(w, "use bone on=(2,155,0)")
check("use bone applies one bone meal and returns two", inv(w).get("bone_meal") == 2 and not inv(w).get("bone"))
put(w, "clay", (2, 155, 2))
act(w, "break (2,155,2)")
check("clay yields four clay balls", inv(w).get("clay_ball") == 4)
for block, item, tries in [("short_grass", "wheat_seeds", 48), ("oak_leaves", "oak_sapling", 120), ("gravel", "flint", 64)]:
    for _ in range(tries):
        put(w, block, (2, 155, 2))
        w.do("<act> break (2,155,2) expect: ok in 5s")
        if inv(w).get(item):
            break
    check(f"breaking {block} uses its drop table", bool(inv(w).get(item)), inv(w))

gravel_loot = inv(w).get("gravel", 0) + inv(w).get("flint", 0)
all_single = True
for _ in range(32):
    put(w, "gravel", (2, 155, 2))
    w.do("<act> break (2,155,2) expect: ok in 5s")
    count = inv(w).get("gravel", 0) + inv(w).get("flint", 0)
    all_single &= count == gravel_loot + 1
    gravel_loot = count
check("gravel and flint drops are mutually exclusive", all_single)

put(w, "tall_grass", (2, 155, 2))
put(w, "tall_grass", (2, 156, 2))
act(w, "break (2,156,2)")
check("breaking tall grass removes both halves", w.sim.block(2, 155, 2) == "air")


for x in range(2, 4):
    put(w, "obsidian", (x, 154, -2))
    put(w, "obsidian", (x, 158, -2))
for x in (1, 4):
    for y in range(155, 158):
        put(w, "obsidian", (x, y, -2))
act(w, "use flint_and_steel on=(2,154,-2)")
check("igniting an obsidian frame fills the portal", all(
    w.sim.block(x, y, -2) == "nether_portal" for x in range(2, 4) for y in range(155, 158)))

# ---- generated surface and passive mobs, without setup placement or summons
terrain_cases = {
    7: {"clay": (-48, 59, -36), "kelp": (-42, 61, 30), "seagrass": (-48, 60, 36)},
    11: {"sweet_berry_bush": (-33, 73, 45), "tall_grass": (39, 74, 48), "pumpkin": (42, 75, 9)},
    12: {"cactus": (-63, 70, -48)},
    23: {"dead_bush": (-48, 66, -48), "melon": (-44, 68, 63)},
    38: {"brown_mushroom": (-36, 71, 24), "red_mushroom": (-36, 70, 33), "allium": (-33, 71, 12)},
    61: {"sugar_cane": (-63, 63, 42)},
    113: {"cornflower": (-53, 65, -1)},
}
for seed, blocks in terrain_cases.items():
    w = World(seed)
    for name, p in blocks.items():
        check(f"generated {name}", w.sim.block(*p) == name, (seed, p))

for seed, mob, p in [
    (7, "squid", (-48, 65, -48)),
    (11, "rabbit", (-48, 65, -48)),
    (11, "chicken", (-48, 65, 0)),
    (11, "wolf", (-48, 65, 48)),
]:
    w = World(seed)
    w.setup(cmd="tp", pos=p)
    check(f"naturally spawned {mob}", f" {mob} " in w.obs(), (seed, p))

print(f"\n{len(FAILS)} failed" if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
