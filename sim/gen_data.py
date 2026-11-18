"""Build sim/data/mc.json from minecraft-data 1.21.11 (+ names.json tags) and hand tables.

The Rust crate embeds the result (include_str!), so rerun this then rebuild after any change:
    python sim/gen_data.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.join(HERE, "..")
D = os.path.join(MC, "node_modules", "minecraft-data", "minecraft-data", "data")
VER = "1.21.11"


def load(kind, ver=VER):
    paths = json.load(open(os.path.join(D, "dataPaths.json")))["pc"][VER]
    return json.load(open(os.path.join(D, paths[kind], kind + ".json")))


blocks = load("blocks")
items = load("items")
recipes = load("recipes")
foods = load("foods")
materials = load("materials")
loot = {x["block"]: x["drops"] for x in load("blockLoot")}
names = json.load(open(os.path.join(MC, "dsl", "names.json")))
btags, itags = names["block_tags"], names["item_tags"]

iname = {x["id"]: x["name"] for x in items}

# ---------------------------------------------------------------- blocks
LEAF_DROPS = {  # vanilla: sapling 5 %, stick 2 % (1-2), apple 0.5 % for oak / dark oak
    "sapling": 0.05, "stick": 0.02, "apple": 0.005,
}
OVERRIDE = {
    "gravel": [["flint", 0.1, 1, 1], ["gravel", 0.9, 1, 1]],
    "short_grass": [["wheat_seeds", 0.125, 1, 1]],
    "tall_grass": [["wheat_seeds", 0.125, 1, 1]],
    "fern": [["wheat_seeds", 0.125, 1, 1]],
    "glass": [], "glass_pane": [], "ice": [],
    "redstone_ore": [["redstone", 1, 4, 5]],
    "deepslate_redstone_ore": [["redstone", 1, 4, 5]],
    "lapis_ore": [["lapis_lazuli", 1, 4, 9]],
    "deepslate_lapis_ore": [["lapis_lazuli", 1, 4, 9]],
    "copper_ore": [["raw_copper", 1, 2, 5]],
    "deepslate_copper_ore": [["raw_copper", 1, 2, 5]],
    "coal_ore": [["coal", 1, 1, 1]], "deepslate_coal_ore": [["coal", 1, 1, 1]],
    "iron_ore": [["raw_iron", 1, 1, 1]], "deepslate_iron_ore": [["raw_iron", 1, 1, 1]],
    "gold_ore": [["raw_gold", 1, 1, 1]], "deepslate_gold_ore": [["raw_gold", 1, 1, 1]],
    "diamond_ore": [["diamond", 1, 1, 1]], "deepslate_diamond_ore": [["diamond", 1, 1, 1]],
    "emerald_ore": [["emerald", 1, 1, 1]], "deepslate_emerald_ore": [["emerald", 1, 1, 1]],
}


def ssr(r):
    lo, hi = (list(r.get("stackSizeRange") or [1, 1]) + [None, None])[:2]
    lo = 1 if lo is None else lo
    hi = max(lo, 1) if hi is None else hi
    lo = max(0, min(255, int(lo)))
    return [lo, max(lo, min(255, int(hi)))]


def drops_of(b):
    n = b["name"]
    if n in OVERRIDE:
        return OVERRIDE[n]
    if n.endswith("_leaves"):
        out = []
        sap = n.replace("_leaves", "_sapling")
        if sap in {x["name"] for x in items}:
            out.append([sap, LEAF_DROPS["sapling"], 1, 1])
        out.append(["stick", LEAF_DROPS["stick"], 1, 2])
        if n in ("oak_leaves", "dark_oak_leaves"):
            out.append(["apple", LEAF_DROPS["apple"], 1, 1])
        return out
    rows = loot.get(n)
    if rows is None:
        return [[iname[d], 1, 1, 1] for d in b.get("drops", []) if d in iname][:1]
    nosilk = [r for r in rows if r.get("noSilkTouch")]
    if nosilk:
        tot = sum(r["dropChance"] for r in nosilk)
        return [[r["item"], r["dropChance"] / tot, *ssr(r)] for r in nosilk]
    plain = [r for r in rows if not r.get("silkTouch")]
    return [[r["item"], 1 if r["item"] == n else r["dropChance"], *ssr(r)] for r in plain]


mine_keys = ["mineable/pickaxe", "mineable/axe", "mineable/shovel", "mineable/hoe"]
out_blocks = []
for b in blocks:
    keys = {k for k in b["material"].split(";") if not k.startswith("incorrect_for")}
    for k in mine_keys:
        if b["name"] in btags.get(k, []):
            keys.add(k)
    tools = {}
    for k in keys:
        for tid, sp in materials.get(k, {}).items():
            nm = iname[int(tid)]
            tools[nm] = max(tools.get(nm, 0), sp)
    out_blocks.append({
        "name": b["name"],
        "hardness": b["hardness"] if b["hardness"] is not None else -1,
        "diggable": b["diggable"],
        "solid": b["boundingBox"] == "block",
        "transparent": b["transparent"],
        "light": b["emitLight"],
        "harvest": sorted(iname[int(t)] for t in (b.get("harvestTools") or {})),
        "tools": tools,
        "drops": drops_of(b),
    })

# ---------------------------------------------------------------- recipes
out_recipes = []
for rid, rows in recipes.items():
    for r in rows:
        res = r["result"]
        cnt = {}
        if "inShape" in r:
            grid = r["inShape"]
            h, w = len(grid), max(len(row) for row in grid)
            for row in grid:
                for c in row:
                    if c is not None:
                        cnt[c] = cnt.get(c, 0) + 1
            table = h > 2 or w > 2
        else:
            ing = r["ingredients"]
            for c in ing:
                if isinstance(c, list):
                    c = c[0]
                cnt[c] = cnt.get(c, 0) + 1
            table = len(ing) > 4
        if not cnt:
            continue
        out_recipes.append({"out": iname[res["id"]], "n": res["count"], "table": table,
                            "in": [[iname[k], v] for k, v in sorted(cnt.items())]})

# ---------------------------------------------------------------- smelting (not in minecraft-data)
SMELT = {
    "raw_iron": "iron_ingot", "raw_gold": "gold_ingot", "raw_copper": "copper_ingot",
    "iron_ore": "iron_ingot", "gold_ore": "gold_ingot", "copper_ore": "copper_ingot",
    "deepslate_iron_ore": "iron_ingot", "deepslate_gold_ore": "gold_ingot", "diamond_ore": "diamond",
    "sand": "glass", "red_sand": "glass", "cobblestone": "stone", "stone": "smooth_stone",
    "cobbled_deepslate": "deepslate", "clay_ball": "brick", "clay": "terracotta", "netherrack": "nether_brick",
    "cactus": "green_dye", "kelp": "dried_kelp", "wet_sponge": "sponge", "ancient_debris": "netherite_scrap",
    "beef": "cooked_beef", "porkchop": "cooked_porkchop", "chicken": "cooked_chicken", "mutton": "cooked_mutton",
    "rabbit": "cooked_rabbit", "cod": "cooked_cod", "salmon": "cooked_salmon", "potato": "baked_potato",
}
for log in itags["logs_that_burn"]:
    SMELT[log] = "charcoal"
FOOD_IN = {"beef", "porkchop", "chicken", "mutton", "rabbit", "cod", "salmon", "potato", "kelp"}
ORE_IN = {k for k in SMELT if k.startswith("raw_") or k.endswith("_ore") or k == "ancient_debris"}
FUEL = {"coal": 8, "charcoal": 8, "coal_block": 80, "lava_bucket": 100, "blaze_rod": 12, "stick": 0.5,
        "dried_kelp_block": 20}
for t in ("planks", "logs_that_burn", "wooden_slabs", "wooden_stairs"):
    for x in itags.get(t, []):
        FUEL[x] = 0.75 if t == "wooden_slabs" else 1.5
for x in ("wooden_pickaxe", "wooden_axe", "wooden_shovel", "wooden_sword", "wooden_hoe", "crafting_table",
          "chest", "bowl"):
    FUEL[x] = 1.5 if x not in ("bowl",) else 0.5

# ---------------------------------------------------------------- items / food / combat
food = {f["name"]: [f["foodPoints"], round(f["saturation"] / (2 * f["foodPoints"]), 2)] for f in foods if f["foodPoints"]}
WEAPON = {  # name: [damage, attacks per second]
    "wooden_sword": [4, 1.6], "golden_sword": [4, 1.6], "stone_sword": [5, 1.6], "copper_sword": [5, 1.6],
    "iron_sword": [6, 1.6], "diamond_sword": [7, 1.6], "netherite_sword": [8, 1.6],
    "wooden_axe": [7, 0.8], "golden_axe": [7, 1.0], "stone_axe": [9, 0.8], "copper_axe": [9, 0.8],
    "iron_axe": [9, 0.9], "diamond_axe": [9, 1.0], "netherite_axe": [10, 1.0],
    "wooden_pickaxe": [2, 1.2], "stone_pickaxe": [3, 1.2], "iron_pickaxe": [4, 1.2], "diamond_pickaxe": [5, 1.2],
    "wooden_shovel": [2.5, 1], "stone_shovel": [3.5, 1], "iron_shovel": [4.5, 1], "diamond_shovel": [5.5, 1],
}
ARMOR = {}  # name: [slot, points]
for mat, pts in {"leather": [1, 3, 2, 1], "golden": [2, 5, 3, 1], "chainmail": [2, 5, 4, 1], "copper": [2, 4, 3, 1],
                 "iron": [2, 6, 5, 2], "diamond": [3, 8, 6, 3], "netherite": [3, 8, 6, 3]}.items():
    for slot, part, p in zip(range(4), ["helmet", "chestplate", "leggings", "boots"], pts):
        ARMOR[f"{mat}_{part}"] = [slot, p]
ARMOR["turtle_helmet"] = [0, 2]
MOBS = {  # name: hp, damage, speed m/s, hostile, drops [[item, min, max]]
    "zombie": [20, 3, 2.3, True, [["rotten_flesh", 0, 2]]],
    "husk": [20, 3, 2.3, True, [["rotten_flesh", 0, 2]]],
    "skeleton": [20, 3, 2.5, True, [["bone", 0, 2], ["arrow", 0, 2]]],
    "spider": [16, 2, 3.0, True, [["string", 0, 2]]],
    "creeper": [20, 0, 2.5, True, [["gunpowder", 0, 2]]],
    "cow": [10, 0, 1.5, False, [["beef", 1, 3], ["leather", 0, 2]]],
    "pig": [10, 0, 1.5, False, [["porkchop", 1, 3]]],
    "sheep": [8, 0, 1.5, False, [["mutton", 1, 2], ["white_wool", 1, 1]]],
    "chicken": [4, 0, 1.5, False, [["chicken", 1, 1], ["feather", 0, 2]]],
}

data = {
    "version": VER,
    "blocks": out_blocks,
    "items": [{"name": x["name"], "stack": x["stackSize"]} for x in items],
    "recipes": out_recipes,
    "smelt": [[k, v, k in FOOD_IN, k in ORE_IN] for k, v in sorted(SMELT.items())],
    "fuel": sorted(FUEL.items()),
    "food": sorted([k, *v] for k, v in food.items()),
    "weapons": sorted([k, *v] for k, v in WEAPON.items()),
    "armor": sorted([k, *v] for k, v in ARMOR.items()),
    "mobs": sorted([k, *v] for k, v in MOBS.items()),
    "item_tags": itags,
    "block_tags": btags,
}
for b in out_blocks:  # the Rust loader wants u8 ranges
    for dr in b["drops"]:
        assert 0 <= dr[2] <= dr[3] <= 255, (b["name"], dr)
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
p = os.path.join(HERE, "data", "mc.json")
json.dump(data, open(p, "w"), separators=(",", ":"))
print(p, os.path.getsize(p) // 1024, "KB", len(out_blocks), "blocks", len(out_recipes), "recipes", len(food), "foods")
