"""Build sim/data/mc.json from minecraft-data 1.21.11 (+ names.json tags) and hand tables.

The Rust crate embeds the result (include_str!), so rerun this then rebuild after any change:
    python sim/gen_data.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.join(HERE, "..")
D = os.environ.get("M2X_MINECRAFT_DATA", os.path.join(MC, "node_modules", "minecraft-data", "minecraft-data", "data"))
VER = "1.21.11"

# Vanilla interaction tables where minecraft-data has no corresponding recipes.
# Crop values: planted block, maximum age, produce. Trades are a representative
# novice offer list, each row giving cost item/count and result item/count.
FARM = {
    "crops": {
        "wheat_seeds": ["wheat", 7, "wheat"],
        "carrot": ["carrots", 7, "carrot"],
        "potato": ["potatoes", 7, "potato"],
        "beetroot_seeds": ["beetroots", 3, "beetroot"],
    },
    "feed": {
        "cow": ["wheat"], "sheep": ["wheat"], "pig": ["carrot", "potato", "beetroot"],
        "chicken": ["wheat_seeds", "beetroot_seeds", "pumpkin_seeds", "melon_seeds", "torchflower_seeds", "pitcher_pod"],
        "rabbit": ["carrot", "golden_carrot", "dandelion"],
        "wolf": ["beef", "cooked_beef", "chicken", "cooked_chicken", "porkchop", "cooked_porkchop",
                 "mutton", "cooked_mutton", "rabbit", "cooked_rabbit", "rotten_flesh"],
    },
    "trades": {
        "farmer": [["wheat", 20, "emerald", 1], ["emerald", 1, "bread", 6]],
        "fletcher": [["stick", 32, "emerald", 1], ["emerald", 1, "arrow", 16]],
        "librarian": [["paper", 24, "emerald", 1], ["emerald", 9, "bookshelf", 1]],
    },
    "brew": {
        "awkward": ["nether_wart"], "swiftness": ["nether_wart", "sugar"],
        "healing": ["nether_wart", "glistering_melon_slice"], "strength": ["nether_wart", "blaze_powder"],
        "fire_resistance": ["nether_wart", "magma_cream"], "night_vision": ["nether_wart", "golden_carrot"],
        "water_breathing": ["nether_wart", "pufferfish"], "weakness": ["fermented_spider_eye"],
    },
}
# Stonecutter recipes are exact input/output pairs, independent of hand crafting.
STONECUT = {}
for base, stem in {
    "stone": "stone", "cobblestone": "cobblestone", "mossy_cobblestone": "mossy_cobblestone",
    "stone_bricks": "stone_brick", "mossy_stone_bricks": "mossy_stone_brick",
    "granite": "granite", "diorite": "diorite", "andesite": "andesite",
    "cobbled_deepslate": "cobbled_deepslate", "polished_deepslate": "polished_deepslate",
    "deepslate_bricks": "deepslate_brick", "deepslate_tiles": "deepslate_tile",
    "tuff": "tuff", "polished_tuff": "polished_tuff", "tuff_bricks": "tuff_brick",
    "sandstone": "sandstone", "red_sandstone": "red_sandstone", "blackstone": "blackstone",
    "bricks": "brick", "mud_bricks": "mud_brick", "quartz_block": "quartz",
    "nether_bricks": "nether_brick", "red_nether_bricks": "red_nether_brick",
    "prismarine": "prismarine", "prismarine_bricks": "prismarine_brick",
    "dark_prismarine": "dark_prismarine", "purpur_block": "purpur", "end_stone_bricks": "end_stone_brick",
}.items():
    STONECUT[base] = {f"{stem}_{shape}": count for shape, count in (("slab", 2), ("stairs", 1), ("wall", 1))}
for base, variants in {
    "stone": ["stone_bricks", "chiseled_stone_bricks"],
    "granite": ["polished_granite"], "diorite": ["polished_diorite"], "andesite": ["polished_andesite"],
    "cobbled_deepslate": ["polished_deepslate", "deepslate_bricks", "deepslate_tiles", "chiseled_deepslate"],
    "tuff": ["polished_tuff", "tuff_bricks", "chiseled_tuff", "chiseled_tuff_bricks"],
    "sandstone": ["cut_sandstone", "chiseled_sandstone"],
    "red_sandstone": ["cut_red_sandstone", "chiseled_red_sandstone"],
    "blackstone": ["polished_blackstone", "polished_blackstone_bricks", "chiseled_polished_blackstone"],
    "quartz_block": ["quartz_bricks", "quartz_pillar", "chiseled_quartz_block"],
    "end_stone": ["end_stone_bricks"],
}.items():
    target = STONECUT.setdefault(base, {})
    for variant in variants:
        target[variant] = 1
        target.update(STONECUT.get(variant, {}))
EXTRA_MOBS = {
    "rabbit": [3, 0, 2.0, False, [["rabbit", 0, 1], ["rabbit_hide", 0, 1], ["rabbit_foot", 1, 1]]],
    "wolf": [8, 4, 3.0, False, []],
    "squid": [10, 0, 1.0, False, [["ink_sac", 1, 3]]],
    "villager": [20, 0, 1.5, False, []],
}


def add_interactions(data):
    data["mobs"] = sorted({row[0]: row for row in [
        *data["mobs"], *([name, *row] for name, row in EXTRA_MOBS.items())
    ]}.values())
    data["farm"] = FARM
    items = {item["name"] for item in data["items"]}
    data["farm"]["stonecut"] = {
        base: {out: count for out, count in recipes.items() if out in items}
        for base, recipes in STONECUT.items()
    }
    # Blocks such as clay and gravel use mutually exclusive loot in vanilla.
    drops = {"clay": [["clay_ball", 1, 4, 4]], "sugar_cane": [["sugar_cane", 1, 1, 1]],
             "sweet_berry_bush": [["sweet_berries", 1, 2, 3]], "kelp_plant": [["kelp", 1, 1, 1]]}
    for block in data["blocks"]:
        if block["name"] in drops:
            block["drops"] = drops[block["name"]]



def load(kind, ver=VER):
    paths = json.load(open(os.path.join(D, "dataPaths.json")))["pc"][VER]
    return json.load(open(os.path.join(D, paths[kind], kind + ".json")))


blocks = load("blocks")
items = load("items")
enchantments = [row for row in load("enchantments") if row["discoverable"] and not row["treasureOnly"]]
recipes = load("recipes")
foods = load("foods")
materials = load("materials")
loot = {x["block"]: x["drops"] for x in load("blockLoot")}
names = json.load(open(os.path.join(MC, "dsl", "names.json")))
btags, itags = names["block_tags"], names["item_tags"]

iname = {x["id"]: x["name"] for x in items}

# Enchant categories also include anvil-only items such as shields and shears.
table_suffixes = {"sword", "axe", "pickaxe", "shovel", "hoe", "helmet", "chestplate", "leggings", "boots", "spear"}
table_items = {"bow", "crossbow", "fishing_rod", "trident", "mace", "book"}
FARM["enchant"] = {}
for item in items:
    name = item["name"]
    if name not in table_items and name.rsplit("_", 1)[-1] not in table_suffixes:
        continue
    choices = [[e["name"], e["maxLevel"]] for e in enchantments
               if name == "book" or e["category"] in item.get("enchantCategories", [])]
    if choices:
        FARM["enchant"][name] = choices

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
    "items": [{"name": x["name"], "stack": x["stackSize"],
               **({"durability": x["maxDurability"]} if x.get("maxDurability") else {}),
               **({"repair_with": x["repairWith"]} if x.get("repairWith") else {})} for x in items],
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
add_interactions(data)
for b in out_blocks:  # the Rust loader wants u8 ranges
    for dr in b["drops"]:
        assert 0 <= dr[2] <= dr[3] <= 255, (b["name"], dr)
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
p = os.path.join(HERE, "data", "mc.json")
p = os.path.join(HERE, "data", "mc.json")
json.dump(data, open(p, "w"), separators=(",", ":"))
print(p, os.path.getsize(p) // 1024, "KB", len(out_blocks), "blocks", len(out_recipes), "recipes", len(food), "foods")
