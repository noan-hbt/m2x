"""Build sim/data/mc.json from minecraft-data 1.21.11 (+ names.json tags) and hand tables.

The Rust crate embeds the result (include_str!), so rerun this then rebuild after any change:
    python sim/gen_data.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
MC = os.path.join(HERE, "..")
D = os.path.join(MC, "node_modules", "minecraft-data", "minecraft-data", "data")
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
EXTRA_MOBS = {
    "rabbit": [3, 0, 2.0, False, [["rabbit", 0, 1], ["rabbit_hide", 0, 1]]],
    "wolf": [8, 4, 3.0, False, []],
    "squid": [10, 0, 1.0, False, [["ink_sac", 1, 3]]],
    "villager": [20, 0, 1.5, False, []],
}


def add_interactions(data):
    data["mobs"] = sorted({row[0]: row for row in [
        *data["mobs"], *([name, *row] for name, row in EXTRA_MOBS.items())
    ]}.values())
    data["farm"] = FARM
    # Blocks such as clay and gravel use mutually exclusive loot in vanilla.
    drops = {"clay": [["clay_ball", 1, 4, 4]], "sugar_cane": [["sugar_cane", 1, 1, 1]],
             "sweet_berry_bush": [["sweet_berries", 1, 2, 3]], "kelp_plant": [["kelp", 1, 1, 1]]}
    for block in data["blocks"]:
        if block["name"] in drops:
            block["drops"] = drops[block["name"]]


p = os.path.join(HERE, "data", "mc.json")
if sys.argv[1:] == ["--refresh-interactions"]:
    with open(p, encoding="utf-8") as source:
        data = json.load(source)
    add_interactions(data)
    with open(p, "w", encoding="utf-8") as output:
        json.dump(data, output, separators=(",", ":"))
    sys.exit()


def load(kind, ver=VER):
    paths = json.load(open(os.path.join(D, "dataPaths.json")))["pc"][VER]
    return json.load(open(os.path.join(D, paths[kind], kind + ".json")))


def registry_data():
    return {
        "version": VER,
        "blocks": out_blocks,
        "items": [{"name": x["name"], "stack": x["stackSize"]} for x in items],
        "recipes": out_recipes,
        "smelt": [[k, v, k in FOOD_IN, k in ORE_IN] for k, v in sorted(SMELT.items())],
        "fuel": sorted(FUEL.items()),
        "food": sorted([k, *v] for k, v in food.items()),
        "weapons": sorted([k, *v] for k, v in WEAPON.items()),
        "armor": sorted([k, *v] for k, v in ARMOR.items()),
        "item_tags": itags,
        "block_tags": btags,
    }


MOBS = {
    "rabbit": [3, 0, 2.0, False, [["rabbit", 0, 1], ["rabbit_hide", 0, 1]]],
    "wolf": [8, 4, 3.0, False, []],
    "squid": [10, 0, 1.0, False, [["ink_sac", 1, 3]]],
    "villager": [20, 0, 1.5, False, []],
}


def add_interactions(data):
    data["mobs"] = sorted({row[0]: row for row in [
        *data["mobs"], *([name, *row] for name, row in EXTRA_MOBS.items())
    ]}.values())
    data["farm"] = FARM
    # Blocks such as clay and gravel use mutually exclusive loot in vanilla.
    drops = {"clay": [["clay_ball", 1, 4, 4]], "sugar_cane": [["sugar_cane", 1, 1, 1]],
             "sweet_berry_bush": [["sweet_berries", 1, 2, 3]], "kelp_plant": [["kelp", 1, 1, 1]]}
    for block in data["blocks"]:
        if block["name"] in drops:
            block["drops"] = drops[block["name"]]


p = os.path.join(HERE, "data", "mc.json")
if sys.argv[1:] == ["--refresh-interactions"]:
    with open(p, encoding="utf-8") as source:
        data = json.load(source)
    add_interactions(data)
    with open(p, "w", encoding="utf-8") as output:
        json.dump(data, output, separators=(",", ":"))
    sys.exit()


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

# Vanilla gameplay tables absent from minecraft-data's crafting/loot registry.
MOBS.update({
    "rabbit": [3, 0, 1.5, False, [["rabbit", 0, 1], ["rabbit_hide", 0, 1]]],
    "wolf": [8, 4, 2.0, False, []],
    "squid": [10, 0, 1.0, False, [["ink_sac", 1, 3]]],
    "villager": [20, 0, 1.3, False, []],
})
CROPS = {  # seed -> [block, max age, produce, min produce, max produce]
    "wheat_seeds": ["wheat", 7, "wheat", 1, 1],
    "carrot": ["carrots", 7, "carrot", 2, 5],
    "potato": ["potatoes", 7, "potato", 2, 5],
    "beetroot_seeds": ["beetroots", 3, "beetroot", 1, 1],
}
ANIMAL_FOOD = {
    "cow": ["wheat"], "sheep": ["wheat"],
    "pig": ["carrot", "potato", "beetroot"],
    "chicken": ["wheat_seeds", "beetroot_seeds", "melon_seeds", "pumpkin_seeds", "torchflower_seeds", "pitcher_pod"],
    "rabbit": ["carrot", "golden_carrot", "dandelion"],
    "wolf": ["beef", "cooked_beef", "chicken", "cooked_chicken", "porkchop", "cooked_porkchop",
             "mutton", "cooked_mutton", "rabbit", "cooked_rabbit", "rotten_flesh"],
}
TRADES = {  # representative novice offers, zero-based in setup villagers
    "farmer": [[20, "wheat", 1, "emerald"], [1, "emerald", 6, "bread"]],
    "librarian": [[24, "paper", 1, "emerald"], [9, "emerald", 1, "bookshelf"]],
    "fletcher": [[32, "stick", 1, "emerald"], [1, "emerald", 16, "arrow"]],
    "toolsmith": [[15, "coal", 1, "emerald"], [1, "emerald", 1, "stone_pickaxe"]],
}
BREWS = {  # result -> [ingredient, prerequisite potion]; one batch holds up to three bottles
    "awkward": ["nether_wart", "water"],
    "healing": ["glistering_melon_slice", "awkward"],
    "swiftness": ["sugar", "awkward"],
    "strength": ["blaze_powder", "awkward"],
    "fire_resistance": ["magma_cream", "awkward"],
    "water_breathing": ["pufferfish", "awkward"],
    "night_vision": ["golden_carrot", "awkward"],
    "regeneration": ["ghast_tear", "awkward"],
    "poison": ["spider_eye", "awkward"],
    "leaping": ["rabbit_foot", "awkward"],
    "weakness": ["fermented_spider_eye", "water"],
}
ENCHANTMENTS = {  # subsets of valid vanilla table rolls by item family
    "sword": ["sharpness", "unbreaking", "looting"],
    "axe": ["efficiency", "unbreaking", "sharpness"],
    "pickaxe": ["efficiency", "unbreaking", "fortune"],
    "shovel": ["efficiency", "unbreaking", "fortune"],
    "hoe": ["efficiency", "unbreaking", "fortune"],
    "helmet": ["protection", "unbreaking", "respiration"],
    "chestplate": ["protection", "unbreaking", "blast_protection"],
    "leggings": ["protection", "unbreaking", "fire_protection"],
    "boots": ["protection", "unbreaking", "feather_falling"],
    "bow": ["power", "unbreaking", "punch"],
    "crossbow": ["quick_charge", "unbreaking", "multishot"],
    "fishing_rod": ["luck_of_the_sea", "unbreaking", "lure"],
    "book": ["protection", "sharpness", "efficiency"],
}
REPAIR = {  # equipment material prefix -> anvil ingredient
    "wooden": "tag:planks", "stone": "cobblestone", "iron": "iron_ingot",
    "copper": "copper_ingot", "golden": "gold_ingot", "diamond": "diamond",
    "netherite": "netherite_ingot", "leather": "leather", "chainmail": "iron_ingot",
    "turtle": "turtle_scute",
}


def stonecut_recipes(items):
    # Hand-written vanilla families and their permitted intermediate forms.
    available = {item["name"] for item in items}
    rows = {}

    def add(source, output, count=1):
        if source in available and output in available:
            rows[source, output] = count

    def shapes(source, stem, kinds):
        for kind in kinds.split():
            add(source, f"{stem}_{kind}", 2 if kind == "slab" else 1)

    for source, stem, kinds in [
        ("stone", "stone", "slab stairs"), ("stone", "stone_brick", "slab stairs wall"),
        ("stone_bricks", "stone_brick", "slab stairs wall"),
        ("cobblestone", "cobblestone", "slab stairs wall"),
        ("mossy_cobblestone", "mossy_cobblestone", "slab stairs wall"),
        ("mossy_stone_bricks", "mossy_stone_brick", "slab stairs wall"),
        ("bricks", "brick", "slab stairs wall"), ("mud_bricks", "mud_brick", "slab stairs wall"),
        ("nether_bricks", "nether_brick", "slab stairs wall"),
        ("red_nether_bricks", "red_nether_brick", "slab stairs wall"),
        ("end_stone_bricks", "end_stone_brick", "slab stairs wall"),
        ("purpur_block", "purpur", "slab stairs"),
        ("quartz_block", "quartz", "slab stairs"),
        ("smooth_quartz", "smooth_quartz", "slab stairs"),
        ("prismarine", "prismarine", "slab stairs wall"),
        ("prismarine_bricks", "prismarine_brick", "slab stairs"),
        ("dark_prismarine", "dark_prismarine", "slab stairs"),
        ("smooth_stone", "smooth_stone", "slab"),
    ]:
        shapes(source, stem, kinds)
    for stone in ("granite", "diorite", "andesite", "blackstone", "tuff", "cobbled_deepslate"):
        polished = "polished_" + stone.removeprefix("cobbled_")
        add(stone, polished)
        shapes(stone, stone, "slab stairs wall")
        for source in (stone, polished):
            shapes(source, polished, "slab stairs wall" if stone in ("blackstone", "tuff", "cobbled_deepslate") else "slab stairs")
    for stone in ("sandstone", "red_sandstone"):
        for variant in ("cut_", "chiseled_"):
            add(stone, variant + stone)
        shapes(stone, stone, "slab stairs wall")
        shapes(stone, "cut_" + stone, "slab")
        shapes("cut_" + stone, "cut_" + stone, "slab")
        shapes("smooth_" + stone, "smooth_" + stone, "slab stairs")
    for base, target, stem in [
        ("stone", "stone_bricks", "stone_brick"),
        ("end_stone", "end_stone_bricks", "end_stone_brick"),
        ("blackstone", "polished_blackstone_bricks", "polished_blackstone_brick"),
        ("tuff", "tuff_bricks", "tuff_brick"),
        ("cobbled_deepslate", "deepslate_bricks", "deepslate_brick"),
        ("cobbled_deepslate", "deepslate_tiles", "deepslate_tile"),
    ]:
        sources = [base, target]
        if base in ("blackstone", "tuff", "cobbled_deepslate"):
            sources.append("polished_" + base.removeprefix("cobbled_"))
        for source in sources:
            if source != target:
                add(source, target)
            shapes(source, stem, "slab stairs wall")
    for base, out in [
        ("stone", "chiseled_stone_bricks"), ("stone_bricks", "chiseled_stone_bricks"),
        ("quartz_block", "quartz_pillar"), ("quartz_block", "chiseled_quartz_block"),
        ("purpur_block", "purpur_pillar"), ("blackstone", "chiseled_polished_blackstone"),
        ("polished_blackstone", "chiseled_polished_blackstone"),
        ("cobbled_deepslate", "chiseled_deepslate"), ("tuff", "chiseled_tuff"),
        ("tuff", "chiseled_tuff_bricks"), ("tuff_bricks", "chiseled_tuff_bricks"),
    ]:
        add(base, out)
    for wax in ("", "waxed_"):
        for oxidation in ("", "exposed_", "weathered_", "oxidized_"):
            prefix = wax + oxidation
            block = prefix + ("copper_block" if not oxidation else "copper")
            cut = prefix + "cut_copper"
            add(block, cut, 4)
            add(block, cut + "_stairs", 4)
            add(block, cut + "_slab", 8)
            shapes(cut, cut, "slab stairs")
            add(block, prefix + "copper_grate", 4)
            add(block, prefix + "chiseled_copper", 4)
            add(cut, prefix + "chiseled_copper")
    return [[a, b, n] for (a, b), n in sorted(rows.items())]


if __name__ == "__main__":
    from pathlib import Path

    path = Path(HERE) / "data" / "mc.json"
    # In a worktree without node_modules, keep the checked-in 1.21.11 registry
    # and regenerate the hand-written tables without accessing the network.
    if os.path.isfile(os.path.join(D, "dataPaths.json")):
        data = registry_data()
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
    data.update(mobs=sorted([k, *v] for k, v in MOBS.items()), crops=CROPS,
                animal_food=ANIMAL_FOOD, trades=TRADES, brews=BREWS, enchantments=ENCHANTMENTS,
                repair=REPAIR, stonecut=stonecut_recipes(data["items"]))
    for block in data["blocks"]:
        for drop in block["drops"]:
            assert 0 <= drop[2] <= drop[3] <= 255, (block["name"], drop)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(path, path.stat().st_size // 1024, "KB", len(data["blocks"]), "blocks",
          len(data["recipes"]), "recipes", len(data["food"]), "foods")
