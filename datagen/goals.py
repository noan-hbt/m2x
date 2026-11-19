"""Goal catalogue for "get N ITEM" episodes (data v2, 2026-11-19): every item the Expert can plan from an empty
inventory, weighted by its real use in survival, with French names from the game (sim/data/fr_names.json, fr_fr
1.21.11) and natural orders.

    from goals import GOALS, sample_goal, order_for, fr_name
    python datagen/goals.py            # catalogue summary (weights per category)

Variant families (16 colours, 12 wood species) share one weight, so the doors do not drown the pickaxes. Wood
variants other than oak / birch / spruce only come with a kit holding that species' logs (the sim's forests are
oak, birch and spruce). Nether-only blocks (blackstone, crimson, warped) are left out: the planner maps them to
overworld sources.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from expert import ITEMS, Unplannable, plan  # noqa: E402

FR_NAMES = json.load(open(os.path.join(ROOT, "sim", "data", "fr_names.json"), encoding="utf-8"))
WOODS = ["oak", "birch", "spruce", "jungle", "acacia", "dark_oak", "mangrove", "cherry", "pale_oak", "bamboo"]
SIM_WOODS = {"oak", "birch", "spruce"}
COLORS = ["white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray", "light_gray", "cyan", "purple",
          "blue", "brown", "green", "red", "black"]
SKIP = re.compile(r"^(crimson|warped|blackstone|polished_blackstone|chiseled_polished_blackstone)|_log$|_wood$|^stripped_"
                  r"|deepslate|^tuff|^bamboo")

# (regex on the id, weight, (min n, max n)) — first match wins
CATS = [
    (r"_(pickaxe)$", 9, (1, 1)),
    (r"_(sword|axe|shovel)$", 5, (1, 1)),
    (r"_(hoe|spear)$", 1.2, (1, 1)),
    (r"^(iron|diamond|golden|copper|leather)_(helmet|chestplate|leggings|boots)$", 4, (1, 1)),
    (r"^(shield|bucket|shears|flint_and_steel|compass|clock|fishing_rod|bow|crossbow|brush)$", 4, (1, 1)),
    (r"^(arrow)$", 3, (8, 32)),
    (r"^(crafting_table|furnace|chest|blast_furnace|smoker|barrel|anvil|smithing_table|stonecutter|grindstone|"
     r"cauldron|composter|campfire|fletching_table|lodestone|jukebox|note_block|crafter)$", 4, (1, 2)),
    (r"^(torch|lantern|copper_torch|copper_lantern|redstone_torch)$", 4, (4, 16)),
    (r"^cooked_|^(bread|baked_potato|golden_carrot|mushroom_stew)$", 4, (2, 8)),
    (r"^(beef|porkchop|chicken|mutton|rabbit|leather|feather|rabbit_hide|ink_sac)$", 1.5, (2, 6)),
    (r"_(door|trapdoor|fence|fence_gate)$", 3, (1, 4)),
    (r"_(stairs|slab|wall)$", 2.5, (4, 16)),
    (r"^(ladder|glass|glass_pane|stone_bricks|bricks|smooth_stone|sandstone|cut_sandstone|deepslate_bricks|"
     r"deepslate_tiles|polished_deepslate|iron_bars|.*_planks)$", 3, (4, 32)),
    (r"^(cobblestone|stone|cobbled_deepslate|deepslate|dirt|sand|gravel|coarse_dirt)$", 2, (8, 32)),
    (r"^(coal|iron_ingot|gold_ingot|copper_ingot|diamond|redstone|lapis_lazuli|flint|charcoal|raw_iron|raw_gold|"
     r"raw_copper)$", 4, (2, 12)),
    (r"_(block)$", 1, (1, 2)),
    (r"_(nugget)$", 0.5, (4, 9)),
    (r"_?(boat|chest_boat|raft|chest_raft|minecart)$", 2, (1, 1)),
    (r"rail$", 1.5, (4, 16)),
    (r"^(piston|lever|repeater|hopper|dropper|tripwire_hook|lightning_rod|redstone_block|daylight_detector|"
     r"observer|comparator|target)$|_button$|_pressure_plate$", 1.5, (1, 4)),
    (r"_(bed)$", 3, (1, 1)),
    (r"_(sign)$", 1.5, (1, 4)),
    (r"^(stick)$", 1.5, (4, 16)),
    (r"_(wool|carpet|banner|dye|stained_glass|stained_glass_pane|concrete_powder|terracotta|harness)$", 0.8, (1, 8)),
]
DEFAULT = (1, (1, 4))


def fr_name(item):
    return FR_NAMES.get(item, item.replace("_", " ")).lower()


def family_key(item):
    k = item
    for w in sorted(WOODS, key=len, reverse=True):
        if k.startswith(w + "_"):
            return "WOOD_" + k[len(w) + 1:]
    for c in sorted(COLORS, key=len, reverse=True):
        if k.startswith(c + "_"):
            return "COLOR_" + k[len(c) + 1:]
    return k


def wood_of(item):
    for w in sorted(WOODS, key=len, reverse=True):
        if item.startswith(w + "_"):
            return w
    return None


def build():
    goals = {}
    for it in sorted(ITEMS):
        if SKIP.search(it):
            continue
        try:
            plan({}, it, 1)
        except (Unplannable, RecursionError, KeyError):
            continue
        w, rng = DEFAULT
        for rx, ww, rr in CATS:
            if re.search(rx, it):
                w, rng = ww, rr
                break
        goals[it] = [w, rng]
    groups = {}
    for it in goals:
        groups.setdefault(family_key(it), []).append(it)
    for key, its in groups.items():
        for it in its:
            goals[it][0] = goals[it][0] / len(its)
    return {it: (w, tuple(r)) for it, (w, r) in goals.items()}


GOALS = build()

# French gender for the article: feminine when the head noun ends with -e, except these masculine ones
MASC_E = {"coffre", "livre", "verre", "sucre", "cadre", "support", "piège", "seau", "four", "bouclier", "lit", "arc",
          "escalier", "plastron", "casque", "pantalon", "bloc", "lingot", "diamant", "minerai", "charbon", "silex",
          "bâton", "tonneau", "fumoir", "haut", "établi", "compas", "briquet", "chaudron", "composteur", "feu",
          "rail", "levier", "piston", "répéteur", "entonnoir", "bateau", "radeau", "wagonnet", "panneau", "bouton",
          "tapis", "drapeau", "colorant", "tableau", "seau", "poulet", "bœuf", "porc", "mouton", "lapin", "cuir",
          "pain", "sable", "gravier", "verre", "pavé", "pavés", "plancher", "mur", "muret", "poteau", "aimant",
          "jukebox", "cuivre", "fer", "or", "grès", "bol", "harnais", "pinceau", "stonecutter", "tailleur",
          "métier", "pupitre", "fourneau", "crochet", "paratonnerre", "sac", "fragment", "carré", "observateur",
          "comparateur", "distributeur", "dropper", "crafteur", "arbalète"}
FEM_X = {"arbalète", "épée", "pioche", "hache", "pelle", "houe", "lance", "porte", "trappe", "barrière", "échelle",
         "table", "torche", "lanterne", "dalle", "pierre", "planche", "planches", "bûche", "laine", "boussole",
         "horloge", "cisaille", "cisailles", "enclume", "meule", "pomme", "carotte", "patate", "flèche", "plume",
         "brique", "briques", "vitre", "plaque", "barre", "barres", "canne", "corne", "toile", "selle", "chaîne",
         "redstone", "pancarte", "bannière", "teinture", "poudre", "boîte", "fiole", "bouteille"}
ORD_ONE = ["fais moi {a}", "tu peux me faire {a} ?", "il me faut {a}", "fabrique {a}", "craft moi {a}", "jveux {a}",
           "file moi {a}", "ramene {a} stp", "{a} stp", "tu me fais {a} ?", "go {a}", "fais {a} stp",
           "il nous faut {a}", "trouve moi {a}", "tu pourrais faire {a} ?", "maax fais {a}"]
CRAFT_WORDS = ("fais", "fabrique", "craft", "faire")
ORD_N = ["fais {n} {x}", "il me faut {n} {x}", "ramene {n} {x}", "jai besoin de {n} {x} stp", "{n} {x} stp",
         "tu peux me faire {n} {x} ?", "craft {n} {x}", "go {n} {x}", "file moi {n} {x}", "fabrique {n} {x}"]


def article(name):
    head = name.split()[0]
    if head.endswith("s") and head not in {"compas", "tapis", "harnais", "bois", "gris"}:
        return f"des {name}"
    fem = head in FEM_X or (head.endswith("e") and head not in MASC_E)
    if head[0] in "aeéèêiouyœh":
        return f"un {name}" if not fem else f"une {name}"
    return f"une {name}" if fem else f"un {name}"


def plural(name):
    words = name.split()
    for i, w in enumerate(words):
        if w in ("de", "en", "des", "du", "à", "d'") or "'" in w:
            break
        if not w.endswith(("s", "x")):
            words[i] = w + ("x" if w.endswith(("eau", "au")) else "s")
    return " ".join(words)


def crafted(item):
    from expert import RECIPES, SMELT, canon
    return canon(item) in RECIPES or canon(item) in SMELT


def order_for(rng, item, n):
    """(chat order, French label) for 'get n item'."""
    name = fr_name(item)
    if rng.random() < 0.12:                          # players often say the English id
        name = item.replace("_", " ")
    ok = (lambda o: True) if crafted(item) else (lambda o: not any(w in o.split() for w in CRAFT_WORDS))
    if n == 1:
        a = article(name)
        return ascii_chat(rng, rng.choice([o for o in ORD_ONE if ok(o)]).format(a=a)), a
    x = plural(name)
    return ascii_chat(rng, rng.choice([o for o in ORD_N if ok(o)]).format(n=n, x=x)), f"{n} {x}"


def ascii_chat(rng, text):
    """Half of the players type without accents."""
    if rng.random() < 0.5:
        import unicodedata
        return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return text


# starting inventories by progression stage (the expert skips what it holds: less wood-first, more variety)
STAGES = [
    (15, {}),
    (25, {"LOGS": (2, 12), "PLANKS": (0, 16), "stick": (0, 8), "crafting_table": (0, 1)}),
    (25, {"LOGS": (0, 8), "PLANKS": (4, 24), "stick": (2, 12), "wooden_pickaxe": (0, 1), "stone_pickaxe": (0, 1),
          "cobblestone": (4, 32), "coal": (0, 8), "torch": (0, 8), "crafting_table": (0, 1), "bread": (0, 4)}),
    (20, {"LOGS": (0, 8), "PLANKS": (8, 32), "stick": (4, 16), "stone_pickaxe": (0, 1), "iron_pickaxe": (0, 1),
          "iron_ingot": (0, 12), "raw_iron": (0, 6), "coal": (2, 16), "cobblestone": (8, 64), "furnace": (0, 1),
          "crafting_table": (0, 1), "cooked_beef": (0, 6), "stone_sword": (0, 1), "torch": (0, 16)}),
    (15, {"PLANKS": (8, 48), "stick": (4, 24), "iron_pickaxe": (0, 1), "diamond_pickaxe": (0, 1), "iron_ingot": (4, 24),
          "gold_ingot": (0, 8), "diamond": (0, 6), "coal": (8, 32), "cobblestone": (16, 64), "sand": (0, 16),
          "redstone": (0, 12), "crafting_table": (0, 1), "furnace": (0, 1), "iron_sword": (0, 1), "bread": (0, 8),
          "leather": (0, 6), "string": (0, 6)}),
]


def sample_kit(rng, item=None):
    stage = rng.choices(STAGES, [w for w, _ in STAGES])[0][1]
    wood = wood_of(item or "") or rng.choice(["oak", "oak", "birch", "spruce"])
    kit = {}
    for k, (lo, hi) in stage.items():
        if rng.random() < 0.7:
            n = rng.randint(lo, hi)
            if n:
                name = f"{wood}_log" if k == "LOGS" else f"{wood}_planks" if k == "PLANKS" else k
                kit[name] = kit.get(name, 0) + n
    if item and wood_of(item) and wood_of(item) not in SIM_WOODS and not any(k.startswith(wood) for k in kit):
        kit[f"{wood}_log"] = rng.randint(3, 8)       # no such trees in the sim: the player gave the logs
    return kit


def sample_goal(rng, exclude=()):
    items = [i for i in GOALS if i not in exclude]
    item = rng.choices(items, [GOALS[i][0] for i in items])[0]
    lo, hi = GOALS[item][1]
    return item, rng.randint(lo, hi)


if __name__ == "__main__":
    import random
    from collections import Counter
    tot = sum(w for w, _ in GOALS.values())
    print(len(GOALS), "goals")
    by = Counter()
    for it, (w, _) in GOALS.items():
        by[next((rx for rx, _, _ in CATS if re.search(rx, it)), "other")[:40]] += w / tot
    for k, v in by.most_common():
        print(f"{v:6.1%}  {k}")
    r = random.Random(1)
    for _ in range(15):
        it, n = sample_goal(r)
        print(it, n, "|", order_for(r, it, n))
