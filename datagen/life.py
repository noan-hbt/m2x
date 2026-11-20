"""Data v3b: the `life` family -- every interaction verb that no other generator emitted (audit 2026-11-20).

Farming (use hoe, plant, bonemeal, harvest), animals (breed, feed, milk, shear, lead, tame), stations and villagers
(trade, enchant, repair, brew, stonecut, smith), ranged / hazards (shoot, extinguish, use bucket / flint) and `follow`.
Each kind has several orders and thoughts, an optional autonomous variant (no order: M2X acts on what it sees and
needs) and recovery chains (missing food -> harvest first, no shears -> craft them, not enough levels -> say so).
Every episode is played and checked in `sim/` like the other families (`datagen/gen.py --family life`).
"""
import random

from families import NAMES, Script, ground, pick, rand_time

KINDS = ["till_plant", "harvest", "harvest_bread", "bonemeal", "cane", "breed", "breed_harvest", "feed_baby", "milk",
         "shear", "shear_craft", "lead", "tame", "trade", "enchant", "enchant_low", "repair", "brew", "stonecut",
         "smith", "shoot", "extinguish", "bucket", "follow"]
WEIGHTS = {"till_plant": 3, "harvest": 3, "harvest_bread": 2, "breed": 3, "breed_harvest": 2, "shear": 2, "trade": 2,
           "enchant": 2, "brew": 2, "stonecut": 2}

SEEDS = [("wheat_seeds", "wheat", "wheat", "ble"), ("carrot", "carrots", "carrot", "carottes"),
         ("potato", "potatoes", "potato", "patates"), ("beetroot_seeds", "beetroots", "beetroot", "betteraves")]
HOES = ["wooden_hoe", "stone_hoe", "iron_hoe"]
FR_FOOD = {"wheat": "ble", "carrot": "carottes", "wheat_seeds": "graines"}
FR_ING = {"sugar": "sucre", "glistering_melon_slice": "pasteque doree", "blaze_powder": "poudre de blaze",
          "magma_cream": "creme de magma", "golden_carrot": "carotte doree"}
ANIMALS = {"cow": ("wheat", "vaches", "une vache"), "sheep": ("wheat", "moutons", "un mouton"),
           "pig": ("carrot", "cochons", "un cochon"), "chicken": ("wheat_seeds", "poules", "une poule")}
TRADES = {"farmer": [("wheat", 20, "emerald", 1, "du ble contre une emeraude"), ("emerald", 1, "bread", 6, "du pain")],
          "fletcher": [("stick", 32, "emerald", 1, "des batons contre une emeraude"), ("emerald", 1, "arrow", 16, "des fleches")],
          "librarian": [("paper", 24, "emerald", 1, "du papier contre une emeraude"), ("emerald", 9, "bookshelf", 1, "une biblio")]}
POTIONS = {"swiftness": ("sugar", "vitesse"), "healing": ("glistering_melon_slice", "soin"),
           "strength": ("blaze_powder", "force"), "fire_resistance": ("magma_cream", "resistance au feu"),
           "night_vision": ("golden_carrot", "vision nocturne")}
CUTS = [("stone", "stone_bricks", 1, "briques de pierre"), ("stone", "stone_slab", 2, "dalles de pierre"),
        ("stone", "stone_stairs", 1, "escaliers en pierre"), ("cobblestone", "cobblestone_stairs", 1, "escaliers en cobble"),
        ("cobblestone", "cobblestone_wall", 1, "murets en cobble"), ("cobblestone", "cobblestone_slab", 2, "dalles de cobble")]
ENCH_ITEMS = [("iron_pickaxe", "pioche"), ("diamond_pickaxe", "pioche"), ("iron_sword", "epee"), ("diamond_sword", "epee"),
              ("bow", "arc"), ("iron_axe", "hache")]
SMITH = [("diamond_pickaxe", "pioche"), ("diamond_sword", "epee"), ("diamond_chestplate", "plastron"), ("diamond_axe", "hache")]

O = {
    "till_plant": ["fais un petit champ de {fr} stp", "plante des {fr} ici", "lance une ferme de {fr}", "laboure et plante tes {fr}"],
    "harvest": ["recolte le {fr} stp", "le champ de {fr} est pret, recolte", "ramasse les {fr} et replante", "go recolte"],
    "harvest_bread": ["fais du pain avec le ble du champ", "on a plus de bouffe, recolte le ble et fais du pain"],
    "bonemeal": ["fais pousser ca avec de la poudre d'os", "mets de l'engrais dessus", "accelere la pousse stp"],
    "cane": ["plante la canne a sucre au bord de l'eau", "pose ta canne a sucre pres de l'eau"],
    "breed": ["fais se reproduire les {fr}", "fais des bebes {fr}", "agrandis l'elevage de {fr}", "reproduis les {fr} stp"],
    "breed_harvest": ["fais se reproduire les {fr}", "fais des bebes {fr} stp"],
    "feed_baby": ["nourris le petit {fr}", "donne a manger au bebe {fr}"],
    "milk": ["ramene du lait", "trais la vache stp", "remplis ton seau de lait"],
    "shear": ["tond le mouton", "recupere de la laine sur le mouton", "il me faut de la laine, tond le"],
    "shear_craft": ["tond le mouton stp", "recupere de la laine"],
    "lead": ["ramene {fr} a la base avec la laisse", "mets une laisse a {fr} et ramene la"],
    "tame": ["apprivoise le loup", "fais toi un chien avec ce loup", "dresse le loup stp"],
    "trade": ["echange avec le villageois", "fais du commerce avec le {prof}", "va trader avec le {prof}"],
    "enchant": ["enchante ta {fr}", "mets un enchant sur ta {fr}", "enchante ta {fr} a la table"],
    "enchant_low": ["enchante ta {fr} niveau 3", "fais le meilleur enchant sur ta {fr}"],
    "repair": ["repare ta {fr} a l'enclume", "ta {fr} est abimee, repare la"],
    "brew": ["fais des potions de {fr}", "brasse {n} potions de {fr}", "il nous faut des potions de {fr}"],
    "stonecut": ["fais des {fr} au tailleur", "taille de la pierre en {fr}", "fais moi {n} {fr}"],
    "smith": ["passe ta {fr} en netherite", "ameliore ta {fr} en netherite a la table de forge"],
    "shoot": ["tire sur le {fr} a l'arc", "abats le {fr} de loin", "a l'arc, tue le {fr}"],
    "bucket": ["remplis ton seau d'eau", "prends de l'eau avec le seau", "va chercher de la lave au seau"],
    "follow": ["suis moi", "viens avec moi", "colle moi", "suis moi on bouge"],
}
TH = {
    "till_plant": ["je laboure avec la houe puis je plante", "terre a cote de l'eau, parfait pour un champ",
                   "houe d'abord, ensuite les graines"],
    "harvest": ["le {c} est mur, je recolte et je replante", "champ pret, je ramasse", "age max, je recolte"],
    "bonemeal": ["un coup de poudre d'os et ca pousse", "j'ai de l'os en poudre, je l'utilise"],
    "breed": ["j'ai de quoi les nourrir, je les fais se reproduire", "{food} en main, je fais des bebes",
              "deux {a} adultes, ca suffit pour un bebe"],
    "no_food": ["pas de {food} pour les {a}, je recolte d'abord", "il me faut du {food}, le champ est pret"],
    "milk": ["seau vide et une vache, je trais", "je prends le lait"],
    "shear": ["cisailles en main, je tonds", "je tonds le mouton, la laine repousse"],
    "no_shears": ["pas de cisailles, je les crafte avec deux fers", "il me faut des cisailles, j'ai du fer"],
    "lead": ["laisse sur {a}, puis je rentre", "j'attache {a} et je la ramene"],
    "tame": ["des os pour le loup, je l'apprivoise", "je lui file des os jusqu'a ce qu'il soit a moi"],
    "trade": ["le {prof} prend {what}, j'ai ce qu'il faut", "j'ai de quoi payer, je trade"],
    "enchant": ["table, lapis et niveaux ok, j'enchante", "j'ai {lvl} niveaux, j'enchante au slot {slot}"],
    "enchant_low": ["seulement {lvl} niveaux, le slot 3 est trop cher, je prends le 1", "pas assez de niveaux pour le max"],
    "repair": ["enclume a cote, je repare avec un lingot", "je repare au lieu d'en refaire une"],
    "brew": ["alambic pose, verrue et {ing}, je brasse", "potion de {fr} : verrue du nether puis {ing}"],
    "stonecut": ["le tailleur donne plus que la table de craft", "je taille la pierre"],
    "smith": ["modele, lingot de netherite et table de forge, je l'ameliore", "upgrade en netherite"],
    "shoot": ["trop loin pour l'epee, je tire a l'arc", "je l'allume a distance"],
    "extinguish": ["je brule, je m'eteins avec l'eau", "en feu, seau d'eau vite"],
    "bucket": ["je remplis le seau", "seau vide, je prends le liquide"],
    "follow": ["je suis le joueur", "ok je reste derriere", "je colle le joueur"],
}
SAY = {"done": ["c'est fait", "voila", "fini", "ok c'est bon", "c'est bon", "", ""],
       "follow": ["je te suis", "ok je te colle", "go je suis la", "j'arrive"],
       "low": ["j'ai que {lvl} niveaux, j'ai mis l'enchant du slot 1", "pas assez de niveaux pour le max, j'ai pris le slot 1"]}


def life_sample(rng, seed):
    kinds = list(KINDS)
    k = rng.choices(kinds, [WEIGHTS.get(x, 1) for x in kinds])[0]
    t = dict(family="life", kind=k, seed=seed, who=pick(rng, NAMES), auto=rng.random() < 0.2)
    if k in ("till_plant", "harvest", "bonemeal"):
        t["crop"] = pick(rng, SEEDS if k != "harvest" else SEEDS)
        t["n"] = rng.randint(2, 4)
        t["hoe"] = pick(rng, HOES)
    if k == "harvest_bread":
        t["crop"] = SEEDS[0]
        t["n"] = rng.randint(3, 6)
    if k in ("breed", "breed_harvest", "feed_baby", "lead"):
        t["mob"] = pick(rng, list(ANIMALS)) if k != "breed_harvest" else pick(rng, ["cow", "sheep"])
        t["pairs"] = 1 if k != "breed" else rng.choice([1, 1, 2])
    if k == "trade":
        t["prof"] = pick(rng, list(TRADES))
        t["offer"] = rng.choice([0, 0, 1])
    if k in ("enchant", "enchant_low"):
        t["item"] = pick(rng, ENCH_ITEMS)
        t["lvl"] = rng.randint(8, 30) if k == "enchant" else rng.randint(2, 6)
        t["slot"] = rng.choice([1, 2, 3]) if k == "enchant" else 3
    if k == "repair":
        t["item"] = pick(rng, [("iron_pickaxe", "pioche", "iron_ingot"), ("diamond_pickaxe", "pioche", "diamond"),
                               ("iron_axe", "hache", "iron_ingot")])
    if k == "brew":
        t["potion"] = pick(rng, list(POTIONS))
        t["n"] = rng.randint(1, 3)
    if k == "stonecut":
        t["cut"] = pick(rng, CUTS)
        t["n"] = rng.randint(2, 8)
    if k == "smith":
        t["item"] = pick(rng, SMITH)
    if k == "shoot":
        t["mob"] = pick(rng, ["chicken", "pig", "cow", "sheep"])
        t["arrows"] = rng.randint(2, 12)
    if k == "bucket":
        t["liquid"] = rng.choice(["water", "water", "lava"])
    if k == "tame":
        t["bones"] = rng.randint(4, 16)
    if k in ("lead", "follow", "milk", "shear", "shear_craft", "extinguish", "cane"):
        pass
    if k in ("extinguish", "follow", "harvest_bread", "breed_harvest", "enchant_low", "repair", "shear_craft"):
        t["auto"] = False if k in ("follow", "enchant_low") else t["auto"]
    return t


def _fr_order(rng, k, **kw):
    return pick(rng, O[k]).format(**kw)


class LifeBrain(Script):
    """One short plan per kind; thoughts grounded on the task, short `<say>` at the end when a player asked."""

    def say_end(self, line=None):
        t = self.task
        if t["auto"]:
            return ""
        self.final = line if line is not None else pick(self.rng, SAY["done"])
        return ""   # an <act> ends the turn: the reply goes in its own turn once the result is in (see step)

    def th(self, key, **kw):
        return pick(self.rng, TH[key]).format(**kw)

    def step(self, s, stream):
        out = self._step(s, stream)
        if out is None and getattr(self, "final", None):
            line, self.final = self.final, None
            tail = stream[-400:] if isinstance(stream, str) else "\n".join(map(str, stream[-6:]))
            if "<res> ok" in tail or "<res> partial" in tail:
                return f"<say> {line}"
        return out

    def _step(self, s, stream):
        t, k, i, inv = self.task, self.task["kind"], self.i, s["inv"]
        if k == "till_plant":
            seed, crop, _, fr = t["crop"]
            n = t["n"]
            x, y, z = t["at"]
            if i == 0:
                tills = "; ".join(f"use {t['hoe']} on=({x + 2 + j},{y - 1},{z})" for j in range(n))
                return f"<think> {self.th('till_plant')}\n<act> seq[{tills}] expect: ok in {10 + 3 * n}s"
            if i == 1:
                return (f"<act> plant {seed} at=(({x + 2},{y - 1},{z}),({x + 1 + n},{y - 1},{z})) "
                        f"expect: have({seed})<=~-{n} in {5 + 2 * n}s" + self.say_end())
            return None
        if k in ("harvest", "harvest_bread"):
            seed, crop, drop, fr = t["crop"]
            if i == 0:
                th = self.th("harvest", c=fr)
                return (f"<think> {th}\n<act> harvest {crop} n={t['n']} replant=yes "
                        f"expect: have({drop})>=+{t['n']} in {10 + 4 * t['n']}s" + ("" if k == "harvest_bread" else self.say_end()))
            if i == 1 and k == "harvest_bread":
                nb = inv.get("wheat", 0) // 3
                if nb < 1:
                    return None
                return (f"<think> {inv.get('wheat', 0)} ble, ca fait {nb} pain{'s' if nb > 1 else ''}\n"
                        f"<act> seq[place crafting_table; craft bread n={nb}] expect: have(bread)>=+{nb} in 15s" + self.say_end())
            return None
        if k == "bonemeal":
            seed, crop, drop, fr = t["crop"]
            if i == 0:
                x, y, z = t["at"]
                bm = "; ".join([f"bonemeal ({x + 2},{y},{z})"] * 3)
                return f"<think> {self.th('bonemeal')}\n<act> seq[{bm}] expect: ok in 10s"
            if i == 1:
                return f"<act> harvest {crop} replant=yes expect: have({drop})>=+1 in 15s" + self.say_end()
            return None
        if k == "cane":
            if i == 0:
                x, y, z = t["at"]
                return (f"<think> la canne doit toucher l'eau\n<act> plant sugar_cane at=({x + 2},{y - 1},{z + 1}) expect: ok in 10s"
                        + self.say_end())
            return None
        if k in ("breed", "breed_harvest"):
            food, frs, _ = ANIMALS[t["mob"]]
            if k == "breed_harvest" and i == 0:
                return (f"<think> {self.th('no_food', food=FR_FOOD[food], a=frs)}\n<act> harvest wheat n=4 replant=yes "
                        f"expect: have(wheat)>=+4 in 30s")
            j = i - (1 if k == "breed_harvest" else 0)
            if j == 0:
                return (f"<think> {self.th('breed', food=FR_FOOD[food], a=frs)}\n<act> breed {t['mob']} n={t['pairs']} "
                        f"expect: ok in {15 * t['pairs']}s" + self.say_end())
            return None
        if k == "feed_baby":
            food, frs, _ = ANIMALS[t["mob"]]
            if i == 0:
                return (f"<think> le petit grandit plus vite si je le nourris\n<act> feed {t['mob']} {food} expect: ok in 10s"
                        + self.say_end())
            return None
        if k == "milk":
            if i == 0:
                return f"<think> {self.th('milk')}\n<act> milk cow expect: have(milk_bucket)>=1 in 15s" + self.say_end()
            return None
        if k in ("shear", "shear_craft"):
            if k == "shear_craft" and i == 0:
                return f"<think> {self.th('no_shears')}\n<act> craft shears expect: have(shears)>=1 in 10s"
            j = i - (1 if k == "shear_craft" else 0)
            if j == 0:
                return f"<think> {self.th('shear')}\n<act> shear sheep expect: have(tag:wool)>=+1 in 15s" + self.say_end()
            return None
        if k == "lead":
            _, _, fr1 = ANIMALS[t["mob"]]
            if i == 0:
                return f"<think> {self.th('lead', a=fr1)}\n<act> lead {t['mob']} expect: ok in 15s"
            if i == 1:
                return "<act> goto @home dist=2 expect: ok in 1m" + self.say_end()
            return None
        if k == "tame":
            if i == 0:
                return f"<think> {self.th('tame')}\n<act> tame wolf expect: ok in 30s" + self.say_end(
                    pick(self.rng, ["c'est mon chien maintenant", "apprivoise", "il est a moi", ""]))
            return None
        if k == "trade":
            give, gn, get, en, what = TRADES[t["prof"]][t["offer"]]
            if i == 0:
                return (f"<think> {self.th('trade', prof=t['prof'], what=what)}\n<act> trade #villager {t['offer']} "
                        f"expect: have({get})>=+{en} in 20s" + self.say_end())
            return None
        if k in ("enchant", "enchant_low"):
            item, fr = t["item"]
            slot = t["slot"] if k == "enchant" else 1
            if i == 0:
                th = self.th(k, lvl=t["lvl"], slot=slot)
                say = self.say_end(pick(self.rng, SAY["low"]).format(lvl=t["lvl"])) if k == "enchant_low" else self.say_end()
                return f"<think> {th}\n<act> enchant {item} level={slot} expect: ok in 15s" + say
            return None
        if k == "repair":
            item, fr, mat = t["item"]
            if i == 0:
                return f"<think> {self.th('repair')}\n<act> repair {item} with={mat} expect: ok in 15s" + self.say_end()
            return None
        if k == "brew":
            ing, fr = POTIONS[t["potion"]]
            if i == 0:
                return (f"<think> {self.th('brew', ing=FR_ING[ing], fr=fr)}\n<act> brew {t['potion']} n={t['n']} "
                        f"expect: ok in {30 + 20 * t['n']}s" + self.say_end())
            return None
        if k == "stonecut":
            src, out, per, fr = t["cut"]
            if i == 0:
                runs = -(-t["n"] // per)
                return (f"<think> {self.th('stonecut')}\n<act> stonecut {src} {out} n={runs} "
                        f"expect: have({out})>=+{runs * per} in 20s" + self.say_end())
            return None
        if k == "smith":
            item, fr = t["item"]
            if i == 0:
                up = item.replace("diamond", "netherite")
                return (f"<think> {self.th('smith')}\n<act> smith {item} netherite_ingot expect: have({up})>=1 in 15s"
                        + self.say_end())
            return None
        if k == "shoot":
            if i == 0:
                return f"<think> {self.th('shoot')}\n<act> shoot {t['mob']} n={min(3, t['arrows'])} expect: ok in 20s" + self.say_end()
            return None
        if k == "extinguish":
            if i == 0:
                return f"<think> {self.th('extinguish')}\n<act> extinguish expect: ok in 5s"
            return None
        if k == "bucket":
            if i == 0:
                liq = t["liquid"]
                x, y, z = t["at"]
                return (f"<think> {self.th('bucket')}\n<act> use bucket on=({x + 2},{y - 1},{z}) "
                        f"expect: have({liq}_bucket)>=1 in 10s" + self.say_end())
            return None
        if k == "follow":
            if i == 0:
                return (f"<think> {self.th('follow')}\n<say> {pick(self.rng, SAY['follow'])}\n"
                        f"<act> follow #player.{t['who']} dist=3 expect: ok in 2m")
            return None
        return None


def _flat(w, x0, y, z0, x1, z1, top="grass_block"):
    """Clear the air above a small patch and lay a solid floor (natural terrain stays around it)."""
    w.setup(**{"cmd": "fill", "from": [x0, y, z0], "to": [x1, y + 2, z1], "block": "air"})
    w.setup(**{"cmd": "fill", "from": [x0, y - 1, z0], "to": [x1, y - 1, z1], "block": top})


def life_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 77)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    give = lambda it, n=1: setup.append(dict(cmd="give", item=it, n=n))
    post, pre_do, prompt_extra = None, [], []
    kw = {}
    turns = 6

    if k == "till_plant":
        seed, crop, drop, fr = task["crop"]
        give(task["hoe"]); give(seed, task["n"] + rng.randint(0, 6))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 2 + task["n"], z + 1)
            w.setup(cmd="setblock", block="water", pos=[x + 2, y - 1, z + 1])
        kw["fr"] = fr
        check = lambda s, s0, ep: s["inv"].get(seed, 0) <= s0["inv"].get(seed, 0) - task["n"]
    elif k in ("harvest", "harvest_bread", "bonemeal"):
        seed, crop, drop, fr = task["crop"]
        n = task["n"]
        if k == "bonemeal":
            give("bone_meal", rng.randint(3, 10))
        if k == "harvest_bread":
            setup.append(dict(cmd="food", v=rng.randint(6, 14)))
            give("crafting_table")
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            cnt = 1 if k == "bonemeal" else n + rng.randint(0, 2)
            _flat(w, x - 1, y, z - 1, x + 2 + cnt, z + 1)
            w.setup(**{"cmd": "fill", "from": [x + 2, y - 1, z], "to": [x + 1 + cnt, y - 1, z], "block": "farmland"})
            w.setup(cmd="setblock", block="water", pos=[x + 2, y - 1, z + 1])
            for j in range(cnt):
                age = (rng.randint(4, 6) if crop != "beetroots" else 2) if k == "bonemeal" else (7 if crop != "beetroots" else 3)
                w.setup(cmd="setblock", block=crop, pos=[x + 2 + j, y, z], age=age)
        kw["fr"] = fr
        if k == "harvest_bread":
            check = lambda s, s0, ep: s["inv"].get("bread", 0) >= 1
        else:
            check = lambda s, s0, ep: s["inv"].get(drop, 0) >= s0["inv"].get(drop, 0) + 1
    elif k == "cane":
        give("sugar_cane", rng.randint(1, 5))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 3, z + 2, top="sand")
            w.setup(cmd="setblock", block="water", pos=[x + 2, y - 1, z])
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k in ("breed", "breed_harvest", "feed_baby", "lead"):
        food, frs, fr1 = ANIMALS[task["mob"]]
        if k == "breed":
            give(food, 2 * task["pairs"] + rng.randint(0, 8))
        if k == "feed_baby":
            give(food, rng.randint(1, 6))
        if k == "lead":
            give("lead", 1)
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 2, x + 6, z + 2)
            if k == "lead":
                w.setup(cmd="mark", name="home", pos=[x - 8, ground(w, x - 8, z, y), z])
            if k == "breed_harvest":
                w.setup(**{"cmd": "fill", "from": [x - 1, y - 1, z - 2], "to": [x + 3, y - 1, z - 2], "block": "farmland"})
                w.setup(cmd="setblock", block="water", pos=[x - 1, y - 1, z - 1])
                for j in range(5):
                    w.setup(cmd="setblock", block="wheat", pos=[x - 1 + j, y, z - 2], age=7)
            n = 1 if k in ("feed_baby", "lead") else 2 * task["pairs"] + rng.randint(0, 2)
            for j in range(n):
                w.setup(cmd="spawn", mob=task["mob"], pos=[x + 3 + j % 3, y, z - 1 + j // 3], baby=(k == "feed_baby"))
        kw["fr"] = frs if k != "lead" else fr1
        check = lambda s, s0, ep: ep.m["act_ok"] >= (2 if k in ("breed_harvest", "lead") else 1)
    elif k == "milk":
        give("bucket")
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 3 + 1, z + 1)
            w.setup(cmd="spawn", mob="cow", pos=[x + 3, y, z])
        check = lambda s, s0, ep: s["inv"].get("milk_bucket", 0) >= 1
    elif k in ("shear", "shear_craft"):
        give("shears") if k == "shear" else give("iron_ingot", rng.randint(2, 5))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 3 + 1, z + 1)
            w.setup(cmd="spawn", mob="sheep", pos=[x + 3, y, z])
        check = lambda s, s0, ep: s["inv"].get("white_wool", 0) >= 1
    elif k == "tame":
        give("bone", task["bones"])
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 4 + 1, z + 1)
            w.setup(cmd="spawn", mob="wolf", pos=[x + 4, y, z])
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "trade":
        give_it, gn, get, en, _ = TRADES[task["prof"]][task["offer"]]
        give(give_it, gn + rng.randint(0, gn))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 3 + 1, z + 1)
            w.setup(cmd="spawn", mob="villager", pos=[x + 3, y, z], profession=task["prof"])
        kw["prof"] = {"farmer": "fermier", "fletcher": "fabricant de fleches", "librarian": "bibliothecaire"}[task["prof"]]
        check = lambda s, s0, ep: s["inv"].get(get, 0) >= s0["inv"].get(get, 0) + en
    elif k in ("enchant", "enchant_low"):
        item, fr = task["item"]
        give(item); give("lapis_lazuli", rng.randint(3, 12))
        setup.append(dict(cmd="xp", level=task["lvl"]))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 3, y, z - 1, x + 1, z + 1)
            w.setup(cmd="setblock", block="enchanting_table", pos=[x - 2, y, z])
        kw["fr"] = fr
        check = lambda s, s0, ep: any(it.get("enchantments") for it in s.get("item_traits", []))
    elif k == "repair":
        item, fr, mat = task["item"]
        give(item); give(mat, rng.randint(1, 3)); give("cooked_beef", 4)
        setup.append(dict(cmd="xp", level=rng.randint(3, 15)))
        pre_do = ["<act> mine stone n=6 expect: have(cobblestone)>=+6 in 1m"] if "pickaxe" in item else \
            ["<act> mine tag:logs n=3 expect: have(tag:logs)>=+3 in 1m"]
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 3, y, z - 1, x + 1, z + 1)
            w.setup(cmd="setblock", block="anvil", pos=[x - 2, y, z])
        kw["fr"] = fr
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1 and s["inv"].get(mat, 0) < s0["inv"].get(mat, 99)
    elif k == "brew":
        ing, fr = POTIONS[task["potion"]]
        give("potion", task["n"] + rng.randint(0, 2)); give("nether_wart", rng.randint(1, 3))
        give(ing, rng.randint(1, 3)); give("blaze_powder", rng.randint(1, 4))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 3, y, z - 1, x + 1, z + 1)
            w.setup(cmd="setblock", block="brewing_stand", pos=[x - 2, y, z])
        kw.update(fr=fr, n=task["n"])
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "stonecut":
        src, out, per, fr = task["cut"]
        runs = -(-task["n"] // per)
        give(src, runs + rng.randint(0, 10))
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 3, y, z - 1, x + 1, z + 1)
            w.setup(cmd="setblock", block="stonecutter", pos=[x - 2, y, z])
        kw.update(fr=fr, n=task["n"])
        check = lambda s, s0, ep: s["inv"].get(out, 0) >= runs * per
    elif k == "smith":
        item, fr = task["item"]
        give(item); give("netherite_ingot"); give("netherite_upgrade_smithing_template")
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 3, y, z - 1, x + 1, z + 1)
            w.setup(cmd="setblock", block="smithing_table", pos=[x - 2, y, z])
        kw["fr"] = fr
        up = item.replace("diamond", "netherite")
        check = lambda s, s0, ep: s["inv"].get(up, 0) >= 1
    elif k == "shoot":
        give("bow"); give("arrow", task["arrows"])
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 9 + 1, z + 1)
            w.setup(cmd="spawn", mob=task["mob"], pos=[x + 9, y, z])
        kw["fr"] = {"chicken": "poulet", "pig": "cochon", "cow": "vache", "sheep": "mouton"}[task["mob"]]
        check = lambda s, s0, ep: s["stats"].get("kills", 0) >= 1
    elif k == "extinguish":
        give("water_bucket"); setup.append(dict(cmd="fire", seconds=8))
        check = lambda s, s0, ep: s.get("fire", 0) == 0 and ep.m["act_ok"] >= 1
    elif k == "bucket":
        give("bucket")
        liq = task["liquid"]
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            w.setup(cmd="setblock", block=liq, pos=[x + 2, y - 1, z])
        check = lambda s, s0, ep: s["inv"].get(f"{liq}_bucket", 0) >= 1
    else:  # follow
        def post(w):
            x, y, z = w.state()["pos"]
            task["at"] = (x, y, z)
            _flat(w, x - 1, y, z - 1, x + 4 + 1, z + 1)
            w.setup(cmd="spawn", mob="player", pos=[x + 4, y, z], name=task["who"])
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
        turns = 2

    if k == "bucket":
        o = pick(rng, O["bucket"][:2]) if task["liquid"] == "water" else O["bucket"][2]
    elif k == "extinguish":
        o = None
    else:
        o = _fr_order(rng, k, **kw)
    if task["auto"] or o is None:
        prompt = []
    else:
        prompt = [f"<chat {task['who']}> {o}"]
    return dict(name=f"life_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, pre_do=pre_do,
                prompt=prompt + prompt_extra, check=check, max_turns=turns, max_sim_s=900, max_wall_s=60,
                check_at_start=False)


def life_brain(w, task, rng):
    return LifeBrain(w, task, rng)


LIFE_FAMILIES = {"life": (3, life_sample, life_scenario, life_brain)}
