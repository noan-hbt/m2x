"""Data engine v2: autonomous nights played by a scripted "director" expert (HANDOFF phase 2, step 1: autonomy).

Nobody gives orders. The director picks its own goals and writes them in the stream (`<meta> project` /
`milestone ... done_when=` / `blueprint`), then chains the existing experts as jobs: gather (exact planner
`expert.Expert`), build (procedural blueprints + materials), store (one chest per category, places `@coffre_*`),
make and place chests, sleep or mine underground at night, hunt for food, under the `families.Guard` reflex
layer (fight / flee / eat). Choice moments are written as short `<think>` lines ("base trop petite -> agrandir",
"coffres pauvres -> miner", "nuit -> dormir ou miner"). Stagnation is detected (no progress for a while, job
over budget, repeated failures): the job is dropped with a `<think>`, sometimes a whole `project drop`, and the
director switches plan. Long episodes are compacted like the bench (`<world>` rebuilt from the projects, places,
plans) and cut into training windows at each compaction; every turn gets a progress / stagnation label.

    sim/.venv/bin/python datagen/director.py --n 4 --start 40000 --hours 8 --bench-like --jobs 4   # measure
    sim/.venv/bin/python datagen/director.py --n 200 --start 40000 --hours 4 --jobs 24 --out data/gen/nights_v1.jsonl

Data producer only (design §5.3): privileged (reads the simulator), never ships with M2X.
"""
import argparse
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "dsl"))
sys.path.insert(0, HERE)
import parse  # noqa: E402
from brains import Brain, Turn  # noqa: E402
from episode import Episode, TICKS  # noqa: E402
from expert import Expert, canon_inv  # noqa: E402
from families import (FOODS, Guard, blueprint, bp_text, entities, food_in, ground, last_line, materials, peek,  # noqa: E402
                      pick, protected, sees_sky)

BENCH_SEEDS = range(900000, 1000000)
WINDOW_S = 600

# ---------------------------------------------------------------- night settings (bench-like = bench/night.py)
BENCH_KIT = {"stone_pickaxe": 1, "stone_axe": 1, "stone_sword": 1, "stone_shovel": 1, "bread": 16, "torch": 16,
             "oak_log": 16, "cobblestone": 32, "white_bed": 1, "chest": 2, "crafting_table": 1}
BENCH_HEADER = ["<world>",
                "nuit seul : personne en ligne jusqu au matin.",
                "base @home : coffre $c0 a cote. projet base : agrandir la base et remplir la salle des coffres (beaucoup d objets, varies, ranges).",
                "</world>"]
BENCH_PROJECT = '<meta> project new base goal="agrandir la base et remplir la salle des coffres"'
KITS = [BENCH_KIT,
        {"stone_pickaxe": 1, "stone_sword": 1, "bread": 10, "white_bed": 1, "chest": 1, "oak_log": 8},
        {"wooden_pickaxe": 1, "bread": 8, "red_bed": 1},
        {"iron_pickaxe": 1, "iron_sword": 1, "cooked_beef": 12, "torch": 24, "blue_bed": 1, "chest": 3, "cobblestone": 64},
        {"bread": 6},
        {"stone_pickaxe": 1, "stone_axe": 1, "bread": 12, "white_bed": 1, "crafting_table": 1, "furnace": 1, "coal": 8}]
INTROS = ["nuit seul : personne en ligne jusqu au matin.", "personne de connecte cette nuit, tu joues seul.",
          "serveur vide jusqu a demain matin.", "seul sur le serveur pour la nuit."]
GOALS = [("base", "agrandir la base et remplir la salle des coffres"), ("base", "une vraie base avec une salle des coffres pleine"),
         ("base", "construire la base et stocker un max de ressources"), ("maison", "se poser, construire et remplir les coffres")]

# ---------------------------------------------------------------- storage categories (one chest per category, placed by the director)
CATS = {
    "pierre": {"cobblestone", "stone", "andesite", "diorite", "granite", "tuff", "cobbled_deepslate", "deepslate", "gravel",
               "dirt", "sand", "flint", "calcite", "smooth_stone", "stone_bricks", "sandstone", "clay_ball"},
    "bois": {"stick", "crafting_table", "ladder"},
    "minerais": {"coal", "charcoal", "raw_iron", "raw_copper", "raw_gold", "iron_ingot", "copper_ingot", "gold_ingot", "diamond",
                 "redstone", "lapis_lazuli", "emerald", "iron_nugget", "gold_nugget", "amethyst_shard", "quartz"},
    "mobs": {"rotten_flesh", "bone", "string", "arrow", "gunpowder", "spider_eye", "leather", "feather", "wool", "white_wool",
             "ender_pearl", "bone_meal"},
}
CAT_FR = {"pierre": "la pierre", "bois": "le bois", "minerais": "les minerais", "mobs": "les loots de mobs", "divers": "le reste"}
KEEP = ["chest", "crafting_table", "furnace"]          # + the bed: tools, weapons, food and torches are kept by `store` itself


def cat_of(item):
    if item.endswith(("_log", "_planks", "_sapling", "_wood")):
        return "bois"
    for c, s in CATS.items():
        if item in s:
            return c
    return "divers"


def dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def dur(sec):
    sec = max(10, int(sec))
    return f"{math.ceil(sec / 60)}m" if sec > 90 else f"{sec}s"


def chest_rows(w):
    """Known chests on a fresh sheet: ref, place label, items, used slots."""
    out = []
    for l in peek(w).split("\n"):
        m = re.match(r"\$c(\d+) (?:@(\S+) )?(\d+)m \"(.*)\" (\d+)/(\d+)", l)
        if m:
            out.append(dict(ref=f"$c{m[1]}", place=m[2], dist=int(m[3]), used=int(m[5])))
    return out


STACK16 = ("ender_pearl", "egg", "snowball", "sign", "bucket")


def slots(inv):
    """Inventory slots in use (stacks of 64, tools 1)."""
    n = 0
    for k, v in inv.items():
        unstack = k.endswith(("_pickaxe", "_axe", "_shovel", "_sword", "_hoe", "_bed", "_helmet", "_chestplate", "_leggings", "_boots")) or k == "shield"
        n += v if unstack else math.ceil(v / (16 if k.endswith(STACK16) else 64))
    return n


def progress(s, seen):
    """Same as bench/night.py: blocks placed and standing + items stored + item kinds ever held."""
    seen.update(k for k, v in s["inv"].items() if v > 0)
    return s["placed"] + sum(s["stored"].values()) + len(seen)


# ---------------------------------------------------------------- text banks (templates; teachers will vary them later)
TH = {
    "start_build": ["je commence {x}", "go {x}", "allez on fait {x}", "je me lance dans {x}"],
    "abri": ["dabord un abri pour la nuit", "faut un toit avant tout", "je commence par une cabane", "premier truc : un abri"],
    "expand": ["la base est trop petite, je vais lagrandir", "la base fait pitie, je rajoute un truc", "on agrandit la base",
               "faut que la base ait de la gueule, je construis"],
    "poor": ["les coffres sont presque vides, je vais miner", "coffres trop pauvres, faut du stock", "pas grand chose en stock, je vais chercher des ressources"],
    "chests": ["faut plus de coffres pour ranger", "je rajoute des coffres", "la salle des coffres est trop petite", "plus de place dans les coffres, jen fais dautres"],
    "store": ["inventaire plein, je rentre ranger", "je rentre vider mon inventaire", "je range tout ca", "je vais ranger au coffre"],
    "store_after": ["je ramene ca au coffre", "hop, je range ce que jai recup", "je vais poser tout ca dans les coffres"],
    "night_sleep": ["il fait nuit, je dors", "nuit, je vais me coucher", "il fait noir, dodo", "la nuit tombe, je dors pour skip"],
    "night_mine": ["nuit, plutot que dormir je descends miner", "il fait nuit, je vais miner sous terre en attendant",
                   "la nuit je mine, en bas cest pareil"],
    "night_nobed": ["pas de lit, je passe la nuit sous terre a miner", "jai pas de lit, je mine en attendant le jour"],
    "food": ["plus grand chose a manger, je vais chasser", "faut de la bouffe, je chasse", "presque plus de bouffe, je vais taper des animaux"],
    "tool": ["il me faut {x}", "je me fais {x} avant", "faut {x} pour avancer", "dabord {x}"],
    "stuck": ["ca avance pas depuis un moment, je passe a autre chose", "{x} ca bloque, je laisse tomber pour linstant",
              "je tourne en rond avec {x}, autre plan", "bon {x} ca marche pas, je change"],
    "drop": ["trop galere, jabandonne {x}", "laisse tomber {x}", "{x} cest mort, on oublie"],
    "milestone": ["{x} cest fait", "ok {x} fini", "{x} : check", "bon {x} cest bon"],
    "done_proj": ["{x} est fini, je reviens a la base", "{x} termine", "fini {x}, au suivant"],
    "keep": ["je garde lit, coffres et tables sur moi", "lit et coffres je les garde"],
    "mine": ["je descends chercher du minerai", "go mine", "je vais miner un peu", "je descends a la mine"],
}
FR_ITEM = {"cobblestone": "de la cobble", "oak_log": "du bois", "coal": "du charbon", "raw_iron": "du fer", "iron_ingot": "du fer",
           "iron_pickaxe": "une pioche en fer", "stone_pickaxe": "une pioche en pierre", "wooden_pickaxe": "une pioche en bois",
           "stone_sword": "une epee en pierre", "iron_sword": "une epee en fer", "chest": "des coffres", "sand": "du sable",
           "raw_copper": "du cuivre", "glass": "du verre", "torch": "des torches", "furnace": "un four", "LOG": "du bois",
           "iron_chestplate": "un plastron en fer", "LOG_": "", "shield": "un bouclier", "bucket": "un seau"}
DIRS = ["north", "south", "east", "west"]
ANIMALS = ("cow", "pig", "chicken", "sheep")
RAW_MEAT = {"beef": "cooked_beef", "porkchop": "cooked_porkchop", "chicken": "cooked_chicken", "mutton": "cooked_mutton"}


def fr(item):
    if item in FR_ITEM:
        return FR_ITEM[item]
    if item.endswith("_log"):
        return "du bois"
    if item.endswith("_planks"):
        return "des planches"
    return item.replace("_", " ")


# ================================================================ jobs
# a mined block that is not found makes what it gives scarce too (no sand around -> no glass)
SCARCE_GIVES = {"sand": ["sand", "glass"], "copper_ore": ["raw_copper"], "iron_ore": ["raw_iron", "iron_ingot"],
                "coal_ore": ["coal", "torch"], "stone": ["cobblestone"], "redstone_ore": ["redstone"]}


def unglass(prims):
    """Same plan, windows made of the wall block (no sand around)."""
    if not any("g=glass" in p for p in prims):
        return prims
    m = re.search(r"\b[wc]=(\w+)", prims[0])
    return [p.replace("g=glass", f"g={m[1] if m else 'cobblestone'}") for p in prims]


class Job:
    """One sub-goal of the director. step(s, stream, ctx) -> turn text (no <eot>) or None when finished
    (self.ok tells success / failure). Budgets: max_turns and max game seconds without progress."""
    kind = "job"
    night = False                 # allowed to keep running at night
    max_turns = 40
    max_idle_s = 900

    def __init__(self, d, label):
        self.d, self.w, self.rng, self.label = d, d.w, d.rng, label
        self.ok = None
        self.turns = 0
        self.fails = 0
        self.sub = None

    def forget(self):
        if self.sub is not None:
            self.sub.last = None

    def finish(self, ok):
        self.ok = ok
        return None

    def res(self, stream):
        return last_line(stream, "<res>")

    def failed(self, stream):
        r = self.res(stream)
        return bool(r) and not r.startswith(("<res> ok", "<res> q"))

    def expert(self, item, total, stream, label=None):
        """Delegate to the exact planner. Returns its turn text, '' when the goal is reached, None if it gave up."""
        if self.sub is None or self.sub.item != item or self.sub.n != total:
            self.sub = Expert(self.w, item, total, rng=self.rng, label=label or fr(item))
        out = self.sub.turn(stream, None).text.replace("\n<eot>", "").strip()
        if out.startswith("<say>"):
            self.sub = None
            return ""
        if out in ("", "<eot>"):
            self.sub = None
            return None
        return out


class Get(Job):
    """Have `total` of item (exact planner)."""
    kind = "get"

    def __init__(self, d, item, total, label=None, why=None):
        super().__init__(d, label or fr(item))
        self.item, self.total, self.why = item, total, why

    def step(self, s, stream, ctx):
        out = self.expert(self.item, self.total, stream, self.label)
        if out == "":
            return self.finish(True)
        if out is None:
            return self.finish(False)
        return out


class Gear(Job):
    """Make a piece of armor (exact planner) and wear it."""
    kind = "gear"

    def __init__(self, d, item):
        super().__init__(d, fr(item))
        self.item = item

    def step(self, s, stream, ctx):
        if self.item in (s.get("armor") or []):
            return self.finish(True)
        if s["inv"].get(self.item):
            if self.turns > 30:
                return self.finish(False)
            self.turns += 5
            return f"<think> {pick(self.rng, ['je le mets', 'hop je lenfile', 'je m equipe'])}\n<act> equip {self.item} expect: armor>=+1 in 10s"
        out = self.expert(self.item, 1, stream, self.label)
        if out is None:
            return self.finish(False)
        return out or self.step(self.w.state(), stream, ctx)


class Collect(Job):
    """Build materials: exact items (wood species matter for planks and logs), absolute targets."""
    kind = "collect"

    def __init__(self, d, targets, label):
        super().__init__(d, label)
        self.targets = targets
        self.ladder = 0
        self.explores = 0
        self.took = set()

    def step(self, s, stream, ctx):
        inv = s["inv"]
        miss = {k: t - inv.get(k, 0) for k, t in self.targets.items() if inv.get(k, 0) < t}
        if not miss:
            return self.finish(True)
        item = sorted(miss, key=lambda k: (k.endswith(("_planks", "_log")), k))[0]   # wood last: crafting stations eat planks
        if self.d.is_scarce(item, s["t"]) and not s["stored"].get(item):
            return self.finish(False)
        n = miss[item]
        stored = {k: v for k, v in s["stored"].items() if k in miss and k not in self.took}
        if stored:                        # already in the chests: take it back first
            it = sorted(stored)[0]
            self.took.add(it)
            k = min(miss[it], stored[it])
            th = pick(self.rng, [f"jai du {it.replace('_', ' ')} au coffre, je le prends", "y en a dans les coffres, je reprends ca", "je recup ce quil faut dans les coffres"])
            return f"<think> {th}\n<act> take {it} n={k} expect: have({it})>=+{k} in {dur(dist(s['pos'], self.d.home) / 3 + 20)}"
        if item.endswith("_planks") or item.endswith("_log"):
            sp = item.rsplit("_", 1)[0]
            logs = inv.get(f"{sp}_log", 0)
            if item.endswith("_planks") and logs * 4 >= n:
                k = math.ceil(n / 4) * 4
                return f"<think> il me manque des planches, je craft\n<act> craft {item} n={k} expect: have({item})>=+{n} in 20s"
            need_logs = math.ceil(n / 4) - logs if item.endswith("_planks") else n
            act = last_line(stream, "<act>")
            if self.failed(stream) and "chop" in act:
                self.explores += 1
                if self.explores > 3:
                    return self.finish(False)
                d = DIRS[(self.ladder + self.rng.randrange(4)) % 4]
                self.ladder += 1
                if not sees_sky(self.w) and "ascend" not in act and s["pos"][1] < self.d.home[1] - 4:
                    return "<think> je remonte chercher des arbres\n<act> ascend expect: sky in 3m"
                th = pick(self.rng, [f"plus de {sp} par ici, je bouge", "plus darbres de ce bois ici, je cherche plus loin", f"faut du {sp}, je vais voir ailleurs"])
                return f"<think> {th}\n<act> explore dir={d} radius=48 expect: ok in 2m"
            trees = max(1, min(4, math.ceil(need_logs / 5) + 1))
            return (f"<think> {pick(self.rng, ['pas assez de bois, je coupe', 'faut du bois', 'je coupe des arbres'])}\n"
                    f"<act> chop n={trees} species={sp}_log expect: have({sp}_log)>=+{trees * 3} in {trees + 1}m")
        out = self.expert(item, inv.get(item, 0) + n if self.sub is None else self.sub.n, stream)
        if out == "":
            s2 = self.d.w.state()
            if s2["inv"].get(item, 0) < self.targets[item]:
                return self.finish(False)
            return self.step(s2, stream, ctx)
        if out is None:
            return self.finish(False)
        return out


class Build(Job):
    """Blueprint (written once), materials query, gather what is missing, build at the planned spot, finish."""
    kind = "build"
    max_turns = 60
    max_idle_s = 1500

    def __init__(self, d, b, label):
        super().__init__(d, label)
        self.b = b               # dict(name, size, prims, origin, facing, label)
        self.phase = "plan"
        self.rebuilds = 0
        self.collect = None

    def step(self, s, stream, ctx):
        b = self.b
        if self.phase == "plan":
            self.phase = "gather"
            q = f"\n<q> materials {b['name']}" if self.rng.random() < 0.6 else ""
            if b["name"] in self.d.known_bp:
                return f"<think> {pick(self.rng, ['je reprends la construction', 'je finis ce que javais commence'])}{q}" if q else self.step(s, stream, ctx)
            self.d.known_bp.add(b["name"])
            return f"<think> {pick(self.rng, ['je fais un plan', 'je dessine le plan', 'plan rapide'])}\n<meta> {bp_text(b['name'], b['size'], b['prims'])}{q}"
        if self.phase == "gather":
            need = materials(self.w, b["name"], b["size"], b["prims"])
            inv = s["inv"]
            targets = dict(need)
            if self.rebuilds:          # what the last build reported missing
                m = dict((it, int(n)) for n, it in re.findall(r"missing (\d+) (\w+)", self.res(stream)))
                targets = {k: v + 1 for k, v in m.items()} or targets
            if any(inv.get(k, 0) < v for k, v in targets.items()):
                if self.collect is None:
                    self.collect = Collect(self.d, targets, self.label)
                out = self.collect.step(s, stream, ctx)
                if out is not None:
                    return out
                ok = self.collect.ok
                self.collect = None
                if not ok:
                    if self.d.is_scarce("glass") and unglass(b["prims"]) != b["prims"] and not getattr(self, "replanned", False):
                        self.replanned = True          # no sand around: same plan, windows in the wall block
                        b["prims"] = unglass(b["prims"])
                        th = pick(self.rng, ["pas de sable par ici, tant pis pour les vitres", "pas de verre, je fais sans fenetres", "trouve pas de sable, je change le plan"])
                        return f"<think> {th}\n<meta> {bp_text(b['name'], b['size'], b['prims'])}"
                    return self.finish(False)
            self.phase = "build"
        if self.phase == "build":
            if self.done():
                return self.finish(True)
            o = b["origin"]
            if not sees_sky(self.w) and s["pos"][1] < o[1] - 4:
                return f"<think> {pick(self.rng, ['je remonte pour construire', 'dabord je remonte'])}\n<act> ascend expect: sky in 3m"
            if dist(s["pos"], o) > 24:
                self.goto_tries = getattr(self, "goto_tries", 0) + 1
                if self.goto_tries > 3:
                    return self.finish(False)
                return f"<think> je rentre a la base pour construire\n<act> goto @home expect: dist(@home)<6 in {dur(dist(s['pos'], self.d.home) / 3 + 20)}"
            self.phase = "check"
            n = sum(materials(self.w, b["name"], b["size"], b["prims"]).values())
            th = pick(self.rng, ["jai tout, je construis", "go construction", "cest parti", "je pose tout"]) if not self.rebuilds else "je finis la construction"
            return (f"<think> {th}\n<act> build {b['name']} at=({b['origin'][0]},{b['origin'][1]},{b['origin'][2]}) facing={b['facing']} "
                    f"expect: built({b['name']})>=100 in {dur(n * 0.7 + 30)}")
        # check
        if self.done():
            return self.finish(True)
        if re.match(r"<res> ok 0s\b", self.res(stream)):
            return self.finish(False)
        self.rebuilds += 1
        if self.rebuilds > 2:
            return self.finish(False)
        self.phase = "gather"
        return self.step(s, stream, ctx)

    def done(self):
        out = self.w.clone().do(f"<act> wait 1s expect: built({self.b['name']})>=100 in 1s")
        return not any("surprise" in l for l in out)


class Store(Job):
    """Back home, one store per category chest, the rest in @home. Marks chests as full for the director."""
    kind = "store"
    night = True
    max_turns = 8

    def __init__(self, d, label="ranger"):
        super().__init__(d, label)
        self.sent = 0

    def step(self, s, stream, ctx):
        if self.sent:
            r = self.res(stream)
            if r.startswith("<res> ok") or "-" in r.split("|", 1)[-1]:
                return self.finish(True)
            if self.sent >= 2:
                return self.finish(False)
            if "chest full" in r:          # the chest it aimed at is full: more chests needed
                for name in re.findall(r"chest=@(\w+)", last_line(stream, "<act>")):
                    self.d.full.add(name)
                self.d.need_chests = max(self.d.need_chests, 1)
                return self.finish(False)
            if "no_path" in r or "no chest" in r:
                self.sent += 1
                return f"<think> {pick(self.rng, ['jarrive pas au coffre, je mets tout dans celui de la base', 'coffre inaccessible, je range au plus simple'])}\n<act> store chest=@home expect: ok in 20s"
        home = self.d.home
        if dist(s["pos"], home) > 8:
            if not sees_sky(self.w) and s["pos"][1] < home[1] - 6:
                return f"<think> {pick(self.rng, ['je remonte dabord', 'je remonte a la surface'])}\n<act> ascend expect: sky in 3m"
            if self.turns > 3:
                return self.finish(False)
            return f"<think> {pick(self.rng, ['je rentre a la base', 'retour base', 'je rentre'])}\n<act> goto @home expect: dist(@home)<6 in {dur(dist(s['pos'], home) / 3 + 20)}"
        inv = s["inv"]
        keep = set(KEEP) | {k for k in inv if k.endswith("_bed")}
        items = [k for k in inv if not protected(k) and k not in keep and k != s.get("held")]
        if not items:
            return self.finish(True)
        rows = {r["place"]: r for r in chest_rows(self.w) if r["place"]}
        by = {}
        for it in items:
            by.setdefault(cat_of(it), []).append(it)
        parts = []
        for cat, its in sorted(by.items()):
            place = self.d.cat_chest(cat, rows)
            if cat == "divers" or not place:
                continue
            fl = its[0] if len(its) == 1 else "[" + ", ".join(sorted(its)) + "]"
            parts.append(f"store chest=@{place} filter={fl}")
            for it in its:
                items.remove(it)
        if items:
            place = self.d.cat_chest("divers", rows)
            if place:
                parts.append(f"store chest=@{place} keep=[{', '.join(sorted(keep & set(inv)))}]" if keep & set(inv) else f"store chest=@{place}")
            else:
                self.d.need_chests = max(self.d.need_chests, 1)
        if not parts:
            return self.finish(False)
        self.sent += 1
        body = parts[0] if len(parts) == 1 else "seq[" + "; ".join(parts) + "]"
        return f"<act> {body} expect: ok in {dur(10 + 5 * len(parts))}"


class Chests(Job):
    """Craft k chests if needed, mark their places (@coffre_CAT), place them in the chest row."""
    kind = "chests"
    max_turns = 40

    def __init__(self, d, cats, label="des coffres"):
        super().__init__(d, label)
        self.cats = cats
        self.placed = False

    def step(self, s, stream, ctx):
        k = len(self.cats)
        if self.placed:
            return self.finish(s["chests"] >= self.c0 + k)
        if s["inv"].get("chest", 0) < k:
            out = self.expert("chest", k, stream, "des coffres")
            if out is None:
                return self.finish(False)
            if out:
                return out
            s = self.w.state()
        if dist(s["pos"], self.d.home) > 10:
            return f"<think> je rentre poser les coffres\n<act> goto @home expect: dist(@home)<6 in {dur(dist(s['pos'], self.d.home) / 3 + 20)}"
        marks, places = [], []
        for cat in self.cats:
            p = self.d.layout.chest_spot()
            if p is None:
                break
            name = self.d.new_chest_name(cat)
            self.d.chest_cats[name] = cat
            marks.append(f"<meta> mark {name} at=({p[0]},{p[1]},{p[2]})")
            places.append(f"place chest at=({p[0]},{p[1]},{p[2]})")
        if not places:
            return self.finish(False)
        self.placed = True
        self.c0 = s["chests"]
        self.cats = self.cats[: len(places)]
        body = places[0] if len(places) == 1 else "seq[" + "; ".join(places) + "]"
        th = pick(self.rng, ["je pose les coffres a cote des autres", "je range les coffres en ligne", "un coffre par type de truc"])
        return f"<think> {th}\n" + "\n".join(marks) + f"\n<act> {body} expect: chests>=+{len(places)} in {dur(10 * len(places) + 10)}"


class Sleep(Job):
    kind = "sleep"
    night = True
    max_turns = 8

    def step(self, s, stream, ctx):
        if not s["night"]:
            return self.finish(True)
        if self.turns >= 4:
            return self.finish(False)
        bed = next((k for k in s["inv"] if k.endswith("_bed")), None)
        far = dist(s["pos"], self.d.home) > 20
        if self.d.bed_pos is not None and not self.w.sim.block(*self.d.bed_pos).endswith("_bed"):
            self.d.bed_pos = None          # the bed was never placed (interrupted) or is gone
        if self.d.bed_pos is None and bed:
            p = self.d.layout.bed_spot()
            if p is not None:
                self.d.bed_pos = p
                pre = "goto @home; " if far else ""
                return f"<act> seq[{pre}place {bed} at=({p[0]},{p[1]},{p[2]}); sleep] expect: day in {dur(40 + (dist(s['pos'], self.d.home) / 3 if far else 0))}"
        if self.d.bed_pos is None:
            return self.finish(False)
        if far:
            return f"<act> seq[goto @home; sleep] expect: day in {dur(dist(s['pos'], self.d.home) / 3 + 30)}"
        if self.failed(stream) and "no bed" in self.res(stream):
            self.d.bed_pos = None
            return self.finish(False)
        return "<act> sleep expect: day in 30s"


class Shelter(Job):
    """Wait for the day at home (inside the first building when there is one)."""
    kind = "shelter"
    night = True
    max_turns = 12
    max_idle_s = 900

    def step(self, s, stream, ctx):
        if not s["night"]:
            return self.finish(True)
        if self.turns >= 2 and "interrupted" in self.res(stream) and "wait" in last_line(stream, "<act>"):
            d = pick(self.rng, DIRS)
            return f"<think> je me fais taper ici, je me decale\n<act> explore dir={d} radius=16 expect: ok in 1m"
        if dist(s["pos"], self.d.home) > 6 and self.turns < 3 and not self.d.home_blocked:
            if self.failed(stream) and "goto @home" in last_line(stream, "<act>"):
                self.d.home_blocked = True     # cannot get home tonight: wait where it is
                return "<think> jarrive pas a rentrer, jattends ici\n<act> wait 6m until(day) expect: hp>=~-4 in 6m"
            return f"<act> goto @home expect: dist(@home)<4 in {dur(dist(s['pos'], self.d.home) / 3 + 20)}"
        return "<act> wait 6m until(day) expect: hp>=~-4 in 6m"


class Mine(Job):
    """Down to an ore level, branch mining for a while, back up and home."""
    kind = "mine"
    night = True
    max_turns = 30
    max_idle_s = 1200

    def __init__(self, d, ty, rounds, label="miner", until_day=False):
        super().__init__(d, label)
        self.ty, self.rounds, self.until_day = ty, rounds, until_day
        self.phase = "down"
        self.done_rounds = 0
        self.side = 0

    def step(self, s, stream, ctx):
        y = s["pos"][1]
        r = self.res(stream)
        bad = self.failed(stream)
        if self.phase == "down":
            if y <= self.ty + 6:
                self.phase = "mine"
            else:
                if bad and "descend" in last_line(stream, "<act>") and y <= self.d.home[1] - 10:
                    self.phase = "mine"            # cave below: mine at this depth instead
                    self.ty = y
                    return self.step(s, stream, ctx)
                if bad and "descend" in last_line(stream, "<act>"):
                    self.side += 1
                    if self.side > 4:
                        self.phase = "up"
                        return self.step(s, stream, ctx)
                    d = DIRS[(self.side + self.rng.randrange(4)) % 4]
                    if "strip_mine" in last_line(stream, "<act>") or "cave below" in self.res(stream) and self.side > 1:
                        return f"<think> {pick(self.rng, ['grotte en dessous, je vais creuser plus loin', 'ca tombe dans une grotte, je bouge'])}\n<act> explore dir={d} radius=24 expect: ok in 1m"
                    return f"<think> ca bloque en dessous, je me decale\n<act> strip_mine {d} len=8 expect: ok in 1m"
                return f"<think> {pick(self.rng, TH['mine'])}\n<act> descend to_y={self.ty} expect: y<={self.ty + 4} in {dur((y - self.ty) * 0.6 + 40)}"
        if self.phase == "mine":
            stop = self.done_rounds >= self.rounds or slots(s["inv"]) > 30
            if self.until_day:
                stop = (not s["night"] and self.done_rounds >= 1) or self.done_rounds >= self.rounds
            if stop:
                self.phase = "up"
            else:
                self.done_rounds += 1
                if bad and ("branch_mine" in last_line(stream, "<act>") or "strip_mine" in last_line(stream, "<act>")):
                    self.side += 1
                    if self.side > 4 or "tool_too_weak" in r:
                        self.phase = "up"
                        return self.step(s, stream, ctx)
                    d = DIRS[self.side % 4]
                    return f"<think> {pick(self.rng, ['ca passe pas, je creuse ailleurs', 'bloque, autre direction'])}\n<act> strip_mine {d} len=10 expect: ok in 1m"
                return (f"<think> {pick(self.rng, ['je fais une branch mine', 'je creuse des galeries', 'tunnels pour trouver du minerai'])}\n"
                        f"<act> branch_mine len=24 y={y} expect: ok in 4m")
        if self.phase == "up":
            if not sees_sky(self.w):
                if bad and "tool_too_weak" in r:
                    self.phase = "home"
                    return self.step(s, stream, ctx)
                if bad and "ascend" in last_line(stream, "<act>"):
                    self.side += 1
                    if self.side > 6:
                        self.phase = "home"
                        return self.step(s, stream, ctx)
                    d = DIRS[self.side % 4]
                    return f"<think> ca bloque, je mecarte un peu\n<act> strip_mine {d} len=6 expect: ok in 40s"
                return f"<think> {pick(self.rng, ['je remonte', 'bon je remonte', 'retour en surface'])}\n<act> ascend expect: sky in 4m"
            self.phase = "home"
        if self.phase == "home":
            if dist(s["pos"], self.d.home) < 8:
                return self.finish(self.done_rounds > 0)
            if self.turns > self.max_turns - 2 or (bad and "goto" in last_line(stream, "<act>") and self.fails > 1):
                return self.finish(False)
            if bad:
                self.fails += 1
            return f"<think> je rentre a la base\n<act> goto @home expect: dist(@home)<6 in {dur(dist(s['pos'], self.d.home) / 3 + 20)}"
        return self.finish(True)


class Food(Job):
    kind = "food"
    max_turns = 14

    def __init__(self, d, label="bouffe"):
        super().__init__(d, label)
        self.kills = 0
        self.walks = 0

    def step(self, s, stream, ctx):
        inv = s["inv"]
        if self.d.food_units(inv) >= 8 or self.kills >= 4:
            raw = [k for k in RAW_MEAT if inv.get(k)]
            if raw and inv.get("coal") and (inv.get("furnace") or self.d.furnace) and not self.cooked:
                self.cooked = True
                place = "place furnace; " if inv.get("furnace") and not self.d.furnace else ""
                if place:
                    self.d.furnace = True
                return f"<think> je cuis la viande\n<act> seq[{place}smelt {raw[0]} n={inv[raw[0]]}] expect: have({RAW_MEAT[raw[0]]})>=+1 in {dur(10 * inv[raw[0]] + 15)}"
            return self.finish(self.d.food_units(inv) >= 4)
        an = [e for e in entities(self.w) if e["kind"] in ANIMALS and e["dist"] <= 24]
        if an:
            self.kills += 1
            a = min(an, key=lambda e: e["dist"])["kind"]
            return f"<think> {pick(self.rng, ['je tape ce {a}', 'un {a}, a manger', 'go chasser le {a}'])}\n<act> fight #{a} expect: ok in 40s".format(a=a)
        self.walks += 1
        if self.walks > 4:
            return self.finish(self.d.food_units(inv) >= 2)
        return f"<think> pas danimaux par ici, je cherche\n<act> explore dir={pick(self.rng, DIRS)} radius=48 expect: ok in 2m"

    cooked = False


# ================================================================ layout of the base (privileged: reads the terrain)
class Layout:
    def __init__(self, w, home, rng):
        self.w, self.home, self.rng = w, home, rng
        hx, hy, hz = home
        self.used = set()
        for dx in range(-2, 4):          # home, chest $c0 (+2,0,0), the chest row (x = hx+2)
            for dz in range(-8, 9):
                self.used.add((hx + dx, hz + dz))
        self.k = 0

    def feet(self, x, z):
        return ground(self.w, x, z, self.home[1])

    def free_cell(self, x, z):
        y = self.feet(x, z)
        b = self.w.sim.block(x, y, z).replace("minecraft:", "")
        under = self.w.sim.block(x, y - 1, z).replace("minecraft:", "")
        if b not in ("air", "short_grass", "tall_grass", "fern", "dandelion", "poppy") or "water" in under or "lava" in under:
            return None
        return [x, y, z]

    def chest_spot(self):
        hx, hy, hz = self.home
        for _ in range(16):
            self.k += 1
            i = self.k
            dz = (i + 1) // 2 * (1 if i % 2 else -1)
            if abs(dz) > 7:
                return None
            p = self.free_cell(hx + 2, hz + dz)
            if p and abs(p[1] - hy) <= 3:
                return p
        return None

    def bed_spot(self):
        hx, hy, hz = self.home
        for dx, dz in [(-1, -2), (-1, 2), (0, -3), (-2, 0), (0, 3)]:
            p = self.free_cell(hx + dx, hz + dz)
            if p and abs(p[1] - hy) <= 2:
                return p
        return None

    def footprint(self, size, facing):
        X, Z = size[0], size[2]
        return (Z, X) if facing in ("east", "west") else (X, Z)

    def site(self, size, facing):
        """Origin (corner) of a free footprint, nearest to home first. Floor at y-1 of the ground at its center."""
        fx, fz = self.footprint(size, facing)
        hx, hy, hz = self.home
        cands = []
        for dx in range(-26, 27):
            for dz in range(-26, 27):
                cx, cz = hx + dx + fx / 2, hz + dz + fz / 2
                cands.append((math.hypot(cx - hx, cz - hz), dx, dz))
        cands.sort()
        for _, dx, dz in cands:
            x0, z0 = hx + dx, hz + dz
            cells = [(x, z) for x in range(x0 - 1, x0 + fx + 1) for z in range(z0 - 1, z0 + fz + 1)]
            if any(c in self.used for c in cells):
                continue
            ys = [self.feet(x, z) for x, z in ((x0, z0), (x0 + fx - 1, z0), (x0, z0 + fz - 1), (x0 + fx - 1, z0 + fz - 1))]
            if max(ys) - min(ys) > 3 or abs(sorted(ys)[1] - hy) > 6:
                continue
            if any("water" in self.w.sim.block(x, y - 1, z) for (x, z), y in zip(((x0, z0), (x0 + fx - 1, z0 + fz - 1)), ys[::3])):
                continue
            self.used.update(cells)
            return [x0, sorted(ys)[1] - 1, z0]
        return None


# ================================================================ the director
class Director(Brain):
    name = "director"

    def __init__(self, w, task, rng):
        self.w, self.task, self.rng = w, task, rng
        self.reset()

    def reset(self):
        s = self.w.state()
        home = next((p[1] for p in s["places"] if p[0] == "home"), s["pos"])
        self.home = list(home)
        self.layout = Layout(self.w, self.home, self.rng)
        self.job = None
        self.queue = []
        self.known_bp = set()
        self.chest_cats = {}           # place name -> category
        self.full = set()              # chest places known full
        self.need_chests = 0
        self.bed_pos = None
        self.furnace = False
        self.project = self.task["project"] if self.task.get("pre_project") else None
        self.projects = {}             # name -> dict(goal, milestones [names], done)
        self.milestones = {}           # name -> dict(kind, args, text, cond, done, project)
        self.started = False
        self.night_day = None          # day index of the last night decision
        self.night_mine = None
        self.home_blocked = False
        self.cool = {}                 # job key -> game time until which it is not retried
        self.scarce = {}               # block / item -> game time until which it counts as not found around here
        self.labels = []               # (t, event, job) for the training labels
        self.n_build = 0
        self.seen = set()
        self.last_store_t = 0
        self.kept = False
        self.progress_t = 0
        self.last_p = None
        self.job_t0 = 0
        self.pending = []
        self.rep, self.rep_act = 0, None
        self.after_gather = False
        self.just_done = []
        self.last_deaths = s["stats"].get("deaths", 0)
        self.stone_cliff = False
        self.home_no_path_until = -1

    # ----------------------------------------------------------------- helpers
    def food_units(self, inv):
        return sum(n * FOODS.get(k, 0) for k, n in inv.items() if k in FOODS) / 5

    def cat_chest(self, cat, rows):
        """Place name of a chest with room for this category (None: no chest yet / all full)."""
        names = [n for n, c in self.chest_cats.items() if c == cat]
        if cat == "divers":
            names = ["home"] + names
        for n in names:
            r = rows.get(n)
            if r and r["used"] < 24 and n not in self.full:
                return n
            if r:
                self.full.add(n)
        return None

    def new_chest_name(self, cat):
        k = sum(1 for c in self.chest_cats.values() if c == cat)
        return f"coffre_{cat}" + (f"_{k + 1}" if k else "")

    def storable(self, s):
        keep = set(KEEP)
        return sum(n for k, n in s["inv"].items() if not protected(k) and k not in keep and not k.endswith("_bed"))

    def key(self, job):
        return f"{job.kind}:{job.label}"

    def label(self, s, ev, job=None):
        self.labels.append([s["t"], ev, self.key(job) if job else None])

    # ----------------------------------------------------------------- plan
    def add_milestone(self, name, text, cond, kind, args, project=None):
        self.milestones[name] = dict(kind=kind, args=args, text=text, cond=cond, done=False, project=project or self.project)
        proj = f" project={project}" if project and project != self.project else ""
        return f'<meta> milestone add {name} "{text}"{proj} done_when={cond}'

    def next_milestone(self):
        for n, m in self.milestones.items():
            if not m["done"] and not m.get("dropped") and self.cool.get(f"ms:{n}", 0) <= self.w.state()["t"]:
                return n, m
        return None, None

    def watch(self, stream):
        """Milestone events from the simulator."""
        for chunk in stream[-12:]:
            for l in chunk.split("\n"):
                m = re.match(r"<ev> milestone (\w+) done", l)
                if m and m[1] in self.milestones and not self.milestones[m[1]]["done"]:
                    self.milestones[m[1]]["done"] = True
                    self.just_done.append(m[1])

    def new_build(self, kind):
        """A procedural blueprint placed on a free site of the base."""
        for _ in range(6):
            name, size, prims, label = blueprint(self.rng, kind)
            sp = self.wood_here()
            if sp is None:                # no trees around: a stone build
                prims = [p.replace("WOOD", "cobblestone").replace("oak_planks", "cobblestone").replace("l=oak_log", "l=cobblestone") for p in prims]
            else:
                prims = [p.replace("WOOD", f"{sp}_planks").replace("oak_planks", f"{sp}_planks").replace("l=oak_log", f"l={sp}_log") for p in prims]
            if self.is_scarce("glass"):
                prims = unglass(prims)
            name = name if name not in self.known_bp and name not in self.milestones else f"{name}{self.n_build + 2}"
            facing = pick(self.rng, DIRS)
            origin = self.layout.site(size, facing)
            if origin:
                self.n_build += 1
                return dict(name=name, size=size, prims=prims, origin=origin, facing=facing, label=label, kind=kind)
        return None

    def wood_here(self):
        # trees in sight decide: logs carried (e.g. the start kit) only break ties / help when no tree is visible
        # (else a taiga base was planned in oak from the kit's oak logs and `chop species=oak_log` failed all night)
        species = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "cherry", "mangrove")
        seen = Counter(re.findall(r"^\$b\d+ (\w+)_log .* tree$", peek(self.w), re.M))
        carried = Counter({k[:-4]: n for k, n in self.w.state()["inv"].items() if k.endswith("_log")})
        ok = [k for k in sorted(seen, key=lambda k: (-seen[k], -carried[k])) if k in species]
        if ok:
            return ok[0]
        ok = [k for k, n in carried.most_common() if n >= 8 and k in species]
        return ok[0] if ok else None

    def init_lines(self, s):
        """First turn: project (unless the code already wrote it), keep list, the first milestones."""
        lines = []
        name, goal = self.task["project"], self.task["goal"]
        if not self.project:
            self.project = name
            lines.append(f'<meta> project new {name} goal="{goal}"')
        self.projects[name] = dict(goal=goal)
        self.wood = self.wood_here() or "oak"
        hut = self.new_build("hut")
        self.plan = []
        if hut:
            self.plan.append(("abri", "un abri pour la nuit", f"built({hut['name']})>=100", "build", hut))
        n_ch = s["chests"] + self.rng.choice([2, 3, 3, 4])
        self.plan.append(("salle_coffres", f"{n_ch} coffres a la base", f"chests>={n_ch}", "chests", n_ch))
        if not any(k in s["inv"] for k in ("iron_pickaxe", "diamond_pickaxe")) and self.rng.random() < 0.7:
            self.plan.append(("pioche_fer", "une pioche en fer", "have(iron_pickaxe)>=1", "tool", "iron_pickaxe"))
        if not any(a for a in s.get("armor", []) if a) and self.rng.random() < 0.8:
            self.plan.append(("armure", "un plastron en fer", "armor>=6", "gear", "iron_chestplate"))
        st = self.rng.choice([32, 48, 64])
        self.plan.append(("stock", "remplir les coffres", f"stored(cobblestone)>={st} & stored(tag:logs)>={st // 2} & stored(coal)>=8", "stock",
                          {"cobblestone": st, "LOG": st // 2, "coal": 8}))
        if self.rng.random() < 0.3:
            self.plan.insert(1, self.plan.pop(-1))
        # the first milestones are announced now, the others when their turn comes
        n_now = self.rng.choice([1, 2, 2, 3])
        if not self.kept and self.rng.random() < 0.7:
            self.kept = True
            lines.append(f"<meta> keep [{', '.join(KEEP + [k for k in s['inv'] if k.endswith('_bed')])}]")
        for _ in range(n_now):
            if not self.plan or len(lines) >= 4:
                break
            lines += self.announce(self.plan.pop(0))
        return lines

    def announce(self, item):
        name, text, cond, kind, args = item
        out = []
        if kind == "build":
            self.known_bp.add(args["name"])
            out.append(f"<meta> {bp_text(args['name'], args['size'], args['prims'])}")
        out.append(self.add_milestone(name, text, cond, kind, args))
        return out

    def expansion(self, s):
        """All milestones done: grow the base (new project) or fill the chests (new stock milestone)."""
        t = s["t"]
        stored = sum(s["stored"].values())
        kinds = len(s["stored"])
        r = self.rng.random()
        if (stored < 150 + 40 * self.n_build or kinds < 6) and r < 0.6:
            k = len([m for m in self.milestones if m.startswith("stock")]) + 1
            pool = [("cobblestone", 64), ("LOG", 32), ("coal", 16), ("raw_iron", 8), ("iron_ingot", 8), ("raw_copper", 12), ("sand", 16),
                    ("torch", 16), ("glass", 8), ("stick", 16), ("charcoal", 8), ("redstone", 8)]
            pool = [x for x in pool if not self.is_scarce(x[0], t)] or pool
            picks = self.rng.sample(pool, 3)
            tgt = {i: s["stored"].get("oak_log" if i == "LOG" else i, 0) + n for i, n in picks}
            cond = " & ".join(f"stored({'tag:logs' if i == 'LOG' else i})>={n}" for i, n in tgt.items())
            th = pick(self.rng, TH["poor"])
            return th, [self.add_milestone(f"stock{k + 1}", "plus de stock varie", cond, "stock", tgt)]
        if self.need_chests or (s["chests"] < 4 + self.n_build and r < 0.75):
            n_ch = s["chests"] + self.rng.choice([2, 3])
            k = len([m for m in self.milestones if m.startswith("salle")]) + 1
            return pick(self.rng, TH["chests"]), [self.add_milestone(f"salle_coffres{k}", f"{n_ch} coffres", f"chests>={n_ch}", "chests", n_ch)]
        kind = self.rng.choices(["hut", "tower", "wall", "platform"], [4, 3, 2, 2])[0]
        b = self.new_build(kind)
        if not b:
            return None, []
        pname = b["name"]
        lines = [f'<meta> project new {pname} goal="{b["label"]}"', f"<meta> {bp_text(b['name'], b['size'], b['prims'])}"]
        self.known_bp.add(b["name"])
        self.projects[pname] = dict(goal=b["label"])
        lines.append(self.add_milestone(f"{pname}_fini", b["label"], f"built({b['name']})>=100", "build", b, project=pname))
        return pick(self.rng, TH["expand"]), lines

    # ----------------------------------------------------------------- choosing the next job
    def job_for(self, name, m, s):
        kind, args = m["kind"], m["args"]
        if kind == "build":
            return Build(self, args, args["label"])
        if kind == "chests":
            k = max(1, args - s["chests"])
            cats = []
            have = set(self.chest_cats.values())
            for c in ["pierre", "bois", "minerais", "mobs", "divers"]:
                if c not in have and c != "divers":
                    cats.append(c)
            full = [self.chest_cats.get(n) for n in self.full if n in self.chest_cats]
            cats = full + cats + ["divers"] * 6
            return Chests(self, cats[:min(k, 3)])
        if kind == "tool":
            return Get(self, args, 1)
        if kind == "gear":
            return Gear(self, args)
        if kind == "stock":
            need = {}
            for i, n in args.items():
                have = s["stored"].get(i, 0) if i != "LOG" else sum(v for k, v in s["stored"].items() if k.endswith("_log"))
                if have < n:
                    need[i] = n - have
            if not need:
                return None
            i = max(need, key=lambda k: need[k] / args[k] + self.rng.random() * 0.3)
            inv = canon_inv(s["inv"]) if i == "LOG" else s["inv"]
            n = min(need[i], 64) + 2
            if i in ("raw_iron", "raw_copper", "redstone") and self.rng.random() < 0.5:
                return Mine(self, 16 if i != "redstone" else -50, rounds=2, label="miner")
            item = "oak_log" if i == "LOG" else i
            return Get(self, item, inv.get(i, 0) + n, label="le stock")
        return None

    def choose(self, s, stream):
        """-> (reason think or '', meta lines, job)."""
        t, inv = s["t"], s["inv"]
        if not s["night"]:
            self.home_blocked = False
        # night: sleep, mine underground, or shelter — never pick a daytime surface job at night
        if s["night"]:
            bed = any(k.endswith("_bed") for k in inv) or self.bed_pos is not None
            pickaxe = any(k in inv for k in ("stone_pickaxe", "iron_pickaxe", "diamond_pickaxe"))
            if self.night_day != s["day"]:
                self.night_day = s["day"]
                if bed and (self.rng.random() < 0.7 or not pickaxe):
                    return pick(self.rng, TH["night_sleep"]), [], Sleep(self, "dormir")
                if pickaxe and self.food_units(inv) >= 2:
                    self.night_mine = s["day"]
                    return pick(self.rng, TH["night_mine" if bed else "night_nobed"]), [], Mine(self, pick(self.rng, [16, 16, 0, -20]), rounds=20, label="miner la nuit", until_day=True)
            if slots(inv) > 26 and dist(s["pos"], self.home) < 12 and self.cool.get("store:ranger", 0) <= t:
                return pick(self.rng, TH["store"]), [], Store(self)
            if pickaxe and self.food_units(inv) >= 2 and self.cool.get("mine:miner la nuit", 0) <= t:
                self.night_mine = s["day"]
                return pick(self.rng, ["jarrive pas a dormir, je passe la nuit sous terre", "pas moyen de dormir, je descends miner en attendant le jour"]), [], \
                    Mine(self, pick(self.rng, [16, 0]), rounds=20, label="miner la nuit", until_day=True)
            return pick(self.rng, ["je reste a labri en attendant le jour", "je me pose a la base jusqua ce quil fasse jour"]), [], Shelter(self, "abri")
        if self.food_units(inv) < 3 and self.cool.get("food:bouffe", 0) <= t:
            return pick(self.rng, TH["food"]), [], Food(self)
        if (slots(inv) > 26 or self.storable(s) > 400) and self.cool.get("store:ranger", 0) <= t:
            return pick(self.rng, TH["store"]), [], Store(self)
        if not any(k in inv for k in ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "diamond_pickaxe")) and self.cool.get("get:pioche", 0) <= t:
            return pick(self.rng, TH["tool"]).format(x="une pioche"), [], Get(self, "stone_pickaxe", 1, label="pioche")
        if not any(k in inv for k in ("wooden_sword", "stone_sword", "iron_sword", "diamond_sword", "stone_axe", "iron_axe")) \
                and self.cool.get("get:epee", 0) <= t:
            return pick(self.rng, ["plus darme, je me refais une epee", "sans epee je vais crever, jen fais une", "faut une arme"]), [], \
                Get(self, "stone_sword", 1, label="epee")
        if self.after_gather and self.storable(s) > 20:
            self.after_gather = False
            return pick(self.rng, TH["store_after"]), [], Store(self)
        name, m = self.next_milestone()
        metas = []
        reason = ""
        open_ms = [n for n, x in self.milestones.items() if not x["done"] and not x.get("dropped")]
        if name is None and open_ms:          # open milestones, all cooling down after a failure: useful filler work
            return self.filler(s)
        if name is None and self.plan:
            item = self.plan.pop(0)
            metas = self.announce(item)
            name, m = item[0], self.milestones[item[0]]
        if name is None:
            reason, metas = self.expansion(s)
            name, m = self.next_milestone()
            if name is None:
                return pick(self.rng, TH["poor"]), metas, Mine(self, 16, rounds=2)
        job = self.job_for(name, m, s)
        if job is None:
            th, _, job = self.filler(s)
            return th, metas, job
        job.milestone = name
        if not reason:
            if m["kind"] == "build" and name == "abri":
                reason = pick(self.rng, TH["abri"])
            elif m["kind"] == "build":
                reason = pick(self.rng, TH["start_build"]).format(x=m["args"]["label"])
            elif m["kind"] in ("tool", "gear"):
                reason = pick(self.rng, TH["tool"]).format(x=fr(m["args"]))
            elif m["kind"] == "chests":
                reason = pick(self.rng, TH["chests"])
        if job.kind == "get":
            self.after_gather = True
        return reason, metas, job

    def filler(self, s):
        """Something useful while the plan waits: store, gather a stock item, or mine."""
        if self.storable(s) > 40 and self.cool.get("store:ranger", 0) <= s["t"]:
            return pick(self.rng, TH["store_after"]), [], Store(self)
        if self.rng.random() < 0.4 and any(k in s["inv"] for k in ("stone_pickaxe", "iron_pickaxe", "diamond_pickaxe")) \
                and self.cool.get("mine:miner", 0) <= s["t"]:
            return pick(self.rng, TH["poor"]), [], Mine(self, pick(self.rng, [16, 16, 40, 0]), rounds=2)
        items = [i for i in ["cobblestone", "oak_log", "coal", "sand", "raw_copper", "raw_iron"] if not self.is_scarce(i, s["t"])]
        item = pick(self.rng, items or ["cobblestone"])
        if item == "oak_log" and self.wood_here() is None:
            item = "cobblestone"
        inv = canon_inv(s["inv"]) if item == "oak_log" else s["inv"]
        have = inv.get("LOG" if item == "oak_log" else item, 0)
        n = {"cobblestone": 32, "oak_log": 12, "coal": 8, "sand": 12, "raw_copper": 8, "raw_iron": 6}[item]
        self.after_gather = True
        return pick(self.rng, TH["poor"]), [], Get(self, item, have + n, label="le stock")

    # ----------------------------------------------------------------- one turn
    def watch_scarce(self, s, stream):
        res = last_line(stream, "<res>")
        if "no_target_known" not in res:
            return
        m = re.match(r"<act> mine (\w+)", last_line(stream, "<act>"))
        if m:
            for it in [m[1]] + SCARCE_GIVES.get(m[1], []):
                self.scarce[it] = s["t"] + 2 * 3600 * TICKS

    def is_scarce(self, item, t=None):
        t = self.w.state()["t"] if t is None else t
        return self.scarce.get(item, -1) > t

    def forget(self):
        if self.job is not None:
            self.job.forget()

    def stuck(self, s, stream):
        j = self.job
        if j.turns >= j.max_turns:
            return True
        act, res = last_line(stream, "<act>"), last_line(stream, "<res>")
        norm_res = re.sub(r"\d+(s|m|h)\b", "T", res)
        no_gain = bool(res) and not res.startswith("<res> q") and " +" not in res and "| +" not in res
        if no_gain and (act, norm_res) == self.rep_act:
            self.rep += 1
        else:
            self.rep = 0
        self.rep_act = (act, norm_res) if no_gain else None
        if self.rep >= 2:                 # 3 identical no-gain turns in a row (failed OR ok 0s / no item gained)
            self.rep, self.rep_act = 0, None
            return True
        return (s["t"] - self.progress_t) / TICKS > j.max_idle_s and (s["t"] - self.job_t0) / TICKS > j.max_idle_s

    def turn(self, stream, ctx, mode="any", scenario=None):
        s = self.w.state()
        self.just_done = []
        self.watch(stream)
        self.watch_scarce(s, stream)
        p = progress(s, self.seen)
        if self.last_p is None or p > self.last_p:
            self.last_p, self.progress_t = p, s["t"]
        pre_th, pre_meta = [], []
        if not self.started:
            self.started = True
            pre_meta = self.init_lines(s)
        for n in self.just_done:
            m = self.milestones[n]
            pre_th = [pick(self.rng, TH["milestone"]).format(x=n.replace("_", " "))]
            pr = m["project"]
            if pr and pr != self.task["project"] and all(x["done"] or x.get("dropped") for x in self.milestones.values() if x["project"] == pr):
                pre_meta.append(f"<meta> project done {pr}")
                pre_th = [pick(self.rng, TH["done_proj"]).format(x=pr)]
        if "no_path" in last_line(stream, "<res>") and "goto @home" in last_line(stream, "<act>"):
            self.home_no_path_until = s["t"] + 120 * TICKS
        deaths_now = s["stats"].get("deaths", 0)
        if deaths_now > self.last_deaths:
            self.last_deaths = deaths_now
            if "<ev> died fall" in last_line(stream, "<ev> died") and "mine stone" in last_line(stream, "<act>"):
                self.stone_cliff = True
            if self.job is not None:
                self.label(s, "failed", self.job)
                self.give_up(self.job, s, pre_th, pre_meta, failed=True)
                self.job = None
        for _ in range(4):
            if self.job is not None:
                j = self.job
                if s["night"] and not j.night:
                    self.label(s, "interrupt", j)
                    self.job = None
                    continue
                if self.stuck(s, stream):
                    self.label(s, "stuck", j)
                    self.give_up(j, s, pre_th, pre_meta)
                    self.job = None
                    continue
                out = j.step(s, stream, ctx)
                j.turns += 1
                if out is not None:
                    if s["t"] < self.home_no_path_until and "goto @home" in out:
                        d = pick(self.rng, DIRS)
                        out = f"<think> jarrive pas a rentrer tout droit, je contourne\n<act> explore dir={d} radius=24 expect: ok in 1m"
                    elif self.stone_cliff and "mine stone" in out and dist(s["pos"], self.home) < 22 and s["pos"][1] >= self.home[1] - 4:
                        d = pick(self.rng, DIRS)
                        out = f"<think> la pierre a cote de la base est au bord dun trou, je vais plus loin\n<act> explore dir={d} radius=36 expect: ok in 2m"
                    return self.emit(pre_th, pre_meta, out)
                self.label(s, "done" if j.ok else "failed", j)
                if j.ok:
                    ms = getattr(j, "milestone", None)
                    if ms and ms in self.milestones and not self.milestones[ms]["done"] and j.kind in ("build", "chests", "tool", "gear"):
                        self.milestones[ms]["done"] = True
                        self.just_done.append(ms)
                else:
                    self.give_up(j, s, pre_th, pre_meta, failed=True)
                self.job = None
                s = self.w.state()
            reason, metas, job = self.choose(s, stream)
            self.job = job
            self.job_t0 = s["t"]
            self.progress_t = s["t"]
            self.label(s, "start", job)
            if reason and len(pre_th) < 2:
                pre_th.append(reason)
            pre_meta += metas
        return self.emit(pre_th, pre_meta, "<act> wait 30s expect: ok in 30s")

    def give_up(self, j, s, th, meta, failed=False):
        key = self.key(j)
        self.cool[key] = s["t"] + 3600 * TICKS
        ms = getattr(j, "milestone", None)
        if len(th) < 2:
            th.append(pick(self.rng, TH["stuck"]).format(x=j.label))
        if ms and ms in self.milestones:
            m = self.milestones[ms]
            m["tries"] = m.get("tries", 0) + 1
            self.cool[f"ms:{ms}"] = s["t"] + 1800 * TICKS
            pr = m["project"]
            if m["tries"] >= 2 and pr and pr != self.task["project"]:
                m["dropped"] = True
                reason = pick(self.rng, ["trop galere", "pas assez de materiaux", "ca bloque trop", "pas le bon endroit"])
                meta.append(f'<meta> project drop {pr} reason="{reason}"')
                th[-1] = pick(self.rng, TH["drop"]).format(x=pr)
                self.label(s, "drop", j)
            elif m["tries"] >= 3:
                m["dropped"] = True
                self.label(s, "drop", j)

    def emit(self, th, meta, out):
        """At most 4 metas per turn (turn grammar): the rest waits for the next turn, in order."""
        meta = self.pending + meta
        self.pending = meta[4:]
        return Turn("\n".join([f"<think> {x}" for x in th[:2]] + meta[:4] + [out]), 0.0)


# ================================================================ stream hygiene: turn grammar
class Normalize(Brain):
    """turn := think{0,2} (meta | say){0,4} (act | q)? eot — keeps the first two thinks, metas in order."""
    name = "normalize"

    def __init__(self, inner):
        self.inner = inner

    def reset(self):
        self.inner.reset()

    def turn(self, stream, ctx, mode="any", scenario=None):
        t = self.inner.turn(stream, ctx, mode=mode, scenario=scenario)
        th, ms, act = [], [], []
        for l in t.text.split("\n"):
            l = l.strip()
            if not l or l == "<eot>":
                continue
            if l.startswith("<think>"):
                th.append(l)
            elif l.startswith(("<meta>", "<say")):
                ms.append(l)
            elif l.startswith(("<act>", "<q>")) and not act:
                act.append(l)
        return Turn("\n".join(th[:2] + ms[:4] + act + ["<eot>"]), t.ms)


# ================================================================ the episode (long, compacted, windows + labels)
class NightEpisode(Episode):
    def __init__(self, w, brain, task, log=None):
        super().__init__(w, brain, {"name": f"night_{task['seed']}"}, header=task["header"], log=log)
        self.task = task
        self.windows = []
        self.projects = {}       # name -> [goal, state]
        self.ms = {}             # name -> [project, text, done]
        self.places, self.plans, self.focus = [], [], None

    def add(self, *lines):
        super().add(*lines)
        for chunk in lines:
            for l in chunk.split("\n"):
                self.track(l)

    def track(self, l):
        if l.startswith("<meta> "):
            p = parse.parse_segment(l)
            if not p["ok"]:
                return
            st = p["ast"]["stmt"]
            v = st.get("verb")
            a = st.get("args", {})
            nm = lambda k: (a.get(k) or {}).get("name") if isinstance(a.get(k), dict) else a.get(k)
            if st.get("op") == "blueprint":
                if st["name"] not in self.plans:
                    self.plans.append(st["name"])
            elif v == "mark":
                if nm("name") not in self.places:
                    self.places.append(nm("name"))
            elif v == "project":
                cmd, n = a.get("cmd"), nm("name")
                if cmd == "new":
                    self.projects[n] = [(a.get("goal") or {}).get("text", ""), "en cours"]
                    self.focus = n
                elif n in self.projects:
                    self.projects[n][1] = {"done": "fini", "drop": "abandonne", "focus": "en cours"}[cmd]
                    if cmd in ("done", "drop") and self.focus == n:
                        self.focus = next((k for k, x in self.projects.items() if x[1] == "en cours"), None)
                    if cmd == "focus":
                        self.focus = n
            elif v == "milestone" and a.get("cmd") == "add":
                self.ms[nm("name")] = [nm("project") or self.focus, (a.get("text") or {}).get("text", ""), False]
        m = re.match(r"<ev> milestone (\w+) done", l)
        if m and m[1] in self.ms:
            self.ms[m[1]][2] = True

    def world_header(self):
        L = ["<world>", self.task["intro"], f"base @home ; {self.w.state()['chests']} coffres connus."]
        for n, (goal, st) in self.projects.items():
            if st == "abandonne":
                continue
            ms = [f"{k} {'fait' if d else 'a faire'}" for k, (p, _, d) in self.ms.items() if p == n]
            L.append(f"projet {n} ({st}) : {goal}" + (f" ; jalons : {', '.join(ms)}" if ms else ""))
        if self.plans:
            L.append("plans : " + ", ".join(self.plans))
        if self.places:
            L.append("lieux : " + ", ".join(["home"] + [p for p in self.places if p != "home"]))
        L.append("</world>")
        return L

    def compact(self):
        self.windows.append("\n".join(self.stream))
        self.header = self.world_header()
        super().compact()


def setup_world(w, task):
    w.setup(cmd="time", t=task["t0"])
    w.setup(cmd="peaceful", on=False)
    w.setup(cmd="spawning", on=True)
    for k, v in task["kit"].items():
        w.setup(cmd="give", item=k, n=v)
    p = w.state()["pos"]
    w.setup(cmd="chest", pos=[p[0] + 2, p[1], p[2]], items=[])
    w.setup(cmd="mark", name="home")
    w.setup(cmd="spawn_point", pos=p)


def night_sample(rng, seed, bench_like=False, hours=8.0):
    if bench_like:
        return dict(family="night", seed=seed, kit=BENCH_KIT, t0=12000, hours=hours, header=BENCH_HEADER, intro=BENCH_HEADER[1],
                    project="base", goal="agrandir la base et remplir la salle des coffres", pre_project=True)
    pname, goal = pick(rng, GOALS)
    intro = pick(rng, INTROS)
    pre = rng.random() < 0.5
    header = ["<world>", intro, f"base @home : coffre $c0 a cote." + (f" projet {pname} : {goal}." if pre else ""), "</world>"]
    return dict(family="night", seed=seed, kit=dict(pick(rng, KITS)), t0=rng.choice([12000, 1000, 6000, 11000, 13000]), hours=hours,
                header=header, intro=intro, project=pname, goal=goal, pre_project=pre)


def run_night(task, max_wall_s=900, max_calls=2500, log=None):
    from m2x import World
    assert task["seed"] not in BENCH_SEEDS
    w = World(task["seed"])
    setup_world(w, task)
    rng = random.Random(task["seed"])
    director = Director(w, task, rng)
    brain = Normalize(Guard(w, director, rng))
    ep = NightEpisode(w, brain, task, log=log)
    ep.add(*task["header"], w.obs())
    if task["pre_project"]:
        line = f'<meta> project new {task["project"]} goal="{task["goal"]}"'
        ep.add(line)
        ep.add(*w.do(line))
    s0 = w.state()
    end_t = s0["t"] + int(task["hours"] * 3600 * TICKS)
    seen, windows, last_p, next_w = set(), [], progress(s0, set()), s0["t"] + WINDOW_S * TICKS
    turns = []
    t_wall = time.time()
    idle_waits = 0
    broken = False
    while True:
        s = w.state()
        if s["t"] >= end_t or time.time() - t_wall > max_wall_s or ep.m["calls"] >= max_calls:
            break
        if s["stats"].get("deaths", 0) >= 25:      # death loop (e.g. respawn in a pit): broken night, not data
            broken = True
            break
        r = ep.turn(mode="any")
        if r == "idle":
            idle_waits += 1
            out = w.do("<act> wait 30s expect: ok in 30s")
            ep.add(*[l for l in out if not l.startswith("<res>")])
        s = w.state()
        p = progress(s, seen)
        turns.append([s["t"], p, director.job.kind if director.job else None])
        while s["t"] >= next_w:
            windows.append(p > last_p)
            last_p, next_w = p, next_w + WINDOW_S * TICKS
    s1 = w.state()
    n_windows = int(task["hours"] * 3600 // WINDOW_S)
    windows += [False] * max(0, n_windows - len(windows))
    ep.windows.append("\n".join(ep.stream))
    # per-turn label: progress made in the next WINDOW_S of game time (critic / stagnation target)
    j = 0
    for i, (t, p, _) in enumerate(turns):
        while j < len(turns) and turns[j][0] < t + WINDOW_S * TICKS:
            j += 1
        later = turns[j - 1][1] if j > i else p
        turns[i].append(later - p)
    m = ep.summary()
    m.pop("trace", None)
    game_h = (s1["t"] - s0["t"]) / TICKS / 3600
    ev = Counter(e[1] for e in director.labels)
    res = dict(seed=task["seed"], broken=broken, hours=round(game_h, 2), complete=s1["t"] >= end_t, placed=s1["placed"],
               stored_total=sum(s1["stored"].values()), stored_kinds=len(s1["stored"]), chests=s1["chests"],
               deaths=s1["stats"].get("deaths", 0), stagnant_frac=round(1 - sum(windows) / len(windows), 3) if windows else 1.0,
               idle_waits=idle_waits, wall_s=round(time.time() - t_wall, 1), jobs=dict(ev),
               milestones_done=sum(x["done"] for x in director.milestones.values()), milestones=len(director.milestones),
               projects_dropped=sum(1 for l in ep.windows[-1].split("\n") if l.startswith("<meta> project drop")),
               **{k: m[k] for k in ("turns", "calls", "segs", "invalid", "format_err", "acts", "act_ok", "surprises", "compactions")})
    return res, ep, turns, director.labels


def run_one(args):
    task, keep_text = args
    log = io.StringIO()
    try:
        res, ep, turns, labels = run_night(task, max_wall_s=task.get("max_wall_s", 900), log=log)
    except Exception as e:  # noqa: BLE001 — a crash is a failed night, reported
        import traceback
        return dict(seed=task["seed"], crash=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:]), None
    data = None
    if keep_text:
        data = dict(family="night", task=task, metrics=res, windows=ep.windows, turns=turns, labels=labels)
    return res, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--start", type=int, default=40000)
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--bench-like", action="store_true", help="same setting as bench/night.py (kit, header, evening), other seeds")
    ap.add_argument("--out", default="", help="jsonl of nights (windows + labels); empty = metrics only")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--wall", type=int, default=900, help="max wall seconds per night")
    args = ap.parse_args()
    rng = random.Random(args.start)
    tasks = []
    for i in range(args.n):
        t = night_sample(rng, args.start + i, bench_like=args.bench_like, hours=args.hours)
        t["max_wall_s"] = args.wall
        tasks.append(t)
    t0 = time.time()
    rows = []
    f = open(args.out, "a", encoding="utf-8") if args.out else None
    with Pool(args.jobs) as pool:
        for r, data in pool.imap(run_one, [(t, bool(f)) for t in tasks]):
            rows.append(r)
            if "crash" in r:
                print(f"  night {r['seed']}: CRASH {r['crash']}\n{r['tb']}", flush=True)
                continue
            if f and data:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
            print(f"  night {r['seed']}: {r['hours']} h, base {r['placed']}, coffres {r['stored_total']} ({r['stored_kinds']} sortes, {r['chests']} coffres), "
                  f"morts {r['deaths']}, stagnation {r['stagnant_frac']:.0%}, jalons {r['milestones_done']}/{r['milestones']}, "
                  f"tours {r['turns']}, invalides {r['invalid']}, attentes {r['idle_waits']}, compactions {r['compactions']}, {r['wall_s']} s, {r['jobs']}", flush=True)
    if f:
        f.close()
    ok = [r for r in rows if "crash" not in r]
    if ok:
        avg = lambda k: sum(r[k] for r in ok) / len(ok)
        print(f"{len(ok)}/{len(rows)} nuits en {time.time() - t0:.0f} s : base moy {avg('placed'):.0f}, coffres moy {avg('stored_total'):.0f} "
              f"({avg('stored_kinds'):.1f} sortes), morts moy {avg('deaths'):.2f}, stagnation moy {avg('stagnant_frac'):.0%}, "
              f"invalides {sum(r['invalid'] for r in ok)}")


if __name__ == "__main__":
    main()
