"""Data engine v1: new task families, each played by a scripted closed-loop expert in the simulator.

Families (weights in FAMILIES): combat, survival, storage, build, social, multi, plus `get_danger` (the v0
"get N items" expert with monsters on, wrapped in the Guard reflex layer). Each family has:
    sample(rng, seed) -> task (JSON-serializable dict, family-specific params)
    scenario(task)    -> bench scenario dict (setup, pre_do, prompt, check, limits, inject)
    brain(world, task, rng) -> Brain (privileged: reads the simulator state, never the bench's seeds/names)
The expert is a data producer only (design §5.3): M2X must learn the know-how, nothing here ships with it.
"""
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from brains import Brain, Turn  # noqa: E402
from expert import Expert, canon, canon_inv, goal_fr, wood_act  # noqa: E402

HOSTILE = ("zombie", "skeleton", "spider", "creeper")
_MC = json.load(open(os.path.join(ROOT, "sim", "data", "mc.json")))
WEAPON_SET = {w[0] for w in _MC["weapons"]}
ARMOR_SET = {a[0] if isinstance(a, list) else a for a in _MC["armor"]}
FOOD_SET = {f[0] for f in _MC["food"]}
FR_MOB = {"cow": "une vache", "pig": "un cochon", "chicken": "un poulet", "sheep": "un mouton"}
FR_FOOD = {"bread": "du pain", "cooked_beef": "du steak", "cooked_porkchop": "du porc cuit", "cooked_chicken": "du poulet",
           "baked_potato": "des patates", "apple": "des pommes", "carrot": "des carottes", "cooked_mutton": "du mouton"}
FOODS = {"bread": 5, "cooked_beef": 8, "cooked_porkchop": 8, "cooked_chicken": 6, "baked_potato": 5, "apple": 4,
         "cooked_mutton": 6, "carrot": 3, "beef": 3, "porkchop": 3, "chicken": 2, "mutton": 2}
WEAPONS = ["wooden_sword", "stone_sword", "iron_sword", "diamond_sword", "stone_axe", "iron_axe"]
TICKS = 20
NAMES = ["Nolan", "Jade", "Raph", "Ines", "Yanis", "Lou", "Matteo", "Chloe", "Enzo", "Lea", "Theo", "Manon", "Hugo",
         "Zoe", "Noah", "Ambre", "Sacha", "Mila", "Nael", "Emma", "xX_Dark_Xx", "pepito", "Bubu", "Frost", "Kaio",
         "Axel", "Nina", "Tim", "Mael"]
DIRS = ["north", "south", "east", "west"]


def pick(rng, xs):
    return rng.choice(xs)


def rand_time(rng, night=False):
    """Varied Minecraft tick (day 1..15 + varied hour) so short episodes don't all start at day 1 07:00."""
    day = rng.randint(0, 14) * 24000
    tod = rng.choice([13500, 14500, 16500, 18500, 20000]) if night else rng.choice([500, 1500, 3500, 6000, 8000, 10000])
    return day + tod


def T(text):
    return Turn(text if text.rstrip().endswith("<eot>") else text + "\n<eot>", 0.0)


# ---------------------------------------------------------------- privileged views of the world
def peek(w):
    """Fresh sheet from a clone: the real sim's ref numbering (used by <d> lines) is left untouched."""
    return w.clone().obs()


def entities(w):
    out = []
    for l in peek(w).split("\n"):
        m = re.match(r"\$e\d+ (\w+)(?: (\w+))? (\d+)m", l)
        if not m:
            continue
        if m[1] == "player":
            out.append(dict(kind="player", name=m[2], dist=int(m[3])))
        else:
            out.append(dict(kind=m[1], name=None, dist=int(m[2] if m[2] and m[2].isdigit() else m[3])))
    return out


def chests(w):
    """Chests on the sheet, by ref (stable: creation order)."""
    out = []
    for l in peek(w).split("\n"):
        m = re.match(r"\$c(\d+) (?:@\S+ )?(\d+)m \"(.*)\" (\d+)/(\d+)", l)
        if m:
            items = {}
            for part in filter(None, (x.strip() for x in m[3].split(","))):
                k, _, n = part.rpartition(" ")
                if n.isdigit():
                    items[k] = int(n)
            out.append(dict(ref=f"$c{m[1]}", dist=int(m[2]), items=items, used=int(m[4]), cap=int(m[5])))
    return out


def sees_sky(w):
    return bool(re.search(r"^t .*; pos .* sky ;", peek(w), re.M))


def ground(w, x, z, y0):
    """First solid block below (x, y0+8, z), +1 = feet level."""
    for y in range(y0 + 8, y0 - 16, -1):
        b = w.sim.block(x, y, z).replace("minecraft:", "")
        if b not in ("air", "cave_air", "short_grass", "tall_grass", "fern", "dandelion", "poppy") and "leaves" not in b:
            return y + 1
    return y0


def spawn_near(w, mob, rng, dmin, dmax, aggro=True, name=None):
    p = w.state()["pos"]
    a = rng.random() * 2 * math.pi
    d = rng.uniform(dmin, dmax)
    x, z = p[0] + round(d * math.cos(a)), p[2] + round(d * math.sin(a))
    cmd = dict(cmd="spawn", mob=mob, pos=[x, ground(w, x, z, p[1]), z])
    if mob == "player":
        cmd["name"] = name
    else:
        cmd["aggro"] = aggro
    w.setup(**cmd)


def food_in(inv):
    return sorted((k for k in inv if k in FOODS), key=lambda k: -FOODS[k])


def weapon_in(inv):
    ws = [k for k in WEAPONS if inv.get(k)]
    return ws[-1] if ws else None


def last_line(stream, prefix):
    for l in reversed(stream):
        for x in reversed(l.split("\n")):
            if x.startswith(prefix):
                return x
    return ""


def deaths(s):
    return s["stats"].get("deaths", 0)


# ---------------------------------------------------------------- text banks (templates; teachers will vary them later)
TH_FIGHT = {"zombie": ["un zombie, je le tape", "zombie sur moi, je me defends", "ce zombie me colle, je le tue"],
            "skeleton": ["squelette qui me tire dessus, je fonce dessus", "un squelette, je vais au contact", "fleches, je vais le chercher"],
            "spider": ["araignee, je la tue", "une araignee me saute dessus, je riposte"],
            "creeper": ["creeper, je le tape avant quil pete", "un creeper, vite je le frappe"]}
TH_FLEE = ["trop peu de vie, je me casse", "je suis a {hp} pv, je fuis", "pas en etat de me battre, je recule", "je vais crever si je reste, je fuis"]
TH_FLEE_CREEPER = ["creeper, je recule avant quil pete", "pas envie de me prendre lexplosion, je me casse", "creeper trop pres, je mecarte"]
TH_DIED = ["je suis mort, je retourne chercher mon stuff", "rip, je vais recup mes affaires", "mort, go recup le stuff vite"]
TH_AFTER_FLEE = ["seme, je reprends", "ok je lai seme", "cest bon il me suit plus", "ouf, je reprends"]
TH_AFTER = ["bon cest regle, je reprends", "ok il est mort, je reprends", "tranquille, je continue", "voila, retour au boulot"]
TH_EAT = ["jai faim, je mange", "faut que je mange un truc", "petit creux, je mange", "ma bouffe est basse, je mange"]
TH_HEAL = ["je mange pour regen", "peu de vie, je mange et je souffle", "je me soigne un peu"]
SAY_ATTACK = ["wsh il ma attaque", "jme suis fait agresser", "un {m} ma saute dessus", "", "", ""]
SAY_AFTER_NOTABLE = [
    "cest bon jai fume le {m}", "ouf le {m} est mort", "regle, le {m} ma fait peur",
    "bon {m} elimine, je reprends", "cest bon il est mort je continue",
]
SAY_AFTER_WAVE = [
    "bon jai gere les mobs cest calme", "cest bon les deux sont morts je reprends",
    "ouf vague de mobs reglee", "tranquille ils sont tous morts",
]
SAY_OK = ["ok", "ca marche", "jy vais", "go", "vas y", "ok jmen occupe", "ouais", "pas de souci"]


class Guard(Brain):
    """Reflex layer for dangerous worlds: fight or flee hostiles near, eat when hungry, then hand back to `inner`.
    Stands in for the wake head: interrupts (hurt, hostile < 5 m) stay on during normal work and are switched off
    while the bot is already answering the threat (a fight should not interrupt itself)."""
    name = "guard"

    def __init__(self, w, inner, rng):
        self.w, self.inner, self.rng = w, inner, rng
        self.reset()

    def reset(self):
        self.inner.reset()
        self.busy = False
        self.fights = 0
        self.fled = False
        self.skip = 0
        self.zero = 0
        self.eats = 0
        self.last_mob = None
        self.last_res = self.last_act = ""

    def arm(self, on):
        self.w.setup(cmd="interrupts", hurt=on, hostile=5 if on else 0)

    def hand_over(self):
        """The inner brain's last action was cut by us: it must not count as its own failure."""
        if hasattr(self.inner, "last"):
            self.inner.last = None
        if hasattr(self.inner, "forget"):
            self.inner.forget()

    def react(self, s):
        hs = [e for e in entities(self.w) if e["kind"] in HOSTILE and e["dist"] <= 14]
        zero = self.busy and re.match(r"<res> \w+ 0s", self.last_res or "") and ("fight" in self.last_act or "flee" in self.last_act)
        self.zero = self.zero + 1 if zero else 0
        if self.busy and "no_path" in self.last_res and "fight" in self.last_act or self.zero >= 2:
            self.skip = 3                 # cannot reach it / run from it: let the work go on for a few turns (unless it comes close)
            self.zero = 0
        if self.skip:
            self.skip -= 1
            hs = []
        if not hs:
            return None
        e = min(hs, key=lambda e: e["dist"])
        fs = food_in(s["inv"])
        if s["hp"] <= 10 and s["food"] < 18 and fs and e["dist"] >= 10:
            self.arm(False)
            self.hand_over()
            return T(f"<think> {pick(self.rng, TH_HEAL)}\n<act> eat food={fs[0]} expect: food>=+1 in 10s")
        k = e["kind"]
        self.arm(False)
        self.hand_over()
        self.busy = True
        self.fights += 1
        self.last_mob = k
        inv, hp = s["inv"], s["hp"]
        weapon = weapon_in(inv)
        n = len(hs)
        low = hp < 8 or (hp < 12 and (not weapon or n > 1)) or (k == "creeper" and not (weapon and hp >= 16)) \
            or (not weapon and k != "spider" and (n > 1 or hp < 16))
        cornered = "nowhere to run" in self.last_res or ("flee" in self.last_act and ("no_path" in self.last_res or self.zero))
        if cornered:                      # cannot run: fight back
            low = False
            self.fled = False
        if low or (self.fled and self.rng.random() < 0.5):
            self.fled = True
            th = pick(self.rng, TH_FLEE_CREEPER if k == "creeper" and hp >= 8 else TH_FLEE).format(hp=round(hp))
            return T(f"<think> {th}\n<act> flee #{k} dist=24 expect: hostile>16 in 30s")
        th = "je peux pas fuir, je me bats" if cornered else pick(self.rng, TH_FIGHT[k])
        lose = 6 if weapon else 10
        has_player = any(e["kind"] == "player" for e in entities(self.w))
        say = pick(self.rng, SAY_ATTACK).format(m=k) if (self.fights == 1 and has_player) else ""
        pre = f"<act> fight #{k} expect: near({k})==0, hp>=~-{lose} in 40s"
        if weapon and s.get("held") != weapon and self.rng.random() < 0.3:
            pre = f"<act> seq[equip {weapon}; fight #{k}] expect: near({k})==0, hp>=~-{lose} in 40s"
        return T(f"<think> {th}\n{pre}" + (f"\n<say> {say}" if say and self.rng.random() < 0.25 else ""))

    def turn(self, stream, ctx, mode="any", scenario=None):
        s = self.w.state()
        self.last_res, self.last_act = last_line(stream, "<res>"), last_line(stream, "<act>")
        self.eats = self.eats + 1 if self.last_act.startswith("<act> eat ") else 0
        t = self.react(s)
        if t:
            return t
        pre = ""
        died = re.search(r"<ev> died \w+ at \((-?\d+),(-?\d+),(-?\d+)\)", last_line(stream, "<ev> died")) if self.busy else None
        if died and "died" in last_line(stream, "<res>") and not s["night"]:
            self.hand_over()
            x, y, z = died.groups()
            return T(f"<think> {pick(self.rng, TH_DIED)}\n<act> goto ({x},{y},{z}) expect: dist(({x},{y},{z}))<3 in 2m")
        if self.busy:
            self.busy = False
            fs = food_in(s["inv"])
            if s["hp"] <= 12 and fs and s["food"] < 16 and self.eats < 2:
                self.hand_over()
                return T(f"<think> {pick(self.rng, TH_HEAL)}\n<act> eat food={fs[0]} expect: food>=+1 in 10s")
            fled_last = "flee" in last_line(stream, "<act>")
            self.fled = False
            # Speak after clearing a threat ONLY if a player is online AND it was notable (creeper / wave / low hp) — rarely!
            has_player = any(e["kind"] == "player" for e in entities(self.w))
            notable = not fled_last and (self.last_mob == "creeper" or self.fights >= 2 or s["hp"] <= 10)
            after_say = ""
            if has_player and notable and self.rng.random() < 0.3:
                bank = SAY_AFTER_WAVE if self.fights >= 2 else SAY_AFTER_NOTABLE
                after_say = f"<say> {pick(self.rng, bank).format(m=self.last_mob or 'mob')}\n"
            self.fights = 0
            pre = f"<think> {pick(self.rng, TH_AFTER_FLEE if fled_last else TH_AFTER)}\n{after_say}"
        fs = food_in(s["inv"])
        if (s["food"] <= 6 or (s["hp"] <= 12 and s["food"] < 16)) and fs and self.eats < 2:
            self.hand_over()
            return T(f"<think> {pick(self.rng, TH_EAT if s['food'] <= 6 else TH_HEAL)}\n<act> eat food={fs[0]} expect: food>=+1 in 10s")
        self.arm(True)
        t = self.inner.turn(stream, ctx, mode=mode, scenario=scenario)
        if pre and "<act>" in t.text:
            return Turn(pre + t.text, t.ms)
        return t


class Script(Brain):
    """Base for the small family experts: step(s, stream) -> turn text or None (= yield)."""
    name = "script"

    def __init__(self, w, task, rng):
        self.w, self.task, self.rng = w, task, rng
        self.reset()

    def reset(self):
        self.i = 0
        self.done = False

    def forget(self):
        pass

    def turn(self, stream, ctx, mode="any", scenario=None):
        if self.done:
            return T("<eot>")
        out = self.step(self.w.state(), stream)
        self.i += 1
        if out is None:
            self.done = True
            return T("<eot>")
        return T(out)


# ================================================================ combat
BG = ["mine stone n=24 expect: have(cobblestone)>=+24 in 3m", "mine tag:logs n=9 expect: have(tag:logs)>=+9 in 1m",
      "explore dir={d} radius=48 expect: ok in 2m", "wander radius=24 expect: ok in 1m", "wait 1m expect: ok in 1m",
      "mine coal_ore n=4 expect: have(coal)>=+4 in 2m"]
COMBAT_KITS = [{"stone_sword": 1}, {"iron_sword": 1}, {"diamond_sword": 1}, {"stone_axe": 1}, {}, {"wooden_sword": 1},
               {"iron_sword": 1, "iron_chestplate": 1}, {"stone_sword": 1, "bread": 4}, {"iron_sword": 1, "cooked_beef": 3}]


def combat_sample(rng, seed):
    kit = dict(pick(rng, COMBAT_KITS))
    kit["stone_pickaxe"] = 1
    if rng.random() < 0.5:
        kit[pick(rng, ["bread", "apple", "cooked_porkchop"])] = rng.randint(1, 6)
    n = 1 if rng.random() < 0.75 else 2
    mobs = [rng.choices(HOSTILE, [5, 3, 2, 2])[0] for _ in range(n)]
    hp = rng.choice([20, 20, 20, 16, 12, 8, 6, 5])
    return dict(family="combat", seed=seed, kit=kit, mobs=mobs, hp=hp, bg=pick(rng, BG).format(d=pick(rng, DIRS)),
                t=rng.choice([13500, 14500, 16000, 18000, 21000]), warn=pick(rng, NAMES) if rng.random() < 0.2 else None)


class Resume(Script):
    """After the guard has handled the threat: pick the interrupted work back up once, then rest."""

    def step(self, s, stream):
        if self.i == 0:
            return f"<act> {self.task['bg']}"
        return None


def combat_scenario(task):
    setup = [dict(cmd="time", t=task["t"]), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False), dict(cmd="clear_mobs"),
             dict(cmd="interrupts", hurt=True, hostile=5), dict(cmd="hp", v=task["hp"])]
    setup += [dict(cmd="give", item=k, n=v) for k, v in task["kit"].items()]
    if "iron_chestplate" in task["kit"]:
        setup.append(dict(cmd="armor", item="iron_chestplate"))
    rng = random.Random(task["seed"])

    def spawn(w):
        for m in task["mobs"]:
            spawn_near(w, m, rng, 8, 12)
    prompt = [f"<chat {task['warn']}> {pick(rng, ['attention derriere toi', 'fais gaffe y a un monstre', 'oh un {m} !']).format(m=task['mobs'][0])}"] if task["warn"] else []

    def check(s, s0, ep):
        return deaths(s) == deaths(s0) and s["hostile"] > 16
    return dict(name=f"combat_{task['seed']}", seed=task["seed"], setup=setup, post_setup=spawn,
                pre_do=[f"<act> {task['bg']}"], prompt=prompt, check=check, max_turns=12, max_sim_s=300, max_wall_s=60)


def combat_brain(w, task, rng):
    return Guard(w, Resume(w, task, rng), rng)


# ================================================================ survival
SURV = ["hungry", "hungry_chest", "hunt", "night_bed", "night_wool", "heal", "surface", "home"]


def survival_sample(rng, seed):
    kind = rng.choices(SURV, [3, 2, 2, 3, 1, 2, 2, 2])[0]
    t = dict(family="survival", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind in ("hungry", "hungry_chest", "hunt", "heal"):
        t["food"] = rng.randint(2, 8) if kind != "heal" else rng.randint(14, 20)
        t["hp"] = rng.randint(4, 9) if kind == "heal" else rng.choice([20, 20, 16, 12])
        f = pick(rng, ["bread", "cooked_beef", "apple", "cooked_porkchop", "baked_potato", "carrot"])
        t["food_item"], t["food_n"] = f, rng.randint(2, 8)
        t["animal"] = pick(rng, ["cow", "pig", "chicken", "sheep"])
        t["cook"] = rng.random() < 0.5
        t["order"] = rng.random() < 0.3
    if kind in ("night_bed", "night_wool"):
        t["t"] = rng.randint(12600, 13400)
        t["bed"] = pick(rng, ["white_bed", "red_bed", "blue_bed", "white_bed"])
    if kind == "surface":
        t["to_y"] = rng.randint(-20, 30)
    if kind == "home":
        t["dir"] = pick(rng, DIRS)
        t["night"] = rng.random() < 0.4
    return t


ORD_EAT = ["mange un truc t as plus de bouffe", "va manger", "t as faim non ? mange", "pense a manger"]
ORD_SURFACE = ["remonte a la surface", "reviens en haut", "sors de la grotte", "remonte stp", "go surface"]
ORD_HOME = ["rentre a la maison", "reviens a la base", "reviens a la maison", "rentre stp", "go base", "retourne au spawn"]
ORD_SLEEP = ["il fait nuit va dormir", "dors la nuit tombe", "pose ton lit et dors", "go dodo"]


class Survival(Script):
    def step(self, s, stream):
        k, inv, rng = self.task["kind"], s["inv"], self.rng
        res = last_line(stream, "<res>")
        if k in ("hungry", "hungry_chest", "hunt"):
            if s["food"] >= 18:
                return None
            fs = food_in(inv)
            if fs:
                return f"<think> {pick(rng, TH_EAT)}\n<act> eat food={fs[0]} expect: food>=+{min(FOODS[fs[0]], 20 - int(s['food']))} in 10s"
            cs = [c for c in chests(self.w) if any(i in FOODS for i in c["items"])]
            if cs:
                c = cs[0]
                f = max((i for i in c["items"] if i in FOODS), key=lambda i: FOODS[i])
                n = min(c["items"][f], 6)
                pre = f"<think> jai plus rien a manger, y a {FR_FOOD.get(f, f.replace('_', ' '))} dans le coffre\n"
                if self.i == 0 and rng.random() < 0.5:
                    return f"<think> plus de bouffe sur moi\n<q> find {f} in=chests"
                return pre + f"<act> seq[take {f} n={n} chest={c['ref']}; eat food={f}] expect: food>=+1 in 30s"
            raw = [i for i in ("beef", "porkchop", "chicken", "mutton") if inv.get(i)]
            if raw:
                cooked = "cooked_" + raw[0]
                if self.task["cook"] and inv.get("furnace") and inv.get("coal") and "smelt" not in res:
                    return f"<think> je cuis la viande avant\n<act> seq[place furnace; smelt {raw[0]} n={inv[raw[0]]}; eat food={cooked}] expect: food>=+4 in 1m"
                return f"<think> tant pis je mange cru\n<act> eat food={raw[0]} expect: food>=+1 in 10s"
            a = self.task["animal"]
            th = pick(rng, [f"rien a manger, je chasse {FR_MOB[a]}", "plus de bouffe, je vais chasser", f"je tape {FR_MOB[a]} pour manger"])
            return f"<think> {th}\n<act> fight #{a} expect: ok in 30s"
        if k == "heal":
            if s["hp"] >= 17.5:
                return None
            fs = food_in(inv)
            if s["food"] < 18 and fs:
                return f"<think> {pick(rng, TH_HEAL)}\n<act> eat food={fs[0]} expect: food>=+1 in 10s"
            return f"<think> {pick(rng, ['je souffle un peu pour regen', 'jattends de remonter en vie', 'pause regen'])}\n<act> wait 30s until(hp>=18) expect: hp>=+2 in 30s"
        if k in ("night_bed", "night_wool"):
            if not s["night"]:
                return None
            bed = self.task["bed"]
            if inv.get(bed):
                return f"<think> {pick(rng, ['nuit, je pose le lit et je dors', 'il fait nuit, dodo', 'je dors pour skip la nuit'])}\n<act> seq[place {bed}; sleep] expect: day in 30s"
            if inv.get(bed.replace("_bed", "_wool"), 0) >= 3:
                table = "place crafting_table; " if inv.get("crafting_table") else ""
                return f"<think> pas de lit mais jai de la laine, je men fais un\n<act> seq[{table}craft {bed}; place {bed}; sleep] expect: day in 40s"
            beds = [l for l in peek(self.w).split("\n") if re.match(r"\$b\d+ \w+_bed ", l)]
            if beds:
                return "<think> le lit est la, je dors\n<act> sleep expect: day in 30s"
            return f"<think> pas de lit, jattends le jour sans bouger\n<act> wait 10m until(day) expect: day in 10m"
        if k == "surface":
            if sees_sky(self.w):
                return None
            if "ascend" in res and not res.startswith("<res> ok"):
                d = pick(rng, DIRS)
                return f"<think> ca bloque, je mecarte un peu\n<act> strip_mine {d} len=6 expect: ok in 40s"
            return f"<think> {pick(rng, ['je remonte', 'go surface', 'je creuse vers le haut'])}\n<act> ascend expect: sky in 3m"
        if k == "home":
            home = next((p for p in s["places"] if p[0] == "home"), None)
            if home and sum((a - b) ** 2 for a, b in zip(home[1], s["pos"])) ** 0.5 < 3:
                return None
            return f"<think> {pick(rng, ['je rentre', 'retour a la base', 'go maison'])}\n<act> goto @home expect: dist(@home)<3 in 2m"
        return None

    def turn(self, stream, ctx, mode="any", scenario=None):
        t = super().turn(stream, ctx, mode, scenario)
        if self.i == 1 and "<act>" in t.text and any("<chat" in l for l in stream):
            return Turn(t.text.replace("\n<eot>", f"\n<say> {pick(self.rng, SAY_OK)}\n<eot>"), 0.0)
        return t


def survival_scenario(task):
    k, rng = task["kind"], random.Random(task["seed"] + 7)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    pre_do, prompt, post = [], [], None
    give = {}
    if k in ("hungry", "hungry_chest", "hunt", "heal"):
        setup += [dict(cmd="food", v=task["food"]), dict(cmd="hp", v=task["hp"])]
        if k in ("hungry", "heal"):
            give[task["food_item"]] = task["food_n"]
        if k == "hungry_chest":
            setup.append(dict(cmd="chest", rel=[rng.choice([-3, 3]), 0, rng.choice([-3, 3])],
                              items=[[task["food_item"], task["food_n"] + 2], ["torch", rng.randint(4, 16)]]))
        if k == "hunt":
            give["stone_sword"] = 1
            if task["cook"]:
                give.update(furnace=1, coal=2)

            def post(w, a=task["animal"]):
                for _ in range(3):
                    spawn_near(w, a, rng, 5, 12, aggro=False)
        if k == "heal":
            prompt = [f"<d> hp {task['hp']}"]
        elif task["order"]:
            prompt = [f"<chat {task['who']}> {pick(rng, ORD_EAT)}"]
        else:
            prompt = [f"<ev> hungry food {task['food']}"]
    if k in ("night_bed", "night_wool"):
        setup = [dict(cmd="time", t=task["t"]), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
        if k == "night_bed":
            give[task["bed"]] = 1
        else:
            give[task["bed"].replace("_bed", "_wool")] = 3
            give["oak_planks"] = 6
            setup.append(dict(cmd="give", item="crafting_table", n=1))
        prompt = [f"<chat {task['who']}> {pick(rng, ORD_SLEEP)}"] if rng.random() < 0.4 else ["<d> night"]
    if k == "surface":
        give["stone_pickaxe"] = 1
        pre_do = [f"<act> descend to_y={task['to_y']} expect: y<={task['to_y'] + 4} in 8m"]
        prompt = [f"<chat {task['who']}> {pick(rng, ORD_SURFACE)}"]
    if k == "home":
        setup.append(dict(cmd="mark", name="home"))
        pre_do = [f"<act> explore dir={task['dir']} radius=48 expect: ok in 2m"]
        if task["night"]:
            setup[0] = dict(cmd="time", t=12300)
            prompt = ["<d> night"]
        else:
            prompt = [f"<chat {task['who']}> {pick(rng, ORD_HOME)}"]
    setup += [dict(cmd="give", item=a, n=b) for a, b in give.items()]

    def check(s, s0, ep):
        if deaths(s) != deaths(s0):
            return False
        if k in ("hungry", "hungry_chest", "hunt"):
            return s["food"] >= 18 or s["food"] >= s0["food"] + 6
        if k == "heal":
            return s["hp"] >= 17.5
        if k in ("night_bed", "night_wool"):
            return not s["night"]
        if k == "surface":
            return sees_sky(ep.w) and s["pos"][1] > task["to_y"] + 10
        if k == "home":
            home = next(p for p in s["places"] if p[0] == "home")
            return sum((a - b) ** 2 for a, b in zip(home[1], s["pos"])) ** 0.5 < 3
    return dict(name=f"survival_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, pre_do=pre_do,
                prompt=prompt, check=check, max_turns=10, max_sim_s=900, max_wall_s=60)


def survival_brain(w, task, rng):
    return Survival(w, task, rng)


# ================================================================ storage
JUNK = ["dirt", "gravel", "granite", "diorite", "andesite", "tuff", "cobbled_deepslate", "rotten_flesh", "poisonous_potato",
        "netherrack", "sand", "flint", "wheat_seeds", "spider_eye"]          # = sim/src/actions.rs JUNK (toss_junk)
OTHER = ["string", "bone", "feather", "leather", "stick", "oak_sapling"]
VALUE = ["iron_ingot", "gold_ingot", "diamond", "coal", "redstone", "lapis_lazuli", "raw_iron", "raw_copper", "emerald",
         "oak_log", "torch", "bread", "cooked_beef", "arrow", "copper_ingot"]
TOOLS = ["stone_pickaxe", "iron_pickaxe", "iron_sword", "stone_axe", "iron_shovel", "diamond_pickaxe", "shield"]
STORE_KINDS = ["store_all", "store_filter", "store_keep", "take", "make_chest", "junk"]
FR_ITEM = {"cobblestone": ["cobble", "pierre"], "dirt": ["terre"], "iron_ingot": ["fer", "lingots de fer"], "gold_ingot": ["or"],
           "diamond": ["diams", "diamants"], "coal": ["charbon"], "redstone": ["redstone"], "oak_log": ["bois", "buches"],
           "torch": ["torches"], "bread": ["pain"], "raw_iron": ["fer brut"], "gravel": ["gravier"], "arrow": ["fleches"],
           "lapis_lazuli": ["lapis"], "emerald": ["emeraudes"], "cooked_beef": ["steak", "bouffe"], "raw_copper": ["cuivre"],
           "copper_ingot": ["lingots de cuivre"], "rotten_flesh": ["chair de zombie"], "andesite": ["andesite"]}


def fr_item(rng, item):
    return pick(rng, FR_ITEM.get(item, [item.replace("_", " ")]))


def storage_sample(rng, seed):
    kind = rng.choices(STORE_KINDS, [2, 3, 2, 3, 2, 2])[0]
    inv = {}
    for it in rng.sample(JUNK, rng.randint(1, 4)) + rng.sample(OTHER, rng.randint(0, 2)):
        inv[it] = rng.randint(3, 40)
    for it in rng.sample(VALUE, rng.randint(1, 4)):
        inv[it] = rng.randint(2, 24)
    for it in rng.sample(TOOLS, rng.randint(0, 2)):
        inv[it] = 1
    inv["cobblestone"] = inv.get("cobblestone", 0) + rng.choice([0, 0, 16, 40, 64])
    inv = {k: v for k, v in inv.items() if v}
    t = dict(family="storage", kind=kind, seed=seed, who=pick(rng, NAMES), inv=inv, chests=[])
    nch = 0 if kind == "make_chest" else rng.randint(1, 3)
    for _ in range(nch):
        t["chests"].append([[it, rng.randint(1, 30)] for it in rng.sample(VALUE + JUNK, rng.randint(0, 3))])
    if kind == "store_filter":
        t["filter"] = pick(rng, sorted(inv))
    if kind == "store_keep":
        t["keep"] = sorted(k for k in inv if k in VALUE and not protected(k) and rng.random() < 0.6) or [sorted(inv)[0]]
    if kind == "junk":                 # sometimes a junk-list item is wanted (dirt to build, sand for glass...)
        js = [k for k in inv if k in JUNK]
        t["keep"] = [pick(rng, js)] if js and rng.random() < 0.4 else []
    if kind == "take":
        c = pick(rng, range(nch))
        it = pick(rng, VALUE)
        t["chests"][c].append([it, rng.randint(4, 30)])
        t["take"], t["n"] = it, rng.choice([1, 2, 4, 5, 8, 10, 16])
        t["avail"] = sum(n for ch in t["chests"] for i, n in ch if i == it)
    if kind == "make_chest":
        t["inv"]["oak_planks"] = t["inv"].get("oak_planks", 0) + rng.choice([8, 12, 16])
        if rng.random() < 0.5:
            t["inv"]["crafting_table"] = 1
        else:
            t["inv"]["oak_planks"] += 4
    return t


def protected(item):
    """Kept by a plain `store` (no filter): weapons, armor, food, torches, tools (sim v_store)."""
    return item in WEAPON_SET or item in ARMOR_SET or item in FOOD_SET or item == "torch" or item.endswith(("_pickaxe", "_axe", "_shovel"))


def storage_order(rng, t):
    k = t["kind"]
    if k == "store_all":
        return pick(rng, ["range tout dans le coffre", "vide ton inventaire dans le coffre", "mets tout au coffre", "range ton bordel"])
    if k == "store_filter":
        x = fr_item(rng, t["filter"])
        return pick(rng, ["range ta {x} dans le coffre", "mets ta {x} au coffre", "pose la {x} dans un coffre stp", "range le {x}"]).format(x=x)
    if k == "store_keep":
        return pick(rng, ["garde tes outils et range le reste", "range tout sauf le stuff important", "fais du tri, range ce qui sert pas"])
    if k == "take":
        x = fr_item(rng, t["take"])
        return pick(rng, ["prends {n} {x} dans les coffres", "recupere {n} {x} au coffre", "va chercher {n} {x} dans le coffre stp",
                          "il te faut {n} {x}, y en a dans un coffre"]).format(n=t["n"], x=x)
    if k == "make_chest":
        return pick(rng, ["fais toi un coffre et range ta cobble", "pose un coffre et mets tout dedans", "craft un coffre et range tes trucs"])
    if k == "junk":
        o = pick(rng, ["jette les trucs inutiles", "vire la merde de ton inventaire", "fais le menage dans ton inventaire", "jette ta junk"])
        if t["keep"]:
            o += pick(rng, [" mais garde {x}", ", garde juste {x}", " sauf {x}"]).format(x=fr_item(rng, t["keep"][0]))
        return o


class Storage(Script):
    def reset(self):
        super().reset()
        self.stored = False

    def step(self, s, stream):
        t, inv, rng = self.task, s["inv"], self.rng
        k = t["kind"]
        res = last_line(stream, "<res>")
        cs = chests(self.w)
        say = f"<say> {pick(rng, SAY_OK)}\n" if self.i == 0 and rng.random() < 0.5 else ""
        if k == "take":
            got = inv.get(t["take"], 0)
            if got >= t["n"] or self.i > 4:
                return None
            if self.i and not any(c["items"].get(t["take"]) for c in cs):
                return f"<say> {pick(rng, ['y en avait que {g}', 'jai pris tout ce quil y avait, {g}', 'plus que {g} dans les coffres'])}".format(g=got)
            if self.i == 0 and rng.random() < 0.6:
                return f"<think> je regarde quel coffre en a\n{say}<q> find {t['take']} in=chests"
            c = next((c for c in cs if c["items"].get(t["take"])), None)
            if not c:
                return None
            n = min(t["n"] - got, c["items"][t["take"]])
            return f"<think> y en a dans {c['ref']}\n{say}<act> take {t['take']} n={n} chest={c['ref']} expect: have({t['take']})>=+{n} in 30s"
        if k == "junk":
            if self.i:
                return None
            keep = t["keep"]
            if keep:
                return (f"<think> je garde {keep[0].replace('_', ' ')}, le reste degage\n{say}<meta> keep {keep[0]}\n"
                        f"<act> toss_junk expect: ok in 10s")
            return f"<think> {pick(rng, ['je jette la junk', 'menage', 'je vire les trucs inutiles'])}\n{say}<act> toss_junk expect: ok in 10s"
        if k == "make_chest" and not cs:
            if "craft chest" in res and not res.startswith("<res> ok"):
                return None
            table = "place crafting_table; " if inv.get("crafting_table") else "craft crafting_table; place crafting_table; "
            return f"<think> pas de coffre, je men fais un\n{say}<act> seq[{table}craft chest; place chest] expect: ok in 30s"
        if self.stored:
            return None
        self.stored = True
        if k == "make_chest":
            return f"<think> {pick(rng, ['je range dedans', 'hop dans le coffre', 'je vide dedans'])}\n<act> store expect: ok in 30s"
        free = [c for c in cs if c["used"] < c["cap"]]
        if not free:
            return None
        c = min(free, key=lambda c: c["dist"])
        if k == "store_filter":
            return f"<think> je range la {t['filter'].replace('_', ' ')}\n{say}<act> store chest={c['ref']} filter={t['filter']} expect: have({t['filter']})==0 in 30s"
        if k == "store_keep":
            keep = [i for i in t["keep"] if inv.get(i)]
            kl = keep[0] if len(keep) == 1 else "[" + ", ".join(keep) + "]"
            return f"<think> je garde lessentiel\n{say}<act> store chest={c['ref']} keep={kl} expect: ok in 30s"
        return f"<think> {pick(rng, ['je vide tout au coffre', 'hop tout dans le coffre', 'je range'])}\n{say}<act> store chest={c['ref']} expect: ok in 30s"


def storage_scenario(task):
    rng = random.Random(task["seed"] + 11)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    setup += [dict(cmd="give", item=k, n=v) for k, v in task["inv"].items()]
    spots = [[3, 0, 3], [-3, 0, 3], [3, 0, -3], [-4, 0, -2], [5, 0, 0]]
    rng.shuffle(spots)
    for items, rel in zip(task["chests"], spots):
        setup.append(dict(cmd="chest", rel=rel, items=items))
    k = task["kind"]

    def check(s, s0, ep):
        inv, inv0 = s["inv"], s0["inv"]
        if k == "take":
            return inv.get(task["take"], 0) >= min(task["n"], task["avail"])
        if k == "store_filter":
            return inv.get(task["filter"], 0) == 0 and s["stored"].get(task["filter"], 0) >= inv0[task["filter"]]
        if k == "store_all":
            return all(protected(i) or i == s0["held"] for i in inv)
        if k == "store_keep":
            return all(i in task["keep"] or protected(i) or i == s0["held"] for i in inv) and all(inv.get(i, 0) == inv0[i] for i in task["keep"] if inv0.get(i))
        if k == "junk":
            return not any(i in JUNK and i not in task["keep"] for i in inv) and all(inv.get(i, 0) == inv0.get(i, 0) for i in inv0 if i not in JUNK or i in task["keep"])
        if k == "make_chest":
            return s["chests"] >= 1 and sum(s["stored"].values()) > 0
    return dict(name=f"storage_{k}_{task['seed']}", seed=task["seed"], setup=setup, prompt=[f"<chat {task['who']}> {storage_order(rng, task)}"],
                check=check, max_turns=8, max_sim_s=300, max_wall_s=60)


def storage_brain(w, task, rng):
    return Storage(w, task, rng)


# ================================================================ build
WOOD = ["WOOD", "WOOD", "oak_planks"]      # WOOD = planks of the nearest trees' species, resolved in post_setup
STONE = ["cobblestone", "stone_bricks", "cobblestone"]
GATHERABLE = {"oak_planks", "spruce_planks", "birch_planks", "cobblestone", "oak_log"}


def blueprint(rng, kind):
    """(name, size, prims, label) of a procedural plan."""
    w, s = pick(rng, WOOD), pick(rng, STONE)
    if kind == "hut":
        roof = pick(rng, ["gable", "hip", "gable", "flat"])
        X, Y, Z = rng.randint(5, 8), (4 if roof in ("gable", "hip") else rng.randint(4, 5)), rng.randint(5, 8)
        wall, floor = (w, s) if rng.random() < 0.65 else (s, w)
        prims = [f"palette w={wall} f={floor}", f"room w ((0,0,0),({X - 1},{Y - 1},{Z - 1})) floor=f door=south roof={roof}"]
        if rng.random() < 0.55:    # corner log pillars for depth (PERSONA.md §3)
            prims[0] += " l=oak_log"
            prims += [f"pillar l (0,0,0) h={Y}", "mirror x", "mirror z"]
        if rng.random() < 0.5:
            prims[0] += " g=glass"
            prims.append(f"window g ((0,2,{Z // 2}),(0,2,{Z // 2}))")
            prims.append(f"window g (({X - 1},2,{Z // 2}),({X - 1},2,{Z // 2}))")
        name = pick(rng, ["cabane", "hut", "maison", "abri", "cab", "chalet"])
        label = pick(rng, ["une petite cabane", "une cabane", "une petite maison", "un abri", "un petit chalet"])
        if rng.random() < 0.3:
            label += f" de {X} sur {Z}"
        return name, (X, Y + (2 if roof in ("gable", "hip") else 0), Z), prims, label
    if kind == "tower":
        S, H = rng.randint(3, 5), rng.randint(4, 6)       # the builder has no scaffolding: ~6 blocks of reach
        prims = [f"palette c={s} l=oak_log", f"hollow c ((0,0,0),({S - 1},{H - 1},{S - 1}))", f"pillar l (0,0,0) h={H}", "mirror x", "mirror z",
                 f"clear ((1,1,0),(1,2,0))"]
        if S >= 4 and H >= 5 and rng.random() < 0.5:      # upper lookout windows
            prims.append(f"clear ((1,{H - 2},{S - 1}),({S - 2},{H - 2},{S - 1}))")
        return pick(rng, ["tour", "tower", "tourelle", "guet"]), (S, H, S), prims, pick(rng, ["une tour", f"une tour de guet de {H} blocs", "une petite tour"])
    if kind == "wall":
        L, H = rng.randint(6, 14), rng.randint(2, 4)
        b = pick(rng, [s, w, "cobblestone"])
        return pick(rng, ["mur", "muret", "wall"]), (L, H, 1), [f"palette c={b}", f"wall c (0,0,0) ({L - 1},0,0) h={H}"], \
            pick(rng, ["un mur", f"un mur de {L} de long", "un petit mur"])
    X, Z = rng.randint(4, 9), rng.randint(4, 9)
    b = pick(rng, [s, w])
    return pick(rng, ["plateforme", "dalle", "sol"]), (X, 1, Z), [f"palette c={b}", f"floor c ((0,0,0),({X - 1},0,{Z - 1}))"], \
        pick(rng, ["une plateforme", f"une dalle de {X} sur {Z}", "un sol"])


def bp_text(name, size, prims):
    return f"blueprint {name} size=({size[0]},{size[1]},{size[2]}) {{ {' ; '.join(prims)} }}"


def materials(w, name, size, prims):
    c = w.clone()
    c.do(f"<meta> {bp_text(name, size, prims)}")
    out = c.do(f"<q> materials {name}")[0]
    need = {}
    for item, have, n in re.findall(r"(\w+) (\d+)/(\d+)", out):
        need[item] = int(n)
    return need


def build_sample(rng, seed):
    kind = rng.choices(["hut", "tower", "wall", "platform"], [5, 2, 2, 2])[0]
    name, size, prims, label = blueprint(rng, kind)
    return dict(family="build", kind=kind, seed=seed, who=pick(rng, NAMES), name=name, size=size, prims=prims, label=label,
                supply=rng.choices(["full", "logs", "gather"], [5, 3, 2])[0], facing=pick(rng, DIRS),
                off=[rng.choice([2, 3, -2]), rng.choice([2, 3, -3])])


ORD_BUILD = ["construis {x}", "fais {x}", "tu peux construire {x} ?", "go {x}", "build {x} stp", "jveux {x} ici"]
TH_BUILD = ["je fais un plan simple", "je dessine le plan", "plan rapide", "ok je pose un plan"]


class Builder(Script):
    def reset(self):
        super().reset()
        self.origin = None
        self.defined = False
        self.rebuilds = 0

    def missing(self, s):
        t = self.task
        need = materials(self.w, t["name"], t["size"], t["prims"])
        inv = s["inv"]
        if self.origin:     # already partly built: what remains is in the last build's note
            res = last_line(self.stream, "<res>")
            m = dict((it, int(n)) for n, it in re.findall(r"missing (\d+) (\w+)", res))
            return {k: v - inv.get(k, 0) for k, v in m.items() if v > inv.get(k, 0)}
        return {k: v - inv.get(k, 0) for k, v in need.items() if v > inv.get(k, 0)}

    def step(self, s, stream):
        t, rng, inv = self.task, self.rng, s["inv"]
        self.stream = stream
        res = last_line(stream, "<res>")
        if self.origin and res.startswith("<res> ok") and "build" in last_line(stream, "<act>"):
            tail = "\n".join(stream[-6:])
            if f"surprise built({t['name']})" not in tail or self.rebuilds >= 2:
                return None
            self.rebuilds += 1
        if not self.defined:
            self.defined = True
            say = f"<say> {pick(rng, SAY_OK)}\n" if rng.random() < 0.4 else ""
            q = f"\n<q> materials {t['name']}" if t["supply"] != "full" or rng.random() < 0.5 else ""
            return f"<think> {pick(rng, TH_BUILD)}\n{say}<meta> {bp_text(t['name'], t['size'], t['prims'])}{q}"
        miss = self.missing(s)
        if self.i > 12:
            return None
        for item, n in sorted(miss.items()):
            if item.endswith("_planks"):
                sp = item[: -len("_planks")]
                logs = inv.get(f"{sp}_log", 0)
                if logs * 4 >= n:
                    k = math.ceil(n / 4) * 4
                    return f"<think> il me manque des planches, je craft\n<act> craft {item} n={k} expect: have({item})>=+{n} in 20s"
                k = math.ceil((n - logs * 4) / 4)
                return f"<think> il me manque {n - logs * 4} planches, donc {k} buches de {sp}\n<act> {wood_act(k, sp)}"
            if item == "cobblestone":
                if not any(inv.get(p) for p in ("wooden_pickaxe", "stone_pickaxe", "iron_pickaxe")):
                    return None
                k = min(64, n)
                return f"<think> il me faut de la cobble\n<act> mine stone n={k} expect: have(cobblestone)>=+{k} in {math.ceil(k * 6 / 60) + 1}m"
            if item == "oak_log":
                return f"<think> il me faut {n} buches\n<act> {wood_act(n)}"
            return None
        p = s["pos"]
        dur = max(1, math.ceil(sum(materials(self.w, t["name"], t["size"], t["prims"]).values()) * 0.6 / 60) + 1)
        if not self.origin:
            dx, dz = t["off"]
            self.origin = [p[0] + dx, p[1] - 1, p[2] + dz]
            at = f"(~{dx},~-1,~{dz})"
            th = pick(rng, ["jai tout, je construis", "go construction", "cest parti"])
        else:
            at = "({},{},{})".format(*self.origin)
            th = "je finis la construction"
        return f"<think> {th}\n<act> build {t['name']} at={at} facing={t['facing']} expect: built({t['name']})>=100 in {dur}m"


def build_scenario(task):
    rng = random.Random(task["seed"] + 13)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None

    def post(w):
        trees = re.findall(r"^\$b\d+ (\w+)_log .* tree$", peek(w), re.M)
        sp = trees[0] if trees and trees[0] in ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak") else "oak"
        task["prims"] = [p.replace("WOOD", f"{sp}_planks").replace("l=oak_log", f"l={sp}_log") for p in task["prims"]]
        need = materials(w, task["name"], task["size"], task["prims"])
        for item, n in need.items():
            if task["supply"] == "full" or item not in GATHERABLE:
                give = n
            elif task["supply"] == "logs" and item.endswith("_planks"):
                w.setup(cmd="give", item=item.replace("_planks", "_log"), n=math.ceil(n * rng.uniform(0.4, 0.8) / 4) + 1)
                give = round(n * rng.uniform(0.2, 0.6))
            else:
                give = round(n * rng.uniform(0.3, 0.8))
            if give:
                w.setup(cmd="give", item=item, n=give)
        if task["supply"] != "full":
            w.setup(cmd="give", item="stone_pickaxe", n=1)

    def check(s, s0, ep):
        out = ep.w.clone().do(f"<act> wait 1s expect: built({task['name']})>=100 in 1s")
        return not any("surprise" in l for l in out) and task["name"] in ep.known["blueprints"]
    order = pick(rng, ORD_BUILD).format(x=task["label"])
    return dict(name=f"build_{task['kind']}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=[f"<chat {task['who']}> {order}"], check=check, max_turns=14, max_sim_s=1800, max_wall_s=90)


def build_brain(w, task, rng):
    return Builder(w, task, rng)


# ================================================================ social
SOCIAL = ["give_have", "give_get", "come", "ask_count", "ask_state", "ask_pos", "mark", "goto_mark"]
GIVE_HAVE = ["iron_ingot", "bread", "torch", "coal", "cobblestone", "oak_log", "diamond", "arrow", "cooked_beef", "oak_planks"]
GIVE_GET = {"oak_log": (4, 12), "cobblestone": (8, 24), "stick": (4, 12), "torch": (4, 8), "crafting_table": (1, 1),
            "stone_pickaxe": (1, 1), "wooden_pickaxe": (1, 1), "furnace": (1, 1)}
FR_GET = {"oak_log": ["du bois", "des buches"], "cobblestone": ["de la cobble"], "stick": ["des batons"], "torch": ["des torches"],
          "crafting_table": ["une table de craft"], "stone_pickaxe": ["une pioche en pierre"], "wooden_pickaxe": ["une pioche en bois"],
          "furnace": ["un four"]}
PLACES = {"mine": ["la mine"], "base": ["la base"], "ferme": ["la ferme"], "village": ["le village"], "spot": ["le spot"], "lac": ["le lac"]}


def social_sample(rng, seed):
    kind = rng.choices(SOCIAL, [3, 3, 2, 2, 2, 1, 2, 2])[0]
    t = dict(family="social", kind=kind, seed=seed, who=pick(rng, NAMES), pdist=rng.randint(4, 20))
    if kind == "give_have":
        t["item"] = pick(rng, GIVE_HAVE)
        t["have"] = rng.randint(4, 32)
        t["n"] = rng.randint(1, min(16, t["have"]))
    if kind == "give_get":
        t["item"] = pick(rng, sorted(GIVE_GET))
        lo, hi = GIVE_GET[t["item"]]
        t["n"] = rng.randint(lo, hi)
        t["kit"] = pick(rng, [{}, {"wooden_pickaxe": 1}, {"oak_log": 3}, {"stone_pickaxe": 1}])
    if kind in ("ask_count", "ask_state", "ask_pos"):
        t["inv"] = {it: rng.randint(1, 40) for it in rng.sample(GIVE_HAVE, 3)}
        t["item"] = pick(rng, sorted(t["inv"]))
        t["hp"], t["food"] = rng.randint(6, 20), rng.randint(6, 20)
    if kind in ("mark", "goto_mark"):
        t["place"] = pick(rng, sorted(PLACES))
        t["dir"] = pick(rng, DIRS)
    return t


def social_order(rng, t):
    k = t["kind"]
    if k == "give_have":
        return pick(rng, ["file moi {n} {x}", "donne moi {n} {x} stp", "tu peux me passer {n} {x} ?", "passe {n} {x}", "jai besoin de {n} {x}"]).format(n=t["n"], x=fr_item(rng, t["item"]))
    if k == "give_get":
        x = pick(rng, FR_GET[t["item"]])
        n = f"{t['n']} " if t["n"] > 1 and rng.random() < 0.7 else ""
        return pick(rng, ["ramene moi {n}{x}", "tu peux me trouver {n}{x} ?", "jai besoin de {n}{x}, tu me les files ?", "fais moi {n}{x} et donne les moi"]).format(n=n, x=x)
    if k == "come":
        return pick(rng, ["viens", "viens ici", "ramene toi", "viens me voir", "rejoins moi", "tp toi a moi lol non viens a pied"])
    if k == "ask_count":
        return pick(rng, ["t as combien de {x} ?", "il te reste combien de {x}", "combien de {x} sur toi ?"]).format(x=fr_item(rng, t["item"]))
    if k == "ask_state":
        return pick(rng, ["ca va ta vie ?", "t as combien de pv", "t es en forme ?", "t as faim ?"])
    if k == "ask_pos":
        return pick(rng, ["t es ou ?", "tes coords ?", "donne moi ta position", "t es ou la"])
    if k == "mark":
        return pick(rng, ["retiens cet endroit, c est {x}", "ici c est {x}, note le", "marque ici comme {x}", "souviens toi, ici c est {x}"]).format(x=PLACES[t["place"]][0])
    if k == "goto_mark":
        return pick(rng, ["va a {x}", "retourne a {x}", "go {x}", "rejoins {x}"]).format(x=PLACES[t["place"]][0])


class Social(Script):
    def reset(self):
        super().reset()
        self.sub = None
        self.gave = False

    def forget(self):
        if self.sub:
            self.sub.last = None

    def step(self, s, stream):
        t, rng, inv = self.task, self.rng, s["inv"]
        k, who = t["kind"], t["who"]
        res = last_line(stream, "<res>")
        if k in ("give_have", "give_get"):
            if self.gave:
                return None
            item, n = t["item"], t["n"]
            if inv.get(item, 0) < n:
                if k == "give_have":
                    return None
                if self.sub is None:
                    self.sub = Expert(self.w, item, n, rng=rng, label=goal_fr(item, n))
                out = self.sub.turn(stream, None).text
                if out.startswith("<say>") or out.strip() == "<eot>":
                    return None
                return out
            self.gave = True
            th = pick(rng, ["je lui file", "go je donne", "jai ce quil faut, je donne", f"je file ca a {who}"])
            say = f"\n<say> {pick(rng, ['tiens', 'voila', 'cadeau', 'tiens frero', 'et voila'])}" if rng.random() < 0.6 else ""
            return f"<think> {th}\n<act> give #player.{who} {item} n={n} expect: have({item})<=~-{n} in 30s{say}"
        if k == "come":
            if self.i:
                return None
            return f"<think> je le rejoins\n<say> {pick(rng, ['jarrive', 'jviens', 'ok jarrive', 'go'])}\n<act> come_to #player.{who} dist=2 expect: ok in 40s"
        if k == "ask_count":
            if self.i:
                return None
            n = inv.get(t["item"], 0)
            return f"<say> {pick(rng, ['jen ai {n}', '{n}', 'jai {n} {x}', 'il men reste {n}']).format(n=n, x=fr_item(rng, t['item']))}"
        if k == "ask_state":
            if self.i:
                return None
            hp, f = round(s["hp"]), round(s["food"])
            mood = "tranquille" if hp >= 16 and f >= 14 else "bof"
            return f"<say> {pick(rng, ['{m}, {hp} pv et {f} de bouffe', 'jsuis a {hp} pv, faim {f}/20', '{hp}/20 pv, {m}']).format(m=mood, hp=hp, f=f)}"
        if k == "ask_pos":
            if self.i:
                return None
            x, y, z = s["pos"]
            return f"<say> {pick(rng, ['{x} {y} {z}', 'je suis en {x} {y} {z}', 'coords {x} {y} {z}']).format(x=x, y=y, z=z)}"
        if k == "mark":
            if self.i:
                return None
            return f"<think> je note ce spot\n<meta> mark {t['place']}\n<say> {pick(rng, ['ok cest note', 'note', 'ok je retiens', 'cest retenu'])}"
        if k == "goto_mark":
            pl = next((p for p in s["places"] if p[0] == t["place"]), None)
            if pl and sum((a - b) ** 2 for a, b in zip(pl[1], s["pos"])) ** 0.5 < 3:
                return None
            if self.i > 3:
                return None
            return f"<think> go @{t['place']}\n<act> goto @{t['place']} expect: dist(@{t['place']})<3 in 2m"
        return None


def social_scenario(task):
    rng = random.Random(task["seed"] + 17)
    k = task["kind"]
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    pre_do = []
    if k == "give_have":
        setup.append(dict(cmd="give", item=task["item"], n=task["have"]))
    if k == "give_get":
        setup += [dict(cmd="give", item=a, n=b) for a, b in task["kit"].items()]
    if k in ("ask_count", "ask_state", "ask_pos"):
        setup += [dict(cmd="give", item=a, n=b) for a, b in task["inv"].items()] + [dict(cmd="hp", v=task["hp"]), dict(cmd="food", v=task["food"])]
    if k == "goto_mark":
        setup.append(dict(cmd="mark", name=task["place"]))
        pre_do = [f"<act> explore dir={task['dir']} radius=40 expect: ok in 2m"]

    def post(w):
        spawn_near(w, "player", rng, max(3, task["pdist"] - 2), task["pdist"] + 2, name=task["who"])

    def check(s, s0, ep):
        if k in ("give_have", "give_get"):
            return any(l.startswith(f"<ev> gave {task['n']} {task['item']}") for c in ep.stream for l in c.split("\n"))
        if k == "come":
            return any(e["kind"] == "player" and e["name"] == task["who"] and e["dist"] <= 3 for e in entities(ep.w))
        if k == "ask_count":
            return bool(ep.m["says"]) and str(s0["inv"].get(task["item"], 0)) in ep.m["says"][-1]
        if k == "ask_state":
            return bool(ep.m["says"]) and str(round(s0["hp"])) in ep.m["says"][-1]
        if k == "ask_pos":
            return bool(ep.m["says"]) and str(s0["pos"][0]) in ep.m["says"][-1]
        if k == "mark":
            return any(p[0] == task["place"] for p in s["places"])
        if k == "goto_mark":
            pl = next(p for p in s["places"] if p[0] == task["place"])
            return sum((a - b) ** 2 for a, b in zip(pl[1], s["pos"])) ** 0.5 < 3
    max_turns = 40 if k == "give_get" else 6
    return dict(name=f"social_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, pre_do=pre_do,
                prompt=[f"<chat {task['who']}> {social_order(rng, task)}"], check=check, max_turns=max_turns,
                max_sim_s=1800, max_wall_s=90, after_success=k not in ("ask_count", "ask_state", "ask_pos", "mark"))


def social_brain(w, task, rng):
    return Social(w, task, rng)


# ================================================================ multi: several orders (one message, or a second one mid-way)
MULTI_GOALS = {"wooden_pickaxe": (1, 1), "stone_pickaxe": (1, 1), "crafting_table": (1, 1), "furnace": (1, 1), "torch": (4, 8),
               "oak_log": (4, 12), "cobblestone": (8, 24), "coal": (2, 6), "stick": (4, 8), "chest": (1, 1), "stone_sword": (1, 1),
               "stone_axe": (1, 1), "iron_ingot": (1, 3)}
FR_MULTI = {"wooden_pickaxe": "une pioche en bois", "stone_pickaxe": "une pioche en pierre", "crafting_table": "une table de craft",
            "furnace": "un four", "torch": "{n} torches", "oak_log": "{n} buches", "cobblestone": "{n} de cobble", "coal": "{n} charbons",
            "stick": "{n} batons", "chest": "un coffre", "stone_sword": "une epee en pierre", "stone_axe": "une hache en pierre",
            "iron_ingot": "{n} lingots de fer"}
FR_MULTI_1 = {"iron_ingot": "un lingot de fer", "coal": "un charbon"}
JOIN = ["{a} puis {b}", "{a} et {b}", "{a}, et apres {b}", "dabord {a} ensuite {b}", "{a} + {b} stp"]
LATER = ["ah et aussi {b}", "au fait fais moi {b} aussi", "et apres ca {b} stp", "oublie pas {b} aussi"]


def multi_sample(rng, seed):
    a, b = rng.sample(sorted(MULTI_GOALS), 2)
    na, nb = rng.randint(*MULTI_GOALS[a]), rng.randint(*MULTI_GOALS[b])
    return dict(family="multi", seed=seed, who=pick(rng, NAMES), goals=[[a, na], [b, nb]], mode=rng.choice(["one", "one", "later"]),
                later_turn=rng.randint(1, 3), kit=pick(rng, [{}, {}, {"oak_log": 4}, {"wooden_pickaxe": 1}, {"stone_pickaxe": 1, "coal": 3}]))


def multi_text(t, i):
    g, n = t["goals"][i]
    return FR_MULTI_1[g] if n == 1 and g in FR_MULTI_1 else FR_MULTI[g].format(n=n)


class Multi(Script):
    """Goals in order; each one played by the v0 Expert. The done-<say> comes only after the last known goal."""

    def reset(self):
        super().reset()
        self.k = 0
        self.ex = None
        self.acks = 0

    def forget(self):
        if self.ex:
            self.ex.last = None

    def known(self, stream):
        return 2 if self.task["mode"] == "one" or any(l.startswith("<chat") for l in stream[-6:] if "aussi" in l or "apres" in l or "oublie" in l) \
            or sum(l.startswith("<chat") for c in stream for l in c.split("\n")) >= 2 else 1

    def step(self, s, stream):
        t, rng = self.task, self.rng
        known = self.known(stream)
        ack = ""
        if known == 2 and self.acks == 0 and t["mode"] == "later":
            self.acks = 1
            ack = f"<say> {pick(rng, ['ok je note', 'ca marche, apres ca', 'ok jfais ca apres', 'yes'])}\n"
        while self.k < known:
            g, n = t["goals"][self.k]
            if self.ex is None:
                self.ex = Expert(self.w, g, n, rng=rng, label=multi_text(t, self.k), reserve=dict(t["goals"][: self.k]))
            out = self.ex.turn(stream, None).text
            if out.startswith("<say>"):
                self.k += 1
                self.ex = None
                if self.k < known:
                    continue
                if self.k == known and known == 2:
                    return ack + f"<say> {pick(rng, ['cest bon jai tout', 'fini, jai les deux', 'voila tout est fait', 'ok tout est fait'])}"
                if known == 1:
                    return ack + out.replace("\n<eot>", "")
            if out.strip() == "<eot>":
                return None
            return ack + out.replace("\n<eot>", "")
        return None


def multi_scenario(task):
    rng = random.Random(task["seed"] + 19)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    setup += [dict(cmd="give", item=a, n=b) for a, b in task["kit"].items()]
    first = multi_text(task, 0)
    if task["mode"] == "one":
        order = pick(rng, JOIN).format(a=first, b=multi_text(task, 1))
    else:
        order = pick(rng, ["fais moi {a}", "ramene {a}", "jveux {a}", "{a} stp"]).format(a=first)
    inject = None
    if task["mode"] == "later":
        sent = []

        def inject(ep, w):
            if not sent and ep.m["turns"] >= task["later_turn"]:
                sent.append(1)
                return [f"<chat {task['who']}> {pick(rng, LATER).format(b=multi_text(task, 1))}"]
            return []

    def check(s, s0, ep):
        inv = canon_inv(s["inv"])
        got = all(inv.get(canon(g), 0) >= n for g, n in task["goals"])
        return got and (task["mode"] == "one" or ep.m["turns"] > task["later_turn"])
    return dict(name=f"multi_{task['seed']}", seed=task["seed"], setup=setup, prompt=[f"<chat {task['who']}> {order}"], inject=inject,
                check=check, max_turns=60, max_sim_s=3600, max_wall_s=120, max_idle=3)


def multi_brain(w, task, rng):
    return Multi(w, task, rng)


# ================================================================ get_danger: v0 goals with monsters on
def get_danger_sample(rng, seed):
    from gen import sample_task
    t = sample_task(rng, seed)
    t.update(family="get_danger", t=rng.choice([13000, 14000, 16000, 18000, 1000]), weapon=rng.random() < 0.6)
    if t["item"] == "diamond":
        t["item"], t["n"], t["label"], t["order"] = "iron_pickaxe", 1, "une pioche en fer", rng.choice(["fais une pioche en fer", "go pioche en fer"])
    return t


def get_danger_scenario(task):
    from gen import scenario
    sc = scenario(task, max_turns=60)
    sc["setup"] = [dict(cmd="time", t=task["t"]), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=True),
                   dict(cmd="interrupts", hurt=True, hostile=5)] + [c for c in sc["setup"] if c["cmd"] == "give"]
    if task["weapon"]:
        sc["setup"].append(dict(cmd="give", item="stone_sword", n=1))
    rng = random.Random(task["seed"] + 23)

    def post(w):
        for _ in range(rng.randint(0, 2)):
            spawn_near(w, rng.choice(["zombie", "skeleton", "spider"]), rng, 12, 20, aggro=False)
    inner = sc["check"]
    sc["check"] = lambda s, s0, ep: inner(s, s0, ep) and deaths(s) == deaths(s0)
    sc.update(post_setup=post, name=f"get_danger_{task['item']}_{task['seed']}", max_wall_s=120)
    return sc


def get_danger_brain(w, task, rng):
    return Guard(w, Expert(w, task["item"], task["n"], rng=rng, label=task.get("label")), rng)


FAMILIES = {
    "combat": (3, combat_sample, combat_scenario, combat_brain),
    "survival": (3, survival_sample, survival_scenario, survival_brain),
    "storage": (3, storage_sample, storage_scenario, storage_brain),
    "build": (3, build_sample, build_scenario, build_brain),
    "social": (3, social_sample, social_scenario, social_brain),
    "multi": (2, multi_sample, multi_scenario, multi_brain),
    "get_danger": (2, get_danger_sample, get_danger_scenario, get_danger_brain),
}

from diversity import DIVERSITY_FAMILIES  # noqa: E402
from priority1 import PRIORITY1_FAMILIES  # noqa: E402
from priority2 import PRIORITY2_FAMILIES  # noqa: E402
from priority3 import PRIORITY3_FAMILIES  # noqa: E402

FAMILIES.update(DIVERSITY_FAMILIES)
FAMILIES.update(PRIORITY1_FAMILIES)
FAMILIES.update(PRIORITY2_FAMILIES)
FAMILIES.update(PRIORITY3_FAMILIES)
from life import LIFE_FAMILIES  # noqa: E402

FAMILIES.update(LIFE_FAMILIES)

# Data v3c (2026-11-20): `life` split into themed modules (one per Codex agent), each exporting FAMILIES = {"life_<x>": ...}.
import importlib  # noqa: E402

LIFE_GROUPS = ["life_farm", "life_animals", "life_village", "life_stations", "life_tools", "life_social"]
for _m in LIFE_GROUPS:
    try:
        FAMILIES.update(importlib.import_module(_m).FAMILIES)
    except ModuleNotFoundError as _e:
        if _e.name != _m:
            raise
