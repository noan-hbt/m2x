"""Exact expert for "get N of ITEM" tasks — produces data only, never plays for M2X (design §5.3).

Closed loop: every turn it reads the simulator state (privileged: the expert may peek), expands the recipe tree
against the current inventory and emits the next step as one <act> (a gathering action, or a seq of
crafts/places/smelts). Failures and partial yields are handled by re-planning on the next turn.

    from expert import Expert, plan
    steps = plan({"oak_log": 3}, "stone_pickaxe", 1)      # [('gather','LOG',..), ('craft','PLANKS',..), ...]
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from brains import Brain, Turn  # noqa: E402

MC = json.load(open(os.path.join(ROOT, "sim", "data", "mc.json")))
FR_NAMES = json.load(open(os.path.join(ROOT, "sim", "data", "fr_names.json"), encoding="utf-8"))
CANON_FR = {"LOG": "buches", "PLANKS": "planches", "COBBLE": "cobble"}
SHORT_FR = {"stick": "batons", "iron_ingot": "lingots de fer", "gold_ingot": "lingots dor", "coal": "charbon",
            "raw_iron": "fer brut", "copper_ingot": "lingots de cuivre", "diamond": "diams", "string": "ficelle",
            "redstone": "redstone", "leather": "cuir", "sand": "sable", "glass": "verre", "flint": "silex"}


def fr(item):
    """Short French name as players type it (no accents)."""
    import unicodedata
    if item in CANON_FR:
        return CANON_FR[item]
    if item.startswith("tag:"):
        return CANON_FR.get(item[4:].upper().rstrip("S"), item[4:])
    t = SHORT_FR.get(item) or FR_NAMES.get(item, item.replace("_", " ")).lower()
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
COMMON = {"crafting_table", "stick", "PLANKS", "wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "furnace", "chest",
          "torch", "stone_sword", "iron_sword", "iron_ingot", "coal", "COBBLE", "glass", "bucket", "stone_axe"}
ITEMS = {i["name"] for i in MC["items"]}


# ---------------------------------------------------------------- canonical items (wood species, cobble variants)
def canon(item):
    if item.endswith("_log") and not item.startswith("stripped_"):
        return "LOG"
    if item.endswith("_planks"):
        return "PLANKS"
    if item in ("cobblestone", "cobbled_deepslate", "blackstone"):
        return "COBBLE"
    return item


def canon_inv(inv):
    v = {}
    for k, n in inv.items():
        c = canon(k)
        v[c] = v.get(c, 0) + n
    return v


RECIPES = {}   # canon out -> list of (inputs {canon: n}, out_n, table)
for r in MC["recipes"]:
    if r["n"] <= 0 or r["out"] == "air":
        continue
    out = canon(r["out"])
    ins = {}
    for i, c in r["in"]:
        ins[canon(i)] = ins.get(canon(i), 0) + c
    entry = (ins, r["n"], r["table"])
    if entry not in RECIPES.setdefault(out, []):
        RECIPES[out].append(entry)
RECIPES["PLANKS"] = [({"LOG": 1}, 4, False)]

SMELT = {"iron_ingot": "raw_iron", "gold_ingot": "raw_gold", "copper_ingot": "raw_copper", "glass": "sand",
         "stone": "COBBLE", "charcoal": "LOG", "smooth_stone": "stone"}
for _src, _out, _food, _ore in MC["smelt"]:      # every other furnace recipe (cooked food, brick, dyes...), one source
    if _ore or canon(_out) in SMELT or "stripped_" in _src or _src.endswith("_wood"):
        continue
    SMELT[canon(_out)] = canon(_src)

PICK_TIER = {"wooden_pickaxe": 1, "golden_pickaxe": 1, "stone_pickaxe": 2, "copper_pickaxe": 2,
             "iron_pickaxe": 3, "diamond_pickaxe": 4, "netherite_pickaxe": 4}
TIER_PICK = {1: "wooden_pickaxe", 2: "stone_pickaxe", 3: "iron_pickaxe"}

# canon item -> (block to mine or None for logs (any species), pickaxe tier, items per block/tree, seconds per unit, min depth y)
SOURCES = {
    "LOG": (None, 0, 4, 25, None),
    "COBBLE": ("stone", 1, 1, 6, None),
    "coal": ("coal_ore", 1, 1, 20, None),
    "raw_iron": ("iron_ore", 2, 1, 30, None),
    "raw_copper": ("copper_ore", 2, 3, 30, None),
    "raw_gold": ("gold_ore", 3, 1, 45, None),
    "diamond": ("diamond_ore", 3, 1, 60, -50),
    "sand": ("sand", 0, 1, 8, None),
    "redstone": ("redstone_ore", 3, 4, 30, 10),
    "lapis_lazuli": ("lapis_ore", 2, 6, 30, None),
    "gravel": ("gravel", 0, 1, 6, None),
    "flint": ("gravel", 0, 0.1, 6, None),       # 10 % drop: mine ~10 gravel per flint
    "dirt": ("dirt", 0, 1, 4, None),
}
# animal drops: canon item -> (mob, mean drops per kill); hostile drops (string, bone, gunpowder) need night/caves,
# they are planned only with Planner(hostile=True)
HUNT = {}
for _m in MC["mobs"]:
    _name, _hostile, _drops = _m[0], _m[4], _m[5]
    for _it, _lo, _hi in _drops:
        _mean = (_lo + _hi) / 2
        if _mean > 0 and (_it not in HUNT or HUNT[_it][1] < _mean):
            HUNT[_it] = (_name, _mean, _hostile)
PREFER = ["COBBLE", "PLANKS", "LOG", "stick", "iron_ingot", "coal"]   # recipe inputs we like (cheap, common)


class Unplannable(Exception):
    pass


def tier(vinv):
    return max([PICK_TIER[p] for p in PICK_TIER if vinv.get(p, 0) > 0], default=0)


def recipe_cost(ins):
    """Lower = better: unknown inputs are expensive, preferred ones cheap."""
    c = 0
    for i, n in ins.items():
        if i in PREFER:
            c += PREFER.index(i)
        elif i in SOURCES or i in SMELT or i in RECIPES:
            c += 20
        else:
            c += 1000
    return c


class Planner:
    def __init__(self, inv, stations=(), y=64, hostile=False):
        self.hostile = hostile
        self.making = []                    # items being expanded (cycle guard: iron_block -> iron_ingot -> ...)
        self.v = canon_inv(inv)
        self.stations = set(stations)       # stations known within reach ("crafting_table", "furnace")
        self.y = y
        self.steps = []
        self.depth = 0

    def station(self, name):
        if name in self.stations:
            return
        self.need(name, 1)
        self.steps.append(("place", name, 1))
        self.stations.add(name)

    def tool(self, t):
        if tier(self.v) >= t:
            return
        p = TIER_PICK[t]
        self.need(p, 1)
        self.v[p] = self.v.get(p, 0) + 1     # a tool is kept, not consumed

    def need(self, item, n):
        """Make the virtual inventory hold n of item, then consume them."""
        self.depth += 1
        if self.depth > 40:
            raise Unplannable(f"recursion on {item}")
        have = self.v.get(item, 0)
        if have >= n:
            self.v[item] = have - n
            self.depth -= 1
            return
        rem = n - have
        self.v[item] = 0
        if item in self.making:
            raise Unplannable(f"cycle on {item}")
        self.making.append(item)
        try:
            self._make(item, rem)
        finally:
            self.making.pop()
        self.depth -= 1

    def _snap(self):
        return dict(self.v), list(self.steps), set(self.stations), self.y

    def _restore(self, s):
        self.v, self.steps, self.stations, self.y = dict(s[0]), list(s[1]), set(s[2]), s[3]

    def _make(self, item, rem):
        """Try every way to get `rem` of item (cheapest first); backtrack on cycles / missing sources."""
        ways = []
        if item in SOURCES:              # raw resources are mined, never crafted back from storage blocks
            ways.append(("gather", None))
        if item in HUNT and (self.hostile or not HUNT[item][2]):
            ways.append(("hunt", None))
        if item in SMELT:
            ways.append(("smelt", SMELT[item]))
        if item in RECIPES and item not in SOURCES:
            for r in sorted(RECIPES[item], key=lambda r: recipe_cost(r[0])):
                ways.append(("craft", r))
        if not ways:
            raise Unplannable(f"no way to get {item}")
        err = None
        for kind, arg in ways:
            snap, depth = self._snap(), self.depth
            try:
                if kind == "gather":
                    self.gather(item, rem)
                elif kind == "hunt":
                    self.steps.append(("hunt", item, rem))
                elif kind == "smelt":
                    self.need(arg, rem)
                    self.fuel(rem)
                    self.station("furnace")
                    self.steps.append(("smelt", arg, rem))
                else:
                    ins, out_n, table = arg
                    k = math.ceil(rem / out_n)
                    for i, c in ins.items():
                        self.need(i, c * k)
                    if table:
                        self.station("crafting_table")
                    self.steps.append(("craft", item, k * out_n))
                    self.v[item] = self.v.get(item, 0) + k * out_n - rem
                return
            except Unplannable as e:
                self._restore(snap)
                self.depth = depth
                err = e
        raise err

    def fuel(self, n):
        k = math.ceil(n / 8)
        for f in ("coal", "charcoal"):
            if self.v.get(f, 0) >= k:
                self.need(f, k)
                return
        self.need("PLANKS", math.ceil(n / 1.5))

    def gather(self, item, n):
        block, t, per, _, min_y = SOURCES[item]
        if t:
            self.tool(t)
        if min_y is not None and self.y > min_y:
            self.steps.append(("descend", min_y - 4, 1))
            self.y = min_y - 4
        self.steps.append(("gather", item, n))


def plan(inv, item, n, stations=(), y=64, hostile=False):
    p = Planner(inv, stations, y, hostile)
    p.need(canon(item), n)
    return p.steps


# ---------------------------------------------------------------- steps -> DSL
WOOD_SPECIES = ["pale_oak", "dark_oak", "oak", "birch", "spruce", "jungle", "acacia", "mangrove", "cherry", "bamboo"]


def wood_of(item):
    for w in WOOD_SPECIES:
        if item.startswith(w + "_"):
            return w
    return None


def species(inv, suffix, prefer=None):
    """Wood species the bot actually holds as `suffix` (_log to craft planks, _planks for wooden ingredients; the
    goal's species first, then the most held)."""
    held = {}
    for k, n in inv.items():
        if k.endswith(suffix) and not k.startswith("stripped_"):
            w = wood_of(k)
            if w:
                held[w] = held.get(w, 0) + n
    if prefer and held.get(prefer):
        return prefer
    return max(held, key=held.get) if held else (prefer or "oak")


def wood_act(n, species=None):
    """Logs are mined like any block (`chop` is deprecated since 2026-11-19): exactly the logs needed, no more."""
    n = max(1, min(16, int(n)))
    what = f"{species.removesuffix('_log')}_log" if species else "tag:logs"
    t = 4 * n + 20
    dur = f"{math.ceil(t / 60)}m" if t > 90 else f"{t}s"
    return f"mine {what} n={n} expect: have({what})>=+{n} in {dur}"


def act_gather(item, n, rng):
    block, _, per, sec, _ = SOURCES[item]
    if item == "LOG":
        return wood_act(n)
    k = max(1, min(16, math.ceil(n / per)))
    got = "cobblestone" if item == "COBBLE" else item
    exp = max(1, int(min(n, k * per))) if item != "raw_copper" else k * 2
    t = k * sec + 30
    dur = f"{math.ceil(t / 60)}m" if t > 90 else f"{t}s"
    return f"mine {block} n={k} expect: have({got})>=+{exp} in {dur}"


def stmt(step, inv, goal=None):
    kind, item, n = step
    if kind == "craft":
        prefer = wood_of(goal or "")
        name = f"{species(inv, '_log', prefer)}_planks" if item == "PLANKS" else item
        w = wood_of(name)
        if w and item != "PLANKS" and name != goal:     # wooden slab / fence... as an ingredient: any species works
            sp = species(inv, "_planks", prefer) if any(k.endswith("_planks") for k in inv) else species(inv, "_log", prefer)
            name = sp + name[len(w):]
        return (f"craft {name} n={n}" if n > 1 else f"craft {name}"), 0.5 * n + 3
    if kind == "place":
        return f"place {item}", 4
    if kind == "smelt":
        src = "cobblestone" if item == "COBBLE" else (f"{species(inv, '_log')}_log" if item == "LOG" else item)
        return f"smelt {src} n={n}", 10 * n + 10
    raise ValueError(kind)


def product(step, inv):
    kind, item, n = step
    if kind == "smelt":
        out = next(o for o, s in SMELT.items() if s == item)
        return out, n
    if kind == "craft":
        return ("tag:planks" if item == "PLANKS" else item), n
    return None, 0


FR = {"LOG": "du bois", "COBBLE": "de la pierre", "coal": "du charbon", "raw_iron": "du fer", "raw_copper": "du cuivre",
      "raw_gold": "de lor", "diamond": "des diams", "sand": "du sable", "redstone": "de la redstone",
      "lapis_lazuli": "du lapis", "gravel": "du gravier", "flint": "du silex", "dirt": "de la terre"}
THINK_GATHER = ["faut {fr} pour {goal}", "il me manque {fr}", "jai pas assez, faut {fr}", "dabord {fr}",
                "pour {goal} il me faut {fr}", "je vais chercher {fr}"]
MOB_ART = {"cow": "une vache", "pig": "un cochon", "sheep": "un mouton", "chicken": "une poule", "rabbit": "un lapin",
           "spider": "une araignee", "skeleton": "un squelette", "zombie": "un zombie", "creeper": "un creeper"}
THINK_HUNT = ["faut du {fr}, je vais chercher {amob}", "{amob} pour avoir du {fr}", "il me faut du {fr}, je chasse",
              "{fr} pour {goal}, je tape {amob}", "{amob} juste la, cest du {fr}"]
THINK_NO_MOB = ["pas de {mob} en vue, je vais voir plus loin", "rien comme {mob} par ici, je bouge", "faut trouver {amob}, jexplore",
                "pour le {fr} faut {amob}, y en a pas ici"]
THINK_CRAFT = ["jai tout ce quil faut, je craft", "ok je peux faire {goal}", "go craft", "bon je fabrique"]
# grounded craft thoughts: {ins} = ingredients actually held, {out} = what this batch makes, {k} = steps in the batch
THINK_CRAFT_G = ["jai {ins}, ca suffit pour {out}", "avec {ins} je fais {out}", "{ins} sur moi, je passe a {out}",
                 "ok {ins}, je lance {out}", "tout est la ({ins}), je craft {out}", "{ins} : de quoi faire {out}"]
THINK_CRAFT_SEQ = ["{k} crafts daffilee jusqua {out}", "je fais tout dun coup : {chain}", "{chain}, dans lordre",
                   "jenchaine {chain}"]
THINK_GATHER_G = ["pour {goal} il me manque {n} {x}", "jai {have} {x}, il en faut {need}, je vais en chercher",
                  "faut encore {n} {x} pour {goal}", "{n} {x} et je pourrai continuer", "pas assez de {x} ({have}/{need})"]
THINK_ASK_RECIPE = ["cest quoi deja la recette de {x} ? je verifie", "je sais plus trop ce quil faut pour {x}, je regarde",
                    "{x}... faut quoi deja ? je check la recette", "avant de foncer je regarde la recette de {x}"]
THINK_DESCEND = ["les diams cest en bas, je descends", "faut descendre vers y -54", "je creuse vers le fond"]
SAY_DONE = ["cest bon jai {goal}", "voila {goal}", "fini, jai {goal}", "tiens cest fait", "ok cest fait"]


def goal_fr(item, n):
    return item.replace("_", " ") if n == 1 else f"{n} {item.replace('_', ' ')}"


ORE_Y = {"coal": 40, "raw_iron": 16, "raw_copper": 40, "raw_gold": -16, "diamond": -54, "redstone": -54, "lapis_lazuli": 0}
THINK_RETRY = {
    "no_path": ["pas de chemin, je tente autrement", "ca passe pas, autre plan", "bloqué, je fais autrement"],
    "no_target_known": ["rien par ici, je bouge", "trouve rien ici, je vais voir ailleurs", "y en a pas autour, je cherche plus loin"],
    "": ["bon ca marche pas comme ca", "rate, je fais autrement", "ca a foiré, autre plan"],
}
THINK_ROOM = ["pas de place pour poser, je creuse un peu", "trop serré ici, je fais de la place"]
DIRS = ["north", "south", "east", "west"]


def res_cause(res):
    for c in ("no_path", "no_target_known"):
        if c in res:
            return c
    return ""


def last_res(stream):
    for l in reversed(stream):
        if l.startswith("<res>") and not l.startswith("<res> q"):
            return l
    return ""


def without(inv, reserve):
    """Inventory minus reserved items (canonical: reserving LOG takes from any log species)."""
    if not reserve:
        return inv
    inv = dict(inv)
    for item, n in reserve.items():
        c = canon(item)
        for k in sorted(inv):
            if n <= 0:
                break
            if canon(k) == c:
                d = min(n, inv[k])
                inv[k] -= d
                n -= d
        inv = {k: v for k, v in inv.items() if v > 0}
    return inv


class Expert(Brain):
    """Brain that plays one 'get N ITEM' goal with the exact planner. Needs the World (privileged state).
    Closed loop: re-plans every turn from the real inventory; after a failed gathering action it switches to a
    fallback (explore for trees/stone, descend + branch mine for ores), which is useful recovery data."""
    name = "expert"

    def __init__(self, world, item, n, rng=None, max_seq=6, label=None, max_fail=10, reserve=None, ask_p=0.3):
        self.ask_p = ask_p
        self.max_hunt_explores = 4
        self.w, self.item, self.n = world, item, n
        self.reserve = reserve or {}     # items already promised (earlier goals of the same order): never spent
        self.label = label
        self.rng = rng or random.Random(0)
        self.max_seq, self.max_fail = max_seq, max_fail
        self.reset()

    def reset(self):
        self.tables = []      # (station, pos) actually placed by us
        self.pending = None   # (placed count before, [stations], pos) of the last emitted seq
        self.last = None      # last emitted gathering item
        self.fails = 0
        self.ladder = -1
        self.heading = self.rng.randrange(4)
        self.asked = False
        self.hunt_explores = 0   # keep one search direction; turn only when blocked (no N/S/E/W tour)

    def turn_if_blocked(self):
        if self.cause == "no_path":
            self.heading = (self.heading + self.rng.choice((1, 3))) % 4
        return DIRS[self.heading]

    def have(self, inv):
        return canon_inv(inv).get(canon(self.item), 0) if canon(self.item) != self.item else inv.get(self.item, 0)

    def near_stations(self, pos):
        return {s for s, p in self.tables if sum((a - b) ** 2 for a, b in zip(p, pos)) ** 0.5 <= 20}

    def observe(self, stream, s):
        """Book-keeping from the previous action's outcome."""
        if self.pending:
            before, names, pos = self.pending
            for name in names[: max(0, s["placed"] - before)]:   # stations placed in order; the rest failed
                self.tables.append((name, pos))
            self.pending = None
        res = last_res(stream)
        act = next((l for l in reversed(stream) if l.startswith("<act> ")), "")
        gained = " +" in res or "| +" in res
        ok = res.startswith("<res> ok") and (not act.startswith(("<act> mine ", "<act> chop ")) or gained)
        self.cause = res_cause(res)
        self.no_room = "no free spot" in res
        if self.cause == "no_path" and act.startswith(("<act> seq[", "<act> craft ", "<act> smelt ")):
            self.tables.clear()          # our station is unreachable from here: plan to place a new one
        if self.last is not None:
            self.fails = 0 if ok else self.fails + 1

    def fallback(self, item, y):
        """Alternative to a gathering action that just failed; each new failure moves down the ladder."""
        self.ladder += 1
        k, d = self.ladder, self.turn_if_blocked()
        if item in ("LOG", "sand") and not self.sky:
            if self.cause == "tool_too_weak":
                places = [p[0] for p in self.w.state().get("places", [])]
                if "home" in places:
                    return "goto @home expect: dist(@home)<6 in 3m"
                return f"explore dir={d} radius=32 expect: ok in 2m"
            return "ascend expect: sky in 3m"
        if item in ("LOG", "COBBLE", "sand"):
            opts = [f"explore dir={d} radius=48 expect: ok in 2m", f"explore dir={d} radius=64 expect: ok in 3m",
                    "explore radius=64 expect: ok in 3m"]
            return opts[k % len(opts)]
        target = ORE_Y.get(item, 16)
        opts = []
        if y > target + 6:
            opts.append(f"descend to_y={target} expect: y<={target + 4} in 5m")
        if item == "diamond":
            return [f"strip_mine {d} len=24 expect: ok in 2m", f"branch_mine len=40 y={y} expect: have(diamond)>=+1 in 6m",
                    f"strip_mine {DIRS[(k + 1) % 4]} len=32 expect: ok in 2m"][k % 3]
        opts += [f"strip_mine {d} len=12 expect: ok in 1m", f"branch_mine len=40 y={y} expect: have({item})>=+1 in 6m",
                 f"strip_mine {DIRS[(k + 2) % 4]} len=8 expect: ok in 1m"]
        return opts[k % len(opts)]

    def turn(self, stream, ctx, mode="any", scenario=None):
        s = self.w.state()
        inv, pos = without(s["inv"], self.reserve), s["pos"]
        self.sky = pos[1] >= 60
        self.observe(stream, s)
        g = self.label or goal_fr(self.item, self.n)
        if self.have(inv) >= self.n:
            self.last = None
            return Turn(f"<say> {self.rng.choice(SAY_DONE).format(goal=g)}\n<eot>", 0.0)
        if self.fails >= self.max_fail:
            return Turn("<eot>", 0.0)
        if not self.asked and canon(self.item) not in COMMON and self.rng.random() < self.ask_p \
                and not any(l.startswith("<res q>") for l in stream):
            self.asked = True
            th = self.rng.choice(THINK_ASK_RECIPE).format(x=fr(self.item))
            return Turn(f"<think> {th}\n<q> recipe {self.item}", 0.0)
        try:
            steps = plan(inv, self.item, self.n, self.near_stations(pos), pos[1])
        except Unplannable:
            return Turn("<eot>", 0.0)
        if not steps:
            return Turn("<eot>", 0.0)
        first = steps[0]
        if first[0] == "hunt":
            item = first[1]
            mob = HUNT[item][0]
            seen = any(l.startswith("$e") and l.split()[1:2] == [mob] for l in self.w.obs().split("\n"))
            if not seen or (self.fails and self.last == ("hunt", item)):
                self.last = ("hunt", item)
                self.hunt_explores += 1
                if self.hunt_explores > self.max_hunt_explores:          # no such animal around: give up (episode dropped), no wandering data
                    return Turn("<eot>", 0.0)
                think = (self.rng.choice(THINK_RETRY[self.cause]) if self.fails and self.cause
                         else self.rng.choice(THINK_NO_MOB).format(mob=MOB_ART.get(mob, " " + fr(mob)).split(" ", 1)[1], amob=MOB_ART.get(mob, fr(mob)), fr=fr(item)))
                d = self.turn_if_blocked()
                r = self.rng.choice((48, 64, 64, 96))
                return Turn(f"<think> {think}\n<act> explore dir={d} radius={r} expect: ok in 2m\n<eot>", 0.0)
            self.last = ("hunt", item)
            think = self.rng.choice(THINK_HUNT).format(fr=fr(item), mob=MOB_ART.get(mob, " " + fr(mob)).split(" ", 1)[1], amob=MOB_ART.get(mob, fr(mob)), goal=g)
            return Turn(f"<think> {think}\n<act> fight #{mob} expect: have({item})>=+1 in 40s\n<eot>", 0.0)
        if first[0] == "gather":
            item = first[1]
            if self.fails and self.last == item:
                think = self.rng.choice(THINK_RETRY[self.cause])
                return Turn(f"<think> {think}\n<act> {self.fallback(item, pos[1])}\n<eot>", 0.0)
            self.last = item
            total = sum(st[2] for st in steps if st[0] == "gather" and st[1] == item)
            have = canon_inv(inv).get(item, 0)
            if self.rng.random() < 0.7:
                think = self.rng.choice(THINK_GATHER_G).format(goal=g, n=math.ceil(total), x=fr(item), have=have,
                                                               need=have + math.ceil(total))
            else:
                think = self.rng.choice(THINK_GATHER).format(fr=FR.get(item, item), goal=g)
            act = act_gather(item, total, self.rng)
            if item == "LOG" and wood_of(self.item) in ("oak", "birch", "spruce"):
                act = wood_act(total, wood_of(self.item))
            return Turn(f"<think> {think}\n<act> {act}\n<eot>", 0.0)
        if self.no_room and self.fails:          # a place failed for lack of room: dig a small room
            self.last = "room"
            return Turn(f"<think> {self.rng.choice(THINK_ROOM)}\n<act> strip_mine {self.rng.choice(DIRS)} len=3 expect: ok in 30s\n<eot>", 0.0)
        self.last = first[0]
        if first[0] == "descend":
            y = first[1]
            if self.fails and self.last == "descend":     # blocked (cave below): move sideways, then retry
                self.ladder += 1
                self.last = "descend_side"
                d = DIRS[self.ladder % 4]
                return Turn(f"<think> {self.rng.choice(THINK_RETRY[''])}\n<act> strip_mine {d} len=10 expect: ok in 1m\n<eot>", 0.0)
            return Turn(f"<think> {self.rng.choice(THINK_DESCEND)}\n<act> descend to_y={y} expect: y<={y + 4} in 8m\n<eot>", 0.0)
        prefix = []
        for st in steps:
            if st[0] not in ("craft", "place", "smelt"):
                break
            prefix.append(st)
        merged = []                          # all planks / sticks of this batch in one craft, first
        for it in ("PLANKS", "stick"):
            k = sum(st[2] for st in prefix if st[0] == "craft" and st[1] == it)
            if k:
                merged.append(("craft", it, k))
        merged += [st for st in prefix if not (st[0] == "craft" and st[1] in ("PLANKS", "stick"))]
        seq, dur, last, places = [], 0, None, []
        for st in merged[: self.max_seq]:
            text, d = stmt(st, inv, self.item)
            seq.append(text)
            dur += d
            if st[0] == "place":
                places.append(st[1])
            out, k = product(st, inv)
            if out:
                last = (out, k)
        self.pending = (s["placed"], places, list(pos)) if places else None
        body = seq[0] if len(seq) == 1 else "seq[" + "; ".join(seq) + "]"
        dur = math.ceil(dur + 15)
        dur_s = f"{math.ceil(dur / 60)}m" if dur > 90 else f"{dur}s"
        exp = f"have({last[0]})>=+{last[1]}" if last else "ok"
        think = self.craft_think(merged[: self.max_seq], inv, g)
        return Turn(f"<think> {think}\n<act> {body} expect: {exp} in {dur_s}\n<eot>", 0.0)

    def craft_think(self, batch, inv, g):
        """A thought that says why this batch is possible: the ingredients actually held, or the chain of crafts."""
        outs = [st[1] for st in batch if st[0] in ("craft", "smelt")]
        final = outs[-1] if outs else None
        r = self.rng.random()
        if final and len(outs) >= 3 and r < 0.35:
            chain = " puis ".join(fr(o) for o in dict.fromkeys(outs))
            return self.rng.choice(THINK_CRAFT_SEQ).format(k=len(outs), out=fr(final), chain=chain)
        if final and r < 0.85:
            ins = set()
            for recipe in RECIPES.get(final, []):
                ins |= set(recipe[0])
            if final in SMELT:
                ins.add(SMELT[final])
            cinv = canon_inv(inv)
            held = [f"{cinv[i]} {fr(i)}" for i in sorted(ins, key=lambda i: -cinv.get(i, 0)) if cinv.get(i, 0) > 0][:3]
            if held:
                k_out = next((st[2] for st in reversed(batch) if st[1] == final), 1)
                return self.rng.choice(THINK_CRAFT_G).format(ins=", ".join(held), out=f"{k_out} {fr(final)}", k=len(outs))
        return self.rng.choice(THINK_CRAFT).format(goal=g)
