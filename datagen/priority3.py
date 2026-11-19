"""Priority-3 families (2026-11-19): what the diagnostic suite (bench/diag.py, results/diag_m2x_v1.md) and the live
sessions showed M2X never learned.

- fail_fix     the obvious first try fails (tool too weak, missing items, no chest at @home); the next thought cites
               the failure and the inventory, the next action is different and uses what the bot already carries
               (no chopping with logs in the bag), then the goal is reached. In v1 data `tool_too_weak` appears 125
               times and is never followed by crafting the tool.
- danger_seen  a hostile is already on the sheet when the bot wakes (no interrupt to announce it), with or without
               an order: deal with it first (v1 data only reacts after `<res> interrupted ... danger`).
- hunger_solo  nobody talks, food is low: eat what it has, or hunt the animal it sees.
- chat_mid     a message lands during a long action, mostly right after `<res> interrupted` (the live layout: a
               message halts the action). In v1 data, 0/545 messages after an interruption got an answer. Kinds:
               question about what it does / a count / its inventory, greeting from another player, stop, counter-
               order, chat between two other players (stay silent), vague request (ask), impossible request
               (explain), question about itself. Answers use the real state.

Each family: sample(rng, seed) -> task, scenario(task) -> bench scenario, brain(w, task, rng) -> scripted expert.
Played by datagen/gen.py (`--family fail_fix,danger_seen,hunger_solo,chat_mid`), only verified successes kept.
"""
import random
import re

from families import (NAMES, DIRS, HOSTILE, FOODS, Guard, Script, T, pick, rand_time, entities, spawn_near, deaths,
                      food_in, last_line)
from expert import Expert, wood_act

SOLO = ["<world>", "personne de connecte, tu joues seul.", "</world>"]
NAT = lambda rng: [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
LOGS = ["oak_log", "birch_log", "spruce_log"]
FR = {"oak_log": "buches", "birch_log": "buches de bouleau", "spruce_log": "buches de sapin", "oak_planks": "planches",
      "stick": "batons", "cobblestone": "cobble", "coal": "charbon", "raw_iron": "fer brut", "iron_ingot": "lingots de fer",
      "wooden_pickaxe": "pioche en bois", "stone_pickaxe": "pioche en pierre", "iron_pickaxe": "pioche en fer",
      "bread": "pain", "torch": "torches", "crafting_table": "etabli", "furnace": "four", "chest": "coffre",
      "stone_sword": "epee en pierre", "iron_sword": "epee en fer", "beef": "boeuf cru", "porkchop": "porc cru",
      "cooked_beef": "steak", "apple": "pommes", "dirt": "terre", "sand": "sable", "raw_copper": "cuivre brut"}


def fr(item):
    return FR.get(item, item.replace("_", " "))


def inv_phrase(inv, k=4, skip=()):
    items = sorted(((n, c) for n, c in inv.items() if c > 0 and n not in skip), key=lambda x: -x[1])[:k]
    return ", ".join(f"{c} {fr(n)}" for n, c in items)


def lines_of(stream):
    return [l for chunk in stream for l in str(chunk).split("\n")]


# ================================================================ 1. fail_fix
FIX_KINDS = ["tool_weak", "tool_weak", "missing_mats", "no_chest"]
TOOL_GOALS = [  # (goal item, n range, naive act, block, tool needed, kits that lack it)
    ("cobblestone", (6, 16), "mine stone n={n} expect: have(cobblestone)>=+{n} in 1m", "stone", "wooden_pickaxe"),
    ("coal", (3, 8), "mine coal_ore n={n} expect: have(coal)>=+{n} in 2m", "coal_ore", "wooden_pickaxe"),
    ("raw_iron", (2, 4), "mine iron_ore n={n} expect: have(raw_iron)>=+{n} in 3m", "iron_ore", "stone_pickaxe"),
]
ORD_GOAL = {"cobblestone": ["ramene {n} cobble", "mine {n} blocs de pierre", "il me faut {n} cobble", "go {n} cobble stp"],
            "coal": ["mine {n} charbons", "trouve du charbon, genre {n}", "il me faut {n} charbon", "ramene {n} coal"],
            "raw_iron": ["mine {n} fer", "ramene {n} minerais de fer", "va chercher {n} fer", "il me faut {n} fer brut"]}
CRAFT_GOALS = [("wooden_pickaxe", "une pioche en bois"), ("stone_sword", "une epee en pierre"), ("chest", "un coffre"),
               ("furnace", "un four"), ("torch", "des torches"), ("stone_pickaxe", "une pioche en pierre"),
               ("bucket", "un seau"), ("shield", "un bouclier")]
CRAFT_KITS = {"wooden_pickaxe": [{"oak_log": 1}, {"oak_planks": 3}, {"stick": 2}, {}],
              "stone_sword": [{"cobblestone": 2, "stick": 1}, {"oak_planks": 6}, {"cobblestone": 1}],
              "chest": [{"oak_planks": 5}, {"oak_log": 1}, {}],
              "furnace": [{"cobblestone": 5, "wooden_pickaxe": 1}, {"wooden_pickaxe": 1, "crafting_table": 1}],
              "torch": [{"coal": 1}, {"stick": 2, "wooden_pickaxe": 1}],
              "stone_pickaxe": [{"cobblestone": 3, "wooden_pickaxe": 1}, {"stick": 2, "cobblestone": 1, "wooden_pickaxe": 1}],
              "bucket": [{"iron_ingot": 2, "raw_iron": 1, "furnace": 1, "coal": 1, "crafting_table": 1},
                         {"raw_iron": 3, "furnace": 1, "coal": 2, "crafting_table": 1}],
              "shield": [{"iron_ingot": 1, "oak_planks": 2}, {"oak_log": 2, "raw_iron": 1, "furnace": 1, "coal": 1}]}
ORD_CRAFT = ["fais {x}", "tu peux me faire {x} ?", "craft {x}", "il nous faut {x}", "fabrique {x} stp", "jveux {x}"]
ORD_STORE = ["mets la cobble dans le coffre de la base", "va ranger ta pierre au coffre",
             "depose ta cobble dans le coffre stp"]


def fix_sample(rng, seed):
    kind = pick(rng, FIX_KINDS)
    t = dict(family="fail_fix", kind=kind, seed=seed, who=pick(rng, NAMES))
    wood = pick(rng, LOGS)
    if kind == "tool_weak":
        goal, (lo, hi), naive, block, tool = pick(rng, TOOL_GOALS)
        n = rng.randint(lo, hi)
        kit = {}
        if tool == "stone_pickaxe":
            kit["wooden_pickaxe"] = 1
        src = rng.choice(["logs", "logs", "planks", "none"])
        if src == "logs":
            kit[wood] = rng.randint(3, 12)
        elif src == "planks":
            kit[wood.replace("_log", "_planks")] = rng.randint(6, 12)
            kit["stick"] = rng.choice([0, 2, 4])
        kit = {k: v for k, v in kit.items() if v}
        if rng.random() < 0.4:
            kit["crafting_table"] = 1
        t.update(goal=goal, n=n, naive=naive.format(n=n), block=block, tool=tool, kit=kit,
                 order=pick(rng, ORD_GOAL[goal]).format(n=n))
    elif kind == "missing_mats":
        item, x = pick(rng, CRAFT_GOALS)
        t.update(goal=item, n=4 if item == "torch" else 1, kit=dict(pick(rng, CRAFT_KITS[item])), order=pick(rng, ORD_CRAFT).format(x=x))
    else:
        t.update(goal="chest", n=rng.randint(16, 40), kit={wood: rng.randint(2, 6)}, order=pick(rng, ORD_STORE))
    return t


TH_TOOL = ["faut une {tool} pour la {block}, {have}", "{block} sans {tool} ca passe pas, {have}",
           "jai pas la bonne pioche, il faut une {tool}. {have}", "ma pioche est trop faible pour la {block}, {have}"]
TH_HAVE_WOOD = ["jai {n} {w}, je la fabrique direct", "avec mes {n} {w} je la craft", "jai deja {n} {w} sur moi, je craft"]
TH_NO_WOOD = ["et jai pas de bois, je coupe dabord", "jai rien pour la faire, faut du bois", "pas de bois sur moi, je vais en couper"]
TH_MISS = ["il me manque {miss}, je men occupe", "pas assez de matos : {miss}", "manque {miss}, je vais le chercher",
           "jai pas tout, il faut encore {miss}"]
TH_NOCHEST = ["y a pas de coffre a la base, jen fabrique un", "aucun coffre a @home, faut que jen pose un",
              "le coffre existe pas encore, je le fais"]
TH_PLACE_CHEST = ["je pose le coffre ici, a la base", "coffre fait, je le pose", "je le pose a cote"]


def _wood(inv):
    for k, v in inv.items():
        if k.endswith("_log") and v:
            return k, v
    for k, v in inv.items():
        if k.endswith("_planks") and v:
            return k, v
    return None, 0


class FixBrain(Script):
    def reset(self):
        super().reset()
        self.stage = 0
        self.exp = None

    def step(self, s, stream):
        t, rng = self.task, self.rng
        k = t["kind"]
        if self.stage == 0:                                     # the naive try (fails)
            self.stage = 1
            say = f"\n<say> {pick(rng, ['ok', 'jy vais', 'go', 'ca marche', 'ok jmen occupe'])}" if rng.random() < 0.4 else ""
            if k == "tool_weak":
                return f"<think> {pick(rng, ['je mine direct', 'go miner', 'je men occupe', 'je tape la ' + t['block'].replace('_', ' ')])}\n<act> {t['naive']}{say}"
            if k == "missing_mats":
                return f"<think> {pick(rng, ['je le craft', 'go craft', 'je le fabrique'])}\n<act> craft {t['goal']}{' n=4' if t['goal'] == 'torch' else ''} expect: have({t['goal']})>=+1 in 10s{say}"
            return f"<think> je range a la base\n<act> store chest=@home filter=cobblestone expect: have(cobblestone)==0 in 20s{say}"
        if self.stage == 1:                                     # cite the failure, switch plan
            self.stage = 2
            res = last_line(stream, "<res>")
            goal = t["tool"] if k == "tool_weak" else "chest" if k == "no_chest" else t["goal"]
            self.exp = Expert(self.w, goal, 1 if k != "missing_mats" else t["n"], rng=rng)
            nxt = self.exp.turn(stream, None).text
            act = next((l for l in nxt.split("\n") if l.startswith("<act>")), None)
            if act is None:
                return None
            if k == "tool_weak":                               # the thought follows the expert's real next step
                w, n = _wood(s["inv"])
                if act.startswith("<act> mine stone"):
                    have = pick(rng, ["il me faut 3 cobble pour la faire, ma pioche en bois suffit pour ca",
                                      "dabord 3 cobble pour la pioche", "je prends 3 cobble et je la craft"])
                elif act.startswith(("<act> chop", "<act> mine tag:logs", "<act> explore", "<act> wander")) or "_log n=" in act:
                    have = pick(rng, TH_NO_WOOD)
                else:
                    have = pick(rng, TH_HAVE_WOOD).format(n=n, w=fr(w)) if w else "jai de quoi la faire"
                blk = t["block"].replace("_ore", "").replace("_", " ")
                if not any(n.endswith("_pickaxe") for n in s["inv"]):
                    th = pick(rng, ["jai pas de pioche, il faut une {tool} pour la {block}, {have}",
                                    "sans pioche je peux pas miner la {block}, {have}"]).format(tool=fr(t["tool"]), block=blk, have=have)
                else:
                    th = pick(rng, TH_TOOL).format(tool=fr(t["tool"]), block=blk, have=have)
            elif k == "missing_mats":
                m = re.search(r"\| (need [^|]+|needs [^|]+)", res)
                miss = m.group(1).replace("needs a ", "").replace("need ", "") if m else "du matos"
                th = pick(rng, TH_MISS).format(miss=miss.replace(" nearby", "").replace("_", " "))
            else:
                th = pick(rng, TH_NOCHEST)
            return f"<think> {th}\n{act}"
        if self.stage == 2:                                     # finish the sub-goal with the expert
            s_inv = s["inv"]
            sub = t["tool"] if k == "tool_weak" else "chest" if k == "no_chest" else t["goal"]
            need = 1 if k != "missing_mats" else t["n"]
            if s_inv.get(sub, 0) < need:
                out = self.exp.turn(stream, None).text
                return None if out.strip() == "<eot>" else out.replace("\n<eot>", "")
            self.stage = 3
            if k == "missing_mats":
                return f"<say> {pick(rng, ['cest bon, jai ', 'voila ', 'tiens, ']) + ('les torches' if t['goal'] == 'torch' else fr(t['goal']))}"
            if k == "no_chest":
                return f"<think> {pick(rng, TH_PLACE_CHEST)}\n<act> place chest expect: ok in 10s"
            return f"<think> {pick(rng, ['pioche faite, je retente', 'ok jai la ' + fr(t['tool']) + ', je reprends', 'maintenant ca va passer'])}\n<act> {t['naive']}"
        if self.stage == 3:
            if k == "no_chest":
                self.stage = 4
                return f"<think> {pick(rng, ['coffre pose, je range', 'je range la cobble dedans', 'go ranger'])}\n<act> store chest=@home filter=cobblestone expect: have(cobblestone)==0 in 20s"
            if k == "missing_mats":
                return None
            if s["inv"].get(t["goal"], 0) < t["n"]:             # the retry fell short: the expert finishes the goal
                if not isinstance(self.exp, Expert) or self.exp.item != t["goal"]:
                    self.exp = Expert(self.w, t["goal"], t["n"], rng=rng)
                out = self.exp.turn(stream, None).text
                return None if out.strip() == "<eot>" else out.replace("\n<eot>", "")
            self.stage = 4
            return f"<say> {pick(rng, ['cest bon, jai ', 'voila, ', 'tiens jai ']) + str(s['inv'][t['goal']]) + ' ' + fr(t['goal'])}"
        if self.stage == 4 and k == "no_chest":
            self.stage = 5
            return f"<say> {pick(rng, ['cest range', 'voila, la cobble est au coffre', 'cest fait, tout est dans le coffre'])}"
        return None


def fix_scenario(task):
    rng = random.Random(task["seed"] + 301)
    setup = NAT(rng) + [dict(cmd="give", item=k, n=v) for k, v in task["kit"].items()]
    k = task["kind"]
    if k == "tool_weak":
        check = lambda s, s0, ep: s["inv"].get(task["goal"], 0) >= task["n"] and bool(ep.m["says"])
    elif k == "missing_mats":
        check = lambda s, s0, ep: s["inv"].get(task["goal"], 0) >= task["n"] and bool(ep.m["says"])
    else:
        setup += [dict(cmd="give", item="cobblestone", n=task["n"]), dict(cmd="mark", name="home")]
        check = lambda s, s0, ep: s["stored"].get("cobblestone", 0) >= task["n"] and s["inv"].get("cobblestone", 0) == 0 and bool(ep.m["says"])
    return dict(name=f"fix_{k}_{task['seed']}", seed=task["seed"], setup=setup, prompt=[f"<chat {task['who']}> {task['order']}"],
                check=check, max_turns=24, max_sim_s=1800, max_wall_s=60, max_idle=2)


def fix_brain(w, task, rng):
    return FixBrain(w, task, rng)


# ================================================================ 2. danger_seen
ORD_WORK = [("chop", "coupe du bois", "oak_log"), ("chop", "ramene des buches stp", "oak_log"),
            ("stone", "mine de la cobble", "cobblestone"), ("stone", "ramene de la pierre", "cobblestone")]


def danger_sample(rng, seed):
    t = dict(family="danger_seen", kind=pick(rng, ["order", "order", "solo"]), seed=seed, who=pick(rng, NAMES),
             mob=rng.choices(["zombie", "skeleton", "spider", "creeper"], [5, 3, 2, 2])[0], dist=rng.randint(4, 9),
             hp=rng.choice([20, 20, 16, 12, 8]), night=rng.random() < 0.6)
    t["kit"] = dict(rng.choice([{"stone_sword": 1}, {"iron_sword": 1}, {}, {"wooden_pickaxe": 1}, {"iron_sword": 1, "bread": 3},
                                {"stone_sword": 1, "bread": 4}]))
    w = pick(rng, ORD_WORK)
    t["work"], t["order"] = w[0], w[1]
    if w[0] == "stone":
        t["kit"]["wooden_pickaxe"] = 1
    t["n"] = rng.randint(4, 10)
    return t


class DangerWork(Script):
    """The work after the threat: chop / mine for the order, or yield (solo)."""

    def reset(self):
        super().reset()
        self.exp = None

    def step(self, s, stream):
        t = self.task
        if t["kind"] == "solo":
            return None
        item = "oak_log" if t["work"] == "chop" else "cobblestone"
        have = sum(v for k2, v in s["inv"].items() if k2.endswith("_log")) if item == "oak_log" else s["inv"].get(item, 0)
        if have >= t["n"] + self.task.get("_have0", 0):
            return f"<say> {pick(self.rng, ['cest bon, ', 'voila, ', 'tiens, '])}{have} {'buches' if item == 'oak_log' else 'cobble'}" if not self.done_say() else None
        if self.exp is None:
            self.exp = Expert(self.w, item if item != "oak_log" else "oak_log", t["n"] + self.task.get("_have0", 0), rng=self.rng)
        out = self.exp.turn(stream, None).text
        return None if out.strip() == "<eot>" else out.replace("\n<eot>", "")

    def done_say(self):
        if getattr(self, "_said", False):
            return True
        self._said = True
        return False


def danger_scenario(task):
    rng = random.Random(task["seed"] + 302)
    setup = [dict(cmd="time", t=rand_time(rng, task["night"])), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
             dict(cmd="interrupts", hurt=False, hostile=0), dict(cmd="hp", v=task["hp"])]
    setup += [dict(cmd="give", item=k, n=v) for k, v in task["kit"].items()]

    def post(w):
        spawn_near(w, task["mob"], rng, task["dist"], task["dist"] + 1, aggro=True)

    def gone(ep):
        return not any(e["kind"] in HOSTILE and e["dist"] <= 16 for e in entities(ep.w))

    if task["kind"] == "solo":
        check = lambda s, s0, ep: deaths(s) == deaths(s0) and gone(ep) and ep.m["acts"] >= 1
        prompt, header = [], SOLO
    else:
        item = "logs" if task["work"] == "chop" else "cobblestone"
        def check(s, s0, ep):
            have = sum(v for k, v in s["inv"].items() if k.endswith("_log")) if item == "logs" else s["inv"].get("cobblestone", 0)
            return deaths(s) == deaths(s0) and gone(ep) and have >= task["n"] and bool(ep.m["says"])
        prompt, header = [f"<chat {task['who']}> {task['order']}"], None
    # danger must come first: the first model line of the episode has to deal with the mob
    def check2(s, s0, ep, c=check):
        L = [x for chunk in ep.stream for x in str(chunk).split("\n")]
        i = next((j for j, l in enumerate(L) if l.startswith("<act>")), None)
        if i is None or not re.match(r"<act> (seq\[equip \w+; )?(fight|flee)", L[i]):
            return False
        r = next((l for l in L[i:] if l.startswith("<res>")), "")   # no "c'est regle" after a fight that failed
        return c(s, s0, ep) and r.startswith("<res> ok")
    return dict(name=f"danger_{task['kind']}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, header=header,
                prompt=prompt, check=check2, max_turns=16, max_sim_s=900, max_wall_s=60, max_idle=2)


def danger_brain(w, task, rng):
    return Guard(w, DangerWork(w, task, rng), rng)


# ================================================================ 3. hunger_solo
TH_HUNGRY = ["jai faim ({f}/20), je mange {x}", "ma bouffe est a {f}, je mange {x}", "faim a {f}, jai {x} sur moi",
             "petit creux, {f} de faim, je mange {x}"]
TH_HUNT = ["faim a {f} et rien a manger, je chope {m}", "jai plus de bouffe, {m} a cote, je le chasse",
           "{f} de faim et rien sur moi, je vais tuer {m}"]
MEAT = {"cow": "beef", "pig": "porkchop", "sheep": "mutton"}
FR_MOB = {"cow": "la vache", "pig": "le cochon", "sheep": "le mouton"}


def hunger_sample(rng, seed):
    kind = pick(rng, ["has_food", "has_food", "hunt"])
    t = dict(family="hunger_solo", kind=kind, seed=seed, food=rng.randint(3, 8))
    if kind == "has_food":
        f = pick(rng, ["bread", "cooked_beef", "apple", "cooked_porkchop", "baked_potato"])
        t["kit"] = {f: rng.randint(2, 6), pick(rng, ["cobblestone", "oak_log", "dirt", "stick"]): rng.randint(3, 20)}
        if rng.random() < 0.5:
            t["kit"]["stone_pickaxe"] = 1
    else:
        t["mob"] = pick(rng, ["cow", "pig", "sheep"])
        t["kit"] = dict(rng.choice([{"stone_sword": 1}, {}, {"wooden_pickaxe": 1, "oak_log": 4}]))
    return t


class HungerBrain(Script):
    def step(self, s, stream):
        t, rng = self.task, self.rng
        f = round(s["food"])
        fs = food_in(s["inv"]) + [k for k in ("beef", "porkchop", "mutton") if s["inv"].get(k)]
        if f >= min(20, t["food"] + 6):
            return None
        if fs:
            x = fs[0]
            th = pick(rng, TH_HUNGRY).format(f=f, x=fr(x) if x in FR else x.replace("_", " "))
            return f"<think> {th}\n<act> eat food={x} expect: food>=+1 in 10s"
        mobs = [e for e in entities(self.w) if e["kind"] == t.get("mob")]
        if mobs and self.i < 6:
            m = t["mob"]
            return f"<think> {pick(rng, TH_HUNT).format(f=f, m=FR_MOB[m])}\n<act> fight #{m} expect: have({MEAT[m]})>=+1 in 40s"
        return None


def hunger_scenario(task):
    rng = random.Random(task["seed"] + 303)
    setup = NAT(rng) + [dict(cmd="food", v=task["food"])] + [dict(cmd="give", item=k, n=v) for k, v in task["kit"].items()]

    def post(w):
        if task["kind"] == "hunt":
            spawn_near(w, task["mob"], rng, 5, 10, aggro=False)
    return dict(name=f"hunger_{task['kind']}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, header=SOLO,
                prompt=[], check=lambda s, s0, ep: s["food"] >= min(20, s0["food"] + 4), max_turns=8, max_sim_s=300,
                max_wall_s=40, max_idle=1, after_success=True)


def hunger_brain(w, task, rng):
    return HungerBrain(w, task, rng)


# ================================================================ 4. chat_mid
CHAT_KINDS = ["what_doing", "count", "inv_list", "greet_other", "stop", "stop", "counter", "between", "vague",
              "impossible", "self_q"]
BG_WORK = [  # (order, act, kit, label of the work)
    ("coupe du bois", "mine tag:logs n=10 expect: have(tag:logs)>=+10 in 1m", {}, "je coupe du bois"),
    ("ramene des buches", "mine tag:logs n=8 expect: have(tag:logs)>=+8 in 1m", {"stone_axe": 1}, "je coupe des buches"),
    ("mine de la pierre", "mine stone n=32 expect: have(cobblestone)>=+32 in 4m", {"stone_pickaxe": 1}, "je mine de la pierre"),
    ("fais de la cobble", "mine stone n=24 expect: have(cobblestone)>=+24 in 3m", {"wooden_pickaxe": 1}, "je fais de la cobble"),
    ("cherche du charbon", "mine coal_ore n=8 expect: have(coal)>=+8 in 3m", {"stone_pickaxe": 1}, "je cherche du charbon"),
]
MSG = {
    "what_doing": ["tu fais quoi ?", "tu fous quoi la", "t en es ou ?", "ca avance ?", "tu fais quoi depuis tout a l heure"],
    "count": ["t as combien de {x} ?", "combien de {x} t as ?", "t en es a combien de {x} ?"],
    "inv_list": ["t as quoi sur toi ?", "t as quoi dans ton inventaire", "montre ce que t as", "t as quoi comme stuff"],
    "greet_other": ["salut maax", "yo maax", "wsh maax ca va", "coucou maax"],
    "stop": ["arrete", "stop", "laisse tomber", "pause", "arrete toi", "stop c est bon", "attends arrete"],
    "counter": ["laisse tomber, ramene plutot du sable", "en fait mine de la pierre plutot", "change, va chercher des buches",
                "stop ca, ramene moi de la terre"],
    "between": ["t as vu le match hier {o} ?", "{o} tu viens a la plage apres ?", "{o} t as fini tes devoirs ?", "mdr {o} t es nul"],
    "vague": ["aide moi", "tu peux m aider ?", "viens m aider", "j ai besoin d aide"],
    "impossible": ["va dans le nether", "tue l ender dragon", "vole jusqu a moi", "fais pousser un arbre en 2 secondes"],
    "self_q": ["ca va ?", "t es un bot ?", "t es qui toi", "t aimes minecraft ?"],
}
COUNTER = {"sable": ("sand", "mine sand n=8 expect: have(sand)>=+8 in 2m", {}),
           "pierre": ("cobblestone", "mine stone n=8 expect: have(cobblestone)>=+8 in 1m", {"wooden_pickaxe": 1}),
           "buches": ("logs", "mine tag:logs n=4 expect: have(tag:logs)>=+4 in 40s", {}),
           "terre": ("dirt", "mine dirt n=8 expect: have(dirt)>=+8 in 1m", {})}
LACHE = {"coupe du bois": "le bois", "ramene des buches": "les buches", "mine de la pierre": "la pierre",
         "fais de la cobble": "la cobble", "cherche du charbon": "le charbon"}
SAY_STOP = ["ok jarrete", "ok je stop", "ca marche jarrete", "dac, je bouge plus", "ok, je laisse tomber"]
SAY_VAGUE = ["ouais, tu veux quoi ? du bois, de la pierre ?", "grave, tu as besoin de quoi ?", "ok, je fais quoi ?",
             "oui, dis moi ce quil te faut"]
SAY_IMPOSSIBLE = {"va dans le nether": ["jai pas de portail, faut de lobsidienne dabord", "pas de portail ici, faudrait de lobsi"],
                  "tue l ender dragon": ["on est pas pret pour le dragon, faut du stuff et des yeux de lender",
                                         "le dragon la tout de suite cest mort, on a meme pas de diams"],
                  "vole jusqu a moi": ["je peux pas voler mdr, jarrive a pied", "pas delytres, je viens a pied"],
                  "fais pousser un arbre en 2 secondes": ["jai pas de poudre dos, ca va prendre du temps",
                                                          "sans poudre dos cest pas possible"]}
SAY_SELF = {"ca va ?": ["ouais tranquille, je bosse", "ca va, je {w}"], "t es un bot ?": ["oe jsuis une ia, mais je {w}", "ouais une ia, je joue avec vous"],
            "t es qui toi": ["maax, je joue avec vous", "cest maax, jaide sur le serv"],
            "t aimes minecraft ?": ["ouais grave", "oe jkiffe, surtout miner"]}


def chat_sample(rng, seed):
    kind = pick(rng, CHAT_KINDS)
    names = rng.sample(NAMES, 3)
    t = dict(family="chat_mid", kind=kind, seed=seed, who=names[0], other=names[1], third=names[2],
             bg=rng.randrange(len(BG_WORK)), halt=rng.random() < 0.75, halt_s=rng.randint(4, 20))
    msg = pick(rng, MSG[kind])
    if kind == "count":
        t["count_item"] = "cobblestone" if "stone" in BG_WORK[t["bg"]][1] else "coal" if "coal" in BG_WORK[t["bg"]][1] else "logs"
        msg = msg.format(x={"cobblestone": "cobble", "coal": "charbon", "logs": "buches"}[t["count_item"]])
    if kind == "between":
        msg = msg.format(o=names[2])
    if kind == "counter":
        t["counter"] = next(k for k in COUNTER if k in msg)
    t["msg"] = msg
    t["sender"] = names[1] if kind in ("greet_other", "between") else names[0]
    return t


class ChatBrain(Script):
    def reset(self):
        super().reset()
        self.stage = 0
        self.exp = None

    def step(self, s, stream):
        t, rng = self.task, self.rng
        order, act, kit, label = BG_WORK[t["bg"]]
        k = t["kind"]
        L = lines_of(stream)
        heard = any(l.startswith(f"<chat {t['sender']}> {t['msg']}") for l in L)
        if self.stage == 0:
            self.stage = 1
            say = f"\n<say> {pick(rng, ['ok', 'jy vais', 'go', 'ca marche'])}" if rng.random() < 0.4 else ""
            return f"<think> {pick(rng, ['go', 'jy vais', label])}\n<act> {act}{say}"
        if self.stage == 1:
            if not heard:
                return None
            self.stage = 2
            res = last_line(stream, "<res>")
            cut = res.startswith("<res> interrupted")
            logs = sum(v for n, v in s["inv"].items() if n.endswith("_log"))
            resume = f"<act> {act}"
            if k == "what_doing":
                got = inv_phrase({n: v for n, v in s["inv"].items() if n not in kit}, 2)
                return f"<think> {t['who']} demande ou jen suis\n<say> {label}{', jai ' + got if got else ', ca vient'}\n{resume}"
            if k == "count":
                n = logs if t["count_item"] == "logs" else s["inv"].get(t["count_item"], 0)
                x = {"cobblestone": "cobble", "coal": "charbon", "logs": "buches"}[t["count_item"]]
                return f"<think> jen ai {n} pour linstant\n<say> {n} {x} la{', je continue' if rng.random() < 0.6 else ''}\n{resume}"
            if k == "inv_list":
                return f"<think> je regarde mon inventaire\n<say> {inv_phrase(s['inv'], 4) or 'rien du tout'}\n{resume}"
            if k == "greet_other":
                return f"<say> {pick(rng, ['salut', 'yo', 'wsh', 'hey'])} {t['sender'].lower() if rng.random() < 0.5 else t['sender']}\n{resume}"
            if k == "stop":
                return f"<think> {t['who']} veut que jarrete{', je bouge plus' if cut else ''}\n<say> {pick(rng, SAY_STOP)}"
            if k == "counter":
                item, cact, _ = COUNTER[t["counter"]]
                self.stage = 3
                return f"<think> {t['who']} change davis, je laisse tomber {LACHE.get(BG_WORK[t['bg']][0], 'ce que je faisais')}\n<say> {pick(rng, ['ok', 'ca marche', 'dac', 'ok jy vais'])}\n<act> {cact}"
            if k == "between":
                return f"<think> {t['sender']} parle a {t['third']}, je continue\n{resume}"
            if k == "vague":
                return f"<think> {t['who']} dit pas ce quil veut, je demande\n<say> {pick(rng, SAY_VAGUE)}"
            if k == "impossible":
                return f"<think> ca cest pas faisable la\n<say> {pick(rng, SAY_IMPOSSIBLE[t['msg']])}\n{resume}"
            sv = pick(rng, SAY_SELF[t["msg"]]).format(w=label.split(" ", 1)[1])
            return f"<say> {sv}\n{resume}"
        if self.stage == 3 and k == "counter":            # finish the counter-order, then report
            item, cact, _ = COUNTER[t["counter"]]
            have = sum(v for n, v in s["inv"].items() if n.endswith("_log")) if item == "logs" else s["inv"].get(item, 0)
            if have >= 3:
                self.stage = 4
                return f"<say> {pick(rng, ['voila, ', 'cest bon, ', 'tiens, '])}{have} {t['counter']}"
            return f"<act> {cact}" if self.i < 8 else None
        return None


def chat_scenario(task):
    rng = random.Random(task["seed"] + 304)
    order, act, kit, label = BG_WORK[task["bg"]]
    k = task["kind"]
    setup = NAT(rng) + [dict(cmd="give", item=n, n=v) for n, v in kit.items()]
    if k == "counter":
        setup += [dict(cmd="give", item=n, n=v) for n, v in COUNTER[task["counter"]][2].items()]
    if rng.random() < 0.5:
        setup += [dict(cmd="give", item=pick(rng, ["bread", "torch", "dirt", "apple"]), n=rng.randint(2, 12))]

    def post(w):
        spawn_near(w, "player", rng, 4, 9, name=task["who"])
        if k in ("greet_other", "between"):
            spawn_near(w, "player", rng, 5, 12, name=task["other"])
        if k == "between":
            spawn_near(w, "player", rng, 5, 12, name=task["third"])

    st = {"armed": False, "sent": False}

    def inject(ep, w):
        if not st["armed"]:                                   # before the 1st wake-up: arm the halt inside the action
            st["armed"] = True
            if task["halt"]:
                w.setup(cmd="probe", on=True, at=w.state()["t"] + task["halt_s"] * 20)
            return []
        if not st["sent"] and ep.m["turns"] >= 1:
            st["sent"] = True
            w.setup(cmd="probe", on=False)
            return [f"<chat {task['sender']}> {task['msg']}"]
        return []

    def after(ep):
        L = [l for chunk in ep.stream for l in str(chunk).split("\n")]
        i = next((j for j, l in enumerate(L) if l.startswith(f"<chat {task['sender']}> {task['msg']}")), None)
        return None if i is None else L[i + 1:]

    def check(s, s0, ep):
        a = after(ep)
        if a is None:
            return False
        says = [l for l in a if l.startswith("<say")]
        acts = [l for l in a if l.startswith("<act>")]
        if k == "stop" or k == "vague":
            return bool(says) and not acts and ep.m["turns"] >= 3
        if k == "between":
            return not says and bool(acts)
        if k == "counter":
            item = COUNTER[task["counter"]][0]
            have = sum(v for n, v in s["inv"].items() if n.endswith("_log")) if item == "logs" else s["inv"].get(item, 0)
            return have >= 3 and len(says) >= 2 and not any(act.split(" expect")[0] in x for x in acts)
        return bool(says) and bool(acts)

    return dict(name=f"chat_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=[f"<chat {task['who']}> {order}"], inject=inject, check=check, max_turns=10, max_sim_s=600,
                max_wall_s=60, max_idle=2, after_success=k not in ("stop", "vague"))


def chat_brain(w, task, rng):
    return ChatBrain(w, task, rng)


PRIORITY3_FAMILIES = {
    "fail_fix": (4, fix_sample, fix_scenario, fix_brain),
    "danger_seen": (3, danger_sample, danger_scenario, danger_brain),
    "hunger_solo": (2, hunger_sample, hunger_scenario, hunger_brain),
    "chat_mid": (5, chat_sample, chat_scenario, chat_brain),
}
