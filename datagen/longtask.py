"""Long tasks (data v2, track A — DATA_V2.md §1-3): one order (or Maax's own idea when nobody is online) -> a project
of 3 to 6 goals played to the end, 10 to 80 actions, in the simulator.

    sim/.venv/bin/python datagen/longtask.py --n 2000 --start 600000 --jobs 24 --out data/gen/long_v1.jsonl

What the episodes teach (the gaps of SFT v1/v2, HANDOFF 2026-11-19):
- **long horizon**: several goals in a row, each played by the exact Expert, items of earlier goals never spent;
- **autonomy**: `auto` episodes have no order: the first thought reads the situation (inventory, time, food) and
  picks a project (tools -> iron -> armour, shelter before night, food when hungry, expedition gear...);
- **self-questioning**: a written plan (`<meta> project new` + `milestone add`, half the episodes), checkpoints
  between goals ("fait : X ; reste : Y, Z -> Y"), `<q> recipe` before an uncommon craft (Expert), `<meta> milestone
  done` when a goal is reached;
- **events** (0-3 per episode): a player asks for progress (answered with the real done / remaining lists), adds a
  goal, cancels one, monsters at night (Guard: fight / flee / eat), hunger;
- **honesty**: a goal the Expert cannot reach is dropped with a reason and reported in the final message, never
  claimed.
Each record keeps the context windows (`windows`, split where the episode compacts its context), like sessions.
"""
import argparse
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import episode as E  # noqa: E402
from brains import Brain, Turn  # noqa: E402
from expert import Expert, canon, canon_inv, fr  # noqa: E402
from families import Guard, NAMES, entities, food_in, pick, rand_time  # noqa: E402
from goals import GOALS, fr_name, order_for, sample_kit  # noqa: E402
from m2x import World  # noqa: E402

BENCH_SEEDS = range(900000, 1000000)
TOOL = re.compile(r"_(pickaxe|axe|shovel|hoe|sword|spear)$|^(shield|bucket|shears|flint_and_steel|crafting_table|furnace)$")
SOLO = ["<world>", "personne de connecte, tu joues seul.", "</world>"]


# ---------------------------------------------------------------- context windows (split at compaction)
class WinLog(io.StringIO):
    marker = "\x00WIN\x00\n"


_orig_compact = E.Episode.compact


def _compact(self):
    if isinstance(self.log, WinLog):
        self.log.write(WinLog.marker)
    _orig_compact(self)


E.Episode.compact = _compact


# ---------------------------------------------------------------- projects
# name -> (weight, [(item, n)], [French labels of the project], ok in auto mode when...)
PROJECTS = {
    "outils": (4, [("wooden_pickaxe", 1), ("stone_pickaxe", 1), ("stone_sword", 1), ("stone_axe", 1), ("furnace", 1)],
               ["fais toi des outils", "equipe toi un minimum", "prepare tes outils en pierre"]),
    "fer": (6, [("stone_pickaxe", 1), ("iron_pickaxe", 1), ("iron_sword", 1), ("shield", 1)],
            ["passe au fer", "fais toi du stuff en fer", "monte en fer stp"]),
    "armure": (4, [("iron_helmet", 1), ("iron_chestplate", 1), ("iron_leggings", 1), ("iron_boots", 1)],
               ["fais toi une armure en fer", "equipe toi en armure de fer", "full fer stp"]),
    "expe": (5, [("iron_pickaxe", 1), ("torch", 16), ("cooked_beef", 4), ("bucket", 1), ("shield", 1)],
             ["prepare une expedition", "on part en exploration, prepare le stuff", "prepare toi pour une grosse mine"]),
    "mine": (4, [("stone_pickaxe", 1), ("torch", 12), ("iron_ingot", 8), ("coal", 8)],
             ["va miner du fer et du charbon", "fais une session de minage", "ramene du minerai"]),
    "base": (5, [("crafting_table", 1), ("furnace", 1), ("chest", 2), ("torch", 8), ("BUILD", 1)],
             ["installe une petite base", "fais nous une base", "construis un camp avec coffres et four"]),
    "bouffe": (3, [("cooked_beef", 6), ("cooked_porkchop", 4), ("cooked_chicken", 3)],
               ["fais des reserves de bouffe", "on a faim, ramene a manger", "fais un stock de viande cuite"]),
    "rail": (2, [("iron_ingot", 6), ("rail", 16), ("minecart", 1)], ["prepare de quoi faire un chemin de fer", "fais des rails et un wagon"]),
    "deco": (2, [("glass", 8), ("lantern", 2), ("oak_door", 1), ("ladder", 4)], ["fais de quoi decorer la base", "ramene de quoi finir la maison"]),
}
AUTO_THINK = {
    "outils": ["jai pas doutils, je commence par une pioche puis tout en pierre", "rien pour miner, je me fais des outils en pierre"],
    "fer": ["jai de la pierre, prochaine etape le fer", "je monte en fer : pioche, epee, bouclier", "outils en pierre ok, je passe au fer"],
    "armure": ["jai les outils en fer, il me manque une armure", "pas darmure, je me fais du fer complet"],
    "expe": ["bien equipe, je prepare une expedition : torches, bouffe, seau", "je me prepare pour partir loin"],
    "mine": ["faut des minerais, je pars miner fer et charbon", "plus de charbon ni de fer, je vais miner"],
    "base": ["pas de base, je pose un petit camp", "faut un endroit pour stocker, je fais une base"],
    "bouffe": ["{food} de faim et presque rien a manger, je fais des reserves", "la bouffe baisse, je chasse et je cuis"],
    "rail": ["jai du fer en trop, je fais des rails"],
    "deco": ["la base est nue, je fais un peu de deco"],
}
NEXT = {"outils": ["fer", "base", "mine"], "fer": ["armure", "expe", "base"], "armure": ["expe", "mine"],
        "expe": ["mine", "rail"], "mine": ["fer", "armure", "rail"], "base": ["fer", "deco", "bouffe"],
        "bouffe": ["base", "fer"], "rail": ["deco"], "deco": ["bouffe", "mine"]}
EXTRA_GOALS = [("torch", 8), ("bucket", 1), ("chest", 1), ("shield", 1), ("bread", 3), ("ladder", 6), ("iron_sword", 1),
               ("arrow", 8), ("glass", 4), ("compass", 1)]
ASK = ["t en es ou ?", "ca avance ?", "il te reste quoi ?", "tu as fait quoi pour l instant ?", "t as fini ?",
       "ca donne quoi ?", "t es a quelle etape ?"]
ADD = ["ah et rajoute {x}", "fais moi aussi {x}", "en plus il me faudrait {x}", "oublie pas {x} aussi"]
CANCEL = ["laisse tomber {x}, pas besoin", "en fait pas besoin de {x}", "oublie {x}", "zappe {x}"]
TH_CHECK = ["fait : {done}. reste : {left}. prochain : {next}", "ou jen suis ? jai {done}. il reste {left}, donc {next}",
            "{done} ok. maintenant {next}, apres {left}", "bon, {done} cest fait. la suite : {next}",
            "je fais le point : {done} fait, {left} a faire"]
TH_BUILD_NEEDS = ["pour la cabane il me faut encore {x}, je fais ca dabord", "je regarde le plan : manque {x}",
                  "avant de construire : {x} a trouver", "cabane : il manque {x}, je men occupe"]
TH_NEXT_PROJECT = ["{prev} cest fait. et maintenant ? {th}", "bon, {prev} fini. la suite : {th}", "{prev} ok, je continue : {th}"]
TH_CHECK_LAST = ["{done} ok. dernier truc : {next}", "plus que {next} et cest fini", "fait : {done}. reste juste {next}"]
TH_SKIP = ["{x} cest pas faisable la ({why}), je passe a la suite", "jarrive pas a faire {x} ({why}), je laisse et je continue",
           "{x} bloque ({why}), tant pis, la suite"]
SAY_FINAL = ["cest bon, jai tout : {done}", "fini ! {done}", "tout est fait : {done}", "voila, {done}, cest pret"]
SAY_FINAL_SKIP = ["jai fait {done}, mais pas {skip} ({why})", "{done} cest bon. par contre {skip} jai pas pu ({why})"]
SAY_PROGRESS = ["jai deja {done}, reste {left}", "{done} cest fait, il me reste {left}", "en cours : {cur}. deja fait : {done}",
                "jai fini {done}, je suis sur {cur}"]
SAY_PROGRESS_NONE = ["je commence a peine, je suis sur {cur}", "rien de fini encore, je fais {cur}", "je suis sur {cur}, cest le debut"]


def goal_label(item, n):
    if item == "BUILD":
        return "la cabane"
    return order_for(random.Random(0), item, n)[1] if item in GOALS else (fr(item) if n == 1 else f"{n} {fr(item)}")


def short(item, n):
    if item == "BUILD":
        return "la cabane"
    return fr(item) if n == 1 else f"{n} {fr(item)}"


def listing(xs):
    xs = list(xs)
    if not xs:
        return "rien"
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " et " + xs[-1]


def sample(rng, seed):
    kind = rng.choices(["order", "auto", "list"], [5, 3, 2])[0]
    t = dict(family="long", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "list":
        goals, seen = [], set()
        while len(goals) < rng.randint(3, 5):
            import goals as G
            it, n = G.sample_goal(rng, exclude=seen)
            seen.add(it)
            if G.wood_of(it) and G.wood_of(it) not in G.SIM_WOODS:
                continue
            goals.append([it, n])
        t["project"] = "liste"
    else:
        name = rng.choices(list(PROJECTS), [p[0] for p in PROJECTS.values()])[0]
        base = PROJECTS[name][1]
        k = rng.randint(min(3, len(base)), len(base))
        goals = [list(g) for g in base[:k]]
        t["project"] = name
        t["order"] = pick(rng, PROJECTS[name][2])
    t["goals"] = goals
    if kind != "list" and rng.random() < 0.45:          # a second project chained after the first
        nxt = rng.choice([p for p in NEXT.get(t["project"], []) if p in PROJECTS] or ["mine"])
        t["project2"] = nxt
        t["goals2"] = [list(g) for g in PROJECTS[nxt][1] if g[0] not in {x[0] for x in goals}]
    t["kit"] = sample_kit(rng)
    if t["project"] in ("fer", "armure", "expe", "rail") and rng.random() < 0.6:
        t["kit"].setdefault("stone_pickaxe", 1)
    t["plan"] = rng.random() < 0.5                       # written plan with <meta> project / milestones
    t["night"] = rng.random() < 0.3
    t["hungry"] = rng.random() < 0.15
    ev = []
    for _ in range(rng.choices([0, 1, 2, 3], [3, 4, 2, 1])[0]):
        ev.append(rng.choices(["ask", "add", "cancel"], [5, 2, 1] if kind != "auto" else [3, 0, 0])[0])
    t["events"] = [[e, rng.randint(3, 14)] for e in ev]
    if any(e == "add" for e, _ in t["events"]):
        t["extra"] = list(pick(rng, [g for g in EXTRA_GOALS if g[0] not in {x[0] for x in goals}]))
    if kind == "auto" and t["project"] == "bouffe":
        t["hungry"] = True
    return t


# ---------------------------------------------------------------- the brain
class LongBrain(Brain):
    name = "long"

    def __init__(self, w, task, rng):
        self.w, self.task, self.rng = w, task, rng
        self.reset()

    def reset(self):
        self.goals = [list(g) for g in self.task["goals"]]
        self.k = 0
        self.ex = None
        self.done, self.skipped = [], []
        self.started = False
        self.seen_chat = 0
        self.finished = False
        self.builder = None
        self.checkpoint = False
        self.tables = []          # stations placed so far, shared by the experts of every goal
        self.build_ready = False
        self.bp = None
        self.bp_defined = False
        self.project_i = 0
        self.mid = {}             # id(goal) -> milestone name (written plan)

    def forget(self):
        if self.ex:
            self.ex.last = None

    def reserve(self):
        """Items of goals already reached: never spent by later goals. Tools and stations are used, not consumed."""
        r = {}
        for it, n in self.done:
            if it != "BUILD" and not TOOL.search(it):
                r[it] = r.get(it, 0) + n
        return r

    def labels(self, xs):
        return [short(i, n) for i, n in xs]

    def milestone(self, g):
        self.mid[id(g)] = f"m{len(self.mid) + 1}"
        return f'<meta> milestone add {self.mid[id(g)]} "{short(*g)}"'

    def plan_lines(self):
        t = self.task
        name = t["project"]
        lines = [f'<meta> project new {name} goal="{t.get("order") or "projet perso"}"']
        for g in self.goals:
            lines.append(self.milestone(g))
        return "\n".join(lines)

    def opening(self, s):
        t, rng = self.task, self.rng
        labels = self.labels(self.goals)
        if t["kind"] == "auto":
            inv = s["inv"]
            held = ", ".join(f"{n} {fr(k)}" for k, n in sorted(inv.items(), key=lambda x: -x[1])[:3]) or "rien"
            th = pick(rng, AUTO_THINK[t["project"]]).format(food=round(s["food"]))
            first = f"<think> personne en ligne. jai {held}. {th}\n"
            first += f"<think> plan : {' -> '.join(labels)}\n"
        else:
            say = pick(rng, ["ok, je men occupe", "ca marche", "go", "ok, ca va prendre un moment", "dac, je fais ca"])
            first = f"<think> {t['who']} veut {listing(labels)}, je fais dans lordre\n<say> {say}\n"
        if t["plan"]:
            first += self.plan_lines() + "\n"
        return first

    def new_chat(self, stream):
        lines = [l for c in stream for l in c.split("\n") if l.startswith("<chat")]
        new = lines[self.seen_chat:]
        self.seen_chat = len(lines)
        return new

    def react_chat(self, msg):
        """Answer a mid-task message; may change the goal list. Returns text lines (no <eot>)."""
        t, rng = self.task, self.rng
        text = msg.split(">", 1)[1].strip()
        cur = short(*self.goals[self.k]) if self.k < len(self.goals) else "le rangement"
        done = self.labels(self.done)
        left = self.labels(self.goals[self.k + 1:])
        if text in [a.format(x="") for a in ASK] or any(text == a for a in ASK):
            if done:
                say = pick(rng, SAY_PROGRESS).format(done=listing(done), left=listing([cur] + left), cur=cur)
            else:
                say = pick(rng, SAY_PROGRESS_NONE).format(cur=cur)
            return f"<think> il demande ou jen suis : {len(done)} fait sur {len(self.done) + len(self.goals) - self.k}\n<say> {say}"
        if t.get("extra") and short(*t["extra"]) in text or (t.get("extra") and goal_label(*t["extra"]) in text):
            self.goals.append(list(t["extra"]))
            t["extra_added"] = True
            line = "\n" + self.milestone(self.goals[-1]) if t["plan"] else ""
            return f"<think> je rajoute {short(*t['extra'])} a la fin de la liste\n<say> {pick(rng, ['ok je rajoute', 'ca marche, je le fais a la fin', 'note'])}{line}"
        if t.get("cancel_item"):
            it = t["cancel_item"]
            for j in range(self.k, len(self.goals)):
                if self.goals[j][0] == it:
                    g = self.goals.pop(j)
                    if j == self.k:
                        self.ex = None
                        self.builder = None
                    t["cancelled"] = g
                    return f"<think> plus besoin de {short(*g)}, je lenleve\n<say> {pick(rng, ['ok je laisse', 'dac, jen fais pas', 'ok, une chose de moins'])}"
        return f"<say> {pick(rng, ['hein ?', 'jai pas compris', 'quoi ?'])}"

    def finish_say(self):
        rng = self.rng
        done = listing(self.labels(self.done))
        if self.skipped:
            it, n, why = self.skipped[0]
            return f"<say> {pick(rng, SAY_FINAL_SKIP).format(done=done, skip=short(it, n), why=why)}"
        return f"<say> {pick(rng, SAY_FINAL).format(done=done)}"

    def goal_reached(self, s, it, n):
        if it == "BUILD":
            return self.builder is not None and self.builder.done_ok
        have = canon_inv(s["inv"]).get(canon(it), 0) if canon(it) != it else s["inv"].get(it, 0)
        return have >= n + self.reserve().get(it, 0)

    def turn(self, stream, ctx, mode="any", scenario=None):
        s = self.w.state()
        pre = ""
        if not self.started:
            self.started = True
            self.new_chat(stream)
            pre = self.opening(s)
        for msg in self.new_chat(stream):
            if msg.startswith(f"<chat {self.task['who']}>"):
                pre += self.react_chat(msg) + "\n"
        if self.finished:
            return Turn(pre + "<eot>" if pre else "<eot>", 0.0)
        while self.k < len(self.goals):
            it, n = self.goals[self.k]
            if self.goal_reached(s, it, n):
                self.done.append([it, n])
                if id(self.goals[self.k]) in self.mid:
                    pre += f"<meta> milestone done {self.mid[id(self.goals[self.k])]}\n"
                self.k += 1
                self.ex = None
                self.builder = None
                self.checkpoint = True
                continue
            if self.checkpoint and self.k < len(self.goals) and self.rng.random() < 0.6:
                left = self.labels(self.goals[self.k + 1:])
                bank = TH_CHECK if left else TH_CHECK_LAST
                pre += f"<think> {pick(self.rng, bank).format(done=listing(self.labels(self.done)), left=listing(left), next=short(it, n))}\n"
            self.checkpoint = False
            if it == "BUILD" and not self.build_ready:
                extra = self.prepare_build(s)
                self.build_ready = True
                if extra:
                    self.goals[self.k:self.k] = extra
                    pre += (f"<think> {pick(self.rng, TH_BUILD_NEEDS).format(x=listing(self.labels(extra)))}\n"
                            f"<meta> {self.bp_line}\n")
                    self.bp_defined = True
                    continue
            if it == "BUILD":
                out = self.build_turn(stream)
            else:
                if self.ex is None:
                    self.ex = Expert(self.w, it, n + self.reserve().get(it, 0), rng=self.rng, label=short(it, n),
                                     reserve={k: v for k, v in self.reserve().items() if k != it})
                    self.ex.tables = self.tables
                    self.ex.max_hunt_explores = 2
                out = self.ex.turn(stream, ctx).text
            act = next((l for l in out.split("\n") if l.startswith("<act>")), None)
            last_act, last_res = self.last_lines(stream)
            if act and act == last_act and last_res and not re.match(r"<res> (ok|interrupted)|<res> \w+ \d+s interrupted", last_res):
                out = "<eot>"                        # never the same action after it failed: drop the goal instead
            if out.startswith("<say>"):              # the expert thinks it is done: re-check on the next loop
                s = self.w.state()
                if self.goal_reached(s, it, n):
                    continue
                out = "<eot>"
            if out.strip() == "<eot>" or out.strip() == "":
                from expert import HUNT, MOB_ART
                last = self.ex.last if self.ex else None
                if isinstance(last, tuple) and last[0] == "hunt" and last[1] in HUNT:
                    why = "pas de " + MOB_ART.get(HUNT[last[1]][0], " " + HUNT[last[1]][0]).split(" ", 1)[1] + " autour"
                elif self.ex and self.ex.cause == "no_path":
                    why = "pas de chemin"
                elif self.ex and self.ex.cause == "no_target_known":
                    why = "rien trouve autour"
                else:
                    why = "il me manque des trucs"
                self.skipped.append((it, n, why))
                self.goals.pop(self.k)
                self.ex = None
                if len(self.skipped) > 1:
                    self.finished = True
                    return Turn(pre + self.finish_say() + "\n<eot>", 0.0)
                pre += f"<think> {pick(self.rng, TH_SKIP).format(x=short(it, n), why=why)}\n"
                continue
            return Turn(pre + out, 0.0)
        if self.task.get("goals2") and self.project_i == 0 and not self.skipped:
            self.project_i = 1
            t = self.task
            nxt = t["project2"]
            new = [list(g) for g in t["goals2"]]
            self.goals += new
            new = self.goals[-len(new):]
            prev = {"liste": "la liste"}.get(t["project"], f"le projet {t['project']}")
            th = pick(self.rng, AUTO_THINK[nxt]).format(food=round(s["food"]))
            line = f"<think> {pick(self.rng, TH_NEXT_PROJECT).format(prev=prev, th=th)}\n"
            if t["kind"] != "auto":
                line = f"<say> {pick(self.rng, ['cest fait pour ca', 'premiere partie finie', 'ok ca cest fait'])}\n" + line
            line += f"<think> plan : {' -> '.join(self.labels(new))}\n"
            if t["plan"]:
                line += f'<meta> project new {nxt} goal="{nxt}"\n'
                line += "".join(self.milestone(g) + "\n" for g in self.goals[-len(new):])
            return self.turn_continue(stream, ctx, pre + line)
        self.finished = True
        return Turn(pre + self.finish_say() + "\n<eot>", 0.0)

    def turn_continue(self, stream, ctx, pre):
        t = self.turn(stream, ctx)
        return Turn(pre + t.text, 0.0)

    @staticmethod
    def last_lines(stream):
        lines = [l for c in stream for l in c.split("\n")]
        act = next((l for l in reversed(lines) if l.startswith("<act>")), None)
        res = next((l for l in reversed(lines) if l.startswith("<res>")), None)
        return act, res

    def prepare_build(self, s):
        """Choose the hut (wood of the trees around), and turn its missing materials into goals before BUILD."""
        from families import blueprint, bp_text, materials
        rng = random.Random(self.task["seed"] + 77)
        name, size, prims, label = blueprint(rng, "hut")
        sp = next((x for x in ("oak", "spruce", "birch") if "nothing" not in self.w.clone().do(f"<q> find {x}_log in=world n=1")[0]), "oak")
        prims = [p.replace("WOOD", f"{sp}_planks").replace("l=oak_log", f"l={sp}_log") for p in prims]
        self.bp = dict(name=name, size=size, prims=prims, label=label, supply="gather",
                       facing=pick(rng, ["north", "south", "east", "west"]), off=[3, 3])
        self.bp_line = bp_text(name, size, prims)
        need = materials(self.w, name, size, prims)
        inv = s["inv"]
        extra = []
        for item, n in sorted(need.items(), key=lambda x: -x[1]):
            miss = n - inv.get(item, 0)
            if miss > 0:
                extra.append([item, miss])
        return extra

    def build_turn(self, stream):
        from families import Builder
        if self.builder is None:
            rng = random.Random(self.task["seed"] + 78)
            self.builder = Builder(self.w, dict(self.bp), rng)
            self.builder.defined = self.bp_defined
            self.builder.done_ok = False
        b = self.builder
        out = b.step(self.w.state(), stream)
        b.i += 1
        if out is None:
            check = self.w.clone().do(f"<act> wait 1s expect: built({b.task['name']})>=100 in 1s")
            if not any("surprise" in l for l in check):
                b.done_ok = True
                return "<say> cabane finie"         # re-checked by the goal loop
            return "<eot>"
        return out


# ---------------------------------------------------------------- scenario
def scenario(task):
    rng = random.Random(task["seed"] + 4242)
    night = task["night"]
    setup = [dict(cmd="time", t=rand_time(rng, night)), dict(cmd="peaceful", on=not night),
             dict(cmd="spawning", on=night)]
    setup += [dict(cmd="give", item=k, n=v) for k, v in task["kit"].items()]
    if task["hungry"]:
        setup.append(dict(cmd="food", v=rng.randint(4, 9)))
        if rng.random() < 0.7:
            setup.append(dict(cmd="give", item=pick(rng, ["bread", "cooked_beef", "apple"]), n=rng.randint(2, 5)))
    header = SOLO if task["kind"] == "auto" else None
    if task["kind"] == "auto":
        prompt = []
    elif task["kind"] == "list":
        labels = [goal_label(i, n) for i, n in task["goals"]]
        prompt = [f"<chat {task['who']}> {pick(rng, ['il me faut ', 'fais moi ', 'jai besoin de ', 'ramene '])}{listing(labels)}"]
    else:
        prompt = [f"<chat {task['who']}> {task['order']}"]
    sent = set()
    if any(e == "cancel" for e, _ in task["events"]) and len(task["goals"]) > 2:
        task["cancel_item"] = task["goals"][-1][0]

    def inject(ep, w):
        out = []
        for j, (e, at) in enumerate(task["events"]):
            if j in sent or ep.m["turns"] < at:
                continue
            sent.add(j)
            if e == "ask":
                out.append(f"<chat {task['who']}> {pick(rng, ASK)}")
            elif e == "add" and task.get("extra"):
                out.append(f"<chat {task['who']}> {pick(rng, ADD).format(x=goal_label(*task['extra']))}")
            elif e == "cancel" and task.get("cancel_item"):
                it = task["cancel_item"]
                n = next(n for i, n in task["goals"] if i == it)
                out.append(f"<chat {task['who']}> {pick(rng, CANCEL).format(x=short(it, n))}")
            break
        return out

    def check(s, s0, ep):
        b = ep.brain.inner if isinstance(ep.brain, Guard) else ep.brain
        return b.finished and len(b.done) >= 2 and len(b.skipped) <= 1 and s["stats"].get("deaths", 0) == s0["stats"].get("deaths", 0)

    return dict(name=f"long_{task['seed']}", seed=task["seed"], setup=setup, header=header, prompt=prompt, inject=inject,
                check=check, max_turns=110, max_sim_s=4 * 3600, max_wall_s=300, max_idle=2, after_success=False)


def run_one(task):
    assert task["seed"] not in BENCH_SEEDS
    w = World(task["seed"])
    rng = random.Random(task["seed"])
    brain = LongBrain(w, task, rng)
    if task["night"]:
        brain = Guard(w, brain, rng)
    sc = scenario(task)
    log = WinLog()
    try:
        r, ep = E.run_task(w, brain, sc, log=log)
    except Exception as e:  # noqa: BLE001
        return dict(ok=False, end=f"crash {type(e).__name__}: {e}"), []
    inner = brain.inner if isinstance(brain, Guard) else brain
    r["done"], r["skipped"] = len(inner.done), len(inner.skipped)
    wins = [x for x in log.getvalue().split(WinLog.marker)]
    return r, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=600000)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "gen", "long_v1.jsonl"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--keep-fail", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.start)
    tasks = [sample(rng, args.start + i) for i in range(args.n)]
    stats, ends = Counter(), Counter()
    t0 = time.time()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f, Pool(args.jobs) as pool:
        for task, (r, wins) in zip(tasks, pool.imap(run_one, tasks)):
            key = f"{task['kind']}:{task['project']}"
            stats[key + (" ok" if r["ok"] else " fail")] += 1
            ends[r["end"][:60]] += 1
            if r["ok"] or args.keep_fail:
                m = {k: r.get(k) for k in ("sim_s", "turns", "acts", "act_ok", "deaths", "done", "skipped", "compactions")}
                f.write(json.dumps(dict(family="long", task=task, ok=r["ok"], end=r["end"], metrics=m, windows=wins),
                                   ensure_ascii=False) + "\n")
    ok = sum(v for k, v in stats.items() if k.endswith(" ok"))
    print(f"{ok}/{args.n} ok in {time.time() - t0:.0f}s -> {args.out}")
    for k, v in sorted(stats.items()):
        print(f"  {k:28} {v}")
    for k, v in ends.most_common(10):
        print(f"  end {k}: {v}")


if __name__ == "__main__":
    main()
