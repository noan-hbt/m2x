"""Data engine v2b: Priority-2 families (episodic memory `note` + `recall`, and explicit `<ev> surprise` adaptation).

Adds 2 simulator-verified families to `datagen/families.py::FAMILIES`:
- `memory`: save a fact/promise with `<meta> note "..." key=K`, do intermediate work, then retrieve it via
  `<q> recall K` and answer/act on the real recalled note.
- `surprise_adapt`: an action triggers a real `<ev> surprise ...` (chest has fewer items than expected, ore vein
  smaller than expected, unexpected damage) -> Maax reads the surprise in `<think>` and adapts cleanly.
"""
import random

from families import DIRS, HOSTILE, NAMES, Script, deaths, entities, last_line, pick, rand_time, spawn_near
from priority1 import sheet_refs

# ================================================================ 1. memory (<meta> note + <q> recall)
MEM_FACTS = [
    ("grotte", "grotte pleine de fer au nord", "ct ou deja la grotte de fer ?"),
    ("portail", "portail nether prevu a lest de la base", "on avait dit ou pour le portail ?"),
    ("coffre", "coffre 2 reserve pour le bois et les planches", "ct quoi le coffre 2 deja ?"),
    ("village", "village au sud apres la riviere", "il est ou le village dont on a parle ?"),
    ("diamants", "couche -58 pour les diams sous la mine", "a quelle couche on avait note les diams ?"),
]


def memory_sample(rng, seed):
    kind = pick(rng, ["note_recall_fact", "note_recall_fact", "note_recall_promise"])
    t = dict(family="memory", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "note_recall_fact":
        key, text, q = pick(rng, MEM_FACTS)
        t.update(key=key, text=text, question=q)
    else:
        t["n"] = rng.choice([4, 8])
    return t


class MemoryBrain(Script):
    def reset(self):
        super().reset()
        self.noted = False
        self.worked = False
        self.recalled = False
        self.answered = False

    def step(self, s, stream):
        t = self.task
        k = t["kind"]
        if k == "note_recall_fact":
            if not self.noted:
                self.noted = True
                return (f"<think> je note ca pour pas oublier\n"
                        f"<meta> note \"{t['text']}\" key={t['key']}\n"
                        f"<say> ok cest note\n"
                        f"<act> craft stick n=4 expect: have(stick)>=+4 in 15s")
            if not self.recalled:
                self.recalled = True
                return f"<think> je verifie ma note sur {t['key']}\n<q> recall {t['key']}"
            if not self.answered:
                self.answered = True
                rq = last_line(stream, "<res q>").replace("<res q>", "").strip()
                ans = rq.split(":", 1)[-1].strip() if ":" in rq else rq
                return f"<say> javais note : {ans}"
            return None

        # note_recall_promise
        if not self.noted:
            self.noted = True
            return (f"<think> je note la promesse et je finis mes sticks\n"
                    f"<meta> note \"donner {t['n']} torches a {t['who']}\" key=promesse\n"
                    f"<say> ok je note, je fais ca juste apres\n"
                    f"<act> craft stick n=4 expect: have(stick)>=+4 in 15s")
        if not self.recalled:
            self.recalled = True
            return "<think> voyons ce que javais promis\n<q> recall promesse"
        if s["inv"].get("torch", 0) < t["n"]:
            return f"<think> je craft les {t['n']} torches promises\n<act> craft torch n={t['n']} expect: have(torch)>=+{t['n']} in 15s"
        if not self.answered:
            self.answered = True
            return f"<think> je lui file les torches\n<say> tiens comme promis\n<act> give #player.{t['who']} torch n={t['n']} expect: have(torch)<=~-{t['n']} in 30s"
        return None


def memory_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 67)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False),
             dict(cmd="give", item="oak_planks", n=8)]
    post = None
    inject = None
    if k == "note_recall_fact":
        prompt = [f"<chat {task['who']}> retiens ca stp : {task['text']}, et fais 4 sticks"]
        asked = []
        def inject(ep, w):
            if not asked and ep.m["turns"] >= 1:
                asked.append(1)
                return [f"<chat {task['who']}> au fait, {task['question']}"]
            return []
        check = lambda s, s0, ep: (
            ep.m["qs"] >= 1
            and any("<q> recall " in c for c in ep.stream)
            and any(task["text"][:12] in sy for sy in ep.m["says"])
        )
        after_ok = False
    else:
        setup += [dict(cmd="give", item="coal", n=4), dict(cmd="give", item="stick", n=4)]
        def post(w):
            spawn_near(w, "player", rng, 4, 8, name=task["who"])
        prompt = [f"<chat {task['who']}> fais 4 sticks et oublie pas de me filer {task['n']} torches apres"]
        check = lambda s, s0, ep: (
            ep.m["qs"] >= 1
            and any("<q> recall " in c for c in ep.stream)
            and any(f"<ev> gave {task['n']} torch" in c for c in ep.stream)
        )
        after_ok = True

    return dict(name=f"memory_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, inject=inject,
                prompt=prompt, check=check, max_turns=8, max_sim_s=300, max_wall_s=45, after_success=after_ok)


def memory_brain(w, task, rng):
    return MemoryBrain(w, task, rng)


# ================================================================ 2. surprise_adapt (explicit <ev> surprise handling)
SURPRISE_KINDS = ["chest_short_surprise", "mine_short_surprise", "hurt_surprise"]


def surprise_sample(rng, seed):
    kind = pick(rng, SURPRISE_KINDS)
    t = dict(family="surprise_adapt", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "chest_short_surprise":
        t["item"] = pick(rng, ["iron_ingot", "coal", "torch", "bread"])
        t["have"] = rng.randint(1, 3)
        t["want"] = t["have"] + rng.randint(3, 6)
    elif kind == "mine_short_surprise":
        t["dir"] = pick(rng, DIRS)
    elif kind == "hurt_surprise":
        t["mob"] = pick(rng, ["zombie", "skeleton", "spider"])
    return t


class SurpriseBrain(Script):
    def reset(self):
        super().reset()
        self.tried = False
        self.adapted = False

    def step(self, s, stream):
        t = self.task
        k = t["kind"]
        _, _, c = sheet_refs(stream)
        saw_surprise = any("<ev> surprise " in chunk for chunk in stream[-4:])

        if k == "chest_short_surprise":
            if not self.tried:
                self.tried = True
                ref = next(iter(c), "@home")
                return f"<think> je vais prendre {t['want']} dans {ref}\n<act> take {t['item']} n={t['want']} chest={ref} expect: have({t['item']})>=+{t['want']} in 20s"
            if not self.adapted:
                self.adapted = True
                got = s["inv"].get(t["item"], 0)
                th = "surprise y en avait moins que prevu dans le coffre, je le previens" if saw_surprise else "y en avait pas assez dans le coffre"
                return f"<think> {th}\n<say> y en avait que {got} dans le coffre"
            return None

        if k == "mine_short_surprise":
            if not self.tried:
                self.tried = True
                return "<think> je mine ce filon de charbon\n<act> mine coal_ore n=6 expect: have(coal)>=+6 in 1m"
            if not self.adapted:
                self.adapted = True
                th = "surprise le filon etait plus petit que prevu, je cherche ailleurs" if saw_surprise else "plus de charbon ici, je bouge"
                return f"<think> {th}\n<act> explore dir={t['dir']} radius=32 expect: ok in 1m"
            return None

        # hurt_surprise
        hs = [e for e in entities(self.w) if e["kind"] in HOSTILE and e["dist"] <= 14]
        if hs:
            m = min(hs, key=lambda e: e["dist"])["kind"]
            th = f"surprise jai pris un coup, je regle le {m}" if saw_surprise else f"un {m} ma attaque, je le tue"
            return f"<think> {th}\n<act> fight #{m} expect: near({m})==0 in 35s"
        if not self.adapted:
            self.adapted = True
            return "<think> cest calme, je finis la cobble\n<act> mine stone n=4 expect: have(cobblestone)>=+4 in 1m"
        return None


def surprise_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 71)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    pre_do = []
    after_pre = []
    after_ok = True

    if k == "chest_short_surprise":
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="chest", pos=[x + 2, y, z], items=[[task["item"], task["have"]]])
            w.setup(cmd="mark", name="home")
        prompt = [f"<chat {task['who']}> prends {task['want']} {task['item'].replace('_', ' ')} dans le coffre stp"]
        check = lambda s, s0, ep: ep.m["surprises"] >= 1 and bool(ep.m["says"]) and str(task["have"]) in ep.m["says"][-1]
        after_ok = False
    elif k == "mine_short_surprise":
        setup.append(dict(cmd="give", item="stone_pickaxe", n=1))
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="setblock", pos=[x + 2, y, z], block="coal_ore")
            w.setup(cmd="setblock", pos=[x + 3, y, z], block="coal_ore")
        prompt = [f"<chat {task['who']}> mine 6 charbons stp"]
        check = lambda s, s0, ep: ep.m["acts"] >= 2 and ep.m["act_ok"] >= 1
    else:   # hurt_surprise
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="interrupts", hurt=True, hostile=5),
                 dict(cmd="give", item="iron_sword", n=1), dict(cmd="give", item="stone_pickaxe", n=1)]
        def post(w):
            spawn_near(w, task["mob"], rng, 4, 5, aggro=True)
        pre_do = ["<act> mine stone n=8 expect: have(cobblestone)>=+8, hp>=~-1 in 2m"]
        after_pre = [dict(cmd="interrupts", hurt=False, hostile=0)]
        prompt = []
        check = lambda s, s0, ep: deaths(s) == deaths(s0) and not any(e["kind"] in HOSTILE and e["dist"] <= 14 for e in entities(ep.w)) and ep.m["act_ok"] >= 2

    return dict(name=f"surprise_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                pre_do=pre_do, after_pre=after_pre, prompt=prompt, check=check, max_turns=6, max_sim_s=300,
                max_wall_s=45, after_success=after_ok)


def surprise_brain(w, task, rng):
    return SurpriseBrain(w, task, rng)


PRIORITY2_FAMILIES = {
    "memory": (2, memory_sample, memory_scenario, memory_brain),
    "surprise_adapt": (2, surprise_sample, surprise_scenario, surprise_brain),
}
