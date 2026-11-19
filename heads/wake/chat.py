"""Wake-head scenarios: a player's message arrives while Maax is busy with something else.

    addressed: an order / question for Maax (datagen social family: same expert, same checks) -> answer now;
    chatter:   other players talking between themselves -> keep working (the expert has nothing to say).
The background action is started by the code (`pre_do`), the message arrives `delay` s into it.
Reads datagen/families.py, never changes it.
"""
import random

from families import BG, NAMES, Script, social_brain, social_sample, social_scenario, pick, spawn_near

CHATTER = [
    ("{a} tu viens on va au village", "ouais jarrive"),
    ("{b} t es ou", "a la mine, pourquoi"),
    ("qqn a vu mon chien", "nan"),
    ("{b} rends moi mes diams", "jamais mdr"),
    ("on fait une ferme a ble demain ?", "grave"),
    ("{b} t as vu le creeper qui a pete ma maison", "ptdr rip"),
    ("je deco, a demain", "a plus"),
    ("{b} tu me prets ta pioche", "nan jen ai besoin"),
    ("trop bien le spawn de ce seed", "ouais y a des montagnes partout"),
    ("{b} viens voir ma base", "jsuis occupe la"),
    ("lag de fou", "pareil"),
    ("{b} t as combien de fer", "genre 20"),
]
BG_TOOLS = {"stone_pickaxe": 1, "wooden_axe": 1}


class Busy(Script):
    """Chatter scenarios: Maax has nothing to answer."""
    def step(self, s, stream):
        return None


def chat_sample(rng, seed):
    kind = rng.choices(["addressed", "chatter"], [3, 1])[0]
    t = social_sample(rng, seed)
    t.update(family="wake_chat", chat=kind, bg=pick(rng, BG).format(d=pick(rng, ["north", "south", "east", "west"])),
             delay=round(rng.uniform(2, 25), 1))
    if kind == "chatter":
        a, b = rng.sample([n for n in NAMES if n != t["who"]], 2)
        x, y = pick(rng, CHATTER)
        t["chatter"] = [f"<chat {a}> {x.format(a=b, b=b)}"] + ([f"<chat {b}> {y}"] if rng.random() < 0.7 else [])
        t["others"] = [a, b]
    return t


def chat_scenario(task):
    sc = social_scenario(task)
    sc["setup"] = sc["setup"] + [dict(cmd="give", item=k, n=v) for k, v in BG_TOOLS.items()]
    sc["pre_do"] = [f"<act> {task['bg']}"]
    if task["chat"] == "chatter":
        rng = random.Random(task["seed"] + 29)

        def post(w):
            for n in task["others"]:
                spawn_near(w, "player", rng, 6, 20, name=n)
        sc.update(post_setup=post, prompt=task["chatter"], check=lambda s, s0, ep: False, max_turns=2, max_idle=1)
    sc["chat"] = dict(delay=task["delay"], lines=sc.pop("prompt"))
    sc["prompt"] = []
    return sc


def chat_brain(w, task, rng):
    return Busy(w, task, rng) if task["chat"] == "chatter" else social_brain(w, task, rng)


FAMILY = (3, chat_sample, chat_scenario, chat_brain)
