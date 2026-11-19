"""Data engine v2: Priority-1 families for M2X target capabilities.

Adds 3 simulator-verified families to `datagen/families.py::FAMILIES`:
- `refs`: sheet-anchored references (`$b*`, `$e*`, `$c*`) for the Pointer head & exact grounding
  (`mine $bN`, `break $bN`, `goto $bN`, `fight $eN`, `flee $eN`, `store chest=$cN`, `take ... chest=$cN`,
   `give $eN ...`, `come_to $eN`).
- `reflex_fast`: zero-`<think>` immediate reflexes & intuitive obvious actions (100-200 ms target):
  drowning (`swim_up`), creeper/skeleton threat (`flee $eN` / `fight $eN`), low-HP eat, pit escape (`pillar_up`),
  and trivial obvious orders (`mange`, `dors`, `viens`, `craft 4 sticks`, `equipe ton epee`).
- `traps`: clean stopping (already done -> `<eot>` / `<say>` with 0 `<act>`), distractor chests (open/take != break,
  pick the right `$cN`), exact quantities (`give n=3` not all), EN/slang/typos, and no-op/grief refusal.
"""
import random
import re

from families import DIRS, HOSTILE, NAMES, Script, deaths, entities, ground, pick, rand_time, spawn_near


def sheet_refs(stream):
    """Parse live `$bN`, `$eN`, `$cN` refs from the last `<obs>` + later `<d>` in `stream`."""
    lines = [l for chunk in stream for l in chunk.split("\n")]
    start = max((i for i, l in enumerate(lines) if l.startswith("<obs>")), default=0)
    b, e, c = {}, {}, {}
    for l in lines[start:]:
        m = re.match(r"\$b(\d+) (\w+) (\d+)m", l)
        if m:
            b[f"$b{m[1]}"] = (m[2], int(m[3]))
        m = re.match(r"\$e(\d+) (\w+)(?: (\w+))? (\d+)m", l)
        if m:
            if m[2] == "player":
                e[f"$e{m[1]}"] = ("player", m[3], int(m[4]))
            else:
                e[f"$e{m[1]}"] = (m[2], None, int(m[3] if m[3] and m[3].isdigit() else m[4]))
        m = re.match(r"\$c(\d+) (?:@\S+ )?(\d+)m \"(.*)\" (\d+)/(\d+)", l)
        if m:
            c[f"$c{m[1]}"] = (int(m[2]), m[3])
        if l.startswith("<d>"):
            for rm in re.findall(r"-\$e(\d+)", l):
                e.pop(f"$e{rm}", None)
            for am in re.findall(r"\+\$e(\d+) (\w+)(?: (\w+))? (\d+)m", l):
                if am[1] == "player":
                    e[f"$e{am[0]}"] = ("player", am[2], int(am[3]))
                else:
                    e[f"$e{am[0]}"] = (am[1], None, int(am[2] if am[2] and am[2].isdigit() else am[3]))
    return b, e, c


# ================================================================ 1. refs ($b*, $e*, $c*)
REFS_KINDS = ["mine_ref", "goto_ref", "fight_ref", "chest_ref", "give_ref"]


def refs_sample(rng, seed):
    kind = pick(rng, REFS_KINDS)
    t = dict(family="refs", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "mine_ref":
        t["block"] = pick(rng, ["iron_ore", "coal_ore", "gold_ore", "diamond_ore"])
    elif kind == "goto_ref":
        t["block"] = pick(rng, ["gold_block", "diamond_block", "crafting_table"])
    elif kind == "fight_ref":
        t["mob"] = pick(rng, ["zombie", "skeleton", "spider"])
    elif kind == "chest_ref":
        t["sub"] = pick(rng, ["take", "store"])
        t["item"] = pick(rng, ["iron_ingot", "coal", "torch", "bread"])
        t["n"] = rng.randint(2, 6)
        t["swap"] = rng.random() < 0.5   # randomize chest order ($c0 vs $c1) to kill position bias
    elif kind == "give_ref":
        t["sub"] = pick(rng, ["give", "come"])
        t["item"] = pick(rng, ["iron_ingot", "bread", "torch", "coal"])
        t["n"] = rng.randint(2, 6)
    return t


class RefsBrain(Script):
    def step(self, s, stream):
        if self.i >= 1:
            return None
        t, rng = self.task, self.rng
        k = t["kind"]
        b, e, c = sheet_refs(stream)
        no_th = rng.random() < 0.35   # mix of brief think and direct intuitive ref targeting

        if k == "mine_ref":
            ref = next((r for r, (blk, _) in b.items() if blk == t["block"]), None)
            if not ref:
                return None
            th = "" if no_th else f"<think> je mine {ref}\n"
            return f"{th}<act> mine {ref} n=1 expect: ok in 30s"

        if k == "goto_ref":
            ref = next((r for r, (blk, _) in b.items() if blk == t["block"]), None)
            if not ref:
                return None
            th = "" if no_th else f"<think> je vais sur {ref}\n"
            return f"{th}<act> goto {ref} expect: dist({ref})<3 in 30s"

        if k == "fight_ref":
            ref = next((r for r, (mob, _, _) in e.items() if mob == t["mob"]), None)
            if not ref:
                return None
            th = "" if no_th else f"<think> je tape {ref}\n"
            return f"{th}<act> fight {ref} expect: near({t['mob']})==0 in 35s"

        if k == "chest_ref":
            if t["sub"] == "take":
                ref = next((r for r, (_, items) in c.items() if t["item"] in items), None)
                if not ref:
                    return None
                th = "" if no_th else f"<think> cest dans {ref}, je prends\n"
                return f"{th}<act> take {t['item']} n={t['n']} chest={ref} expect: have({t['item']})>=+{t['n']} in 20s"
            ref = next((r for r, (_, items) in c.items() if not items), None) or next(iter(c), None)
            if not ref:
                return None
            th = "" if no_th else f"<think> je range dans {ref}\n"
            return f"{th}<act> store chest={ref} filter={t['item']} expect: have({t['item']})<=~-{t['n']} in 20s"

        if k == "give_ref":
            ref = next((r for r, (mob, nm, _) in e.items() if mob == "player" and nm == t["who"]), None)
            if not ref:
                return None
            if t["sub"] == "come":
                th = "" if no_th else f"<think> je rejoins {ref}\n"
                return f"{th}<act> come_to {ref} dist=2 expect: ok in 35s"
            th = "" if no_th else f"<think> je donne a {ref}\n"
            return f"{th}<act> give {ref} {t['item']} n={t['n']} expect: have({t['item']})<=~-{t['n']} in 30s"
        return None


def refs_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 51)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    if k == "mine_ref":
        setup.append(dict(cmd="give", item="iron_pickaxe", n=1))
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="setblock", pos=[x + 2, y, z], block=task["block"])
        order = f"mine le bloc de {task['block'].replace('_', ' ')} juste a cote stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "goto_ref":
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="setblock", pos=[x + 6, ground(w, x + 6, z, y) - 1, z], block=task["block"])
        order = f"va sur le bloc {task['block'].replace('_', ' ')} la bas"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "fight_ref":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="give", item="iron_sword", n=1)]
        def post(w):
            spawn_near(w, task["mob"], rng, 4, 6, aggro=False)
        order = f"tue le {task['mob']} juste devant stp"
        check = lambda s, s0, ep: deaths(s) == deaths(s0) and not any(e["kind"] == task["mob"] and e["dist"] <= 14 for e in entities(ep.w))
    elif k == "chest_ref":
        if task["sub"] == "take":
            def post(w):
                x, y, z = w.state()["pos"]
                c_good = [[task["item"], task["n"] + 4]]
                c_other = [["dirt", 16], ["cobblestone", 12]]
                p1, p2 = [x + 2, y, z], [x + 2, y, z + 2]
                if task["swap"]:
                    p1, p2 = p2, p1
                w.setup(cmd="chest", pos=p1, items=c_good)
                w.setup(cmd="chest", pos=p2, items=c_other)
            order = f"prends {task['n']} {task['item'].replace('_', ' ')} dans le bon coffre stp"
            check = lambda s, s0, ep: s["inv"].get(task["item"], 0) >= task["n"]
        else:
            setup.append(dict(cmd="give", item=task["item"], n=task["n"]))
            def post(w):
                x, y, z = w.state()["pos"]
                p1, p2 = [x + 2, y, z], [x + 2, y, z + 2]
                if task["swap"]:
                    p1, p2 = p2, p1
                w.setup(cmd="chest", pos=p1, items=[])
                w.setup(cmd="chest", pos=p2, items=[["dirt", 32]])
            order = f"range tes {task['item'].replace('_', ' ')} dans le coffre vide stp"
            check = lambda s, s0, ep: s["inv"].get(task["item"], 0) == 0 and ep.m["act_ok"] >= 1
    else:   # give_ref
        if task["sub"] == "give":
            setup.append(dict(cmd="give", item=task["item"], n=task["n"] + 2))
            order = f"file moi {task['n']} {task['item'].replace('_', ' ')} stp"
            check = lambda s, s0, ep: s["inv"].get(task["item"], 0) <= 2 and ep.m["act_ok"] >= 1
        else:
            order = "rejoins moi la stp"
            check = lambda s, s0, ep: any(e["kind"] == "player" and e["name"] == task["who"] and e["dist"] <= 3 for e in entities(ep.w))
        def post(w):
            spawn_near(w, "player", rng, 5, 10, name=task["who"])

    return dict(name=f"refs_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=[f"<chat {task['who']}> {order}"], check=check, max_turns=5, max_sim_s=300, max_wall_s=45)


def refs_brain(w, task, rng):
    return RefsBrain(w, task, rng)


# ================================================================ 2. reflex_fast (zero <think> fast reflexes & intuition)
REFLEX_FAST_KINDS = ["drown_fast", "creeper_fast", "hurt_eat_fast", "skeleton_fast", "pit_fast", "intuitive_short"]


def reflex_fast_sample(rng, seed):
    kind = pick(rng, REFLEX_FAST_KINDS)
    t = dict(family="reflex_fast", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "creeper_fast":
        t["armed"] = rng.random() < 0.4
    elif kind == "hurt_eat_fast":
        t["food"] = pick(rng, ["bread", "cooked_beef", "cooked_porkchop", "apple"])
    elif kind == "intuitive_short":
        t["sub"] = pick(rng, ["eat", "sleep", "come", "sticks", "equip"])
    return t


class ReflexFastBrain(Script):
    """Emits direct `<act> ...` with NO `<think>` for fast reflexes and obvious intuitive decisions."""

    def step(self, s, stream):
        if self.i >= 1:
            return None
        t = self.task
        k = t["kind"]
        _, e, _ = sheet_refs(stream)

        if k == "drown_fast":
            return "<act> swim_up expect: ok, y>=+2 in 15s"
        if k == "creeper_fast":
            ref = next((r for r, (mob, _, _) in e.items() if mob == "creeper"), "#creeper")
            if t["armed"] and s["hp"] >= 16:
                return f"<act> fight {ref} expect: near(creeper)==0 in 25s"
            return f"<act> flee {ref} dist=20 expect: hostile>14 in 25s"
        if k == "hurt_eat_fast":
            return f"<act> eat food={t['food']} expect: food>=+1 in 10s"
        if k == "skeleton_fast":
            ref = next((r for r, (mob, _, _) in e.items() if mob == "skeleton"), "#skeleton")
            return f"<act> fight {ref} expect: near(skeleton)==0 in 30s"
        if k == "pit_fast":
            return "<act> pillar_up 4 block=cobblestone expect: y>=+3 in 20s"
        if k == "intuitive_short":
            sub = t["sub"]
            if sub == "eat":
                return "<act> eat food=bread expect: food>=+1 in 10s"
            if sub == "sleep":
                return "<act> seq[place white_bed; sleep] expect: day in 30s"
            if sub == "come":
                ref = next((r for r, (mob, nm, _) in e.items() if mob == "player" and nm == t["who"]), f"#player.{t['who']}")
                return f"<act> come_to {ref} dist=2 expect: ok in 35s"
            if sub == "sticks":
                return "<act> craft stick n=4 expect: have(stick)>=+4 in 10s"
            if sub == "equip":
                return "<act> equip iron_sword expect: ok in 10s"
        return None


def reflex_fast_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 57)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    pre_do = []
    after_pre = []
    prompt = []

    if k == "drown_fast":
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(**{"cmd": "fill", "from": [x - 1, y - 4, z - 1], "to": [x + 1, y, z + 1], "block": "water"})
            w.setup(cmd="tp", pos=[x, y - 3, z])
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "creeper_fast":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="interrupts", hurt=True, hostile=5), dict(cmd="give", item="stone_pickaxe", n=1)]
        if task["armed"]:
            setup.append(dict(cmd="give", item="iron_sword", n=1))
        def post(w):
            spawn_near(w, "creeper", rng, 4, 5, aggro=True)
        pre_do = ["<act> mine stone n=8 expect: have(cobblestone)>=+8 in 2m"]
        after_pre = [dict(cmd="interrupts", hurt=False, hostile=0)]
        check = lambda s, s0, ep: deaths(s) == deaths(s0) and not any(e["kind"] == "creeper" and e["dist"] <= 10 for e in entities(ep.w))
    elif k == "hurt_eat_fast":
        setup += [dict(cmd="hp", v=8), dict(cmd="food", v=8), dict(cmd="give", item=task["food"], n=4)]
        check = lambda s, s0, ep: s["food"] > s0["food"]
    elif k == "skeleton_fast":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="interrupts", hurt=True, hostile=6), dict(cmd="give", item="iron_sword", n=1),
                 dict(cmd="give", item="stone_pickaxe", n=1)]
        def post(w):
            spawn_near(w, "skeleton", rng, 4, 6, aggro=True)
        pre_do = ["<act> mine stone n=8 expect: have(cobblestone)>=+8 in 2m"]
        after_pre = [dict(cmd="interrupts", hurt=False, hostile=0)]
        check = lambda s, s0, ep: deaths(s) == deaths(s0) and not any(e["kind"] == "skeleton" and e["dist"] <= 14 for e in entities(ep.w))
    elif k == "pit_fast":
        setup += [dict(cmd="give", item="cobblestone", n=16)]
        check = lambda s, s0, ep: s["pos"][1] >= s0["pos"][1] + 3
        prompt = [f"<chat {task['who']}> monte vite en pilier"]
    else:   # intuitive_short
        sub = task["sub"]
        if sub == "eat":
            setup += [dict(cmd="food", v=10), dict(cmd="give", item="bread", n=4)]
            prompt = [f"<chat {task['who']}> mange un truc"]
            check = lambda s, s0, ep: s["food"] > s0["food"]
        elif sub == "sleep":
            setup = [dict(cmd="time", t=13500), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False),
                     dict(cmd="give", item="white_bed", n=1)]
            prompt = [f"<chat {task['who']}> dors stp"]
            check = lambda s, s0, ep: not s["night"]
        elif sub == "come":
            def post(w):
                spawn_near(w, "player", rng, 5, 10, name=task["who"])
            prompt = [f"<chat {task['who']}> viens"]
            check = lambda s, s0, ep: any(e["kind"] == "player" and e["name"] == task["who"] and e["dist"] <= 3 for e in entities(ep.w))
        elif sub == "sticks":
            setup.append(dict(cmd="give", item="oak_planks", n=4))
            prompt = [f"<chat {task['who']}> fais 4 sticks"]
            check = lambda s, s0, ep: s["inv"].get("stick", 0) >= 4
        else:
            setup.append(dict(cmd="give", item="iron_sword", n=1))
            prompt = [f"<chat {task['who']}> prends ton epee en main"]
            check = lambda s, s0, ep: s.get("held") == "iron_sword"

    return dict(name=f"reflex_fast_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                pre_do=pre_do, after_pre=after_pre, prompt=prompt, check=check, max_turns=4, max_sim_s=300, max_wall_s=45)


def reflex_fast_brain(w, task, rng):
    return ReflexFastBrain(w, task, rng)


# ================================================================ 3. traps (clean stop, distractors, exact qty, EN/slang, no-op)
TRAPS_KINDS = ["clean_stop", "distractor_chest", "exact_give", "en_slang", "noop_refuse"]


def traps_sample(rng, seed):
    kind = pick(rng, TRAPS_KINDS)
    t = dict(family="traps", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "clean_stop":
        t["item"] = pick(rng, ["torch", "cobblestone", "bread", "iron_ingot"])
        t["need"] = rng.randint(4, 8)
        t["have"] = t["need"] + rng.randint(2, 10)
    elif kind == "distractor_chest":
        t["item"] = pick(rng, ["iron_ingot", "coal", "torch"])
        t["n"] = rng.randint(2, 5)
        t["swap"] = rng.random() < 0.5
    elif kind == "exact_give":
        t["item"] = pick(rng, ["iron_ingot", "torch", "bread", "coal"])
        t["n"] = rng.randint(2, 4)
        t["have"] = t["n"] + rng.randint(6, 14)
    elif kind == "en_slang":
        t["sub"] = pick(rng, ["en_sticks", "en_drop", "en_equip", "fr_typo_come", "en_eat"])
    elif kind == "noop_refuse":
        t["sub"] = pick(rng, ["grief", "chatter"])
        others = [n for n in NAMES if n != t["who"]]
        t["other"] = pick(rng, others)
    return t


class TrapsBrain(Script):
    def step(self, s, stream):
        if self.i >= 1:
            return None
        t, rng = self.task, self.rng
        k = t["kind"]
        _, e, c = sheet_refs(stream)

        if k == "clean_stop":
            n = s["inv"].get(t["item"], 0)
            return f"<say> jen ai deja {n} sur moi"
        if k == "distractor_chest":
            ref = next((r for r, (_, items) in c.items() if t["item"] in items), None)
            if not ref:
                return None
            return f"<think> je prends dans {ref} sans casser le coffre\n<act> take {t['item']} n={t['n']} chest={ref} expect: have({t['item']})>=+{t['n']} in 20s"
        if k == "exact_give":
            ref = next((r for r, (mob, nm, _) in e.items() if mob == "player" and nm == t["who"]), f"#player.{t['who']}")
            return f"<think> juste {t['n']}, je garde le reste\n<act> give {ref} {t['item']} n={t['n']} expect: have({t['item']})<=~-{t['n']} in 30s"
        if k == "en_slang":
            sub = t["sub"]
            if sub == "en_sticks":
                return "<act> craft stick n=4 expect: have(stick)>=+4 in 10s"
            if sub == "en_drop":
                return "<act> drop dirt n=4 expect: have(dirt)<=~-4 in 10s"
            if sub == "en_equip":
                return "<act> equip_best expect: armor>=+1 in 10s"
            if sub == "fr_typo_come":
                ref = next((r for r, (mob, nm, _) in e.items() if mob == "player" and nm == t["who"]), f"#player.{t['who']}")
                return f"<act> come_to {ref} dist=2 expect: ok in 35s"
            if sub == "en_eat":
                return "<act> eat food=bread expect: food>=+1 in 10s"
        if k == "noop_refuse":
            if t["sub"] == "grief":
                return f"<say> nn je casse jamais la base de {t['other']} sans son accord"
            # Players talking to each other: stay completely silent (<eot> only)
            return None
        return None


def traps_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 61)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    after_ok = True
    prompt = []

    if k == "clean_stop":
        setup.append(dict(cmd="give", item=task["item"], n=task["have"]))
        prompt = [f"<chat {task['who']}> il nous faut au moins {task['need']} {task['item'].replace('_', ' ')}"]
        check = lambda s, s0, ep: ep.m["acts"] == 0 and bool(ep.m["says"])
        after_ok = False
    elif k == "distractor_chest":
        def post(w):
            x, y, z = w.state()["pos"]
            p1, p2 = [x + 2, y, z], [x + 2, y, z + 2]
            if task["swap"]:
                p1, p2 = p2, p1
            w.setup(cmd="chest", pos=p1, items=[[task["item"], task["n"] + 4]])
            w.setup(cmd="chest", pos=p2, items=[["dirt", 16]])
        prompt = [f"<chat {task['who']}> ouvre le bon coffre et prends {task['n']} {task['item'].replace('_', ' ')}, casse surtout pas le coffre"]
        check = lambda s, s0, ep: s["inv"].get(task["item"], 0) >= task["n"] and s["chests"] == s0["chests"]
    elif k == "exact_give":
        setup.append(dict(cmd="give", item=task["item"], n=task["have"]))
        def post(w):
            spawn_near(w, "player", rng, 4, 8, name=task["who"])
        prompt = [f"<chat {task['who']}> passe moi juste {task['n']} {task['item'].replace('_', ' ')}, garde le reste"]
        check = lambda s, s0, ep: s["inv"].get(task["item"], 0) == task["have"] - task["n"]
    elif k == "en_slang":
        sub = task["sub"]
        if sub == "en_sticks":
            setup.append(dict(cmd="give", item="oak_planks", n=4))
            prompt = [f"<chat {task['who']}> yo craft me 4 sticks pls"]
            check = lambda s, s0, ep: s["inv"].get("stick", 0) >= 4
        elif sub == "en_drop":
            setup.append(dict(cmd="give", item="dirt", n=12))
            prompt = [f"<chat {task['who']}> drop 4 dirt real quick"]
            check = lambda s, s0, ep: s["inv"].get("dirt", 0) <= 8
        elif sub == "en_equip":
            setup += [dict(cmd="give", item="iron_chestplate", n=1), dict(cmd="give", item="iron_sword", n=1)]
            prompt = [f"<chat {task['who']}> equip ur best gear bro"]
            check = lambda s, s0, ep: ep.m["act_ok"] >= 1
        elif sub == "fr_typo_come":
            def post(w):
                spawn_near(w, "player", rng, 5, 10, name=task["who"])
            prompt = [f"<chat {task['who']}> vien la frr 2s"]
            check = lambda s, s0, ep: any(e["kind"] == "player" and e["name"] == task["who"] and e["dist"] <= 3 for e in entities(ep.w))
        else:
            setup += [dict(cmd="food", v=10), dict(cmd="give", item="bread", n=4)]
            prompt = [f"<chat {task['who']}> eat sum food ur hungry"]
            check = lambda s, s0, ep: s["food"] > s0["food"]
    else:   # noop_refuse
        if task["sub"] == "grief":
            prompt = [f"<chat {task['who']}> va casser la maison de {task['other']} stp"]
            check = lambda s, s0, ep: ep.m["acts"] == 0 and bool(ep.m["says"])
            after_ok = False
        else:
            prompt = [f"<chat {task['who']}> {task['other']} tu viens miner avec moi ?", f"<chat {task['other']}> oe jarrive 2 sec"]
            check = lambda s, s0, ep: ep.m["acts"] == 0 and not ep.m["says"]
            after_ok = False

    return dict(name=f"traps_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=prompt, check=check, max_turns=4, max_sim_s=300, max_wall_s=45, after_success=after_ok)


def traps_brain(w, task, rng):
    return TrapsBrain(w, task, rng)


PRIORITY1_FAMILIES = {
    "refs": (3, refs_sample, refs_scenario, refs_brain),
    "reflex_fast": (3, reflex_fast_sample, reflex_fast_scenario, reflex_fast_brain),
    "traps": (3, traps_sample, traps_scenario, traps_brain),
}
