"""Data engine v1b: diversity families covering all remaining simulated verbs, queries, metas, and DSL constructs.

Adds 3 families to `datagen/families.py::FAMILIES`:
- `utility`: blast, smoke, fish, equip_best, sort, drop, collect, dig, break, set_spawn, pillar_up, bridge, swim_up
- `tactics`: attack, retreat, avoid, whisper (+ <say @NAME>), look, if/else, repeat
- `meta_q`: <q> recipe, <q> scan, <q> path_cost, <meta> note, <meta> forget, <meta> save_routine + routine, <meta> task

All scenarios are played through `bench/episode.py::run_task` and verified by `sim/`.
"""
import math
import random
import re

from families import (DIRS, HOSTILE, NAMES, Script, blueprint, bp_text, deaths, entities, ground, last_line, materials,
                      peek, pick, rand_time, spawn_near)

# ================================================================ 1. utility
UTILITY_KINDS = ["blast", "smoke", "fish", "equip_best", "sort", "drop", "collect", "dig", "break", "set_spawn",
                 "pillar_up", "bridge", "swim_up"]
BLAST_ORES = [("raw_iron", "iron_ingot", "fer"), ("raw_copper", "copper_ingot", "cuivre"), ("raw_gold", "gold_ingot", "or")]
SMOKE_MEATS = [("beef", "cooked_beef", "steak"), ("porkchop", "cooked_porkchop", "porc"), ("chicken", "cooked_chicken", "poulet"),
               ("mutton", "cooked_mutton", "mouton")]


def utility_sample(rng, seed):
    kind = pick(rng, UTILITY_KINDS)
    t = dict(family="utility", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "blast":
        raw, out, fr = pick(rng, BLAST_ORES)
        t.update(raw=raw, out=out, fr=fr, n=rng.randint(2, 5))
    elif kind == "smoke":
        raw, out, fr = pick(rng, SMOKE_MEATS)
        t.update(raw=raw, out=out, fr=fr, n=rng.randint(2, 5))
    elif kind == "fish":
        t["n"] = rng.randint(1, 2)
    elif kind == "equip_best":
        t["slot"] = pick(rng, [None, "armor", "weapon"])
    elif kind == "drop":
        t["item"] = pick(rng, ["cobblestone", "dirt", "oak_log", "coal"])
        t["n"] = rng.randint(2, 8)
    elif kind == "collect":
        t["item"] = pick(rng, ["cobblestone", "oak_log", "iron_ingot"])
    elif kind == "pillar_up":
        t["n"] = rng.randint(3, 5)
    elif kind == "bridge":
        t["dir"] = pick(rng, DIRS)
        t["n"] = rng.randint(3, 5)
    elif kind == "set_spawn":
        t["bed"] = pick(rng, ["white_bed", "red_bed", "blue_bed"])
    return t


class UtilityBrain(Script):
    def step(self, s, stream):
        t, rng = self.task, self.rng
        k = t["kind"]
        if k == "blast":
            if s["inv"].get(t["out"], 0) >= t["n"] or self.i > 1:
                return None
            return (f"<think> je pose le haut fourneau et je fais fondre le {t['fr']}\n"
                    f"<act> seq[place blast_furnace; blast {t['raw']} n={t['n']}] expect: have({t['out']})>=+{t['n']} in {t['n'] * 6 + 20}s")
        if k == "smoke":
            if s["inv"].get(t["out"], 0) >= t["n"] or self.i > 1:
                return None
            return (f"<think> je pose le fumoir et je cuis ca vite\n"
                    f"<act> seq[place smoker; smoke {t['raw']} n={t['n']}] expect: have({t['out']})>=+{t['n']} in {t['n'] * 6 + 20}s")
        if k == "fish":
            if self.i >= 1:
                return None
            return f"<think> je peche au bord de leau\n<act> fish n={t['n']} expect: ok in {t['n'] * 2}m"
        if k == "equip_best":
            if self.i >= 1:
                return None
            sl = f" slot={t['slot']}" if t["slot"] else ""
            exp = "armor>=+1" if t["slot"] in (None, "armor") else "ok"
            return f"<think> je mequipe avec ce que jai de mieux\n<act> equip_best{sl} expect: {exp} in 10s"
        if k == "sort":
            if self.i >= 1:
                return None
            return "<think> je trie le coffre de la base\n<act> sort chest=@home expect: ok in 15s"
        if k == "drop":
            if self.i >= 1:
                return None
            return f"<think> je jette ca au sol\n<act> drop {t['item']} n={t['n']} expect: have({t['item']})<=~-{t['n']} in 10s"
        if k == "collect":
            if self.i == 0:
                return f"<think> je pose puis je ramasse ce qui est par terre\n<act> drop {t['item']} n=2 expect: have({t['item']})<=~-2 in 10s"
            if self.i == 1:
                return f"<think> je ramasse les objets au sol\n<act> collect {t['item']} radius=16 expect: have({t['item']})>=+1 in 20s"
            return None
        if k == "dig":
            if self.i >= 1:
                return None
            return "<think> je creuse la zone demandee\n<act> dig ((~2,~,~),(~3,~1,~1)) expect: ok in 30s"
        if k == "break":
            if self.i >= 1:
                return None
            return "<think> je casse le bloc devant\n<act> break (~1,~,~) expect: ok in 15s"
        if k == "set_spawn":
            if self.i >= 1:
                return None
            return f"<think> je pose le lit et je fixe mon spawn\n<say> je pose mon spawn ici\n<act> seq[place {t['bed']}; set_spawn] expect: ok in 15s"
        if k == "pillar_up":
            if self.i >= 1:
                return None
            return f"<think> je monte en pilier\n<act> pillar_up {t['n']} block=cobblestone expect: y>=+{t['n'] - 1} in 25s"
        if k == "bridge":
            if self.i >= 1:
                return None
            return f"<think> je fais un pont en cobble vers {t['dir']}\n<act> bridge {t['dir']} {t['n']} block=cobblestone expect: ok in 30s"
        if k == "swim_up":
            if self.i >= 1:
                return None
            return "<think> je remonte a la surface vite\n<act> swim_up expect: ok, y>=+2 in 20s"
        return None


def utility_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 31)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    if k == "blast":
        setup += [dict(cmd="give", item="blast_furnace", n=1), dict(cmd="give", item=task["raw"], n=task["n"]), dict(cmd="give", item="coal", n=4)]
        order = f"fais fondre {task['n']} de {task['fr']} au haut fourneau stp"
        check = lambda s, s0, ep: s["inv"].get(task["out"], 0) >= task["n"]
    elif k == "smoke":
        setup += [dict(cmd="give", item="smoker", n=1), dict(cmd="give", item=task["raw"], n=task["n"]), dict(cmd="give", item="coal", n=4)]
        order = f"cuis {task['n']} {task['fr']} au fumoir stp"
        check = lambda s, s0, ep: s["inv"].get(task["out"], 0) >= task["n"]
    elif k == "fish":
        setup += [dict(cmd="give", item="fishing_rod", n=1)]
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(**{"cmd": "fill", "from": [x + 2, y - 2, z - 1], "to": [x + 4, y - 1, z + 1], "block": "water"})
        order = f"peche {task['n']} poisson stp" if task["n"] == 1 else f"va pecher {task['n']} poissons stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "equip_best":
        setup += [dict(cmd="give", item="iron_chestplate", n=1), dict(cmd="give", item="iron_helmet", n=1),
                  dict(cmd="give", item="iron_sword", n=1), dict(cmd="give", item="wooden_sword", n=1)]
        order = "equipe ton meilleur stuff stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "sort":
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="chest", pos=[x + 2, y, z], items=[["cobblestone", 12], ["oak_log", 6], ["coal", 4], ["cobblestone", 8]])
            w.setup(cmd="mark", name="home")
        order = "trie le coffre de la base stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "drop":
        setup += [dict(cmd="give", item=task["item"], n=task["n"] + 4)]
        order = f"lache {task['n']} {task['item'].replace('_', ' ')} par terre stp"
        check = lambda s, s0, ep: s["inv"].get(task["item"], 0) <= s0["inv"].get(task["item"], 0) - task["n"]
    elif k == "collect":
        setup += [dict(cmd="give", item=task["item"], n=6)]
        order = f"pose et ramasse du {task['item'].replace('_', ' ')} par terre"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 2
    elif k == "dig":
        setup += [dict(cmd="give", item="stone_shovel", n=1), dict(cmd="give", item="stone_pickaxe", n=1)]
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(**{"cmd": "fill", "from": [x + 2, y, z], "to": [x + 3, y + 1, z + 1], "block": "dirt"})
        order = "degage le petit tas de terre devant toi stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "break":
        setup += [dict(cmd="give", item="stone_pickaxe", n=1)]
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="setblock", pos=[x + 1, y, z], block="dirt")
        order = "casse le bloc juste a lest de toi stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "set_spawn":
        setup += [dict(cmd="give", item=task["bed"], n=1)]
        order = "pose ton lit et mets ton point de spawn ici"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "pillar_up":
        setup += [dict(cmd="give", item="cobblestone", n=16)]
        order = f"monte de {task['n']} blocs en pilier stp"
        check = lambda s, s0, ep: s["pos"][1] >= s0["pos"][1] + task["n"] - 1
    elif k == "bridge":
        setup += [dict(cmd="give", item="cobblestone", n=24)]
        dvec = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}[task["dir"]]
        def post(w):
            x, y, z = w.state()["pos"]
            dx, dz = dvec
            a = [x + dx, y - 2, z + dz]
            b = [x + dx * (task["n"] + 1), y - 1, z + dz * (task["n"] + 1)]
            w.setup(**{"cmd": "fill", "from": a, "to": b, "block": "water"})
        order = f"fais un pont de {task['n']} blocs vers {task['dir']} stp"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    else:   # swim_up
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(**{"cmd": "fill", "from": [x - 1, y - 4, z - 1], "to": [x + 1, y, z + 1], "block": "water"})
            w.setup(cmd="tp", pos=[x, y - 3, z])
        order = "remonte vite hors de leau !"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1

    return dict(name=f"utility_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=[f"<chat {task['who']}> {order}"], check=check, max_turns=6, max_sim_s=600, max_wall_s=60)


def utility_brain(w, task, rng):
    return UtilityBrain(w, task, rng)


# ================================================================ 2. tactics
TACTICS_KINDS = ["attack", "retreat", "avoid", "whisper", "look", "if_combat", "repeat_chop"]


def tactics_sample(rng, seed):
    kind = pick(rng, TACTICS_KINDS)
    t = dict(family="tactics", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "attack":
        t["mob"] = pick(rng, ["zombie", "spider", "skeleton"])
    elif kind == "avoid":
        t["mob"] = pick(rng, ["creeper", "zombie", "skeleton"])
    elif kind == "whisper":
        t["private_seg"] = rng.random() < 0.5
        t["n_diam"] = rng.randint(1, 5)
    elif kind == "if_combat":
        t["hp"] = rng.choice([8, 10, 18, 20])
    return t


class TacticsBrain(Script):
    def step(self, s, stream):
        t = self.task
        k = t["kind"]
        if self.i >= 1:
            return None
        if k == "attack":
            return f"<think> je tape ce {t['mob']}\n<act> attack #{t['mob']} expect: ok in 20s"
        if k == "retreat":
            return "<think> trop chaud ici je me replie a la base\n<act> retreat to=@home expect: dist(@home)<6 in 40s"
        if k == "avoid":
            return f"<think> je reste loin du {t['mob']}\n<act> avoid #{t['mob']} radius=14 expect: hostile>10 in 30s"
        if k == "whisper":
            n = s["inv"].get("diamond", 0)
            if t["private_seg"]:
                return f"<think> je lui reponds en prive\n<say @{t['who']}> chut jai {n} diams sur moi"
            return f"<think> je lui chuchote le nombre\n<act> whisper #player.{t['who']} \"chut jai {n} diams\" expect: ok in 10s"
        if k == "look":
            return f"<think> je regarde vers {t['who']}\n<act> look #player.{t['who']} expect: ok in 5s"
        if k == "if_combat":
            return "<think> si jai peu de vie je mange sinon je tape le zombie\n<act> if(hp<12) eat else fight #zombie expect: ok in 40s"
        if k == "repeat_chop":
            return "<think> je prends 4 buches, deux fois\n<act> repeat(2) mine tag:logs n=4 expect: have(tag:logs)>=+8 in 2m"
        return None


def tactics_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 37)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    after_ok = True
    if k == "attack":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="give", item="iron_sword", n=1)]
        def post(w):
            spawn_near(w, task["mob"], rng, 3, 5, aggro=False)
        order = f"mets un coup au {task['mob']} la"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "retreat":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="hp", v=8), dict(cmd="mark", name="home")]
        def post(w):
            x, y, z = w.state()["pos"]
            tx, tz = x + 10, z
            w.setup(cmd="tp", pos=[tx, ground(w, tx, tz, y), tz])
            spawn_near(w, "zombie", rng, 6, 8, aggro=False)
        order = "replie toi vite a la base"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "avoid":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False)]
        def post(w):
            spawn_near(w, task["mob"], rng, 5, 7, aggro=False)
        order = f"evite le {task['mob']} reste loin"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "whisper":
        setup += [dict(cmd="give", item="diamond", n=task["n_diam"])]
        def post(w):
            spawn_near(w, "player", rng, 4, 8, name=task["who"])
        order = "dis moi en prive t as combien de diamants ?"
        if task["private_seg"]:
            check = lambda s, s0, ep: any(f"<say @{task['who']}>" in c and str(task["n_diam"]) in c for c in ep.stream)
            after_ok = False
        else:
            check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "look":
        def post(w):
            spawn_near(w, "player", rng, 4, 8, name=task["who"])
        order = "regarde moi 2 sec"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    elif k == "if_combat":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="hp", v=task["hp"]), dict(cmd="food", v=12), dict(cmd="give", item="bread", n=4),
                 dict(cmd="give", item="iron_sword", n=1)]
        def post(w):
            spawn_near(w, "zombie", rng, 4, 6, aggro=False)
        order = "mange si tes bas en vie sinon tue le zombie"
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1
    else:   # repeat_chop
        setup += [dict(cmd="give", item="stone_axe", n=1)]
        order = pick(rng, ["ramene 8 buches en deux fois stp", "fais deux tours de 4 buches"])
        check = lambda s, s0, ep: ep.m["act_ok"] >= 1

    return dict(name=f"tactics_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=[f"<chat {task['who']}> {order}"], check=check, max_turns=6, max_sim_s=600, max_wall_s=60,
                after_success=after_ok)


def tactics_brain(w, task, rng):
    return TacticsBrain(w, task, rng)


# ================================================================ 3. meta_q
META_Q_KINDS = ["recipe", "scan", "path_cost", "note", "forget", "routine", "task"]


def meta_q_sample(rng, seed):
    kind = pick(rng, META_Q_KINDS)
    t = dict(family="meta_q", kind=kind, seed=seed, who=pick(rng, NAMES))
    if kind == "recipe":
        t["item"] = pick(rng, ["torch", "stick", "chest", "crafting_table", "furnace"])
    elif kind == "note":
        t["key"] = pick(rng, ["grotte", "fer", "portail", "village"])
        t["text"] = pick(rng, ["grotte pleine de fer au nord", "village a lest", "spot sable au sud", "entree mine sous le chene"])
    elif kind == "forget":
        t["place"] = pick(rng, ["vieux_camp", "ancien_spot", "mine_tmp"])
    elif kind == "path_cost":
        t["place"] = pick(rng, ["avant_poste", "spot_bois", "mine"])
    return t


class MetaQBrain(Script):
    def step(self, s, stream):
        t = self.task
        k = t["kind"]
        if k == "recipe":
            if self.i == 0:
                return f"<think> je verifie la recette\n<q> recipe {t['item']}"
            if self.i == 1:
                return f"<think> nickel je craft\n<act> craft {t['item']} n=1 expect: have({t['item']})>=+1 in 15s"
            return None
        if k == "scan":
            if self.i == 0:
                return "<think> je scanne autour pour lui dire\n<q> scan radius=16"
            if self.i == 1:
                rq = last_line(stream, "<res q>")
                summary = rq.replace("<res q>", "").strip()[:60] or "rien de special"
                return f"<say> autour de moi jai : {summary}"
            return None
        if k == "path_cost":
            if self.i == 0:
                return f"<think> je regarde la distance jusqua @{t['place']}\n<q> path_cost @{t['place']}"
            if self.i == 1:
                rq = last_line(stream, "<res q>").replace("<res q>", "").strip()
                return f"<think> jy vais\n<say> {rq[:40] or 'cest pas loin'}, jy vais\n<act> goto @{t['place']} expect: dist(@{t['place']})<4 in 2m"
            return None
        if k == "note":
            if self.i >= 1:
                return None
            return f"<think> je garde ca en memoire\n<meta> note \"{t['text']}\" key={t['key']}\n<say> ok cest note"
        if k == "forget":
            if self.i >= 1:
                return None
            return f"<think> jefface ce repere\n<meta> forget {t['place']}\n<say> ok jai oublie @{t['place']}"
        if k == "routine":
            if self.i == 0:
                return "<think> je cree la routine bois et je la lance\n<meta> save_routine bois mine tag:logs n=4\n<act> routine bois expect: have(tag:logs)>=+4 in 1m"
            return None
        if k == "task":
            if self.i == 0:
                return "<think> je note la tache et je fais les torches\n<meta> task add \"faire 4 torches\"\n<act> craft torch n=4 expect: have(torch)>=+4 in 15s"
            if self.i == 1:
                return "<meta> task done 1\n<say> voila les 4 torches cest fait"
            return None
        return None


def meta_q_scenario(task):
    k = task["kind"]
    setup = [dict(cmd="time", t=rand_time(random.Random(task["seed"] + 97), False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    after_ok = True
    if k == "recipe":
        need = {"torch": [("coal", 2), ("stick", 2)], "stick": [("oak_planks", 4)], "chest": [("oak_planks", 8), ("crafting_table", 1)],
                "crafting_table": [("oak_planks", 4)], "furnace": [("cobblestone", 8), ("crafting_table", 1)]}[task["item"]]
        for it, n in need:
            setup.append(dict(cmd="give", item=it, n=n))
        def post(w):
            if task["item"] in ("chest", "furnace"):
                x, y, z = w.state()["pos"]
                w.setup(cmd="setblock", pos=[x + 1, y, z], block="crafting_table")
        order = f"verifie la recette et fais moi {task['item'].replace('_', ' ')} stp"
        check = lambda s, s0, ep: s["inv"].get(task["item"], 0) >= 1 and ep.m["qs"] >= 1
    elif k == "scan":
        order = "regarde ce quil y a autour de toi et dis moi"
        check = lambda s, s0, ep: ep.m["qs"] >= 1 and bool(ep.m["says"])
        after_ok = False
    elif k == "path_cost":
        def post(w):
            x, y, z = w.state()["pos"]
            w.setup(cmd="mark", name=task["place"], pos=[x + 8, ground(w, x + 8, z, y), z])
        order = f"cest loin @{task['place']} ? vas y stp"
        check = lambda s, s0, ep: ep.m["qs"] >= 1 and ep.m["act_ok"] >= 1
    elif k == "note":
        order = f"note ca pour plus tard : {task['text']}"
        check = lambda s, s0, ep: any("<meta> note " in c for c in ep.stream)
        after_ok = False
    elif k == "forget":
        setup.append(dict(cmd="mark", name=task["place"]))
        order = f"oublie le lieu @{task['place']} stp"
        check = lambda s, s0, ep: any(f"<meta> forget {task['place']}" in c for c in ep.stream)
        after_ok = False
    elif k == "routine":
        setup.append(dict(cmd="give", item="stone_axe", n=1))
        order = "enregistre une routine pour couper du bois et lance la"
        check = lambda s, s0, ep: "bois" in ep.known["routines"] and ep.m["act_ok"] >= 1
    else:   # task
        setup += [dict(cmd="give", item="coal", n=2), dict(cmd="give", item="stick", n=2)]
        order = "note toi de faire 4 torches et fais le stp"
        check = lambda s, s0, ep: s["inv"].get("torch", 0) >= 4 and any("<meta> task done 1" in c for c in ep.stream)
        after_ok = False

    return dict(name=f"meta_q_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post,
                prompt=[f"<chat {task['who']}> {order}"], check=check, max_turns=6, max_sim_s=600, max_wall_s=60,
                after_success=after_ok)


def meta_q_brain(w, task, rng):
    return MetaQBrain(w, task, rng)


# ================================================================ 4. reactive (continuous play + mid-action twists, restrained chat)
REACTIVE_KINDS = ["wave_2mobs", "creeper_build", "inv_full_adapt", "night_adapt"]
WAVE_MOBS = ["zombie", "skeleton", "spider"]


def reactive_sample(rng, seed):
    kind = pick(rng, REACTIVE_KINDS)
    t = dict(family="reactive", kind=kind, seed=seed, who=pick(rng, NAMES), with_player=rng.random() < 0.5)
    if kind == "wave_2mobs":
        t["m1"] = pick(rng, WAVE_MOBS)
        t["m2"] = pick(rng, WAVE_MOBS)
        t["goal"] = pick(rng, ["cobblestone", "oak_log"])
    elif kind == "creeper_build":
        name, size, prims, label = blueprint(rng, "wall")
        t.update(bp_name=name, size=size, prims=prims, label=label, facing=pick(rng, DIRS))
    elif kind == "night_adapt":
        t["bed"] = pick(rng, ["white_bed", "red_bed", "blue_bed"])
    return t


class ReactiveBrain(Script):
    def reset(self):
        super().reset()
        self.wave_cleared = 0
        self.said_after = False
        self.defined_bp = False
        self.cleared_junk = False
        self.slept = False

    def step(self, s, stream):
        t, rng = self.task, self.rng
        k = t["kind"]
        hs = [e for e in entities(self.w) if e["kind"] in HOSTILE and e["dist"] <= 16]

        if k == "wave_2mobs":
            if hs:
                m = min(hs, key=lambda e: e["dist"])["kind"]
                self.wave_cleared += 1
                th = (f"encore un {m} qui vient de spawn, je le fume"
                      if self.wave_cleared >= 2 else f"un {m} qui me tombe dessus, je le tue")
                return f"<think> {th}\n<act> fight #{m} expect: near({m})==0 in 40s"
            say = ""
            if self.wave_cleared >= 2 and not self.said_after:
                self.said_after = True
                if t["with_player"]:
                    m2 = t["m2"]
                    say = f"<say> {pick(rng, [f'cest bon jai fume le {m2} aussi, je reprends', 'les deux mobs sont morts, je continue'])}\n"
            if t["goal"] == "cobblestone":
                if s["inv"].get("cobblestone", 0) >= 8:
                    return say + "<say> voila la cobble" if (t["with_player"] and not say) else (say.strip() or None)
                th = "bon cest calme, je reprends la cobble" if self.wave_cleared else "je mine la cobble"
                return f"<think> {th}\n{say}<act> mine stone n=8 expect: have(cobblestone)>=+4 in 2m"
            else:
                logs = sum(v for kk, v in s["inv"].items() if kk.endswith("_log"))
                if logs >= 4:
                    return say + "<say> voila le bois" if (t["with_player"] and not say) else (say.strip() or None)
                th = "cest regle, je coupe le bois" if self.wave_cleared else "je coupe un arbre"
                return f"<think> {th}\n{say}<act> mine tag:logs n=4 expect: have(tag:logs)>=+4 in 1m"

        if k == "creeper_build":
            if hs:
                self.wave_cleared += 1
                m = min(hs, key=lambda e: e["dist"])["kind"]
                if s["hp"] >= 16 and s["inv"].get("iron_sword"):
                    return f"<think> un {m} pres du chantier, je le fume vite avant quil pete\n<act> fight #{m} expect: near({m})==0 in 30s"
                return f"<think> {m} trop pres, je leloigne du chantier\n<act> flee #{m} dist=20 expect: hostile>14 in 30s"
            say = ""
            if self.wave_cleared and not self.said_after:
                self.said_after = True
                if t["with_player"]:
                    say = f"<say> {pick(rng, ['ouf le creeper a pas touche le mur', 'cest bon creeper regle, je finis le mur'])}\n"
            if not self.defined_bp:
                self.defined_bp = True
                return f"<think> je pose le plan du mur\n{say}<meta> {bp_text(t['bp_name'], t['size'], t['prims'])}"
            out = self.w.clone().do(f"<act> wait 1s expect: built({t['bp_name']})>=100 in 1s")
            if not any("surprise" in l for l in out):
                return say.strip() or None
            if self.i > 8:
                return None
            th = "je finis le mur" if self.wave_cleared else "go construire le mur"
            return f"<think> {th}\n{say}<act> build {t['bp_name']} at=(~2,~-1,~2) facing={t['facing']} expect: built({t['bp_name']})>=100 in 2m"

        if k == "inv_full_adapt":
            if s["inv"].get("cobblestone", 0) >= 8:
                return None
            if not self.cleared_junk:
                self.cleared_junk = True
                # Routine inventory maintenance: stay silent (no <say>)
                return ("<think> inventaire quasi plein de junk, je vide avant de miner\n"
                        "<meta> keep [stone_pickaxe, bread, cobblestone]\n"
                        "<act> toss_junk expect: free_slots>=+2 in 15s")
            if self.i > 5:
                return None
            return "<think> nickel jai de la place, je mine la cobble\n<act> mine stone n=8 expect: have(cobblestone)>=+8 in 2m"

        if k == "night_adapt":
            if s["night"] and not self.slept:
                self.slept = True
                say = f"<say> {pick(rng, ['il fait nuit je dors vite fait', 'nuit qui tombe, dodo rapide'])}\n" if (t["with_player"] and rng.random() < 0.4) else ""
                return f"<think> la nuit tombe, je pose le lit et je dors avant de continuer\n{say}<act> seq[place {t['bed']}; sleep] expect: day in 30s"
            if s["inv"].get("cobblestone", 0) >= 8:
                return None
            if self.i > 6:
                return None
            return "<think> il fait jour, je mine la cobble\n<act> mine stone n=8 expect: have(cobblestone)>=+8 in 2m"
        return None


def reactive_scenario(task):
    k = task["kind"]
    rng = random.Random(task["seed"] + 43)
    setup = [dict(cmd="time", t=rand_time(rng, False)), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False)]
    post = None
    inject = None
    pre_do = []
    if k == "wave_2mobs":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="interrupts", hurt=True, hostile=5),
                 dict(cmd="give", item="iron_sword", n=1), dict(cmd="give", item="stone_pickaxe", n=1),
                 dict(cmd="give", item="stone_axe", n=1), dict(cmd="give", item="bread", n=4)]
        def post(w):
            if task["with_player"]:
                spawn_near(w, "player", rng, 6, 12, name=task["who"])
            spawn_near(w, task["m1"], rng, 4, 6, aggro=True)
        spawned2 = []
        def inject(ep, w):
            if not spawned2 and ep.m["turns"] >= 1:
                spawned2.append(1)
                spawn_near(w, task["m2"], rng, 5, 8, aggro=True)
                d = w.sim.delta()
                return [d] if d else []
            return []
        pre_do = ["<act> mine stone n=8 expect: have(cobblestone)>=+8 in 2m"] if task["goal"] == "cobblestone" else ["<act> mine tag:logs n=4 expect: have(tag:logs)>=+4 in 1m"]
        prompt = [f"<chat {task['who']}> ramene un peu de {'cobble' if task['goal'] == 'cobblestone' else 'bois'} stp"] if task["with_player"] else []
        def check(s, s0, ep):
            if deaths(s) > deaths(s0) or not spawned2:
                return False
            no_h = not any(e["kind"] in HOSTILE and e["dist"] <= 14 for e in entities(ep.w))
            got = s["inv"].get("cobblestone", 0) >= 8 if task["goal"] == "cobblestone" else sum(v for kk, v in s["inv"].items() if kk.endswith("_log")) >= 4
            return no_h and got
    elif k == "creeper_build":
        setup = [dict(cmd="time", t=rand_time(rng, True)), dict(cmd="peaceful", on=False), dict(cmd="spawning", on=False),
                 dict(cmd="give", item="iron_sword", n=1), dict(cmd="give", item="stone_pickaxe", n=1)]
        def post(w):
            if task["with_player"]:
                spawn_near(w, "player", rng, 6, 12, name=task["who"])
            task["prims"] = [p.replace("WOOD", "oak_planks") for p in task["prims"]]
            for it, n in materials(w, task["bp_name"], task["size"], task["prims"]).items():
                w.setup(cmd="give", item=it, n=n + 4)
        spawned = []
        def inject(ep, w):
            if not spawned and ep.m["turns"] >= 1:
                spawned.append(1)
                spawn_near(w, "creeper", rng, 5, 8, aggro=True)
                d = w.sim.delta()
                return [d] if d else []
            return []
        prompt = [f"<chat {task['who']}> construis {task['label']} ici stp"] if task["with_player"] else []
        def check(s, s0, ep):
            if deaths(s) > deaths(s0) or not spawned:
                return False
            out = ep.w.clone().do(f"<act> wait 1s expect: built({task['bp_name']})>=100 in 1s")
            return not any("surprise" in l for l in out)
    elif k == "inv_full_adapt":
        setup += [dict(cmd="give", item="stone_pickaxe", n=1), dict(cmd="give", item="bread", n=4),
                  dict(cmd="give", item="dirt", n=64 * 12), dict(cmd="give", item="gravel", n=64 * 12),
                  dict(cmd="give", item="rotten_flesh", n=64 * 8)]
        prompt = [f"<chat {task['who']}> mine 8 de cobble stp"]
        check = lambda s, s0, ep: s["inv"].get("cobblestone", 0) >= 8
    else:   # night_adapt
        setup = [dict(cmd="time", t=13200), dict(cmd="peaceful", on=True), dict(cmd="spawning", on=False),
                 dict(cmd="give", item="stone_pickaxe", n=1), dict(cmd="give", item=task["bed"], n=1)]
        def post(w):
            if task["with_player"]:
                spawn_near(w, "player", rng, 6, 12, name=task["who"])
        prompt = [f"<chat {task['who']}> mine 8 de cobble quand tu peux"] if task["with_player"] else []
        check = lambda s, s0, ep: not s["night"] and s["inv"].get("cobblestone", 0) >= 8

    after_pre = [dict(cmd="interrupts", hurt=False, hostile=0)] if k == "wave_2mobs" else []
    return dict(name=f"reactive_{k}_{task['seed']}", seed=task["seed"], setup=setup, post_setup=post, pre_do=pre_do,
                after_pre=after_pre, inject=inject, prompt=prompt, check=check, max_turns=12, max_sim_s=900, max_wall_s=60)


def reactive_brain(w, task, rng):
    return ReactiveBrain(w, task, rng)


DIVERSITY_FAMILIES = {
    "utility": (3, utility_sample, utility_scenario, utility_brain),
    "tactics": (2, tactics_sample, tactics_scenario, tactics_brain),
    "meta_q": (2, meta_q_sample, meta_q_scenario, meta_q_brain),
    "reactive": (2, reactive_sample, reactive_scenario, reactive_brain),
}
