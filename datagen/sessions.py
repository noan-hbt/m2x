"""Data engine v3: long multi-player sessions (day + night, variable duration) generalizing director.py.

Teaches M2X:
- Autonomy: choosing and chaining own projects/milestones between player requests, recovering from failures.
- Proactivity: warning a player of nearby danger, announcing full chests / nightfall / milestones / morning summary,
  proposing projects — AND staying silent on player-to-player chatter or minor events ("nothing to do" labels).
- Very long tasks: multi-hour player-assigned projects with `<meta> project` / `milestone done_when=`, progress
  reports, clarification questions on ambiguous orders, polite refusal on impossible orders, and resuming autonomy.
- Playing with others: 0 to 3 simulated players (`NAMES`, never `BENCH_NAMES`), overlapping/queued orders,
  cancellations, status questions answered from real world state, cooperative sharing (`give`, `come_to`).

Solo nights (`n_players=0`) are just a special case of a session.
Output format matches `director.py` (one JSON line per session: family, task, ok, metrics, windows, turns, labels).

    sim/.venv/Scripts/python datagen/sessions.py --n 16 --start 60000 --hours 2 --jobs 8
    sim/.venv/Scripts/python datagen/sessions.py --n 200 --start 60000 --jobs 24 --out data/gen/sessions_v1.jsonl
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

import director as D  # noqa: E402
from episode import TICKS  # noqa: E402
from expert import Expert, canon, canon_inv  # noqa: E402
from families import (Guard, HOSTILE, entities, ground, last_line, peek, pick, spawn_near)  # noqa: E402
from gen import BENCH_NAMES, BENCH_ORDERS, BENCH_SEEDS, NAMES, norm  # noqa: E402

assert not (BENCH_NAMES & set(NAMES))

# ---------------------------------------------------------------- persona-aligned text banks (PERSONA.md)
# Lowercase, no trailing period, no emojis, natural French chat style.
SAY_ACK = ["ok jmen occupe", "carre jy vais", "vas y jte fais ca", "ok ca marche", "nickel jy vais", "tkt jgere"]
SAY_QUEUE = ["ok jte fais ca juste apres", "att je finis ca et jarrive", "ca marche je note pour apres", "ok juste apres ce que je fais"]
SAY_CANCEL = ["ok pas de souci", "carre je laisse tomber", "nickel jreprends mon truc", "ok ca marche"]
SAY_DONE_SHORT = ["tiens cest fait", "voila cest bon", "et voila", "tiens frr", "cest bon pour toi"]
SAY_COME = ["jarrive", "ok jviens", "jarrive 2 sec", "go jte rejoins"]
SAY_WARN = ["gaffe {mob} derriere toi {who}", "{who} attention {mob} sur toi", "creeper sur toi {who} recule" , "y a un {mob} a cote de toi {who}"]
SAY_CHEST_FULL = ["le coffre est plein jen rajoute", "plus de place dans les coffres jen fais dautres", "coffres pleins jvais en poser"]
SAY_NIGHT = ["la nuit tombe rentrez ou on dort", "il fait nuit gaffe aux mobs", "nuit qui tombe jvais dormir ou miner"]
SAY_MORNING = ["yo nuit productive : {placed} blocs poses et {stored} objets en coffre",
               "bonjour les gars, {stored} trucs ranges cette nuit",
               "nuit finie, base a {placed} blocs et {chests} coffres"]
SAY_PROJ_START = ["carre jmen occupe, je lance le projet {p}", "vas y jcommence {p}", "ok go {p}, jte tiens au courant"]
SAY_PROJ_STEP = ["{ms} cest fait, je passe a la suite", "petit point : {ms} termine", "nickel {ms} fini, jcontinue"]
SAY_PROJ_DONE = ["projet {p} fini ! viens voir quand tu peux", "cest bon {p} est termine", "voila {p} fini, propre"]

# Short order items
SHORT_ITEMS = [
    ("torch", (4, 12), "torches"),
    ("cobblestone", (8, 24), "de cobble"),
    ("oak_log", (4, 12), "buches"),
    ("coal", (4, 8), "charbons"),
    ("iron_ingot", (2, 4), "lingots de fer"),
    ("stone_pickaxe", (1, 1), "une pioche en pierre"),
    ("stone_sword", (1, 1), "une epee en pierre"),
    ("furnace", (1, 1), "un four"),
    ("chest", (1, 2), "coffres"),
    ("stick", (8, 16), "batons"),
]

# Ambiguous orders -> (player prompt, Maax clarification question, player confirmation, build kind)
AMBIGUOUS = [
    ("fais un truc style a cote de la base", "une petite tour de guet a cote de la base ca te va ?", "ouais carre go", "tower"),
    ("construis un truc cool ici stp", "une cabane en bois avec des fenetres ca te chauffe ?", "oe nickel vas y", "hut"),
    ("tu peux rajouter un batiment ?", "je fais une tour ou une cabane ? jte propose une tour", "vsy fais une tour", "tower"),
    ("amenage un peu le coin stp", "je pose une plateforme propre a cote des coffres ?", "ouais carre", "platform"),
]

# Impossible / unsupported orders -> (player prompt, Maax natural refusal)
IMPOSSIBLE = [
    ("enchante ma pioche en fortune 3 stp", "jai pas de table denchant encore dsl"),
    ("fais moi une ferme auto a ble", "jsuis pas equipe pour les fermes encore, jpeux te chercher de la bouffe sinon"),
    ("file moi 64 diamants vite", "64 diams tes fou mdr, jai pas ca du tout"),
    ("prepare des potions de force", "jai pas dalambic ni de quoi faire des potions dsl"),
    ("trade avec un villageois pour mending", "jai pas de villageois ni demeraudes la dsl"),
    ("donne moi une armure en netherite", "mdr on est pas encore au nether frr, jpeux faire du fer si tu veux"),
]

# Player-to-player chatter (Maax must stay silent!)
CHATTER = [
    ("{a} t es ou ?", "jsuis dans la grotte au nord", "ok jarrive"),
    ("eh {a} ta vu le creeper tout a lheure", "mdr ouais jai failli crever", None),
    ("{a} tu viens miner avec moi ?", "att 2 min je vide mon inventaire", "vsy"),
    ("gg {a} pour le fer", "merci bg", None),
    ("{a} ta combien de bouffe ?", "il me reste 6 steaks tranquille", None),
    ("wesh {a} ca lag pas chez toi ?", "nn nickel ici", None),
]

MARK_PLACES = ["spot_fer", "entree_mine", "coin_bois", "avant_poste", "camp"]


def safe_order(text):
    """Ensure a generated player line never collides with a frozen bench prompt."""
    if norm(text) in BENCH_ORDERS:
        return text + " stp"
    return text


# ---------------------------------------------------------------- player-driven jobs
class GivePlayer(D.Job):
    """Give `n` of `item` to `#player.<who>` (take from chest or craft/gather via Expert first)."""
    kind = "player_give"
    max_turns = 35
    max_idle_s = 900

    def __init__(self, d, who, item, n, label):
        super().__init__(d, f"donner {label} a {who}")
        self.who, self.item, self.n = who, item, n
        self.gave = False
        self.took = False

    def step(self, s, stream, ctx):
        if self.gave:
            return self.finish(True)
        inv = s["inv"]
        have = canon_inv(inv).get(canon(self.item), 0) if canon(self.item) != self.item else inv.get(self.item, 0)
        if have < self.n:
            # try taking from chests first
            stored = s["stored"].get(self.item, 0)
            if stored > 0 and not self.took:
                self.took = True
                k = min(self.n - have, stored)
                return f"<think> jen ai dans les coffres, je prends pour {self.who}\n<act> take {self.item} n={k} expect: have({self.item})>=+{k} in {D.dur(D.dist(s['pos'], self.d.home) / 3 + 20)}"
            out = self.expert(self.item, self.n, stream, self.label)
            if out == "":
                s = self.w.state()
            elif out is None:
                return self.finish(False)
            else:
                return out
        # verify player is still spawned and pick exact item name from inv
        pl = [e for e in entities(self.w) if e["kind"] == "player" and e["name"] == self.who]
        if not pl:
            return self.finish(False)
        actual = self.item
        if s["inv"].get(actual, 0) < self.n and canon(self.item) != self.item:
            actual = next((k for k, v in s["inv"].items() if canon(k) == canon(self.item) and v >= self.n), self.item)
        if s["inv"].get(actual, 0) < self.n:
            return self.finish(False)
        self.gave = True
        say = pick(self.rng, SAY_DONE_SHORT)
        return f"<think> jai tout, je file ca a {self.who}\n<say> {say}\n<act> give #player.{self.who} {actual} n={self.n} expect: have({actual})<=~-{self.n} in 40s"


class ComeToPlayer(D.Job):
    """Walk to `#player.<who>`."""
    kind = "player_come"
    night = True
    max_turns = 5

    def __init__(self, d, who):
        super().__init__(d, f"rejoindre {who}")
        self.who = who
        self.sent = False

    def step(self, s, stream, ctx):
        pl = [e for e in entities(self.w) if e["kind"] == "player" and e["name"] == self.who]
        if not pl:
            return self.finish(False)
        if pl[0]["dist"] <= 3 or self.sent:
            return self.finish(pl[0]["dist"] <= 4)
        self.sent = True
        return f"<think> {self.who} mappelle, jy vais\n<say> {pick(self.rng, SAY_COME)}\n<act> come_to #player.{self.who} dist=2 expect: ok in 45s"


class HelpPlayer(D.Job):
    """Proactively help a player threatened by a nearby hostile mob."""
    kind = "proactive_help"
    night = True
    max_turns = 4

    def __init__(self, d, who, mob):
        super().__init__(d, f"aider {who} contre {mob}")
        self.who, self.mob = who, mob
        self.sent = False

    def step(self, s, stream, ctx):
        hs = [e for e in entities(self.w) if e["kind"] == self.mob and e["dist"] <= 20]
        if not hs or self.sent:
            return self.finish(not hs)
        self.sent = True
        return f"<think> un {self.mob} menace {self.who}, je laide\n<act> fight #{self.mob} expect: near({self.mob})==0 in 40s"


# ---------------------------------------------------------------- SessionScheduler (simulated players + world events)
class SessionScheduler:
    """Injects realistic multi-player events (arrivals, orders, long projects, chatter, dangers, cancellations)."""

    def __init__(self, task, rng):
        self.task = task
        self.rng = rng
        self.players = list(task["players"])
        self.active = list(task["initial_players"])
        self.pending_join = [p for p in self.players if p not in self.active]
        self.next_ev_t = None
        self.pending_confirm = None     # (t_due, who, text, build_kind)
        self.pending_chatter = []       # [(t_due, who, text)]
        self.orders_sent = 0
        self.long_orders_sent = 0
        self.player_pos = {}            # name -> [x, y, z]

    def spawn_players(self, w):
        """Spawn all session players near the base so they are real entities in the simulator."""
        for p in self.players:
            spawn_near(w, "player", self.rng, 6, 18, name=p)
        # record approximate positions
        pos = w.state()["pos"]
        for p in self.players:
            self.player_pos[p] = list(pos)

    def schedule_confirm(self, t_now, who, text, build_kind):
        self.pending_confirm = (t_now + 10 * TICKS, who, text, build_kind)

    def poll(self, w, director):
        """Called before each turn. Returns list of stream lines (`<chat ...>`) to inject."""
        s = w.state()
        t = s["t"]
        if not self.players:
            return []
        if self.next_ev_t is None:
            self.next_ev_t = t + self.rng.randint(90, 240) * TICKS

        lines = []
        # 1. Pending confirmation for an ambiguous order
        if self.pending_confirm and t >= self.pending_confirm[0]:
            _, who, text, bkind = self.pending_confirm
            self.pending_confirm = None
            lines.append(f"<chat {who}> {text}")
            director.on_confirm(who, bkind, s)
            return lines

        # 2. Pending follow-up line of a player-to-player chatter
        if self.pending_chatter and t >= self.pending_chatter[0][0]:
            _, who, text = self.pending_chatter.pop(0)
            lines.append(f"<chat {who}> {text}")
            director.on_chatter(who, text, s)
            return lines

        if t < self.next_ev_t:
            return []

        # Schedule next event (every 3 to 9 minutes of game time)
        self.next_ev_t = t + self.rng.randint(180, 540) * TICKS

        # Occasionally a new player joins in chat
        if self.pending_join and self.rng.random() < 0.25:
            who = self.pending_join.pop(0)
            self.active.append(who)
            msg = pick(self.rng, ["yo tout le monde", "salut les gars", "re", "yo Maax ca va ?"])
            lines.append(f"<chat {who}> {msg}")
            if "Maax" in msg:
                director.on_greeting(who, s)
            else:
                director.on_chatter(who, msg, s)
            return lines

        if not self.active:
            return []

        who = pick(self.rng, self.active)

        # Possibility: cancel an ongoing player order (12% chance if one is active)
        if director.player_job_who and self.rng.random() < 0.14:
            owner = director.player_job_who
            msg = pick(self.rng, ["laisse tomber finalement cest bon", "annule jai trouve tout seul", "laisse tomber pour ca tkt"])
            lines.append(f"<chat {owner}> {msg}")
            director.on_cancel(owner, s)
            return lines

        # Possibility: player-to-player chatter (Maax must stay silent!)
        if len(self.active) >= 2 and self.rng.random() < 0.22:
            a, b = self.rng.sample(self.active, 2)
            l1, l2, l3 = pick(self.rng, CHATTER)
            lines.append(f"<chat {a}> {l1.format(a=b)}")
            self.pending_chatter.append((t + 15 * TICKS, b, l2))
            if l3:
                self.pending_chatter.append((t + 30 * TICKS, a, l3))
            director.on_chatter(a, l1.format(a=b), s)
            return lines

        # Possibility: spawn a danger near a player so Maax can proactively warn/help!
        if self.rng.random() < 0.12 and not s["night"]:
            mob = pick(self.rng, ["zombie", "creeper", "skeleton"])
            spawn_near(w, mob, self.rng, 6, 12, aggro=True)
            director.flag_player_danger(who, mob, s)
            return []

        # Pick an order type
        weights = [
            ("long", 3 if (self.long_orders_sent < 2 and not director.has_long_player_proj()) else 0),
            ("give", 4),
            ("ask", 3),
            ("come", 2),
            ("store", 1),
            ("mark", 1),
            ("ambiguous", 2 if not director.waiting_confirm else 0),
            ("refuse", 2),
        ]
        kinds, ws = zip(*weights)
        if sum(ws) == 0:
            return []
        kind = self.rng.choices(kinds, ws)[0]
        self.orders_sent += 1

        if kind == "long":
            self.long_orders_sent += 1
            tpl = pick(self.rng, [
                ("maison_cmd", "construis une vraie maison et remplis les coffres stp", "hut", True),
                ("tour_cmd", "fais nous une tour de guet et mets du stock dans les coffres", "tower", True),
                ("base_cmd", "agrandis la base avec un batiment et des coffres stp", "hut", False),
            ])
            pname, msg, bkind, with_stock = tpl
            msg = safe_order(msg)
            lines.append(f"<chat {who}> {msg}")
            director.on_long_order(who, f"{pname}_{self.long_orders_sent}", msg, bkind, with_stock, s)
        elif kind == "give":
            item, (lo, hi), fr_name = pick(self.rng, SHORT_ITEMS)
            n = self.rng.randint(lo, hi)
            if n == 1:
                msg = pick(self.rng, [f"tu peux me faire {fr_name} ?", f"file moi {fr_name} stp", f"jai besoin de {fr_name}"])
            else:
                msg = pick(self.rng, [f"passe moi {n} {fr_name} stp", f"tu peux me filer {n} {fr_name} ?", f"ramene moi {n} {fr_name}"])
            msg = safe_order(msg)
            lines.append(f"<chat {who}> {msg}")
            director.on_short_order(who, "give", dict(item=item, n=n, label=fr_name), s)
        elif kind == "ask":
            qkind = pick(self.rng, ["pos", "hp", "count", "proj"])
            if qkind == "pos":
                msg = pick(self.rng, ["t es ou Maax ?", "tes coords stp ?", "t es ou la ?"])
                args = dict(qkind="pos")
            elif qkind == "hp":
                msg = pick(self.rng, ["ca va ta vie ?", "t as combien de pv la ?"])
                args = dict(qkind="hp")
            elif qkind == "count":
                it, fr_it = pick(self.rng, [("cobblestone", "cobble"), ("coal", "charbon"), ("raw_iron", "fer"), ("torch", "torches")])
                msg = pick(self.rng, [f"t as combien de {fr_it} sur toi ?", f"il te reste combien de {fr_it} ?"])
                args = dict(qkind="count", item=it, fr=fr_it)
            else:
                msg = pick(self.rng, ["t en es ou sur la base ?", "ca avance le projet ?", "tu fais quoi la ?"])
                args = dict(qkind="proj")
            msg = safe_order(msg)
            lines.append(f"<chat {who}> {msg}")
            director.on_question(who, args, s)
        elif kind == "come":
            msg = safe_order(pick(self.rng, ["viens voir 2 sec stp", "rejoins moi stp", "viens a cote de moi"]))
            lines.append(f"<chat {who}> {msg}")
            director.on_short_order(who, "come", {}, s)
        elif kind == "store":
            msg = safe_order(pick(self.rng, ["tu peux ranger ton stuff au coffre ?", "va vider ton inventaire au coffre stp"]))
            lines.append(f"<chat {who}> {msg}")
            director.on_short_order(who, "store", {}, s)
        elif kind == "mark":
            pl = pick(self.rng, MARK_PLACES)
            msg = safe_order(pick(self.rng, [f"retiens cet endroit comme {pl}", f"note ici cest {pl}"]))
            lines.append(f"<chat {who}> {msg}")
            director.on_mark(who, pl, s)
        elif kind == "ambiguous":
            prompt, q_maax, confirm, bkind = pick(self.rng, AMBIGUOUS)
            prompt = safe_order(prompt)
            lines.append(f"<chat {who}> {prompt}")
            director.on_ambiguous(who, q_maax, confirm, bkind, s)
        elif kind == "refuse":
            prompt, reply = pick(self.rng, IMPOSSIBLE)
            prompt = safe_order(prompt)
            lines.append(f"<chat {who}> {prompt}")
            director.on_refuse(who, reply, s)

        return lines


# ---------------------------------------------------------------- SessionDirector (generalized Director)
class SessionDirector(D.Director):
    name = "session_director"

    def __init__(self, w, task, rng, scheduler):
        self.scheduler = scheduler
        super().__init__(w, task, rng)

    def reset(self):
        super().reset()
        self.order_queue = []           # queued short orders: [(who, kind, args)]
        self.player_job_who = None      # owner of current player-requested job
        self.player_projects = {}       # pname -> who
        self.immediate_says = []        # [(text, label_ev)] to emit on next turn
        self.immediate_metas = []       # meta lines to emit on next turn
        self.waiting_confirm = None     # (who, build_kind)
        self.last_proactive_t = -10**9
        self.last_night_warn_day = -1
        self.last_morning_day = self.w.state()["day"]
        self.pending_danger = None      # (who, mob)
        self.orders_done = 0
        self.orders_total = 0
        self.proactive_says = 0
        self.silences = 0

    def has_long_player_proj(self):
        return any(
            not m["done"] and not m.get("dropped") and m["project"] in self.player_projects
            for m in self.milestones.values()
        )

    def can_proact(self, s, min_gap_s=180):
        return (s["t"] - self.last_proactive_t) / TICKS >= min_gap_s

    def add_proactive_say(self, s, text, ev="proactive_info"):
        self.last_proactive_t = s["t"]
        self.proactive_says += 1
        self.immediate_says.append(text)
        self.label(s, ev, self.job)

    # ----------------------------------------------------------------- callbacks from SessionScheduler
    def on_greeting(self, who, s):
        self.immediate_says.append(pick(self.rng, [f"yo {who} tranquille et toi ?", f"salut {who} ca va", f"wesh {who}"]))
        self.label(s, "social_reply", self.job)

    def on_chatter(self, who, text, s):
        # Explicit silence label: players talking to each other, Maax stays quiet
        self.silences += 1
        self.label(s, "silence_chat", self.job)

    def flag_player_danger(self, who, mob, s):
        self.pending_danger = (who, mob)

    def on_question(self, who, args, s):
        self.orders_total += 1
        self.orders_done += 1
        qk = args["qkind"]
        if qk == "pos":
            x, y, z = s["pos"]
            ans = f"jsuis en {x} {y} {z}"
        elif qk == "hp":
            ans = f"jsuis a {round(s['hp'])} pv et {round(s['food'])} de bouffe"
        elif qk == "count":
            it = args["item"]
            n = s["inv"].get(it, 0)
            st = s["stored"].get(it, 0)
            ans = f"jai {n} {args['fr']} sur moi" + (f" et {st} au coffre" if st else "")
        else:
            done_ms = sum(1 for m in self.milestones.values() if m["done"])
            tot_ms = len(self.milestones)
            cur = self.job.label if self.job else "la base"
            ans = f"la jsuis sur {cur}, {done_ms}/{tot_ms} jalons faits et {s['placed']} blocs poses"
        self.immediate_says.append(ans)
        self.label(s, "order_done", self.job)

    def on_mark(self, who, place, s):
        self.orders_total += 1
        self.orders_done += 1
        self.immediate_metas.append(f"<meta> mark {place}")
        self.immediate_says.append(pick(self.rng, [f"ok cest note @{place}", "cest note", "ok je retiens"]))
        self.label(s, "order_done", self.job)

    def on_refuse(self, who, reply, s):
        self.orders_total += 1
        self.immediate_says.append(reply)
        self.label(s, "refuse", self.job)

    def on_ambiguous(self, who, q_maax, confirm, bkind, s):
        self.orders_total += 1
        self.waiting_confirm = (who, bkind)
        self.immediate_says.append(q_maax)
        self.label(s, "clarify", self.job)
        self.scheduler.schedule_confirm(s["t"], who, confirm, bkind)

    def on_confirm(self, who, bkind, s):
        self.waiting_confirm = None
        b = self.new_build(bkind)
        if not b:
            self.immediate_says.append("jai pas trouve de place plate a cote dsl")
            return
        pname = f"cmd_{b['name']}"
        self.player_projects[pname] = who
        self.projects[pname] = dict(goal=b["label"])
        self.known_bp.add(b["name"])
        self.immediate_metas.append(f'<meta> project new {pname} goal="{b["label"]}"')
        self.immediate_metas.append(f"<meta> {D.bp_text(b['name'], b['size'], b['prims'])}")
        self.immediate_metas.append(self.add_milestone(f"{pname}_ms", b["label"], f"built({b['name']})>=100", "build", b, project=pname))
        self.immediate_says.append(pick(self.rng, SAY_ACK))
        self.label(s, "order_recv", self.job)

    def on_short_order(self, who, kind, args, s):
        self.orders_total += 1
        self.label(s, "order_recv", self.job)
        if self.player_job_who is not None:
            # Already working on another player's order: queue it cleanly!
            self.order_queue.append((who, kind, args))
            self.immediate_says.append(pick(self.rng, SAY_QUEUE))
            return
        self.order_queue.insert(0, (who, kind, args))
        if kind != "come":
            self.immediate_says.append(pick(self.rng, SAY_ACK))
        # Interrupt autonomous job to prioritize the player's order (PERSONA.md §1)
        if self.job is not None and not self.player_job_who:
            self.label(s, "interrupt", self.job)
            self.job = None

    def on_long_order(self, who, pname, goal, bkind, with_stock, s):
        self.orders_total += 1
        self.label(s, "order_recv", self.job)
        b = self.new_build(bkind)
        if not b:
            self.immediate_says.append("jai pas trouve de spot plat pour construire dsl")
            return
        self.player_projects[pname] = who
        self.projects[pname] = dict(goal=goal)
        self.known_bp.add(b["name"])
        self.immediate_metas.append(f'<meta> project new {pname} goal="{goal}"')
        self.immediate_metas.append(f"<meta> {D.bp_text(b['name'], b['size'], b['prims'])}")
        self.immediate_metas.append(self.add_milestone(f"{pname}_build", b["label"], f"built({b['name']})>=100", "build", b, project=pname))
        if with_stock:
            st_c = s["stored"].get("cobblestone", 0) + 48
            st_l = sum(v for k, v in s["stored"].items() if k.endswith("_log")) + 24
            cond = f"stored(cobblestone)>={st_c} & stored(tag:logs)>={st_l}"
            self.pending.append(self.add_milestone(f"{pname}_stock", "remplir les coffres", cond, "stock",
                                                   {"cobblestone": st_c, "LOG": st_l}, project=pname))
        self.immediate_says.append(pick(self.rng, SAY_PROJ_START).format(p=b["label"]))
        if self.job is not None and not self.player_job_who:
            self.label(s, "interrupt", self.job)
            self.job = None

    def on_cancel(self, who, s):
        self.immediate_says.append(pick(self.rng, SAY_CANCEL))
        self.label(s, "order_cancel", self.job)
        if self.player_job_who == who:
            self.job = None
            self.player_job_who = None
        self.order_queue = [x for x in self.order_queue if x[0] != who]

    # ----------------------------------------------------------------- prioritize player milestones & orders
    def next_milestone(self):
        t = self.w.state()["t"]
        # Player-assigned projects take priority over own autonomous projects (PERSONA.md §1)
        for n, m in self.milestones.items():
            if not m["done"] and not m.get("dropped") and m["project"] in self.player_projects and self.cool.get(f"ms:{n}", 0) <= t:
                return n, m
        return super().next_milestone()

    def choose(self, s, stream):
        # 1. Proactive help if a hostile mob threatens a player
        if self.pending_danger:
            who, mob = self.pending_danger
            self.pending_danger = None
            hs = [e for e in entities(self.w) if e["kind"] == mob and e["dist"] <= 20]
            if hs:
                if self.can_proact(s, min_gap_s=60):
                    self.add_proactive_say(s, pick(self.rng, SAY_WARN).format(mob=mob, who=who), ev="proactive_warn")
                if s["hp"] >= 14 and any(k in s["inv"] for k in ("stone_sword", "iron_sword", "diamond_sword")):
                    return f"un {mob} sur {who}, je vais laider", [], HelpPlayer(self, who, mob)

        # 2. Queued short player orders (even during day, and `come`/`store` at night)
        if self.order_queue:
            who, kind, args = self.order_queue.pop(0)
            self.player_job_who = who
            if kind == "give":
                return f"{who} ma demande {args['label']}, je moccupe de ca", [], GivePlayer(self, who, args["item"], args["n"], args["label"])
            if kind == "come":
                return f"{who} mappelle", [], ComeToPlayer(self, who)
            if kind == "store":
                return f"{who} veut que je range", [], D.Store(self, label=f"ranger pour {who}")

        self.player_job_who = None
        return super().choose(s, stream)

    def check_proactivity(self, s):
        """Proactive announcements (morning summary, nightfall, full chest) with cooldown & silence labels."""
        if not self.scheduler.active:
            return
        # Morning summary after a night
        if not s["night"] and s["day"] > self.last_morning_day:
            self.last_morning_day = s["day"]
            if self.can_proact(s, min_gap_s=240) and self.rng.random() < 0.65:
                msg = pick(self.rng, SAY_MORNING).format(
                    placed=s["placed"], stored=sum(s["stored"].values()), chests=s["chests"]
                )
                self.add_proactive_say(s, msg, ev="proactive_morning")
            else:
                self.silences += 1
                self.label(s, "silence_event", self.job)
        # Nightfall warning (occasionally, not every night)
        if s["night"] and s["day"] != self.last_night_warn_day:
            self.last_night_warn_day = s["day"]
            if self.can_proact(s, min_gap_s=300) and self.rng.random() < 0.35:
                self.add_proactive_say(s, pick(self.rng, SAY_NIGHT), ev="proactive_night")
            else:
                self.silences += 1
                self.label(s, "silence_event", self.job)
        # Chest full warning (announce once per full-chest event, not every 5 min)
        if self.need_chests and self.can_proact(s, min_gap_s=300) and not getattr(self, "_announced_chest_full", False):
            self._announced_chest_full = True
            self.add_proactive_say(s, pick(self.rng, SAY_CHEST_FULL), ev="proactive_chest")
        if not self.need_chests:
            self._announced_chest_full = False

    def turn(self, stream, ctx, mode="any", scenario=None):
        s = self.w.state()
        self.check_proactivity(s)
        # Track player-job completion
        prev_who = self.player_job_who
        t = super().turn(stream, ctx, mode=mode, scenario=scenario)
        if prev_who and self.player_job_who != prev_who:
            self.orders_done += 1
            self.label(s, "order_done", None)

        # Progress reports on player-assigned milestones / projects
        extra_says = list(self.immediate_says)
        self.immediate_says.clear()
        extra_metas = list(self.immediate_metas)
        self.immediate_metas.clear()
        for n in self.just_done:
            m = self.milestones[n]
            pr = m["project"]
            if pr in self.player_projects:
                all_done = all(x["done"] or x.get("dropped") for x in self.milestones.values() if x["project"] == pr)
                label_p = self.projects.get(pr, {}).get("goal", pr)
                if len(label_p) > 40:
                    label_p = m["text"]
                if all_done:
                    self.orders_done += 1
                    extra_says.append(pick(self.rng, SAY_PROJ_DONE).format(p=label_p))
                    self.label(s, "order_done", self.job)
                else:
                    extra_says.append(pick(self.rng, SAY_PROJ_STEP).format(ms=m["text"]))
                    self.label(s, "proactive_progress", self.job)

        if not extra_says and not extra_metas:
            return t
        # Put <say> before <meta> so Normalize (max 4 meta|say) never drops the player reply
        prefix = "\n".join([f"<say> {x}" for x in extra_says[:2]] + extra_metas[:3])
        if len(extra_metas) > 3:
            self.pending = extra_metas[3:] + self.pending
        return D.Turn(prefix + "\n" + t.text, t.ms)


# ---------------------------------------------------------------- session sampling & runner
def session_sample(rng, seed, hours=None, n_players=None):
    assert seed not in BENCH_SEEDS
    if hours is None:
        hours = rng.choices([1.0, 2.0, 3.0, 4.0, 6.0], [2, 3, 2, 2, 1])[0]
    if n_players is None:
        n_players = rng.choices([0, 1, 2, 3], [1, 3, 4, 2])[0]
    players = rng.sample(NAMES, n_players)
    assert not (set(players) & BENCH_NAMES)
    n_init = min(n_players, rng.randint(1, max(1, n_players))) if n_players else 0
    initial_players = players[:n_init]
    pname, goal = pick(rng, D.GOALS)
    if n_players == 0:
        intro = pick(rng, D.INTROS)
        mode = "solo"
    else:
        who_s = ", ".join(initial_players)
        intro = f"session serveur ({who_s} en ligne)."
        mode = "multi"
    pre = rng.random() < 0.5
    header = ["<world>", intro, f"base @home : coffre $c0 a cote." + (f" projet {pname} : {goal}." if pre else ""), "</world>"]
    return dict(
        family="session",
        mode=mode,
        seed=seed,
        hours=hours,
        players=players,
        initial_players=initial_players,
        kit=dict(pick(rng, D.KITS)),
        t0=rng.choice([1000, 4000, 8000, 11500, 13000]),
        header=header,
        intro=intro,
        project=pname,
        goal=goal,
        pre_project=pre,
    )


def run_session(task, max_wall_s=600, max_calls=2500, log=None):
    from m2x import World
    assert task["seed"] not in BENCH_SEEDS
    assert not (set(task["players"]) & BENCH_NAMES)
    w = World(task["seed"])
    D.setup_world(w, task)
    rng = random.Random(task["seed"])
    scheduler = SessionScheduler(task, rng)
    scheduler.spawn_players(w)
    director = SessionDirector(w, task, rng, scheduler)
    brain = D.Normalize(Guard(w, director, rng))
    ep = D.NightEpisode(w, brain, task, log=log)
    ep.add(*task["header"], w.obs())
    if task["pre_project"]:
        line = f'<meta> project new {task["project"]} goal="{task["goal"]}"'
        ep.add(line)
        ep.add(*w.do(line))
    s0 = w.state()
    end_t = s0["t"] + int(task["hours"] * 3600 * TICKS)
    seen, windows, last_p, next_w = set(), [], D.progress(s0, set()), s0["t"] + D.WINDOW_S * TICKS
    turns = []
    t_wall = time.time()
    idle_waits = 0
    broken = False
    while True:
        s = w.state()
        if s["t"] >= end_t or time.time() - t_wall > max_wall_s or ep.m["calls"] >= max_calls:
            break
        if s["stats"].get("deaths", 0) >= 25:
            broken = True
            break
        # Inject multi-player events between turns
        injected = scheduler.poll(w, director)
        if injected:
            ep.add(*injected)
        r = ep.turn(mode="any")
        if r == "idle":
            idle_waits += 1
            out = w.do("<act> wait 30s expect: ok in 30s")
            ep.add(*[l for l in out if not l.startswith("<res>")])
        s = w.state()
        p = D.progress(s, seen)
        turns.append([s["t"], p, director.job.kind if director.job else None])
        while s["t"] >= next_w:
            windows.append(p > last_p)
            last_p, next_w = p, next_w + D.WINDOW_S * TICKS
    s1 = w.state()
    n_windows = max(1, int(task["hours"] * 3600 // D.WINDOW_S))
    windows += [False] * max(0, n_windows - len(windows))
    ep.windows.append("\n".join(ep.stream))
    # Per-turn label: progress made in the next WINDOW_S of game time
    j = 0
    for i, (t, p, _) in enumerate(turns):
        while j < len(turns) and turns[j][0] < t + D.WINDOW_S * TICKS:
            j += 1
        later = turns[j - 1][1] if j > i else p
        turns[i].append(later - p)
    m = ep.summary()
    m.pop("trace", None)
    game_h = (s1["t"] - s0["t"]) / TICKS / 3600
    ev = Counter(e[1] for e in director.labels)
    res = dict(
        seed=task["seed"],
        mode=task["mode"],
        n_players=len(task["players"]),
        broken=broken,
        ok=(not broken and m["invalid"] == 0),
        hours=round(game_h, 2),
        complete=s1["t"] >= end_t,
        placed=s1["placed"],
        stored_total=sum(s1["stored"].values()),
        stored_kinds=len(s1["stored"]),
        chests=s1["chests"],
        deaths=s1["stats"].get("deaths", 0),
        stagnant_frac=round(1 - sum(windows) / len(windows), 3) if windows else 1.0,
        orders_done=director.orders_done,
        orders_total=director.orders_total,
        proactive_says=director.proactive_says,
        silences=director.silences,
        says=len(m["says"]),
        idle_waits=idle_waits,
        wall_s=round(time.time() - t_wall, 1),
        events=dict(ev),
        milestones_done=sum(x["done"] for x in director.milestones.values()),
        milestones=len(director.milestones),
        **{k: m[k] for k in ("turns", "calls", "segs", "invalid", "format_err", "acts", "act_ok", "surprises", "compactions")},
    )
    return res, ep, turns, director.labels


def run_one(args):
    task, keep_text = args
    log = io.StringIO()
    try:
        res, ep, turns, labels = run_session(task, max_wall_s=task.get("max_wall_s", 600), log=log)
    except Exception as e:  # noqa: BLE001
        import traceback
        return dict(seed=task["seed"], ok=False, crash=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:]), None
    data = None
    if keep_text:
        data = dict(family="session", task=task, ok=res["ok"], metrics=res, windows=ep.windows, turns=turns, labels=labels)
    return res, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--start", type=int, default=60000)
    ap.add_argument("--hours", type=float, default=None, help="fixed duration in game hours (default: sampled 1-6 h)")
    ap.add_argument("--players", type=int, default=None, help="fixed player count 0..3 (default: sampled)")
    ap.add_argument("--out", default="", help="jsonl output path; empty = metrics only")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--wall", type=int, default=600)
    args = ap.parse_args()
    rng = random.Random(args.start)
    tasks = []
    for i in range(args.n):
        t = session_sample(rng, args.start + i, hours=args.hours, n_players=args.players)
        t["max_wall_s"] = args.wall
        tasks.append(t)
    t0 = time.time()
    rows = []
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    f = open(args.out, "a", encoding="utf-8") if args.out else None
    with Pool(args.jobs) as pool:
        for r, data in pool.imap(run_one, [(t, bool(f)) for t in tasks]):
            rows.append(r)
            if "crash" in r:
                print(f"  session {r['seed']}: CRASH {r['crash']}\n{r['tb']}", flush=True)
                continue
            if f and data:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")
            print(
                f"  session {r['seed']} ({r['mode']} {r['n_players']}p): {r['hours']} h, base {r['placed']}, "
                f"coffres {r['stored_total']} ({r['stored_kinds']}s), morts {r['deaths']}, stag {r['stagnant_frac']:.0%}, "
                f"ordres {r['orders_done']}/{r['orders_total']}, proact {r['proactive_says']}, silences {r['silences']}, "
                f"says {r['says']}, tours {r['turns']}, inv {r['invalid']}, {r['wall_s']} s",
                flush=True,
            )
    if f:
        f.close()
    ok = [r for r in rows if "crash" not in r]
    if ok:
        avg = lambda k: sum(r[k] for r in ok) / len(ok)
        print(
            f"{len(ok)}/{len(rows)} sessions en {time.time() - t0:.0f} s : ok {sum(r['ok'] for r in ok)}/{len(rows)}, "
            f"base moy {avg('placed'):.0f}, coffres moy {avg('stored_total'):.0f}, morts moy {avg('deaths'):.2f}, "
            f"stag moy {avg('stagnant_frac'):.0%}, ordres {sum(r['orders_done'] for r in ok)}/{sum(r['orders_total'] for r in ok)}, "
            f"proact {sum(r['proactive_says'] for r in ok)}, silences {sum(r['silences'] for r in ok)}, "
            f"invalides {sum(r['invalid'] for r in ok)}"
        )


if __name__ == "__main__":
    main()
