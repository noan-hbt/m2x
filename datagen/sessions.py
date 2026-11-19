"""Data engine v3: long multi-player sessions (day + night, variable duration) generalizing director.py.

Teaches M2X:
- Autonomy: choosing and chaining own projects/milestones between player requests, recovering from failures.
- Proactivity: warning a player of nearby danger, helping a hurt player, announcing discoveries (iron/diamonds),
  full chests, nightfall, milestones, morning summary, proposing projects — AND staying silent on player-to-player
  chatter or minor events ("nothing to do" labels).
- Very long tasks: 6 varied multi-hour player-assigned projects (Nether prep, big base, team iron gear, pro chest
  room, fortification, deep mining) with `<meta> project` / `milestone done_when=`, progress reports, clarification
  questions on ambiguous orders, polite refusal on impossible orders, and resuming autonomy.
- Deep multi-player cooperation: 0 to 3 simulated players (`SimPlayer`) who genuinely arrive (`spawn`), move around
  (`move_player`), act in the world (deposit/take in shared chests via `chest_add`, light up/build around the base
  via `setblock`, take damage via `player_hp`), and leave (`despawn_player`); `follow`, `give`, `come_to`, divided
  labor, overlapping/conflicting orders, cancellations, and status questions answered from real world state.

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
from expert import canon, canon_inv  # noqa: E402
from families import (Guard, entities, food_in, ground, last_line, pick)  # noqa: E402
from gen import BENCH_NAMES, BENCH_ORDERS, BENCH_SEEDS, NAMES, norm  # noqa: E402

assert not (BENCH_NAMES & set(NAMES))

# ---------------------------------------------------------------- persona-aligned text banks (PERSONA.md)
SAY_ACK = ["ok jmen occupe", "carre jy vais", "vas y jte fais ca", "ok ca marche", "nickel jy vais", "tkt jgere"]
SAY_QUEUE = ["ok jte fais ca juste apres", "att je finis ca et jarrive", "ca marche je note pour apres", "ok juste apres ce que je fais"]
SAY_PRIORITIZE = ["ok si cest urgent je passe dessus tout de suite", "carre je mets ca en priorite", "ok je pause le reste jarrive"]
SAY_CANCEL = ["ok pas de souci", "carre je laisse tomber", "nickel jreprends mon truc", "ok ca marche"]
SAY_DONE_SHORT = ["tiens cest fait", "voila cest bon", "et voila", "tiens frr", "cest bon pour toi"]
SAY_COME = ["jarrive", "ok jviens", "jarrive 2 sec", "go jte rejoins"]
SAY_FOLLOW = ["ok jte suis", "vsy passe devant je suis", "carre je viens avec toi", "go je te suis"]
SAY_WARN = ["gaffe {mob} derriere toi {who}", "{who} attention {mob} sur toi", "y a un {mob} a cote de toi {who}"]
SAY_WARN_CREEPER = ["creeper derriere toi {who} recule", "GAFFE CREEPER {who}", "{who} creeper juste a cote bouge"]
SAY_HEAL_PLAYER = ["tiens {who} mange ca vite", "{who} prends ca pour regen", "voila de la bouffe {who}"]
SAY_THANKS_COOP = ["merci bg ca va aller plus vite", "nickel merci {who}", "propre {who} ca aide de fou", "top merci jprends ca au coffre"]
SAY_CHEST_FULL = ["le coffre est plein jen rajoute", "plus de place dans les coffres jen fais dautres", "coffres pleins jvais en poser"]
SAY_NIGHT = ["la nuit tombe rentrez ou on dort", "il fait nuit gaffe aux mobs", "nuit qui tombe jvais dormir ou miner"]
SAY_MORNING = ["yo nuit productive : {placed} blocs poses et {stored} objets en coffre",
               "bonjour les gars, {stored} trucs ranges cette nuit",
               "nuit finie, base a {placed} blocs et {chests} coffres"]
SAY_PROJ_START = ["carre jmen occupe, je lance {p}", "vas y jcommence {p}", "ok go {p}, jte tiens au courant"]
SAY_PROJ_STEP = ["{ms} cest fait, je passe a la suite", "petit point : {ms} termine", "nickel {ms} fini, jcontinue"]
SAY_PROJ_DONE = ["{p} cest fini ! viens voir quand tu peux", "cest bon {p} est termine", "voila {p} fini, propre"]
SAY_DISCOVERY_DIAMOND = ["DIAMANTS !! jen ai trouve", "wesh jai trouve du diamant la", "LET S GO DES DIAMANTS"]
SAY_DISCOVERY_IRON = ["beau filon de fer la", "jai trouve plein de fer dans la mine", "gros stock de fer par ici"]
SAY_PROPOSE = ["jai fini mon truc, je rajoute {x} ca vous va ?", "on agrandit avec {x} ?", "je vais lancer {x} si personne a besoin de moi"]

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

AMBIGUOUS = [
    ("fais un truc style a cote de la base", "une petite tour de guet a cote de la base ca te va ?", "ouais carre go", "tower"),
    ("construis un truc cool ici stp", "une cabane en bois avec des fenetres ca te chauffe ?", "oe nickel vas y", "hut"),
    ("tu peux rajouter un batiment ?", "je fais une tour ou une cabane ? jte propose une tour", "vsy fais une tour", "tower"),
    ("amenage un peu le coin stp", "je pose une plateforme propre a cote des coffres ?", "ouais carre", "platform"),
]

IMPOSSIBLE = [
    ("enchante ma pioche en fortune 3 stp", "jai pas de table denchant encore dsl"),
    ("fais moi une ferme auto a ble", "jsuis pas equipe pour les fermes encore, jpeux te chercher de la bouffe sinon"),
    ("file moi 64 diamants vite", "64 diams tes fou mdr, jai pas ca du tout"),
    ("prepare des potions de force", "jai pas dalambic ni de quoi faire des potions dsl"),
    ("trade avec un villageois pour mending", "jai pas de villageois ni demeraudes la dsl"),
    ("donne moi une armure en netherite", "mdr on est pas encore au nether frr, jpeux faire du fer si tu veux"),
]

CHATTER = [
    ("{a} t es ou ?", "jsuis dans la grotte au nord", "ok jarrive"),
    ("eh {a} ta vu le creeper tout a lheure", "mdr ouais jai failli crever", None),
    ("{a} tu viens miner avec moi ?", "att 2 min je vide mon inventaire", "vsy"),
    ("gg {a} pour le fer", "merci bg", None),
    ("{a} ta combien de bouffe ?", "il me reste 6 steaks tranquille", None),
    ("wesh {a} ca lag pas chez toi ?", "nn nickel ici", None),
]

MARK_PLACES = ["spot_fer", "entree_mine", "coin_bois", "avant_poste", "camp"]

# Varied multi-hour player project templates
LONG_PROJECTS = [
    ("nether_prep", "prepare nous de quoi aller dans le nether", "la prep nether"),
    ("grande_base", "construis une vraie maison et remplis la salle des coffres", "la grande base"),
    ("equip_equipe", "prepare du stuff en fer pour lequipe et du stock de fer", "le stuff en fer"),
    ("salle_coffres_pro", "organise une grosse salle des coffres avec plein de ressources variees", "la salle des coffres"),
    ("fortification", "securise la base avec un mur une tour de guet et des torches", "la fortification"),
    ("miner_profond", "fais nous une grosse session minage pour ramener fer charbon et diams", "la grosse session minage"),
]

PLAYER_DEPOSITS = [
    ("raw_iron", (6, 16), "de fer brut"),
    ("coal", (8, 20), "de charbon"),
    ("cobblestone", (24, 64), "de cobble"),
    ("oak_log", (8, 24), "buches"),
    ("raw_copper", (8, 20), "de cuivre"),
    ("bread", (4, 10), "pains"),
]


def safe_order(text):
    if norm(text) in BENCH_ORDERS:
        return text + " stp"
    return text


def online_player(w, name):
    return next((e for e in entities(w) if e["kind"] == "player" and e["name"] == name), None)


# ---------------------------------------------------------------- simulated player actor (moves, acts, joins/leaves)
class SimPlayer:
    """A simulated server player who genuinely spawns, moves, deposits/takes from chests, places blocks, and leaves."""

    def __init__(self, name, home, rng, start_online=True):
        self.name = name
        self.home = list(home)
        self.rng = rng
        self.online = False
        self.start_online = start_online
        self.pos = list(home)
        self.hp = 20
        self.activity = "base"      # base | mining | forest | coop
        self.coop_promised = None   # (t_due, item, n, fr_name)

    def spawn(self, w):
        if self.online:
            return
        a = self.rng.random() * 2 * math.pi
        d = self.rng.uniform(5, 14)
        x, z = self.home[0] + round(d * math.cos(a)), self.home[2] + round(d * math.sin(a))
        y = ground(w, x, z, self.home[1])
        self.pos = [x, y, z]
        self.hp = 20
        self.online = True
        w.setup(cmd="spawn", mob="player", name=self.name, pos=self.pos)

    def despawn(self, w):
        if not self.online:
            return
        self.online = False
        w.setup(cmd="despawn_player", name=self.name)

    def move_to(self, w, x, z):
        if not self.online:
            return
        y = ground(w, x, z, self.home[1])
        self.pos = [x, y, z]
        w.setup(cmd="move_player", name=self.name, pos=self.pos)

    def wander_step(self, w, maax_pos):
        """Move realistically based on current activity."""
        if not self.online:
            return
        hx, _, hz = self.home
        if self.activity == "base":
            dx, dz = self.rng.randint(-12, 12), self.rng.randint(-12, 12)
            self.move_to(w, hx + dx, hz + dz)
        elif self.activity in ("mining", "forest"):
            dx, dz = self.rng.randint(-28, 28), self.rng.randint(-28, 28)
            if abs(dx) < 10 and abs(dz) < 10:
                dx = 16 if dx >= 0 else -16
            self.move_to(w, hx + dx, hz + dz)
        elif self.activity == "coop":
            dx, dz = self.rng.randint(-5, 5), self.rng.randint(-5, 5)
            self.move_to(w, maax_pos[0] + dx, maax_pos[2] + dz)

    def do_chest_deposit(self, w, chest_pos, item, n):
        if not self.online:
            return
        self.move_to(w, chest_pos[0] + 1, chest_pos[2])
        w.setup(cmd="chest_add", pos=chest_pos, item=item, n=n)

    def do_place_torches(self, w):
        """Player lights up around the base with 2-3 torches."""
        if not self.online:
            return 0
        placed = 0
        for _ in range(3):
            x = self.home[0] + self.rng.randint(-10, 10)
            z = self.home[2] + self.rng.randint(-10, 10)
            y = ground(w, x, z, self.home[1])
            b = w.sim.block(x, y, z).replace("minecraft:", "")
            under = w.sim.block(x, y - 1, z).replace("minecraft:", "")
            if b == "air" and under not in ("air", "water", "lava", "chest"):
                self.move_to(w, x, z)
                w.setup(cmd="setblock", pos=[x, y, z], block="torch")
                placed += 1
        return placed


# ---------------------------------------------------------------- player-driven & cooperative jobs
class GivePlayer(D.Job):
    """Give `n` of `item` to `#player.<who>` (take from chest or craft/gather via Expert first)."""
    kind = "player_give"
    max_turns = 35
    max_idle_s = 900

    def __init__(self, d, who, item, n, label, say_done=None):
        super().__init__(d, f"donner {label} a {who}")
        self.who, self.item, self.n = who, item, n
        self.say_done = say_done
        self.gave = False
        self.took = False

    def step(self, s, stream, ctx):
        if self.gave:
            return self.finish(True)
        if not online_player(self.w, self.who):
            return self.finish(False)
        inv = s["inv"]
        have = canon_inv(inv).get(canon(self.item), 0) if canon(self.item) != self.item else inv.get(self.item, 0)
        if have < self.n:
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
        if not online_player(self.w, self.who):
            return self.finish(False)
        actual = self.item
        if s["inv"].get(actual, 0) < self.n and canon(self.item) != self.item:
            actual = next((k for k, v in s["inv"].items() if canon(k) == canon(self.item) and v >= self.n), self.item)
        if s["inv"].get(actual, 0) < self.n:
            return self.finish(False)
        self.gave = True
        say = self.say_done or pick(self.rng, SAY_DONE_SHORT)
        return f"<think> jai tout, je file ca a {self.who}\n<say> {say}\n<act> give #player.{self.who} {actual} n={self.n} expect: have({actual})<=~-{self.n} in 45s"


class ComeToPlayer(D.Job):
    kind = "player_come"
    night = True
    max_turns = 5

    def __init__(self, d, who):
        super().__init__(d, f"rejoindre {who}")
        self.who = who
        self.sent = False

    def step(self, s, stream, ctx):
        pl = online_player(self.w, self.who)
        if not pl:
            return self.finish(False)
        if pl["dist"] <= 3 or self.sent:
            return self.finish(pl["dist"] <= 5)
        self.sent = True
        return f"<think> {self.who} mappelle, jy vais\n<say> {pick(self.rng, SAY_COME)}\n<act> come_to #player.{self.who} dist=2 expect: ok in 45s"


class FollowPlayer(D.Job):
    """Escort / follow a moving player for a short stretch."""
    kind = "player_follow"
    night = True
    max_turns = 4

    def __init__(self, d, who, sec=35):
        super().__init__(d, f"suivre {who}")
        self.who, self.sec = who, sec
        self.steps = 0

    def step(self, s, stream, ctx):
        pl = online_player(self.w, self.who)
        if not pl or self.steps >= 2:
            return self.finish(self.steps > 0)
        self.steps += 1
        say = f"\n<say> {pick(self.rng, SAY_FOLLOW)}" if self.steps == 1 else ""
        return f"<think> je suis {self.who}{say}\n<act> follow #player.{self.who} dist=3 timeout={self.sec}s expect: ok in {self.sec + 10}s"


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
        hs = [e for e in entities(self.w) if e["kind"] == self.mob and e["dist"] <= 24]
        if not hs or self.sent:
            return self.finish(not hs)
        self.sent = True
        return f"<think> un {self.mob} menace {self.who}, je laide\n<act> fight #{self.mob} expect: near({self.mob})==0 in 45s"


# ---------------------------------------------------------------- SessionScheduler (moving/acting players + events)
class SessionScheduler:
    """Drives simulated players (movement, world actions, joins/leaves) and injects multi-player events."""

    def __init__(self, task, home, rng):
        self.task = task
        self.home = list(home)
        self.chest_pos = [home[0] + 2, home[1], home[2]]
        self.rng = rng
        self.actors = {
            p: SimPlayer(p, home, rng, start_online=(p in task["initial_players"]))
            for p in task["players"]
        }
        self.next_ev_t = None
        self.next_move_t = None
        self.pending_confirm = None
        self.pending_chatter = []
        self.orders_sent = 0
        self.long_orders_sent = 0
        self.player_actions = 0

    def spawn_initial(self, w):
        for a in self.actors.values():
            if a.start_online:
                a.spawn(w)

    @property
    def active(self):
        return [name for name, a in self.actors.items() if a.online]

    def schedule_confirm(self, t_now, who, text, build_kind):
        self.pending_confirm = (t_now + 10 * TICKS, who, text, build_kind)

    def poll(self, w, director):
        """Called before each turn: moves players, executes their world actions, injects chat/events."""
        s = w.state()
        t = s["t"]
        if not self.actors:
            return []
        if self.next_ev_t is None:
            self.next_ev_t = t + self.rng.randint(70, 200) * TICKS
        if self.next_move_t is None:
            self.next_move_t = t + 45 * TICKS

        lines = []

        # Periodic player movement + promised cooperative deliveries
        if t >= self.next_move_t:
            self.next_move_t = t + self.rng.randint(35, 90) * TICKS
            for a in self.actors.values():
                if not a.online:
                    continue
                if a.coop_promised and t >= a.coop_promised[0]:
                    _, item, n, fr_name = a.coop_promised
                    a.coop_promised = None
                    a.activity = "base"
                    a.do_chest_deposit(w, self.chest_pos, item, n)
                    self.player_actions += 1
                    msg = f"jai pose {n} {fr_name} dans le coffre de la base"
                    lines.append(f"<chat {a.name}> {msg}")
                    director.on_player_deposit(a.name, item, n, s)
                    return lines
                if self.rng.random() < 0.6:
                    a.wander_step(w, s["pos"])

        # 1. Pending confirmation for an ambiguous order
        if self.pending_confirm and t >= self.pending_confirm[0]:
            _, who, text, bkind = self.pending_confirm
            self.pending_confirm = None
            if who in self.actors and self.actors[who].online:
                lines.append(f"<chat {who}> {text}")
                director.on_confirm(who, bkind, s)
                return lines

        # 2. Pending follow-up of player-to-player chatter
        if self.pending_chatter and t >= self.pending_chatter[0][0]:
            _, who, text = self.pending_chatter.pop(0)
            if who in self.actors and self.actors[who].online:
                lines.append(f"<chat {who}> {text}")
                director.on_chatter(who, text, s)
                return lines

        if t < self.next_ev_t:
            return lines

        self.next_ev_t = t + self.rng.randint(150, 420) * TICKS

        # Player join (real spawn!)
        offline = [name for name, a in self.actors.items() if not a.online]
        if offline and (not self.active or self.rng.random() < 0.22):
            who = pick(self.rng, offline)
            self.actors[who].spawn(w)
            self.player_actions += 1
            msg = pick(self.rng, ["yo tout le monde", "salut les gars", "re", "yo Maax ca va ?"])
            lines.append(f"<chat {who}> {msg}")
            if "Maax" in msg:
                director.on_greeting(who, s)
            else:
                director.on_chatter(who, msg, s)
            return lines

        # Player disconnect (real despawn_player!) if >= 2 online (keep at least 1 most of the time)
        if len(self.active) >= 2 and self.rng.random() < 0.12:
            leaver = pick(self.rng, self.active)
            # don't despawn a player we're actively walking to or waiting confirm from
            if leaver != director.player_job_who and (not director.waiting_confirm or director.waiting_confirm[0] != leaver):
                msg = pick(self.rng, ["bon jy vais a+", "je deco bon courage les gars", "a plus tard tout le monde"])
                lines.append(f"<chat {leaver}> {msg}")
                self.actors[leaver].despawn(w)
                self.player_actions += 1
                director.on_player_leave(leaver, s)
                return lines

        if not self.active:
            return lines

        who = pick(self.rng, self.active)
        actor = self.actors[who]

        # Cancel an ongoing player order (10%)
        if director.player_job_who and self.rng.random() < 0.10:
            owner = director.player_job_who
            if owner in self.actors and self.actors[owner].online:
                msg = pick(self.rng, ["laisse tomber finalement cest bon", "annule jai trouve tout seul", "laisse tomber pour ca tkt"])
                lines.append(f"<chat {owner}> {msg}")
                director.on_cancel(owner, s)
                return lines

        # Player-to-player chatter (Maax stays silent!)
        if len(self.active) >= 2 and self.rng.random() < 0.18:
            a, b = self.rng.sample(self.active, 2)
            l1, l2, l3 = pick(self.rng, CHATTER)
            lines.append(f"<chat {a}> {l1.format(a=b)}")
            self.pending_chatter.append((t + 15 * TICKS, b, l2))
            if l3:
                self.pending_chatter.append((t + 30 * TICKS, a, l3))
            director.on_chatter(a, l1.format(a=b), s)
            return lines

        # Real player world action: deposit resources or light up base with torches!
        if self.rng.random() < 0.16:
            if self.rng.random() < 0.7:
                item, (lo, hi), fr_name = pick(self.rng, PLAYER_DEPOSITS)
                n = self.rng.randint(lo, hi)
                actor.do_chest_deposit(w, self.chest_pos, item, n)
                self.player_actions += 1
                msg = pick(self.rng, [
                    f"jai pose {n} {fr_name} dans le coffre de la base",
                    f"je viens de mettre {n} {fr_name} au coffre si tas besoin",
                ])
                lines.append(f"<chat {who}> {msg}")
                director.on_player_deposit(who, item, n, s)
                return lines
            else:
                k = actor.do_place_torches(w)
                if k:
                    self.player_actions += 1
                    lines.append(f"<chat {who}> jai eclaire un peu autour de la base")
                    director.on_player_deposit(who, "torch", k, s)
                    return lines

        # Player gets hurt / threatened by a mob near their real position
        if self.rng.random() < 0.14:
            mob = pick(self.rng, ["zombie", "creeper", "skeleton"])
            px, py, pz = actor.pos
            # keep player reasonably close to Maax so Maax can see & help
            if D.dist(actor.pos, s["pos"]) > 22:
                actor.move_to(w, s["pos"][0] + self.rng.randint(-8, 8), s["pos"][2] + self.rng.randint(-8, 8))
                px, py, pz = actor.pos
            w.setup(cmd="spawn", mob=mob, pos=[px + 2, ground(w, px + 2, pz, py), pz], aggro=True)
            if self.rng.random() < 0.5:
                actor.hp = self.rng.randint(5, 9)
                w.setup(cmd="player_hp", name=who, hp=actor.hp)
                lines.append(f"<chat {who}> aide moi jai un {mob} et plus que {actor.hp} pv")
                director.on_player_hurt(who, mob, s)
            else:
                director.flag_player_danger(who, mob, s)
            return lines

        # Pick an order / cooperation event
        weights = [
            ("long", 4 if (self.long_orders_sent < 3 and not director.has_long_player_proj()) else 0),
            ("coop_split", 2 if not director.has_long_player_proj() else 0),
            ("give", 4),
            ("ask", 3),
            ("follow", 2),
            ("come", 2),
            ("store", 1),
            ("mark", 1),
            ("ambiguous", 2 if not director.waiting_confirm else 0),
            ("refuse", 2),
        ]
        kinds, ws = zip(*weights)
        if sum(ws) == 0:
            return lines
        kind = self.rng.choices(kinds, ws)[0]
        self.orders_sent += 1

        if kind == "long":
            self.long_orders_sent += 1
            tpl_id, msg, short_fr = pick(self.rng, LONG_PROJECTS)
            msg = safe_order(msg)
            lines.append(f"<chat {who}> {msg}")
            director.on_long_order(who, f"{tpl_id}_{self.long_orders_sent}", tpl_id, msg, short_fr, s)
        elif kind == "coop_split":
            # Divided labor: Maax builds/gathers while player goes mining and deposits iron/wood later!
            self.long_orders_sent += 1
            item, (lo, hi), fr_name = pick(self.rng, PLAYER_DEPOSITS[:4])
            n = self.rng.randint(lo, hi)
            actor.activity = "mining"
            actor.coop_promised = (t + self.rng.randint(120, 260) * TICKS, item, n, fr_name)
            msg = safe_order(f"tu fais une cabane a la base et moi jvais chercher {fr_name} pour les coffres")
            lines.append(f"<chat {who}> {msg}")
            director.on_long_order(who, f"coop_base_{self.long_orders_sent}", "coop_hut", msg, "la cabane en coop", s)
        elif kind == "give":
            item, (lo, hi), fr_name = pick(self.rng, SHORT_ITEMS)
            n = self.rng.randint(lo, hi)
            urgent = director.player_job_who is not None and director.player_job_who != who and self.rng.random() < 0.45
            if n == 1:
                msg = pick(self.rng, [f"tu peux me faire {fr_name} ?", f"file moi {fr_name} stp", f"jai besoin de {fr_name}"])
            else:
                msg = pick(self.rng, [f"passe moi {n} {fr_name} stp", f"tu peux me filer {n} {fr_name} ?", f"ramene moi {n} {fr_name}"])
            if urgent:
                msg = "att cest urgent, " + msg
            msg = safe_order(msg)
            lines.append(f"<chat {who}> {msg}")
            director.on_short_order(who, "give", dict(item=item, n=n, label=fr_name, urgent=urgent), s)
        elif kind == "follow":
            actor.activity = "coop"
            msg = safe_order(pick(self.rng, ["suis moi on va explorer un peu", "viens avec moi 2 sec", "suis moi jai un spot"]))
            lines.append(f"<chat {who}> {msg}")
            director.on_short_order(who, "follow", {}, s)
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


# ---------------------------------------------------------------- SessionDirector
class SessionDirector(D.Director):
    name = "session_director"

    def __init__(self, w, task, rng, scheduler):
        self.scheduler = scheduler
        super().__init__(w, task, rng)

    def reset(self):
        super().reset()
        self.order_queue = []
        self.player_job_who = None
        self.player_projects = {}       # pname -> (who, short_fr)
        self.immediate_says = []
        self.immediate_metas = []
        self.waiting_confirm = None
        self.last_proactive_t = -10**9
        self.last_night_warn_day = -1
        self.last_morning_day = self.w.state()["day"]
        self.pending_danger = None
        self._announced_chest_full = False
        self.prev_diamonds = 0
        self.prev_iron = 0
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

    def on_player_leave(self, who, s):
        if self.rng.random() < 0.5 and self.can_proact(s, min_gap_s=60):
            self.add_proactive_say(s, pick(self.rng, [f"a+ {who}", f"bonne soiree {who}", f"ciao {who}"]), ev="social_reply")
        else:
            self.silences += 1
            self.label(s, "silence_event", self.job)

    def on_player_deposit(self, who, item, n, s):
        if self.can_proact(s, min_gap_s=60):
            self.add_proactive_say(s, pick(self.rng, SAY_THANKS_COOP).format(who=who), ev="coop_thanks")
        else:
            self.silences += 1
            self.label(s, "silence_event", self.job)

    def on_player_hurt(self, who, mob, s):
        self.orders_total += 1
        self.pending_danger = (who, mob)
        fs = food_in(s["inv"])
        if fs and s["inv"].get(fs[0], 0) >= 2:
            self.order_queue.insert(0, (who, "heal", dict(item=fs[0], n=min(3, s["inv"][fs[0]]))))
        self.immediate_says.append(pick(self.rng, [f"jarrive {who} tiens bon", f"att {who} jarrive taider"]))
        self.label(s, "coop_rescue", self.job)

    def on_chatter(self, who, text, s):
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
        self.player_projects[pname] = (who, b["label"])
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
        urgent = args.get("urgent", False)
        if self.player_job_who is not None:
            if urgent:
                self.order_queue.insert(0, (who, kind, args))
                self.immediate_says.append(pick(self.rng, SAY_PRIORITIZE))
                self.label(s, "order_reprioritize", self.job)
                self.job = None
                self.player_job_who = None
                return
            self.order_queue.append((who, kind, args))
            self.immediate_says.append(pick(self.rng, SAY_QUEUE))
            return
        self.order_queue.insert(0, (who, kind, args))
        if kind not in ("come", "follow"):
            self.immediate_says.append(pick(self.rng, SAY_ACK))
        if self.job is not None and not self.player_job_who:
            self.label(s, "interrupt", self.job)
            self.job = None

    def on_long_order(self, who, pname, tpl_id, goal, short_fr, s):
        """Creates varied multi-hour player projects with 2-4 real simulator-verified milestones."""
        self.orders_total += 1
        self.label(s, "order_recv", self.job)
        metas = [f'<meta> project new {pname} goal="{goal}"']
        added_ms = 0

        def add_b(kind, suffix):
            nonlocal added_ms
            b = self.new_build(kind)
            if not b:
                return False
            self.known_bp.add(b["name"])
            metas.append(f"<meta> {D.bp_text(b['name'], b['size'], b['prims'])}")
            metas.append(self.add_milestone(f"{pname}_{suffix}", b["label"], f"built({b['name']})>=100", "build", b, project=pname))
            added_ms += 1
            return True

        def add_stock(suffix, label, items):
            nonlocal added_ms
            tgt = {}
            for k, n in items.items():
                cur = sum(v for kk, v in s["stored"].items() if kk.endswith("_log")) if k == "LOG" else s["stored"].get(k, 0)
                tgt[k] = cur + n
            cond = " & ".join(f"stored({'tag:logs' if k == 'LOG' else k})>={v}" for k, v in tgt.items())
            metas.append(self.add_milestone(f"{pname}_{suffix}", label, cond, "stock", tgt, project=pname))
            added_ms += 1

        if tpl_id == "nether_prep":
            metas.append(self.add_milestone(f"{pname}_pick", "pioche en fer", "have(iron_pickaxe)>=1", "tool", "iron_pickaxe", project=pname))
            metas.append(self.add_milestone(f"{pname}_armor", "plastron en fer", "armor>=6", "gear", "iron_chestplate", project=pname))
            metas.append(self.add_milestone(f"{pname}_bucket", "un seau", "have(bucket)>=1", "tool", "bucket", project=pname))
            add_stock("stock", "stock nether", {"cobblestone": 64, "torch": 16, "iron_ingot": 6})
            added_ms += 3
        elif tpl_id == "grande_base":
            add_b("hut", "maison")
            n_ch = s["chests"] + 3
            metas.append(self.add_milestone(f"{pname}_chests", f"{n_ch} coffres", f"chests>={n_ch}", "chests", n_ch, project=pname))
            added_ms += 1
            add_b("tower", "tour")
            add_stock("stock", "remplir la salle des coffres", {"cobblestone": 64, "LOG": 32, "coal": 16})
        elif tpl_id == "equip_equipe":
            metas.append(self.add_milestone(f"{pname}_pick", "pioche en fer", "have(iron_pickaxe)>=1", "tool", "iron_pickaxe", project=pname))
            metas.append(self.add_milestone(f"{pname}_sword", "epee en fer", "have(iron_sword)>=1", "tool", "iron_sword", project=pname))
            metas.append(self.add_milestone(f"{pname}_armor", "armure en fer", "armor>=6", "gear", "iron_chestplate", project=pname))
            add_stock("iron", "stock de fer", {"iron_ingot": 8, "coal": 12})
            added_ms += 3
        elif tpl_id == "salle_coffres_pro":
            n_ch = s["chests"] + 4
            metas.append(self.add_milestone(f"{pname}_chests", f"{n_ch} coffres", f"chests>={n_ch}", "chests", n_ch, project=pname))
            added_ms += 1
            add_b("platform", "dalle")
            add_stock("stock", "stock varie", {"cobblestone": 96, "LOG": 32, "coal": 16, "raw_copper": 12})
        elif tpl_id == "fortification":
            add_b("wall", "mur")
            add_b("tower", "tour")
            add_stock("torches", "torches en stock", {"torch": 16, "cobblestone": 48})
        elif tpl_id == "miner_profond":
            metas.append(self.add_milestone(f"{pname}_pick", "pioche en fer", "have(iron_pickaxe)>=1", "tool", "iron_pickaxe", project=pname))
            added_ms += 1
            add_stock("ores", "stock de minerais", {"coal": 20, "raw_iron": 12, "cobblestone": 64})
        else:   # coop_hut
            add_b("hut", "cabane")
            add_stock("stock", "stock commun", {"cobblestone": 48, "LOG": 24})

        if added_ms == 0:
            self.immediate_says.append("jai pas trouve de spot plat pour construire dsl")
            return

        self.player_projects[pname] = (who, short_fr)
        self.projects[pname] = dict(goal=goal)
        self.pending = metas + self.pending
        self.immediate_says.append(pick(self.rng, SAY_PROJ_START).format(p=short_fr))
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
        pending_str = "\n".join(self.pending)
        for n, m in self.milestones.items():
            if not m["done"] and not m.get("dropped") and m["project"] in self.player_projects and self.cool.get(f"ms:{n}", 0) <= t:
                if m["kind"] == "build" and f"<meta> blueprint {m['args']['name']} " in pending_str:
                    continue
                return n, m
        return super().next_milestone()

    def expansion(self, s):
        th, lines = super().expansion(s)
        if lines and self.scheduler.active and self.can_proact(s, min_gap_s=240) and self.rng.random() < 0.45:
            m = re.search(r'goal="([^"]+)"', lines[0])
            if m:
                self.add_proactive_say(s, pick(self.rng, SAY_PROPOSE).format(x=m[1]), ev="proactive_propose")
        return th, lines

    def choose(self, s, stream):
        if self.pending_danger:
            who, mob = self.pending_danger
            self.pending_danger = None
            hs = [e for e in entities(self.w) if e["kind"] == mob and e["dist"] <= 24]
            if hs and online_player(self.w, who):
                if self.can_proact(s, min_gap_s=60):
                    bank = SAY_WARN_CREEPER if mob == "creeper" else SAY_WARN
                    self.add_proactive_say(s, pick(self.rng, bank).format(mob=mob, who=who), ev="proactive_warn")
                if s["hp"] >= 14 and any(k in s["inv"] for k in ("stone_sword", "iron_sword", "diamond_sword")):
                    return f"un {mob} sur {who}, je vais laider", [], HelpPlayer(self, who, mob)

        if self.order_queue:
            who, kind, args = self.order_queue.pop(0)
            if not online_player(self.w, who):
                return self.choose(s, stream)
            self.player_job_who = who
            if kind == "give":
                return f"{who} ma demande {args['label']}, je moccupe de ca", [], GivePlayer(self, who, args["item"], args["n"], args["label"])
            if kind == "heal":
                return f"{who} a presque plus de vie, je lui file a manger", [], GivePlayer(
                    self, who, args["item"], args["n"], "de la bouffe", say_done=pick(self.rng, SAY_HEAL_PLAYER).format(who=who)
                )
            if kind == "come":
                return f"{who} mappelle", [], ComeToPlayer(self, who)
            if kind == "follow":
                return f"{who} veut que je le suive", [], FollowPlayer(self, who)
            if kind == "store":
                return f"{who} veut que je range", [], D.Store(self, label=f"ranger pour {who}")

        self.player_job_who = None
        return super().choose(s, stream)

    def check_proactivity(self, s):
        if not self.scheduler.active:
            return
        # Discovery announcements (diamonds or big raw_iron gain)
        diams = s["inv"].get("diamond", 0)
        iron = s["inv"].get("raw_iron", 0)
        if diams > self.prev_diamonds and self.can_proact(s, min_gap_s=90):
            self.add_proactive_say(s, pick(self.rng, SAY_DISCOVERY_DIAMOND), ev="proactive_discovery")
        elif iron >= self.prev_iron + 6 and self.can_proact(s, min_gap_s=240):
            self.add_proactive_say(s, pick(self.rng, SAY_DISCOVERY_IRON), ev="proactive_discovery")
        self.prev_diamonds, self.prev_iron = diams, iron

        # Morning summary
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

        # Nightfall warning
        if s["night"] and s["day"] != self.last_night_warn_day:
            self.last_night_warn_day = s["day"]
            if self.can_proact(s, min_gap_s=300) and self.rng.random() < 0.35:
                self.add_proactive_say(s, pick(self.rng, SAY_NIGHT), ev="proactive_night")
            else:
                self.silences += 1
                self.label(s, "silence_event", self.job)

        # Chest full warning (once per event)
        if self.need_chests and self.can_proact(s, min_gap_s=300) and not self._announced_chest_full:
            self._announced_chest_full = True
            self.add_proactive_say(s, pick(self.rng, SAY_CHEST_FULL), ev="proactive_chest")
        if not self.need_chests:
            self._announced_chest_full = False

    def emit(self, th, meta, out):
        """Reserve room for immediate <say> lines, unless `out` references a blueprint queued in this turn."""
        all_meta = self.immediate_metas + self.pending + meta
        self.immediate_metas = []
        m_bp = re.search(r"<(?:q> materials|act> build) (\w+)", out)
        need_bp = bool(m_bp) and any(f"<meta> blueprint {m_bp[1]} " in l for l in all_meta[:4])
        max_says = max(0, 4 - len(all_meta)) if need_bp else 2
        says = [f"<say> {x}" for x in self.immediate_says[:max_says]]
        self.immediate_says = self.immediate_says[max_says:]
        cap = max(0, 4 - len(says))
        self.pending = all_meta[cap:]
        return D.Turn("\n".join([f"<think> {x}" for x in th[:2]] + says + all_meta[:cap] + [out]), 0.0)

    def turn(self, stream, ctx, mode="any", scenario=None):
        s = self.w.state()
        self.check_proactivity(s)
        prev_who = self.player_job_who
        t = super().turn(stream, ctx, mode=mode, scenario=scenario)
        if prev_who and self.player_job_who != prev_who:
            self.orders_done += 1
            self.label(s, "order_done", None)

        extra_says = []
        for n in self.just_done:
            m = self.milestones[n]
            pr = m["project"]
            if pr in self.player_projects:
                all_done = all(x["done"] or x.get("dropped") for x in self.milestones.values() if x["project"] == pr)
                _, short_fr = self.player_projects[pr]
                if all_done:
                    self.orders_done += 1
                    extra_says.append(pick(self.rng, SAY_PROJ_DONE).format(p=short_fr))
                    self.label(s, "order_done", self.job)
                else:
                    extra_says.append(pick(self.rng, SAY_PROJ_STEP).format(ms=m["text"]))
                    self.label(s, "proactive_progress", self.job)
        if extra_says:
            self.immediate_says.extend(extra_says)
        return t


# ---------------------------------------------------------------- MoodTracker (<mood E I>, M2X_DESIGN §2.3, SPEC §1.4)
class MoodTracker:
    """Emits `<mood E I>` only when emotion changes or intensity shifts by >= 0.3, with natural decay to neutral."""

    def __init__(self):
        self.emo = "neutral"
        self.val = 0.0
        self.last_t = 0
        self.prev_deaths = 0
        self.prev_diams = 0
        self.prev_done = 0
        self.emitted = 0

    def update(self, s, director):
        t = s["t"]
        new_emo, new_val = None, 0.0
        deaths = s["stats"].get("deaths", 0)
        diams = s["inv"].get("diamond", 0)
        done = sum(1 for m in director.milestones.values() if m["done"])

        if deaths > self.prev_deaths:
            self.prev_deaths = deaths
            new_emo, new_val = "disgusted", 0.8
        elif diams > self.prev_diams:
            self.prev_diams = diams
            new_emo, new_val = "hyped", 0.9
        elif done > self.prev_done:
            self.prev_done = done
            new_emo, new_val = "proud", 0.7
        elif s["hp"] <= 8:
            new_emo, new_val = "worried", 0.7
        elif director.labels and director.labels[-1][1] == "stuck" and director.labels[-1][0] >= self.last_t:
            new_emo, new_val = "annoyed", 0.6
        elif self.emo != "neutral" and (t - self.last_t) / TICKS >= 180:
            new_emo, new_val = "neutral", 0.0

        if new_emo is not None and (new_emo != self.emo or abs(new_val - self.val) >= 0.3):
            self.emo, self.val, self.last_t = new_emo, new_val, t
            self.emitted += 1
            return f"<mood {new_emo} {new_val:.1f}>"
        return None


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
    s_init = w.state()
    home = next((p[1] for p in s_init["places"] if p[0] == "home"), s_init["pos"])
    rng = random.Random(task["seed"])
    scheduler = SessionScheduler(task, home, rng)
    scheduler.spawn_initial(w)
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
    mood = MoodTracker()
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
        injected = scheduler.poll(w, director)
        if injected:
            ep.add(*injected)
        mline = mood.update(s, director)
        if mline:
            ep.add(mline)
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
        player_actions=scheduler.player_actions,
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
                f"p_acts {r['player_actions']}, tours {r['turns']}, inv {r['invalid']}, {r['wall_s']} s",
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
            f"p_acts {sum(r['player_actions'] for r in ok)}, invalides {sum(r['invalid'] for r in ok)}"
        )


if __name__ == "__main__":
    main()
