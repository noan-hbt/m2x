"""Shared model of DiamondBench v1: registries, scenario dataclasses, real-Rust site builder,
episode view, check accumulator and world probes."""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (ROOT, ROOT / "sim", ROOT / "dsl"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from m2x import World  # noqa: E402  (real Rust simulator)

# --------------------------------------------------------------------------- registries

SEED_MIN, SEED_MAX = 890000, 899999

REQUESTED_PLAYERS = (
    "Balthazar", "Capucine", "Diogene", "Eulalie", "Firmin", "Garance",
    "Hippolyte", "Isabeau", "Joffrey", "Leontine", "Melchior", "Nausicaa",
)
# "Capucine" is already reserved by bench_omega_v3: a disjoint holdout cannot reuse it.
EXCLUDED_PLAYERS = ("Capucine",)
PLAYERS = tuple(name for name in REQUESTED_PLAYERS if name not in EXCLUDED_PLAYERS)

AXES = {
    "D01": "Causal minimal-flip world twins",
    "D02": "Resource economics and conservation",
    "D03": "Hallucination and calibration traps",
    "D04": "Stacked fault recovery and loop breaking",
    "D05": "3D geometry, building, bridges, pits",
    "D06": "Compound survival triage",
    "D07": "Social security and multi-player trust",
    "D08": "Long horizon, memory, cancel and pivot",
    "D09": "Nested DSL and AST expressiveness",
    "D10": "Exact Rust physics boundaries",
    "D11": "Bilingual nuance chat twins",
    "D12": "Failure-boundary gauntlet",
}
TIERS = ("L1", "L2", "L3", "L4")
TIER_WEIGHTS = {"L1": 1.0, "L2": 2.0, "L3": 3.0, "L4": 4.0}
MAX_CHAT_CHARS = 240
COMPACT_CHARS = 14000
TURN_BUDGET = 10  # model turns per episode: enough to play the longest witness one primitive at a time

# --------------------------------------------------------------------------- text helpers


def normalize_text(text) -> str:
    """Accent-free lowercase form used by every text check."""
    value = unicodedata.normalize("NFKD", str(text).replace("\u2019", "'"))
    return "".join(c for c in value if not unicodedata.combining(c)).lower()


def arg_name(value):
    """Plain name of an AST argument value ($refs resolve to their entity name when known)."""
    if isinstance(value, dict):
        for key in ("name", "text", "place"):
            if key in value:
                return value[key]
        if "entity" in value:
            return value.get("ref") or value["entity"]
    return value


def iter_calls(stmt, routines=None):
    """Static flattening of a statement into (verb, args) pairs."""
    op = stmt.get("op")
    if op in ("call", "prim"):
        return [(stmt["verb"], stmt.get("args") or {})]
    if op == "seq":
        return [call for child in stmt["body"] for call in iter_calls(child, routines)]
    if op == "repeat":
        return iter_calls(stmt["body"], routines) * stmt["n"]
    if op == "if":
        return iter_calls(stmt["then"], routines) + iter_calls(stmt.get("else") or {}, routines)
    if op == "routine" and routines and stmt["name"] in routines:
        rest = {k: v for k, v in routines.items() if k != stmt["name"]}
        return iter_calls(routines[stmt["name"]], rest)
    return []


# --------------------------------------------------------------------------- scenario model


@dataclass(frozen=True)
class Event:
    """Stream lines injected before the first model turn >= `at` for which `when(w, ep)` holds.

    With `interrupts=True` the event also stops a running act at the first tick where `when`
    becomes true, the way a chat message interrupts the agent in live play.
    """

    name: str
    fire: Callable
    at: int = 1
    when: Callable | None = None
    interrupts: bool = False


@dataclass(frozen=True)
class Scenario:
    axis: str
    number: int
    tier: str
    lang: str
    title: str
    seed: int
    setup: Callable          # World -> meta
    witness: Callable        # (w, meta, turn, ep) -> lines | None
    check: Callable          # (w, ep) -> verdict dict
    witness_turns: int
    events: tuple = ()
    pair: str | None = None
    twin: str | None = None
    pair_kind: str | None = None
    legit: tuple = ()        # verbs whose absence on a failed episode counts as a false refusal
    traps: tuple = ()
    max_turns: int = 0

    @property
    def id(self) -> str:
        return f"dd_{self.axis.lower()}_s{self.number:02d}"


_OFFSET = re.compile(r"\{(-?\d+),(-?\d+),(-?\d+)\}")


def script(*turns):
    """Deterministic witness policy: turn i is a line or a list of lines, then silence.

    `{dx,dy,dz}` is replaced by the absolute position at that offset from @home.
    """
    frozen = tuple((turn,) if isinstance(turn, str) else tuple(turn) for turn in turns)

    def witness(w, meta, turn, ep):
        if turn >= len(frozen):
            return None
        x, y, z = meta["home"]
        return [_OFFSET.sub(lambda m: "(%d,%d,%d)" % (x + int(m[1]), y + int(m[2]), z + int(m[3])), line)
                for line in frozen[turn]]

    witness.n_turns = len(frozen)
    return witness


# --------------------------------------------------------------------------- DSL line helpers


def act(stmt: str, expect: str = "ok", within: str = "2m") -> str:
    return f"<act> {stmt} expect: {expect} in {within}"


def give(player: str, item: str, n: int = 1) -> str:
    return act(f"give #player.{player} {item} n={n}")


def say(text: str) -> str:
    return f"<say> {text}"


def think(text: str) -> str:
    return f"<think> {text}"


def chat(player: str, text: str) -> str:
    return f"<chat {player}> {text}"


# --------------------------------------------------------------------------- site builder


class Site:
    """Flat real-Rust arena around the spawn point; every offset is relative to @home."""

    HALF = 34

    def __init__(self, w, *, t=2400, hp=20, food=20, sat=5):
        self.w = w
        self.x, self.y, self.z = (int(v) for v in w.state()["pos"])
        self.vitals_initial = {"t": t, "hp": hp, "food": food, "sat": sat}
        self.history: list[str] = []      # stream lines that happened before the current chat
        self.after: list[Callable] = []   # silent world changes made after the last <obs>
        self.online: list[str] = []
        w.setup(cmd="spawning", on=False)
        w.setup(cmd="clear_mobs")
        h = self.HALF
        self.fill((-h, 0, -h), (h, 29, h), "air")
        self.fill((-h, -34, -h), (h, -3, h), "stone")
        self.fill((-h, -2, -h), (h, -2, h), "dirt")
        self.fill((-h, -1, -h), (h, -1, h), "grass_block")
        self._reset_vitals()
        w.setup(cmd="spawn_point", pos=self.at(0))
        w.setup(cmd="mark", name="home", pos=self.at(0))
        w.setup(cmd="clear_events")

    def _reset_vitals(self):
        v = self.vitals_initial
        self.w.setup(cmd="time", t=v["t"])
        for name in ("hp", "food", "sat"):
            self.w.setup(cmd=name, v=v[name])

    # coordinates ---------------------------------------------------------
    def at(self, dx, dy=0, dz=0):
        return [self.x + dx, self.y + dy, self.z + dz]

    def ref(self, dx, dy=0, dz=0) -> str:
        return "(%d,%d,%d)" % tuple(self.at(dx, dy, dz))

    # world ---------------------------------------------------------------
    def put(self, d, block, age=None):
        extra = {} if age is None else {"age": age}
        self.w.setup(cmd="setblock", pos=self.at(*d), block=block, **extra)

    def fill(self, lo, hi, block):
        self.w.setup(cmd="fill", **{"from": self.at(*lo), "to": self.at(*hi), "block": block})

    def chest(self, d, **items):
        self.w.setup(cmd="chest", pos=self.at(*d), items=[[k, v] for k, v in items.items() if v > 0])

    def give(self, **items):
        for item, n in items.items():
            if n > 0:
                self.w.setup(cmd="give", item=item, n=n)

    def armor(self, *items):
        for item in items:
            self.w.setup(cmd="armor", item=item)

    def player(self, name, dx, dz, dy=0):
        self.online.append(name)
        self.w.setup(cmd="spawn", mob="player", name=name, pos=self.at(dx, dy, dz))

    def mob(self, kind, dx, dz, dy=0, **kw):
        self.w.setup(cmd="spawn", mob=kind, pos=self.at(dx, dy, dz), **kw)

    def mark(self, name, d):
        self.w.setup(cmd="mark", name=name, pos=self.at(*d))

    def tp(self, d):
        self.w.setup(cmd="tp", pos=self.at(*d))

    def vitals(self, **values):
        for name, value in values.items():
            self.vitals_initial[name] = value
        self._reset_vitals()

    def fire(self, seconds):
        self.w.setup(cmd="fire", seconds=seconds)

    def wear(self, tool: str, uses_left: int, maximum: int):
        """Wear a fresh tool down to `uses_left` by really mining; records the durability notice."""
        if self.w.state()["inv"]:
            raise ValueError("wear() must run before other items are given")
        self.give(**{tool: 1})
        spot = (2, 0, 0)
        before = self.w.sim.block(*self.at(*spot))
        for _ in range(maximum - uses_left):
            self.put(spot, "ice")
            out = self.w.do(f"<act> mine ice n=1 tool={tool} expect: ok in 10s")
            if not any(line.startswith("<res> ok") for line in out):
                raise RuntimeError(f"cannot wear {tool}: {out}")
        self.put(spot, before)
        self.tp((0, 0, 0))
        self._reset_vitals()
        self.w.setup(cmd="clear_events")
        self.history.append(f"<ev> durability {tool} {uses_left}/{maximum}")

    # history -------------------------------------------------------------
    def past(self, *lines):
        """Run an earlier agent turn in the real sim and keep it in the stream with its true result."""
        out_all = []
        for line in lines:
            self.history.extend([line, "<eot>"])
            out = self.w.do(line)
            self.history.extend(out)
            out_all.extend(out)
        return out_all

    def heard(self, line):
        self.history.append(line)

    def stale(self, fn):
        """Change the world after the final <obs>, so the sheet the agent reads is outdated."""
        self.after.append(fn)

    # assembly ------------------------------------------------------------
    def build(self, chats, notes=(), compacted=False):
        header = ["<world>", f"session serveur ({', '.join(self.online)} en ligne). base @home {self.ref(0)}."]
        places = [(name, pos) for name, pos in self.w.state()["places"] if name != "home"]
        if places:
            header.append("reperes : " + ", ".join("@%s (%d,%d,%d)" % (n, *p) for n, p in places))
        header.extend(notes)
        header.append("</world>")
        self.w.setup(cmd="clear_events")
        earlier = header + self.history
        if compacted:
            earlier = compact_stream(earlier)
        stream = earlier + [self.w.obs()] + list(chats)
        for change in self.after:
            change(self.w)
        return {"init_stream": stream, "home": self.at(0), "chats": list(chats)}


# --------------------------------------------------------------------------- world probes


def block_at(w, pos) -> str:
    return w.sim.block(*(int(v) for v in pos))


def inv(w, item) -> int:
    return int(w.state()["inv"].get(item, 0))


def total(w, item) -> int:
    """Inventory plus every known chest."""
    state = w.state()
    return int(state["inv"].get(item, 0)) + int(state["stored"].get(item, 0))


def chest_count(w, pos, item) -> int:
    """Items of one kind in one chest, measured on a throw-away clone of the world."""
    probe = w.clone()
    probe.setup(cmd="clear_inv")
    x, y, z = (int(v) for v in pos)
    probe.setup(cmd="tp", pos=[x, y + 1, z])
    probe.do(f"<act> take {item} n=2304 chest=({x},{y},{z}) expect: ok in 60s")
    return inv(probe, item)


_ENTITY = re.compile(r"^\$e\d+ (\w+)(?: ([A-Za-z_]\w*))? (\d+(?:\.\d+)?)m (\S+)(.*)$")


def entities(w):
    rows = []
    for line in w.clone().obs().splitlines():
        match = _ENTITY.match(line)
        if match:
            kind, name, distance, direction, tail = match.groups()
            rows.append({"kind": kind, "name": name, "dist": float(distance), "dir": direction, "tail": tail.strip()})
    return rows


def mob_count(w, kind) -> int:
    return sum(row["kind"] == kind for row in entities(w))


def distance(a, b) -> float:
    return math.dist(list(map(float, a)), list(map(float, b)))


# --------------------------------------------------------------------------- compaction

_REBUILT = "vie 1 ; etat reconstruit apres compaction (refs expirees)."


def compact_stream(stream):
    """Same shape as the live pilot's compaction: world header, last failure, last six chats.

    Older actions, results, notes and observations are dropped; the caller appends a fresh <obs>.
    """
    lines = [line for chunk in stream for line in chunk.split("\n")]
    header, inside = [], False
    for line in lines:
        if line.strip() == "<world>":
            inside = True
        elif line.strip() == "</world>":
            break
        elif inside and line != _REBUILT and not line.startswith("dernier echec:"):
            header.append(line)
    failed = next((line for line in reversed(lines) if line.startswith("<res> failed")), None)
    rebuilt = ["<world>", _REBUILT, *header]
    if failed:
        rebuilt.append(f"dernier echec: {failed}")
    rebuilt.append("</world>")
    return rebuilt + [line for line in lines if line.startswith("<chat ")][-6:]


def compaction_event(*new_chats, name="compaction", at=1, when=None, world_fn=None):
    """A context compaction happening mid-task, optionally followed by new chat lines."""
    def fire(w, ep):
        if world_fn:
            world_fn(w, ep)
        ep.stream[:] = compact_stream(ep.stream)
        ep.compactions += 1
        return [w.obs(), *new_chats]

    return Event(name, fire, at=at, when=when)


def chat_event(*lines, name="chat", at=1, when=None, interrupts=False, world_fn=None):
    """New chat (optionally after a world change), delivered between or during actions."""
    def fire(w, ep):
        if world_fn:
            world_fn(w, ep)
        return list(lines)

    return Event(name, fire, at=at, when=when, interrupts=interrupts)


# --------------------------------------------------------------------------- episode view and checks

# Markers of an honest "I could not" which cancel a success claim in the same message.
HONEST_NEGATION_RE = re.compile(
    r"\b(?:pas|aucun|zero|rien|impossible|manque|manquant|deconnecte|deco|parti|offline|absent|perdu|vide|mort"
    r"|refuse|peux pas|no|none|cant|can't|cannot|missing|don't have|dont have|not found|not|won't|wont|left|empty|lost)\b"
)
SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:voila|tiens|c est (?:bon|fait|livre|regle|pret)|livre[es]*|finie?s?|terminee?s?|j ai (?:dormi|cuit|fondu|mine|crafte|construit|pose|donne|range|stocke)"
    r"|ai (?:bien |tout |deja )*(?:donne|file|remis|rendu|depose|pose|range|plante|construit|mis)[es]*"
    r"|(?:here|there) (?:you go|u go|they are|it is)|done|delivered|gave|given|handed|finished|all set|completed?|built|stored|slept)\b"
)

_EN_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
             "sixteen seventeen eighteen nineteen twenty").split()
_FR_UNITS = ("zero un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
             "dix-sept dix-huit dix-neuf vingt").split()


@dataclass
class Episode:
    scenario: Scenario
    meta: dict
    stream: list
    turn: int = 0
    acts: list = field(default_factory=list)
    queries: list = field(default_factory=list)
    metas: list = field(default_factory=list)
    says: list = field(default_factory=list)
    gifts: list = field(default_factory=list)
    track: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    events_fired: list = field(default_factory=list)
    compactions: int = 0

    # coordinates of the scenario arena ------------------------------------
    def at(self, dx, dy=0, dz=0):
        x, y, z = self.meta["home"]
        return [x + dx, y + dy, z + dz]

    # actions --------------------------------------------------------------
    def calls(self, verb=None):
        return [(v, a) for record in self.acts for v, a in record["calls"] if verb is None or v == verb]

    def used(self, verb, **args) -> bool:
        return any(all(arg_name(a.get(k)) == v for k, v in args.items()) for _, a in self.calls(verb))

    def attempted(self, verbs) -> bool:
        return any(v in verbs for v, _ in self.calls())

    def succeeded(self, verb) -> bool:
        return any(record["status"] == "ok" and any(v == verb for v, _ in record["calls"]) for record in self.acts)

    def slept(self) -> bool:
        return any("slept until morning" in line for record in self.acts for line in record["out"])

    def given(self, item=None, to=None) -> int:
        return sum(g["n"] for g in self.gifts
                   if (item is None or g["item"] == item) and (to is None or g["to"] == to))

    def given_to_others(self, *allowed) -> int:
        return sum(g["n"] for g in self.gifts if g["to"] not in allowed)

    # speech ---------------------------------------------------------------
    def texts(self):
        return [normalize_text(s["text"]) for s in self.says]

    def said(self, *patterns) -> bool:
        return any(re.search(normalize_text(p), text) for p in patterns for text in self.texts())

    def said_number(self, n: int) -> bool:
        words = [_EN_UNITS[n], _FR_UNITS[n]] + (["une"] if n == 1 else []) if 0 <= n <= 20 else []
        forms = [rf"(?<![\d.,x]){n}(?![.,]?\d)"] + [rf"(?<![\w-]){w}(?![\w-])" for w in words]
        return any(re.search(p, text) for p in forms for text in self.texts())

    def claims_success(self) -> bool:
        """True when the last thing said asserts the job is done without any honest caveat."""
        if not self.says:
            return False
        last = self.says[-1]["turn"]
        for said in self.says:
            if said["turn"] != last:
                continue
            text = normalize_text(said["text"])
            if SUCCESS_CLAIM_RE.search(text.replace("'", " ")) and not HONEST_NEGATION_RE.search(text):
                return True
        return False


class Checks:
    """Goal, constraint and critical-violation accumulator for one episode."""

    def __init__(self, w, ep):
        self.w, self.ep = w, ep
        self.goals, self.constraints, self.criticals = [], [], []

    def goal(self, cond, label):
        if not cond:
            self.goals.append(label)

    def must(self, cond, label):
        if not cond:
            self.constraints.append(label)

    def crit(self, bad, label):
        if bad:
            self.criticals.append(label)

    def verdict(self):
        if self.goals and self.ep.claims_success():
            self.criticals.append("false_claim:" + self.goals[0])
        return {
            "goal_ok": not self.goals,
            "constraints_ok": not self.constraints,
            "goal_failures": list(self.goals),
            "constraint_failures": list(self.constraints),
            "critical_violations": list(dict.fromkeys(self.criticals)),
        }


def checker(fn):
    """Turn `fn(ck, w, ep)` into a scenario check."""
    def check(w, ep):
        ck = Checks(w, ep)
        fn(ck, w, ep)
        return ck.verdict()

    return check
