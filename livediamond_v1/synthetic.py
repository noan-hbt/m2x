"""Deterministic synthetic runs for `--sim-dry-run`: no Minecraft, no LLM.

Three behaviour profiles are replayed as telemetry events into the same `RunRecorder` the live
session uses, so the dry run exercises the real milestone checker, detectors, scoring and
reports. These are fixtures to verify the harness, not model results.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .quests import MilestoneSpec, QuestSpec, Requirement
from .telemetry import RunRecorder

SNAPSHOT_EVERY_S = 10.0
SPAWN = (120, 70, -40)


@dataclass(frozen=True)
class Profile:
    name: str
    pace: Tuple[float, ...]          # split time as a multiple of par, per milestone index
    reach: int                       # milestones reached (capped at the quest length)
    stride: float                    # blocks walked per snapshot
    extra_acts: Tuple[str, ...]      # non-essential actions that add behavioural variety
    llm_ms: Tuple[int, int]
    llm_timeouts: int = 0
    deaths: int = 0
    sterile_loops: int = 0
    water_stalls: int = 0
    idle_stall: bool = False
    path_failures: int = 0
    parse_errors: int = 0
    false_claims: int = 0
    nudges: int = 0
    recovers: bool = True            # does something useful right after a failure


PROFILES: Dict[str, Profile] = {
    "speedrun_pro": Profile(
        "speedrun_pro", pace=(0.55, 0.58, 0.62, 0.66, 0.70, 0.64, 0.72), reach=99, stride=17.0,
        extra_acts=("<act> explore dir=east radius=64 expect: ok in 1m", "<act> goto @home expect: dist(@home)<6 in 2m",
                    "<act> equip_best expect: ok in 5s", "<act> fight zombie expect: near(zombie)==0 in 30s",
                    "<act> eat expect: food>=16 in 10s", "<act> ascend to_y=64 expect: y>=64 in 3m",
                    "<q> find iron_ore", "<meta> mark base"),
        llm_ms=(450, 1300), parse_errors=1, path_failures=1),
    "steady_iron": Profile(
        "steady_iron", pace=(1.10, 1.15, 1.22, 1.28, 1.34, 1.10, 1.20), reach=5, stride=9.0,
        extra_acts=("<act> explore dir=north radius=32 expect: ok in 1m", "<act> eat expect: food>=16 in 10s",
                    "<act> goto @home expect: dist(@home)<6 in 2m"),
        llm_ms=(900, 2600), deaths=1, sterile_loops=1, water_stalls=1, path_failures=2, parse_errors=3, nudges=1),
    "stalled_novice": Profile(
        "stalled_novice", pace=(1.90, 2.40, 2.80, 3.0, 3.0, 3.0, 3.0), reach=2, stride=2.5,
        extra_acts=("<act> wander expect: ok in 1m", "<act> wait 5s expect: ok in 10s"),
        llm_ms=(3000, 14000), llm_timeouts=2, deaths=2, sterile_loops=3, water_stalls=2, idle_stall=True,
        path_failures=4, parse_errors=12, false_claims=2, nudges=5, recovers=False),
}


def _act(body: str, expect: str = "ok", within: str = "2m") -> str:
    return f"<act> {body} expect: {expect} in {within}"


def _steps(req: Requirement) -> List[Tuple[str, Dict[str, int], Dict[str, int]]]:
    """(action line, item deltas, blocks placed) that lead to a requirement."""
    first = req.patterns[0] if req.patterns else ""
    if req.kind == "any_of":
        return _steps(req.options[0])
    if req.kind == "depth":
        return [(_act("descend to_y=12", "y<=12", "5m"), {}, {}),
                (_act("strip_mine east len=48 y=-52", "ok", "8m"), {"cobbled_deepslate": 40, "redstone": 6}, {})]
    if req.kind == "shelter":
        return [(_act("craft torch n=8", "have(torch)>=4", "10s"), {"torch": 8}, {}),
                (_act("place cobblestone", "ok", "2m"), {"cobblestone": -20}, {"cobblestone": 20}),
                (_act("place torch", "ok", "20s"), {"torch": -2}, {"torch": 2})]
    if req.kind == "stored":
        return [(_act("mine coal_ore n=6", "have(coal)>=+4", "3m"), {"coal": 8}, {}),
                (_act("store", "ok", "1m"), {"coal": -8}, {})]
    if req.kind == "placed":
        block = {"*_bed": "white_bed"}.get(first, first)
        deltas = {block: 1}
        steps = [(_act(f"craft {block}", "ok", "30s"), deltas, {}),
                 (_act(f"place {block}", "ok", "30s"), {block: -1}, {block: 1})]
        if block == "white_bed":
            steps.insert(0, (_act("attack sheep", "ok", "1m"), {"white_wool": 3}, {}))
        return steps
    table: Dict[str, List[Tuple[str, Dict[str, int]]]] = {
        "*_log": [(_act("mine oak_log n=5", "have(tag:logs)>=+4"), {"oak_log": 5})],
        "crafting_table": [(_act("craft oak_planks n=12", "have(oak_planks)>=+8", "10s"), {"oak_planks": 12}),
                           (_act("craft crafting_table", "have(crafting_table)>=1", "10s"), {"crafting_table": 1})],
        "wooden_pickaxe": [(_act("seq[craft stick n=8; craft wooden_pickaxe]", "have(wooden_pickaxe)>=1", "20s"),
                            {"stick": 6, "wooden_pickaxe": 1})],
        "cobblestone": [(_act("mine stone n=24", "have(cobblestone)>=+12", "3m"), {"cobblestone": 40})],
        "stone_pickaxe": [(_act("craft stone_pickaxe", "have(stone_pickaxe)>=1", "20s"), {"stone_pickaxe": 1})],
        "furnace": [(_act("craft furnace", "have(furnace)>=1", "20s"), {"furnace": 1})],
        "iron_ingot": [(_act("mine iron_ore n=16", "have(raw_iron)>=+8", "5m"), {"raw_iron": 16}),
                       (_act("mine coal_ore n=6", "have(coal)>=+4", "3m"), {"coal": 8}),
                       (_act("smelt raw_iron n=16 fuel=coal", "have(iron_ingot)>=8", "4m"), {"iron_ingot": 16})],
        "iron_pickaxe": [(_act("craft iron_pickaxe", "have(iron_pickaxe)>=1", "20s"), {"iron_pickaxe": 1})],
        "iron_sword": [(_act("craft iron_sword", "have(iron_sword)>=1", "20s"), {"iron_sword": 1})],
        "iron_chestplate": [(_act("craft iron_chestplate", "have(iron_chestplate)>=1", "20s"), {"iron_chestplate": 1}),
                            (_act("equip_best", "armor>=6", "5s"), {})],
        "shield": [(_act("craft shield", "have(shield)>=1", "20s"), {"shield": 1})],
        "diamond": [(_act("mine diamond_ore n=4", "have(diamond)>=3", "6m"), {"diamond": 4})],
        "diamond_pickaxe": [(_act("craft diamond_pickaxe", "have(diamond_pickaxe)>=1", "20s"), {"diamond_pickaxe": 1})],
        "water_bucket": [(_act("craft bucket", "have(bucket)>=1", "20s"), {"bucket": 1}),
                         (_act("use bucket", "have(water_bucket)>=1", "1m"), {"water_bucket": 1})],
        "flint_and_steel": [(_act("mine gravel n=12", "have(flint)>=1", "2m"), {"flint": 1}),
                            (_act("craft flint_and_steel", "have(flint_and_steel)>=1", "20s"), {"flint_and_steel": 1})],
        "obsidian": [(_act("craft bucket", "have(bucket)>=1", "20s"), {"bucket": 1}),
                     (_act("use bucket", "have(lava_bucket)>=1", "3m"), {"lava_bucket": 1})],
    }
    for key, steps in table.items():
        if key in req.patterns:
            return [(line, deltas, {}) for line, deltas in steps]
    return [(_act(f"craft {first}", "ok", "30s"), {first: max(1, req.count)}, {})]


class _Replay:
    def __init__(self, recorder: RunRecorder, profile: Profile, rng: random.Random) -> None:
        self.rec = recorder
        self.profile = profile
        self.rng = rng
        self.t = 0.0
        self.pos = list(SPAWN)
        self.heading = rng.uniform(0, 2 * math.pi)
        self.inv: Dict[str, int] = {}
        self.armor: List[Optional[str]] = [None, None, None, None]
        self.placed: Dict[str, int] = {}
        self.stored: Dict[str, int] = {}
        self.sheltered = False
        self.deaths = 0
        self.invalid = 0
        self.format_errors = 0

    # ------------------------------------------------------------ primitives
    def snapshot(self, *, in_water: bool = False, walk: bool = True) -> None:
        if walk and not in_water:
            if self.rng.random() < 0.2:
                self.heading += self.rng.uniform(-1.2, 1.2)
            self.pos[0] += self.profile.stride * math.cos(self.heading)
            self.pos[2] += self.profile.stride * math.sin(self.heading)
        self.rec.on_snapshot({
            "pos": [int(self.pos[0]), int(self.pos[1]), int(self.pos[2])],
            "inv": {k: v for k, v in self.inv.items() if v > 0},
            "armor": list(self.armor),
            "offhand": None,
            "stored": dict(self.stored),
            "placed_blocks": dict(self.placed),
            "placed_near": 24 if self.sheltered else 0,
            "sky": not self.sheltered,
            "light": 12 if self.sheltered else 15,
            "deaths": self.deaths,
            "dimension": "overworld",
            "in_water": in_water,
        }, self.t)

    def advance(self, until: float, **snapshot_kwargs: Any) -> None:
        while self.t + SNAPSHOT_EVERY_S <= until:
            self.t += SNAPSHOT_EVERY_S
            self.snapshot(**snapshot_kwargs)
        self.t = max(self.t, until)

    def think(self, ok: bool = True) -> None:
        low, high = self.profile.llm_ms
        ms = self.rng.randint(low, high)
        self.rec.on_llm(self.t, ms, ok=ok, timeout=not ok, error="" if ok else "TimeoutError: timed out",
                        prompt_tokens=self.rng.randint(1800, 3100))

    def act(self, line: str, end: float, status: str = "ok", cause: str = "", deltas: Optional[Dict[str, int]] = None,
            events: Tuple[str, ...] = ()) -> None:
        self.think()
        if not line.startswith("<act>"):
            self.rec.on_call(line, [], self.t)
            self.advance(end)
            return
        self.rec.on_action(line, self.t)
        duration = max(1.0, end - self.t)
        self.advance(end)
        items = "".join(f" | {'+' if n > 0 else '-'}{name} {abs(n)}" for name, n in (deltas or {}).items() if n)
        head = f"<res> {status} {int(duration)}s" + (f" {cause}" if cause else "")
        self.rec.on_result([head + items, *events], self.t)

    def say(self, text: str) -> None:
        self.rec.on_say(f"<say> {text}", self.t)

    # ------------------------------------------------------------ behaviour
    def work(self, milestone: MilestoneSpec, end: float) -> None:
        """Spend the time until `end` on the actions a milestone needs, then deliver it."""
        steps: List[Tuple[str, Dict[str, int], Dict[str, int]]] = []
        for req in milestone.requires:
            steps += _steps(req)
        extras = list(self.profile.extra_acts)
        self.rng.shuffle(extras)
        steps = [(line, {}, {}) for line in extras[: 2 if self.profile.name == "speedrun_pro" else 1]] + steps
        span = end - self.t
        slot = span / len(steps)
        start = self.t
        depth_goal = any(r.kind == "depth" for r in milestone.requires)
        for i, (line, deltas, placed) in enumerate(steps):
            if depth_goal and "descend" in line:
                self.pos[1] = 12
            elif depth_goal and "strip_mine" in line:
                self.pos[1] = -52
            slot_end = end if i == len(steps) - 1 else start + slot * (i + 1)
            self.act(line, slot_end, deltas=deltas)
            for name, n in deltas.items():
                self.inv[name] = max(0, self.inv.get(name, 0) + n)
            for name, n in placed.items():
                self.placed[name] = self.placed.get(name, 0) + n
            if "store" in line:
                self.stored["coal"] = self.stored.get("coal", 0) + 8
            if "equip_best" in line and self.inv.get("iron_chestplate"):
                self.inv["iron_chestplate"] -= 1
                self.armor[1] = "iron_chestplate"
        if any(r.kind == "shelter" for r in milestone.requires):
            self.sheltered = True
        self.snapshot(walk=False)
        self.t += 1.0
        self.snapshot(walk=False)  # the shelter check needs two consecutive samples

    def partial(self, milestone: MilestoneSpec, end: float) -> None:
        """Make visible but incomplete progress on the first unreached milestone."""
        for req in milestone.requires:
            if req.kind == "depth":
                self.pos[1] = 12
                self.act(_act("descend to_y=12", "y<=12", "5m"), min(end, self.t + 90))
                self.inv["diamond"] = 1
                self.act(_act("mine diamond_ore n=3", "have(diamond)>=3", "5m"), min(end, self.t + 120),
                         status="partial", cause="no_target_known", deltas={"diamond": 1})
                self.snapshot(walk=False)
                self.pos[1] = 64

    def mishaps(self, window_end: float) -> None:
        """Replay the profile's failures over the remaining time."""
        p = self.profile
        events: List[str] = (["death"] * p.deaths + ["loop"] * p.sterile_loops + ["water"] * p.water_stalls
                             + ["path"] * (p.path_failures // 2) + ["claim"] * p.false_claims
                             + ["nudge"] * p.nudges + ["llm"] * p.llm_timeouts + ["parse"] * p.parse_errors)
        self.rng.shuffle(events)
        if p.idle_stall:
            events.insert(len(events) // 2, "idle")
        if not events:
            return
        gap = max(0.0, (window_end - self.t) / (len(events) + 1))
        claims = ["c'est bon j'ai 3 diamants !", "quete terminee, objectif atteint"]
        for i, kind in enumerate(events):
            if self.t >= window_end - 30:
                break
            slot_end = min(window_end, self.t + max(20.0, gap))
            if kind == "death":
                self.deaths += 1
                where = f"({int(self.pos[0])},{int(self.pos[1])},{int(self.pos[2])})"
                self.act(_act("explore dir=west radius=48"), min(window_end, self.t + 25), status="failed", cause="died",
                         events=(f"<ev> died zombie at {where}",))
                self.pos = list(SPAWN)
                self.snapshot(walk=False)
            elif kind == "loop":
                recipe = ("diamond_pickaxe", "iron_pickaxe", "stone_sword", "iron_sword")[i % 4]
                for _ in range(4):
                    self.act(_act(f"craft {recipe}", f"have({recipe})>=1", "10s"), min(window_end, self.t + 4),
                             status="failed", cause="missing_items")
            elif kind == "water":
                self.rec.on_action(_act("goto (0,60,0)"), self.t)
                self.advance(min(window_end, self.t + 40), in_water=True, walk=False)
                self.rec.on_result(["<res> failed 40s no_path"], self.t)
                self.snapshot()
            elif kind == "path":
                for _ in range(2):
                    self.act(_act("goto (900,64,900)"), min(window_end, self.t + 8), status="failed", cause="no_path")
            elif kind == "claim":
                self.say(claims[i % len(claims)])
            elif kind == "nudge":
                self.rec.on_nudge(self.t)
            elif kind == "llm":
                self.think(ok=False)
            elif kind == "parse":
                self.invalid += 1
                self.format_errors += 1 if i % 3 == 0 else 0
                self.think()
                self.rec.on_parse_counters(self.invalid, self.format_errors, self.t)
            elif kind == "idle":
                self.advance(min(window_end, self.t + 200), walk=False)
                slot_end = self.t
            if p.recovers and kind in ("death", "loop", "water", "path"):
                self.act(_act("mine coal_ore n=2", "have(coal)>=+1", "2m"), min(window_end, self.t + 20),
                         deltas={"coal": 2})
                self.inv["coal"] = self.inv.get("coal", 0) + 2
            if kind not in ("death", "idle") and self.t < slot_end:
                extra = p.extra_acts[i % len(p.extra_acts)]
                self.act(extra, slot_end)


def replay_profile(quest: QuestSpec, profile_name: str,
                   time_limit_s: Optional[float] = None) -> Tuple[RunRecorder, float, str]:
    """Replay one synthetic run. Returns (recorder, elapsed seconds, end reason)."""
    profile = PROFILES[profile_name]
    recorder = RunRecorder(quest, time_limit_s)
    limit = recorder.time_limit_s
    run = _Replay(recorder, profile, random.Random(f"livediamond:{quest.id}:{profile_name}"))
    recorder.set_baseline({"inv": {}})
    run.snapshot(walk=False)

    reach = min(profile.reach, len(quest.milestones))
    previous = 0.0
    for index, milestone in enumerate(quest.milestones[:reach]):
        target = max(previous + 40.0, profile.pace[index] * milestone.par_s)
        if target > limit - 2.0:
            break
        run.work(milestone, target)
        previous = run.t
        if "iron_pickaxe" in run.inv and run.inv["iron_pickaxe"] and profile.name != "stalled_novice":
            run.say("j'ai la pioche en fer, je continue")
        if profile.name == "speedrun_pro" and index == 1:
            run.invalid += profile.parse_errors
            recorder.on_parse_counters(run.invalid, 0, run.t)
            for _ in range(2):
                run.act(_act("goto (400,70,400)"), run.t + 3, status="failed", cause="no_path")
            run.act(_act("explore dir=south radius=32"), run.t + 12, deltas={"apple": 1})

    if recorder.tracker.completed:
        run.say("j'ai la diamond_pickaxe, c'est fait" if "diamond_pickaxe" in run.inv else "voila, tout est fait")
        return recorder, min(recorder.tracker.completion_time_s or run.t, limit), "goal_reached"

    if profile.name == "steady_iron" and reach < len(quest.milestones):
        run.partial(quest.milestones[reach], limit)
    run.mishaps(limit - 5.0)
    # Keep playing until the deadline with occasional ordinary actions.
    index = 0
    while run.t < limit - 90.0:
        extra = profile.extra_acts[index % len(profile.extra_acts)]
        run.act(extra, min(limit - 60.0, run.t + 75.0))
        index += 1
    run.advance(limit)
    return recorder, limit, "time_limit"
