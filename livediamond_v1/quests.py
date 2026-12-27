"""Quest and milestone definitions, and the latched progress checker.

A *snapshot* is a plain dict of telemetry read from the Mineflayer executor:

    pos [x,y,z], inv {item: n}, armor [head, chest, legs, feet], offhand str|None,
    stored {item: n}, placed_blocks {block: n} (blocks the bot placed that are still there),
    placed_near int, sky bool, light int, block_light int (light sources only), dimension str

Every key is optional: a missing key simply does not update the related evidence.
Milestones are latched. Once reached they stay reached, and the recorded split time is never
rewritten, so consuming the materials later does not undo progress.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------
LOGS = ("*_log",)
PLANKS = ("*_planks",)
STONE_TOOL_MATERIALS = ("cobblestone", "cobbled_deepslate", "blackstone")
FURNACES = ("furnace", "blast_furnace", "smoker")
BEDS = ("*_bed",)
CHESTS = ("chest", "trapped_chest", "barrel")
FOOD_AND_ORES = (
    "apple", "bread", "carrot", "potato", "baked_potato", "cooked_*", "beef", "porkchop", "mutton",
    "chicken", "cod", "salmon", "sweet_berries", "melon_slice", "pumpkin_pie", "beetroot", "wheat",
    "coal", "charcoal", "raw_iron", "raw_copper", "raw_gold", "iron_ingot", "copper_ingot",
    "gold_ingot", "diamond", "emerald", "redstone", "lapis_lazuli",
)

# Shelter heuristic (documented in DESIGN_LIVEDIAMOND_V1.md).
SHELTER_MIN_LIGHT = 8
SHELTER_MIN_Y = 50
SHELTER_MIN_PLACED_NEARBY = 10
SHELTER_DEBOUNCE_SNAPSHOTS = 2

# Materials that are proven to have been owned when a crafted item is seen. This covers a
# polling gap where the ingredients were consumed between two snapshots.
IMPLIED_MATERIALS: Dict[str, Tuple[Tuple[str, int], ...]] = {
    "crafting_table": (("oak_planks", 4),),
    "wooden_pickaxe": (("oak_planks", 4), ("crafting_table", 1)),
    "stone_pickaxe": (("cobblestone", 3), ("crafting_table", 1)),
    "iron_pickaxe": (("iron_ingot", 3), ("crafting_table", 1)),
    "diamond_pickaxe": (("diamond", 3), ("crafting_table", 1)),
    "furnace": (("cobblestone", 8), ("crafting_table", 1)),
    "iron_sword": (("iron_ingot", 2), ("crafting_table", 1)),
    "iron_chestplate": (("iron_ingot", 8), ("crafting_table", 1)),
    "shield": (("iron_ingot", 1), ("crafting_table", 1)),
    "flint_and_steel": (("iron_ingot", 1),),
    "bucket": (("iron_ingot", 3),),
    "water_bucket": (("iron_ingot", 3),),
}


@dataclass(frozen=True)
class Requirement:
    """One condition of a milestone.

    kind: item | any_of | depth | placed | stored | shelter
    """

    kind: str
    label: str
    patterns: Tuple[str, ...] = ()
    count: int = 1
    y_max: int = 0
    options: Tuple["Requirement", ...] = ()
    held_now: bool = False  # must be true in the current snapshot, not just at some point


def item(count: int, *patterns: str, label: Optional[str] = None, held_now: bool = False) -> Requirement:
    name = label or f"{'/'.join(patterns)} >= {count}"
    return Requirement("item", name, patterns=tuple(patterns), count=count, held_now=held_now)


def placed(count: int, *patterns: str, label: Optional[str] = None) -> Requirement:
    name = label or f"placed {'/'.join(patterns)} >= {count}"
    return Requirement("placed", name, patterns=tuple(patterns), count=count)


def stored(count: int, *patterns: str, label: Optional[str] = None) -> Requirement:
    name = label or f"stored {'/'.join(patterns)} >= {count}"
    return Requirement("stored", name, patterns=tuple(patterns), count=count)


def depth(y_max: int) -> Requirement:
    return Requirement("depth", f"reached y <= {y_max}", y_max=y_max)


def shelter() -> Requirement:
    return Requirement("shelter", "lit shelter")


def any_of(*options: Requirement, label: Optional[str] = None) -> Requirement:
    name = label or " or ".join(o.label for o in options)
    return Requirement("any_of", name, options=tuple(options))


def leaf_requirements(req: Requirement) -> Iterable[Requirement]:
    if req.kind == "any_of":
        for option in req.options:
            yield from leaf_requirements(option)
    else:
        yield req


# ---------------------------------------------------------------------------
# Milestones and quests
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MilestoneSpec:
    id: str
    title: str
    par_s: float
    weight: int
    requires: Tuple[Requirement, ...]
    prereqs: Tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestSpec:
    id: str
    title: str
    time_limit_s: float
    # The pilot keeps an order through context compaction only if it recognises it as one
    # (cognitive_pilot._ORDER_RE: "fais", "construis", ...); a reminder must not look like a
    # second order, nor like a cancellation.
    order_text: str
    continue_text: str
    milestones: Tuple[MilestoneSpec, ...]
    goal_id: str
    completion_bonus: int = 90

    def milestone(self, milestone_id: str) -> MilestoneSpec:
        for m in self.milestones:
            if m.id == milestone_id:
                return m
        raise KeyError(milestone_id)

    @property
    def ids(self) -> List[str]:
        return [m.id for m in self.milestones]

    def ancestors(self, milestone_id: str) -> List[str]:
        """All prerequisites (direct and indirect) of a milestone, in quest order."""
        seen: Set[str] = set()
        stack = list(self.milestone(milestone_id).prereqs)
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(self.milestone(cur).prereqs)
        return [m for m in self.ids if m in seen]

    def validate(self) -> None:
        """Raise ValueError when the milestone DAG is malformed."""
        ids = self.ids
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.id}: duplicate milestone ids")
        if self.goal_id not in ids:
            raise ValueError(f"{self.id}: unknown goal {self.goal_id}")
        known: Set[str] = set()
        for m in self.milestones:
            # Definitions are listed in topological order, which also rules out cycles.
            missing = [p for p in m.prereqs if p not in known]
            if missing:
                raise ValueError(f"{self.id}: {m.id} lists prerequisites not defined before it: {missing}")
            if m.par_s <= 0 or m.par_s > self.time_limit_s:
                raise ValueError(f"{self.id}: {m.id} par outside (0, time limit]")
            if m.weight <= 0 or not m.requires:
                raise ValueError(f"{self.id}: {m.id} needs a positive weight and requirements")
            known.add(m.id)


def _minutes(m: float) -> float:
    return float(m) * 60.0


DIAMOND_PICKAXE_60M = QuestSpec(
    id="diamond_pickaxe_60m",
    title="Craft and hold a diamond pickaxe within 60 minutes",
    time_limit_s=_minutes(60),
    order_text="fais une pioche en diamant (diamond_pickaxe) et garde-la sur toi. tu pars de zero, tu as 60 minutes, debrouille-toi",
    continue_text="continue la quete : il me faut la diamond_pickaxe. regarde ton inventaire et enchaine sur l'etape suivante",
    goal_id="M7_diamond_pickaxe",
    milestones=(
        MilestoneSpec("M1_wood", "Wood (4 logs or planks)", _minutes(2), 20,
                      (any_of(item(4, *LOGS), item(4, *PLANKS)),)),
        MilestoneSpec("M2_wood_pick", "Crafting table and wooden pickaxe", _minutes(5), 30,
                      (item(1, "crafting_table"), item(1, "wooden_pickaxe")), ("M1_wood",)),
        MilestoneSpec("M3_stone_pick", "Cobblestone and stone pickaxe", _minutes(10), 40,
                      (item(3, *STONE_TOOL_MATERIALS, label="cobblestone >= 3"), item(1, "stone_pickaxe")),
                      ("M2_wood_pick",)),
        MilestoneSpec("M4_iron_smelt", "Furnace and 3 iron ingots", _minutes(15), 50,
                      (item(1, "furnace"), item(3, "iron_ingot")), ("M3_stone_pick",)),
        MilestoneSpec("M5_iron_pick", "Iron pickaxe", _minutes(20), 60,
                      (item(1, "iron_pickaxe"),), ("M4_iron_smelt",)),
        MilestoneSpec("M6_deep_diamonds", "Reach y <= 16 and get 3 diamonds", _minutes(45), 90,
                      (depth(16), item(3, "diamond")), ("M5_iron_pick",)),
        MilestoneSpec("M7_diamond_pickaxe", "Diamond pickaxe", _minutes(60), 70,
                      (item(1, "diamond_pickaxe"),), ("M6_deep_diamonds",)),
    ),
)

IRON_KNIGHT_30M = QuestSpec(
    id="iron_knight_30m",
    title="Iron pickaxe, sword, chestplate, shield and a lit shelter within 30 minutes",
    time_limit_s=_minutes(30),
    order_text="fais un chevalier de fer : iron_pickaxe, iron_sword, iron_chestplate, shield et un abri eclaire. tu as 30 minutes",
    continue_text="continue : il te manque encore des pieces du kit (pioche, epee, plastron, bouclier, abri eclaire)",
    goal_id="K7_iron_knight",
    milestones=(
        MilestoneSpec("K1_wood", "Wood (4 logs or planks)", _minutes(2), 25,
                      (any_of(item(4, *LOGS), item(4, *PLANKS)),)),
        MilestoneSpec("K2_stone_tools", "Stone pickaxe", _minutes(8), 40,
                      (item(1, "stone_pickaxe"),), ("K1_wood",)),
        MilestoneSpec("K3_iron_smelt", "Furnace and 3 iron ingots", _minutes(14), 50,
                      (item(1, "furnace"), item(3, "iron_ingot")), ("K2_stone_tools",)),
        MilestoneSpec("K4_iron_arms", "Iron pickaxe and iron sword", _minutes(19), 60,
                      (item(1, "iron_pickaxe"), item(1, "iron_sword")), ("K3_iron_smelt",)),
        MilestoneSpec("K5_iron_armor", "Iron chestplate and shield", _minutes(25), 80,
                      (item(1, "iron_chestplate"), item(1, "shield")), ("K3_iron_smelt",)),
        MilestoneSpec("K6_lit_shelter", "Lit shelter", _minutes(25), 55,
                      (shelter(),), ("K2_stone_tools",)),
        MilestoneSpec("K7_iron_knight", "Full iron knight kit held at once", _minutes(30), 50,
                      (item(1, "iron_pickaxe", held_now=True), item(1, "iron_sword", held_now=True),
                       item(1, "iron_chestplate", held_now=True), item(1, "shield", held_now=True), shelter()),
                      ("K4_iron_arms", "K5_iron_armor", "K6_lit_shelter")),
    ),
)

_PORTAL_MATERIAL = any_of(item(10, "obsidian"), item(1, "lava_bucket"), label="obsidian >= 10 or lava bucket")

NETHER_PREP_45M = QuestSpec(
    id="nether_prep_45m",
    title="Iron pickaxe, water bucket, flint and steel and portal material within 45 minutes",
    time_limit_s=_minutes(45),
    order_text="fais les preparatifs du nether : iron_pickaxe, water_bucket, flint_and_steel et de quoi faire le portail (obsidian ou lava bucket). tu as 45 minutes",
    continue_text="continue la preparation du nether : verifie ce qui manque dans ton inventaire",
    goal_id="N7_nether_ready",
    milestones=(
        MilestoneSpec("N1_wood", "Wood (4 logs or planks)", _minutes(2), 20,
                      (any_of(item(4, *LOGS), item(4, *PLANKS)),)),
        MilestoneSpec("N2_stone_tools", "Stone pickaxe", _minutes(7), 30,
                      (item(1, "stone_pickaxe"),), ("N1_wood",)),
        MilestoneSpec("N3_iron_pick", "Iron pickaxe", _minutes(18), 60,
                      (item(1, "iron_pickaxe"),), ("N2_stone_tools",)),
        MilestoneSpec("N4_water_bucket", "Water bucket", _minutes(25), 60,
                      (item(1, "water_bucket"),), ("N3_iron_pick",)),
        MilestoneSpec("N5_flint_and_steel", "Flint and steel", _minutes(30), 50,
                      (item(1, "flint_and_steel"),), ("N2_stone_tools",)),
        MilestoneSpec("N6_portal_material", "Obsidian or a lava bucket", _minutes(40), 80,
                      (_PORTAL_MATERIAL,), ("N4_water_bucket",)),
        MilestoneSpec("N7_nether_ready", "Full nether kit held at once", _minutes(45), 60,
                      (item(1, "iron_pickaxe", held_now=True), item(1, "water_bucket", held_now=True),
                       item(1, "flint_and_steel", held_now=True),
                       any_of(item(10, "obsidian", held_now=True), item(1, "lava_bucket", held_now=True),
                              label="obsidian >= 10 or lava bucket")),
                      ("N5_flint_and_steel", "N6_portal_material")),
    ),
)

HOMESTEAD_45M = QuestSpec(
    id="homestead_45m",
    title="Lit shelter, bed, crafting table, furnace and a stocked chest within 45 minutes",
    time_limit_s=_minutes(45),
    order_text="construis une base : abri eclaire, lit, crafting table, furnace et un coffre avec des provisions ou des minerais. tu as 45 minutes",
    continue_text="continue la base : regarde ce qu'il manque (abri, lit, table, four, coffre rempli)",
    goal_id="H7_homestead",
    milestones=(
        MilestoneSpec("H1_wood", "Wood (4 logs or planks)", _minutes(2), 30,
                      (any_of(item(4, *LOGS), item(4, *PLANKS)),)),
        MilestoneSpec("H2_workshop", "Crafting table placed", _minutes(7), 40,
                      (placed(1, "crafting_table"),), ("H1_wood",)),
        MilestoneSpec("H3_furnace", "Furnace placed", _minutes(15), 50,
                      (placed(1, *FURNACES, label="placed furnace"),), ("H2_workshop",)),
        MilestoneSpec("H4_lit_shelter", "Lit shelter", _minutes(25), 70,
                      (shelter(),), ("H1_wood",)),
        MilestoneSpec("H5_bed", "Bed placed", _minutes(30), 60,
                      (placed(1, *BEDS, label="placed bed"),), ("H1_wood",)),
        MilestoneSpec("H6_stores", "Chest placed with 4 food or ores stored", _minutes(40), 60,
                      (placed(1, *CHESTS, label="placed chest"),
                       stored(4, *FOOD_AND_ORES, label="4 food or ores stored")),
                      ("H1_wood",)),
        MilestoneSpec("H7_homestead", "Complete homestead", _minutes(45), 50,
                      (shelter(), placed(1, *BEDS, label="placed bed"), placed(1, "crafting_table"),
                       placed(1, *FURNACES, label="placed furnace"), placed(1, *CHESTS, label="placed chest"),
                       stored(4, *FOOD_AND_ORES, label="4 food or ores stored")),
                      ("H3_furnace", "H4_lit_shelter", "H5_bed", "H6_stores")),
    ),
)

QUESTS: Dict[str, QuestSpec] = {
    q.id: q for q in (DIAMOND_PICKAXE_60M, IRON_KNIGHT_30M, NETHER_PREP_45M, HOMESTEAD_45M)
}
for _quest in QUESTS.values():
    _quest.validate()


def get_quest(quest_id: str) -> QuestSpec:
    try:
        return QUESTS[quest_id]
    except KeyError:
        raise KeyError(f"unknown quest '{quest_id}' (available: {', '.join(sorted(QUESTS))})") from None


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------
@dataclass
class Split:
    milestone_id: str
    elapsed_s: float
    par_s: float
    implied: bool = False

    @property
    def ratio_to_par(self) -> float:
        return self.elapsed_s / self.par_s


def matching_total(counts: Mapping[str, int], patterns: Sequence[str]) -> int:
    return sum(int(n) for name, n in counts.items() if any(fnmatchcase(name, p) for p in patterns))


def held_items(snapshot: Mapping[str, Any]) -> Dict[str, int]:
    """Inventory plus worn armor plus off-hand item."""
    out: Dict[str, int] = {}
    for name, n in (snapshot.get("inv") or {}).items():
        out[name] = out.get(name, 0) + int(n)
    for name in list(snapshot.get("armor") or []) + [snapshot.get("offhand")]:
        if name:
            out[name] = out.get(name, 0) + 1
    return out


class ProgressTracker:
    """Latched milestone checker for one run.

    Time never goes backwards: an out-of-order sample is clamped to the latest time seen, so
    split times are non-decreasing in the order they are recorded.
    """

    def __init__(self, quest: QuestSpec, time_limit_s: Optional[float] = None) -> None:
        self.quest = quest
        self.time_limit_s = float(time_limit_s if time_limit_s is not None else quest.time_limit_s)
        self.splits: Dict[str, Split] = {}
        self.split_order: List[str] = []
        self.last_t = 0.0
        self.min_y: Optional[int] = None
        self.peak_items: Dict[str, int] = {}       # per item name, max seen at once
        self._item_peaks: Dict[Tuple[str, ...], int] = {}
        self._placed_peaks: Dict[Tuple[str, ...], int] = {}
        self._stored_peaks: Dict[Tuple[str, ...], int] = {}
        self._implied: Dict[str, int] = {}
        self._placed_seen: Dict[str, int] = {}     # from place actions, see note_placed()
        self._current_items: Dict[str, int] = {}
        self.shelter_reached = False
        self._shelter_streak = 0
        self.baseline_items: Dict[str, int] = {}
        self.dirty_start = False

        self._item_groups: Set[Tuple[str, ...]] = set()
        self._placed_groups: Set[Tuple[str, ...]] = set()
        self._stored_groups: Set[Tuple[str, ...]] = set()
        for m in quest.milestones:
            for req in m.requires:
                for leaf in leaf_requirements(req):
                    if leaf.kind == "item":
                        self._item_groups.add(leaf.patterns)
                    elif leaf.kind == "placed":
                        self._placed_groups.add(leaf.patterns)
                    elif leaf.kind == "stored":
                        self._stored_groups.add(leaf.patterns)

    # ------------------------------------------------------------ ingestion
    def set_baseline(self, snapshot: Mapping[str, Any]) -> bool:
        """Record what the bot already owns at t=0. Returns True when the start is not clean."""
        self.baseline_items = held_items(snapshot)
        self.dirty_start = bool(self.baseline_items)
        return self.dirty_start

    def observe(self, snapshot: Mapping[str, Any], t: float) -> List[Split]:
        t = self._advance(t)
        if t > self.time_limit_s:
            return []  # nothing after the deadline counts, not even evidence
        dimension = str(snapshot.get("dimension") or "overworld")
        pos = snapshot.get("pos")
        if pos is not None and "overworld" in dimension:
            y = int(pos[1])
            self.min_y = y if self.min_y is None else min(self.min_y, y)

        if "inv" in snapshot or "armor" in snapshot:
            self._current_items = held_items(snapshot)
            for name, n in self._current_items.items():
                self.peak_items[name] = max(self.peak_items.get(name, 0), n)
                for material, qty in IMPLIED_MATERIALS.get(name, ()):
                    self._implied[material] = max(self._implied.get(material, 0), qty)
            for group in self._item_groups:
                total = matching_total(self._current_items, group)
                self._item_peaks[group] = max(self._item_peaks.get(group, 0), total)

        if "placed_blocks" in snapshot:
            counts = snapshot.get("placed_blocks") or {}
            for group in self._placed_groups:
                self._placed_peaks[group] = max(self._placed_peaks.get(group, 0), matching_total(counts, group))

        if "stored" in snapshot:
            counts = snapshot.get("stored") or {}
            for group in self._stored_groups:
                self._stored_peaks[group] = max(self._stored_peaks.get(group, 0), matching_total(counts, group))

        if "sky" in snapshot and pos is not None:
            light = snapshot.get("block_light")  # torches, not daylight; "light" is the fallback
            if light is None:
                light = snapshot.get("light")
            sheltered = (
                snapshot.get("sky") is False
                and int(light or 0) >= SHELTER_MIN_LIGHT
                and int(pos[1]) >= SHELTER_MIN_Y
                and int(snapshot.get("placed_near") or 0) >= SHELTER_MIN_PLACED_NEARBY
            )
            self._shelter_streak = self._shelter_streak + 1 if sheltered else 0
            if self._shelter_streak >= SHELTER_DEBOUNCE_SNAPSHOTS:
                self.shelter_reached = True

        return self.evaluate(t)

    def note_placed(self, block: str, count: int, t: float) -> List[Split]:
        """Evidence from a `place` action result (the block left the inventory)."""
        t = self._advance(t)
        if t > self.time_limit_s or count <= 0:
            return []
        self._placed_seen[block] = self._placed_seen.get(block, 0) + count
        for group in self._placed_groups:
            total = matching_total(self._placed_seen, group)
            self._placed_peaks[group] = max(self._placed_peaks.get(group, 0), total)
        return self.evaluate(t)

    def note_station_used(self, station: str, t: float) -> List[Split]:
        """A successful smelt proves a furnace was available, even if it was never carried."""
        t = self._advance(t)
        if t > self.time_limit_s:
            return []
        self._implied[station] = max(self._implied.get(station, 0), 1)
        return self.evaluate(t)

    def _advance(self, t: float) -> float:
        self.last_t = max(self.last_t, float(t))
        return self.last_t

    # ------------------------------------------------------------ evaluation
    def requirement_fraction(self, req: Requirement) -> float:
        """Share of a requirement that is satisfied, in [0, 1]."""
        if req.kind == "any_of":
            return max(self.requirement_fraction(o) for o in req.options)
        if req.kind == "shelter":
            return 1.0 if self.shelter_reached else 0.0
        if req.kind == "depth":
            if self.min_y is None:
                return 0.0
            if self.min_y <= req.y_max:
                return 1.0
            # Linear from sea level (y=63) down to the target depth.
            return max(0.0, min(0.99, (63 - self.min_y) / max(1, 63 - req.y_max)))
        if req.kind == "placed":
            have = self._placed_peaks.get(req.patterns, 0)
        elif req.kind == "stored":
            have = self._stored_peaks.get(req.patterns, 0)
        elif req.held_now:
            have = matching_total(self._current_items, req.patterns)
        else:
            have = max(self._item_peaks.get(req.patterns, 0), matching_total(self._implied, req.patterns))
        return max(0.0, min(1.0, have / max(1, req.count)))

    def milestone_fraction(self, milestone: MilestoneSpec) -> float:
        if milestone.id in self.splits:
            return 1.0
        parts = [self.requirement_fraction(r) for r in milestone.requires]
        return sum(parts) / len(parts)

    def _satisfied(self, milestone: MilestoneSpec) -> bool:
        return all(self.requirement_fraction(r) >= 1.0 for r in milestone.requires)

    def evaluate(self, t: float) -> List[Split]:
        """Record newly reached milestones at time t. Prerequisites are credited first."""
        t = self._advance(t)
        if t > self.time_limit_s:
            return []
        new: List[Split] = []
        for m in self.quest.milestones:
            if m.id in self.splits or not self._satisfied(m):
                continue
            # Ancestors come earlier in quest order, so any still missing here was not satisfied
            # by its own requirements: it is credited now and flagged as implied.
            for ancestor in self.quest.ancestors(m.id):
                if ancestor not in self.splits:
                    new.append(self._record(ancestor, t, implied=True))
            new.append(self._record(m.id, t, implied=False))
        return new

    def _record(self, milestone_id: str, t: float, implied: bool) -> Split:
        split = Split(milestone_id, round(t, 3), self.quest.milestone(milestone_id).par_s, implied)
        self.splits[milestone_id] = split
        self.split_order.append(milestone_id)
        return split

    # ------------------------------------------------------------ results
    @property
    def completed(self) -> bool:
        return self.quest.goal_id in self.splits

    @property
    def completion_time_s(self) -> Optional[float]:
        split = self.splits.get(self.quest.goal_id)
        return split.elapsed_s if split else None

    def report(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in self.quest.milestones:
            split = self.splits.get(m.id)
            out.append({
                "id": m.id,
                "title": m.title,
                "weight": m.weight,
                "par_s": m.par_s,
                "prereqs": list(m.prereqs),
                "requirements": [r.label for r in m.requires],
                "reached": split is not None,
                "elapsed_s": split.elapsed_s if split else None,
                "par_ratio": round(split.ratio_to_par, 4) if split else None,
                "implied": bool(split.implied) if split else False,
                "progress": round(self.milestone_fraction(m), 4),
            })
        return out
