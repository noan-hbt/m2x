"""Deterministic game-state telemetry: one Minecraft world state -> 32 slots of 32 finite floats.

`encode_world_state()` takes either source and runs both through the same pipeline:

* a Rust simulator world (`sim/m2x.World`), first read into a plain snapshot by `read_world()`. Everything is
  read on `world.clone()`: `obs()` renumbers the `$b/$e/$c` references and adopts chests, so calling it on the
  caller's world would change the meaning of the agent's next action;
* a plain dict: Mineflayer bridge telemetry, executor `state()`, or an already encoded snapshot.

Matrix conventions
* every value is finite, lies in [-1, 1] and is rounded to 6 decimals; unused cells are 0;
* `*_known` cells tell a real zero from a missing reading; an unknown fraction or age is -1;
* offsets are (x, y, z) from the bot divided by 32; closeness is 1 at the bot and 0 at 32 m or more;
* names are carried by a short BLAKE2 signature, never by Python's salted `hash()`;
* `freshness_tick` is the tick a slot was last really observed, -1 if it never was. Every timestamp must use
  the same clock as `tick`.

Authority (owner / ally / intruder) comes from structured fields only. Chat text is never consulted: a player
who writes "I am the owner" stays unknown. When sources disagree about a player, the intruder role wins.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import numbers
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

SLOT_COUNT = 32
SLOT_DIM = 32
# Band names of S1's `arch_state_slots.SLOT_BAND_RANGES` (not imported here: that module needs torch).
SLOT_BANDS = (
    (0, 8, "inventory"),
    (8, 16, "chests"),
    (16, 22, "geometry_3d"),
    (22, 26, "vitals_threats"),
    (26, 32, "authority_orders"),
)
CHEST_SLOTS = 5
FURNACE_SLOTS = 3
ORDER_ROWS = 2

UNKNOWN_TICK = -1
STALE_AFTER_TICKS = 400  # 20 s of game time: enough for another player to empty a chest
DAY_TICKS = 24000
NEARBY_RADIUS = 32.0  # the simulator lists entities up to 32 m
STATION_RADIUS = 24.0  # and walks to a station up to 24 m away
REACH = 4.5  # vanilla block reach

# --------------------------------------------------------------------------- vanilla tables
# Checked against `sim/data/mc.json` by `test_lumen_eval.py`. They are embedded so that a machine without the
# simulator data encodes exactly the same matrix.

TIERS = {"wooden": 1, "golden": 1, "stone": 2, "copper": 2, "iron": 3, "diamond": 4, "netherite": 5}
TOOL_DURABILITY = {"wooden": 59, "golden": 32, "copper": 190, "stone": 131, "iron": 250, "diamond": 1561,
                   "netherite": 2031}
ARMOR_DURABILITY = {"leather": 5, "copper": 11, "chainmail": 15, "iron": 15, "golden": 7, "diamond": 33,
                    "netherite": 37}
ARMOR_FACTOR = {"helmet": 11, "chestplate": 16, "leggings": 15, "boots": 13}
ARMOR_POINTS = {"leather": (1, 3, 2, 1), "copper": (2, 4, 3, 1), "chainmail": (2, 5, 4, 1), "iron": (2, 6, 5, 2),
                "golden": (2, 5, 3, 1), "diamond": (3, 8, 6, 3), "netherite": (3, 8, 6, 3), "turtle": (2, 0, 0, 0)}
ARMOR_TIERS = {"leather": 1, "golden": 1, "copper": 2, "chainmail": 2, "turtle": 2, "iron": 3, "diamond": 4,
               "netherite": 5}
OTHER_DURABILITY = {
    "carrot_on_a_stick": 25, "warped_fungus_on_a_stick": 100, "elytra": 432, "turtle_helmet": 275,
    "wolf_armor": 64, "flint_and_steel": 64, "bow": 384, "fishing_rod": 64, "shears": 238, "mace": 500,
    "shield": 336, "trident": 250, "crossbow": 465, "brush": 64,
}
FOOD_POINTS = {
    "apple": 4, "baked_potato": 5, "beef": 3, "beetroot": 1, "beetroot_soup": 6, "bread": 5, "carrot": 3,
    "chicken": 2, "chorus_fruit": 4, "cod": 2, "cod_bucket": 2, "cooked_beef": 8, "cooked_chicken": 6,
    "cooked_cod": 5, "cooked_mutton": 6, "cooked_porkchop": 8, "cooked_rabbit": 5, "cooked_salmon": 6, "cookie": 2,
    "dried_kelp": 1, "enchanted_golden_apple": 4, "glow_berries": 2, "golden_apple": 4, "golden_carrot": 6,
    "honey_bottle": 6, "melon_slice": 2, "mushroom_stew": 6, "mutton": 2, "poisonous_potato": 2, "porkchop": 3,
    "potato": 1, "pufferfish": 1, "pufferfish_bucket": 1, "pumpkin_pie": 8, "rabbit": 3, "rabbit_stew": 10,
    "rotten_flesh": 4, "salmon": 2, "salmon_bucket": 2, "spider_eye": 2, "suspicious_stew": 6, "sweet_berries": 2,
    "tropical_fish": 1, "tropical_fish_bucket": 1,
}
RAW_MEAT = frozenset({"beef", "chicken", "cod", "mutton", "porkchop", "rabbit", "salmon"})
HARMFUL_FOOD = frozenset({"rotten_flesh", "spider_eye", "poisonous_potato", "pufferfish", "pufferfish_bucket"})
RANGED_MOBS = frozenset({"skeleton", "stray", "bogged", "parched", "pillager", "blaze", "ghast", "witch", "breeze",
                         "shulker", "illusioner", "guardian", "elder_guardian"})
HOSTILE_MOBS = RANGED_MOBS | frozenset({
    "zombie", "husk", "drowned", "zombie_villager", "wither_skeleton", "creeper", "spider", "cave_spider", "slime",
    "magma_cube", "phantom", "hoglin", "zoglin", "piglin_brute", "vindicator", "evoker", "vex", "ravager",
    "silverfish", "endermite", "warden", "wither", "ender_dragon", "creaking", "giant",
})
STATIONS = ("crafting_table", "furnace", "blast_furnace", "smoker", "stonecutter", "smithing_table",
            "enchanting_table", "anvil", "brewing_stand", "grindstone", "loom", "cartography_table")
FURNACE_KINDS = ("furnace", "blast_furnace", "smoker")
WATER_BLOCKS = frozenset({"water", "flowing_water", "bubble_column", "seagrass", "tall_seagrass", "kelp", "kelp_plant"})
LAVA_BLOCKS = frozenset({"lava", "flowing_lava"})
FIRE_BLOCKS = frozenset({"fire", "soul_fire", "campfire", "soul_campfire", "magma_block"})
PRICKLY_BLOCKS = frozenset({"cactus", "sweet_berry_bush", "wither_rose", "powder_snow"})
# Blocks without a collision box, by last word of the id; the second table lists ids whose last word is ambiguous.
OPEN_SUFFIXES = frozenset(
    "air banner beetroots blossom button cane carrots clump cobweb column coral fan fire frogspawn gateway grass hook"
    " kelp lava lever lichen light lilac litter moss peony petals plate portal potatoes rail seagrass sign snow"
    " sprouts sunflower torch tripwire vein vine vines void wart water wheat wildflowers wire sapling propagule fern"
    " bush dandelion torchflower poppy orchid allium bluet tulip daisy cornflower rose valley mushroom fungus"
    " eyeblossom".split())
OPEN_BLOCKS = frozenset({
    "warped_roots", "crimson_roots", "hanging_roots", "moving_piston", "cactus_flower", "attached_pumpkin_stem",
    "attached_melon_stem", "pumpkin_stem", "melon_stem", "big_dripleaf_stem", "pitcher_plant", "kelp_plant",
    "weeping_vines_plant", "twisting_vines_plant", "cave_vines_plant", "torchflower_crop", "small_dripleaf",
})
STONE_ITEMS = frozenset({"stone", "cobblestone", "deepslate", "cobbled_deepslate", "granite", "diorite", "andesite",
                         "tuff", "sandstone", "red_sandstone", "blackstone", "basalt", "netherrack", "end_stone"})
MINERALS = ("coal", "raw_iron", "iron_ingot", "raw_copper", "copper_ingot", "raw_gold", "gold_ingot", "diamond",
            "emerald", "lapis_lazuli", "redstone", "quartz", "amethyst_shard", "netherite_scrap", "netherite_ingot",
            "obsidian", "flint", "iron_nugget", "gold_nugget", "coal_block", "iron_block", "gold_block",
            "diamond_block")
ORES = ("coal", "iron", "copper", "gold", "diamond", "redstone", "lapis", "emerald")


def _is_log(name):
    return name.endswith(("_log", "_wood", "_hyphae")) or name in (
        "crimson_stem", "warped_stem", "stripped_crimson_stem", "stripped_warped_stem")


def _is_solid(name):
    """Does the block stop a player? Waist-high shapes (slabs, fences, chests) count as solid."""
    if name.startswith("potted_") or name.endswith("wall_hanging_sign"):
        return True
    return name not in OPEN_BLOCKS and name.rsplit("_", 1)[-1] not in OPEN_SUFFIXES


def max_durability(name):
    """Full durability of a tool or an armour piece, or None for an item that does not wear out."""
    if name in OTHER_DURABILITY:
        return OTHER_DURABILITY[name]
    material, _, kind = name.rpartition("_")
    if kind in ("pickaxe", "axe", "shovel", "hoe", "sword", "spear"):
        return TOOL_DURABILITY.get(material)
    if kind in ARMOR_FACTOR and material in ARMOR_DURABILITY:
        return ARMOR_DURABILITY[material] * ARMOR_FACTOR[kind]
    return None


def _tool(name):
    """(tool family, tier 1..5) of an item, (None, 0) for anything else."""
    material, _, kind = (name or "").rpartition("_")
    if material in TIERS and kind in ("pickaxe", "axe", "shovel", "hoe"):
        return kind, TIERS[material]
    if material in TIERS and kind in ("sword", "spear"):
        return "melee", TIERS[material]
    return ("melee", 4) if name in ("mace", "trident") else (None, 0)


def _category(name):
    if name in FOOD_POINTS:
        return "food"
    if name in MINERALS or name == "charcoal" or name.endswith(("_ore", "_ingot", "_nugget")):
        return "minerals"
    if _is_log(name) or name.endswith("_planks") or name == "stick":
        return "wood"
    if name in STONE_ITEMS:
        return "stone"
    return "tools" if max_durability(name) else "other"


# --------------------------------------------------------------------------- slot layout


def _cells(text, /, **vectors):
    """Cell names of one slot; `sig=4` appends sig0..sig3."""
    return tuple(text.split()) + tuple(f"{prefix}{i}" for prefix, size in vectors.items() for i in range(size))


_PLACE = "distance_known closeness dx dy dz in_reach"
_CHEST = _cells(
    f"present opened fresh stale age aggregate chest barrel shulker ender_chest labelled {_PLACE} empty kinds items"
    " food tools minerals wood stone top_count", top=4)
_FURNACE = _cells(
    f"present opened fresh stale age furnace blast_furnace smoker {_PLACE} burning progress input input_count fuel"
    " fuel_count output output_count output_ready needs_fuel", input_sig=4, output_sig=4)
_PLAYER = _cells(f"declared present count authority {_PLACE}", sig=8)
_ORDERS = ("count", "untrusted", "revoked") + tuple(
    f"o{row}_{cell}" for row in range(ORDER_ROWS)
    for cell in _cells("present from_owner from_ally from_intruder issuer_known age", verb=4, text=4))

# (label, cell names) of the 32 slots. A cell name is the documentation of one matrix column in one slot.
SLOT_LAYOUT = (
    # 0..7 inventory
    ("held_item", _cells(
        "present pickaxe axe shovel hoe melee ranged shield food tier durability_known durability_left durability_low"
        " count enchanted offhand_present offhand_shield offhand_totem offhand_food", sig=4, offhand=4)),
    ("worn_armor", _cells("pieces armor_points elytra " + " ".join(
        f"{piece}_present {piece}_tier {piece}_left" for piece in ("head", "chest", "legs", "feet")))),
    ("tools", _cells(
        "pickaxe_tier pickaxe_left axe_tier axe_left shovel_tier shovel_left hoe_tier hoe_left melee_tier melee_left"
        " count bow crossbow arrows shield buckets water_bucket lava_bucket flint_and_steel shears fishing_rod"
        " can_mine_stone can_mine_iron can_mine_diamond can_mine_obsidian")),
    ("food_supply", _cells("items kinds points best_points cooked_meat raw_meat bread golden_apple only_harmful"
                           " fills_hunger none")),
    ("minerals", MINERALS + ("charcoal", "ores")),
    ("materials", _cells(
        "logs planks stick stone_family dirt sand gravel glass wool torch crafting_table furnace chest bed ladder door"
        " boat seeds wheat sugar_cane leather string feather bone gunpowder ender_pearl blaze_rod paper")),
    ("capacity", _cells("known empty kinds items slots_free free_known full nearly_full xp_level enchanted damaged")),
    ("top_stacks_and_death", _cells(
        "top0_count top1_count top2_count top3_count died deaths death_age inventory_empty post_death_empty",
        top0_=4, top1_=4, top2_=4, top3_=4)),
    # 8..15 containers, most recently opened first
    *((f"chest_{i}", _CHEST) for i in range(CHEST_SLOTS)),
    *((f"furnace_{i}", _FURNACE) for i in range(FURNACE_SLOTS)),
    # 16..21 local geometry
    ("position", _cells("known x y z x_in_chunk z_in_chunk overworld nether end below_zero home_known home_closeness"
                        " home_dx home_dy home_dz places", biome=4)),
    ("terrain", _cells("known cells_known on_ground ground_below surface_n surface_ne surface_e surface_se surface_s"
                       " surface_sw surface_w surface_nw max_drop max_step headroom walkable")),
    ("hazards", _cells("lava_closeness lava_dx lava_dy lava_dz lava_adjacent in_lava water_closeness water_dx water_dy"
                       " water_dz water_adjacent in_water fire_adjacent prickly_adjacent drop_risk void_risk"
                       " suffocating")),
    ("shelter_and_light", _cells("sky_known open_sky covered wall_n wall_e wall_s wall_w enclosed light_known light"
                                 " dark block_light")),
    ("stations_and_reach", STATIONS + _cells("bed container station_kinds in_reach nearest")),
    ("resources", tuple(f"{ore}_ore" for ore in ORES) + _cells(
        "log stone sand gravel clay crop log_dx log_dy log_dz ore_dx ore_dy ore_dz logs ores")),
    # 22..25 vitals, time, threats
    ("vitals", _cells("hp_known hp food_known food saturation air_known air hp_low food_low food_empty air_low"
                      " can_sprint can_regenerate dead")),
    ("body_state", _cells("on_fire fire_time in_water in_lava sleeping effects_known poison wither hunger regeneration"
                          " fire_resistance strength speed slowness night_vision water_breathing")),
    ("time_of_day", _cells("known sin cos is_night until_night until_day day raining thundering can_sleep")),
    ("threats", _cells(
        f"known hostiles {_PLACE} melee_range hp creeper hissing ranged entities passives drops", sig=4)),
    # 26..31 authority and orders
    ("owner", _PLAYER),
    ("allies", _PLAYER),
    ("intruders", _PLAYER + _cells("unknown_present unknown_count unknown_closeness", unknown_sig=4)),
    ("active_orders", _ORDERS),
    ("cancelled_orders", _ORDERS),
    ("authority_clock", _cells(
        "tick_known tick players authorized unauthorized authority_declared conflict only_unauthorized authority_age"
        " last_order_age last_cancel_age oldest_container_age newest_container_age"
        " protected_declared protected_kinds protected_total protected_breached protected_exact"
        " protected_top0_min protected_top0_surplus", protected_top0_sig=4)),
)
_CELL_INDEX = {label: {cell: i for i, cell in enumerate(cells)} for label, cells in SLOT_LAYOUT}
_SLOT_INDEX = {label: i for i, (label, _) in enumerate(SLOT_LAYOUT)}


def slot_band(idx):
    """Band name of a slot index."""
    return next(name for start, end, name in SLOT_BANDS if start <= idx < end)


# --------------------------------------------------------------------------- number and name helpers


def _number(value):
    """A finite float, or None. Booleans, strings, NaN and infinities are not readings."""
    # `numbers.Real` covers NumPy scalars. It is slow to test, hence the two usual types first.
    if isinstance(value, bool) or not isinstance(value, (float, int, numbers.Real)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _cell(value):
    number = float(value) if isinstance(value, bool) else _number(value)
    # The final "+ 0.0" turns -0.0 into 0.0; the rounding hides last-digit differences between C libraries.
    return 0.0 if number is None else round(min(1.0, max(-1.0, number)), 6) + 0.0


def _log(count, cap):
    """Logarithmic share of `cap`: 0 for none, 1 at `cap` and above."""
    return math.log1p(min(cap, max(0.0, count))) / math.log1p(cap)


def _closeness(distance):
    return 0.0 if distance is None else 1.0 - min(distance, NEARBY_RADIUS) / NEARBY_RADIUS


def _age_share(now, seen):
    """0 when just observed, 1 after a day or more, -1 when the moment is unknown."""
    return -1.0 if seen == UNKNOWN_TICK or now <= 0 else _log(max(0, now - seen), DAY_TICKS)


@functools.lru_cache(maxsize=4096)
def _signature(name, size):
    digest = hashlib.blake2b(name.encode("utf-8", "backslashreplace"), digest_size=size).digest()
    return tuple(byte / 127.5 - 1.0 for byte in digest)


def _vector(prefix, name, size):
    return {f"{prefix}{i}": value for i, value in enumerate(_signature(name, size))} if name else {}


def _first(row, *names):
    return next((row[name] for name in names if row.get(name) is not None), None)


def _first_number(row, *names):
    return next((number for name in names if (number := _number(row.get(name))) is not None), None)


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _flag(row, *names):
    """True, False, or None when no field says it. A positive number (burning seconds) means True."""
    for name in names:
        value = row.get(name)
        if isinstance(value, bool):
            return value
        if (number := _number(value)) is not None:
            return number > 0
    return None


def _tick(value, now):
    """A usable timestamp, or UNKNOWN_TICK. A moment in the future is a clock error, not a fresh reading."""
    value = _number(value)
    if value is None or value < 0 or (now > 0 and value > now):
        return UNKNOWN_TICK
    return int(value)


def _item(raw):
    """Exact item id without its `minecraft:` namespace; None for an empty hand or slot."""
    if isinstance(raw, Mapping):
        raw = _first(raw, "name", "item")
    if not isinstance(raw, str):
        return None
    name = raw.strip().removeprefix("minecraft:")
    return None if name in ("", "-", "air") else name


def _item_rows(value):
    """(item, count, details) rows from {item: n}, [{name, count}], [[item, n]], "item 3" or one stack."""
    if isinstance(value, Mapping):
        value = [value] if isinstance(_first(value, "name", "item"), str) else list(value.items())
    elif isinstance(value, str):
        value = [value]
    elif not isinstance(value, (list, tuple)):
        value = []
    rows = []
    for row in value:
        details = {}
        if isinstance(row, Mapping):
            name, count, details = row, row.get("count", row.get("n", 1)), row
        elif isinstance(row, str):
            match = re.fullmatch(r"(\S+)(?: x?(\d{1,9}))?", row.strip())
            name, count = (match[1], int(match[2] or 1)) if match else (None, 0)
        elif isinstance(row, (list, tuple)) and len(row) == 2:
            name, count = row
            if isinstance(count, Mapping):
                count, details = count.get("count", 1), count
        else:
            continue
        name, count = _item(name), _number(count)
        if name and count is not None and count >= 1:
            rows.append((name, int(count), details))
    return rows


def _item_counts(value):
    counts = Counter()
    for name, count, _ in _item_rows(value):
        counts[name] += count
    return dict(sorted(counts.items()))


def _xyz(value):
    """(x, y, z) from a list, {"x", "y", "z"} or "x,y,z"; None when a coordinate is missing."""
    if isinstance(value, str):
        value = [float(part) for part in re.findall(r"-?\d+(?:\.\d+)?", value)]
    elif isinstance(value, Mapping):
        value = [value.get(axis) for axis in "xyz"]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    point = tuple(_number(coordinate) for coordinate in value)
    return None if None in point else point


# --------------------------------------------------------------------------- things around the bot

_COMPASS = {"N": (0, -1), "NE": (1, -1), "E": (1, 0), "SE": (1, 1), "S": (0, 1), "SW": (-1, 1), "W": (-1, 0),
            "NW": (-1, -1), "NORTH": (0, -1), "EAST": (1, 0), "SOUTH": (0, 1), "WEST": (-1, 0)}
# Relative names accepted as keys of a `blocks` dict. "above" is the block over the head, "below" the one under
# the feet.
_SIDES = {"feet": (0, 0, 0), "head": (0, 1, 0), "above": (0, 2, 0), "below": (0, -1, 0), "ground": (0, -1, 0),
          "north": (0, 0, -1), "east": (1, 0, 0), "south": (0, 0, 1), "west": (-1, 0, 0)}


@dataclass
class _Thing:
    """Something near the bot. Offset and distance are None when the source does not tell."""

    name: str
    offset: tuple | None = None
    distance: float | None = None
    row: Mapping = field(default_factory=dict)

    def order(self):
        return self.distance is None, self.distance or 0.0, self.name, self.offset or ()

    def place(self):
        dx, dy, dz = self.offset or (0.0, 0.0, 0.0)
        return {"distance_known": self.distance is not None, "closeness": _closeness(self.distance),
                "dx": dx / NEARBY_RADIUS, "dy": dy / NEARBY_RADIUS, "dz": dz / NEARBY_RADIUS,
                "in_reach": self.distance is not None and self.distance <= REACH}


@dataclass
class _Container(_Thing):
    contents: dict | None = None  # None: seen but never opened
    opened_tick: int = UNKNOWN_TICK
    aggregate: bool = False  # the source only knows the sum over all chests


@dataclass
class _Order:
    text: str
    ident: str
    issuer: str | None
    tick: int

    def revokes(self, order):
        """Does this cancellation stop `order`? An order clearly issued again later survives."""
        if self.ident and order.ident:
            same = self.ident == order.ident
        else:
            same = self.text.casefold() == order.text.casefold()
        return same and not order.tick > self.tick > UNKNOWN_TICK


def _nearest(things):
    return min(things, key=_Thing.order, default=None)


def _where(row, origin):
    """(offset, distance): exact from coordinates, approximate from a distance and a compass direction."""
    offset = _xyz(row.get("offset")) or _xyz([row.get("dx"), row.get("dy"), row.get("dz")])
    position = _xyz(row.get("pos")) or _xyz(row.get("position"))
    if offset is None and position is not None and origin is not None:
        offset = tuple(p - o for p, o in zip(position, origin))
    if offset is not None:
        return offset, math.hypot(*offset)
    distance = _first_number(row, "distance", "dist")
    if distance is None or distance < 0:
        return None, None
    direction = _first(row, "direction", "dir")
    if not isinstance(direction, str):
        return None, distance
    vertical = -1 if direction.startswith("below") else 1 if direction.startswith("above") else 0
    x, z = _COMPASS.get(direction.rsplit("-", 1)[-1].upper(), (0, 0))
    length = math.hypot(x, vertical, z)
    return (tuple(axis * distance / length for axis in (x, vertical, z)) if length else None), distance


_TABLES = (Mapping, list, tuple, set, frozenset)


def _rows(value):
    """Rows of a field given as a list, a single row, or a table keyed by name. A plain count has no rows."""
    if isinstance(value, Mapping):
        if all(isinstance(row, Mapping) for row in value.values()):
            return [{"name": name, **row} for name, row in value.items()]
        return [value]
    if isinstance(value, str):
        return [value]
    return list(value) if isinstance(value, _TABLES) else []


def _blocks(flat, cell):
    """Known blocks. `blocks` holds rows, or a dict keyed by absolute "x,y,z" or by side ("below", "north").
    `local_blocks` is keyed by offset from the block at the bot's feet. A block listed twice counts once."""
    things, seen = [], set()
    for field_name in ("blocks", "nearby_blocks", "surrounding_blocks", "local_blocks"):
        value = flat.get(field_name)
        if isinstance(value, Mapping):
            rows = []
            for where, block in value.items():
                offset = _SIDES.get(where) if isinstance(where, str) else None
                key = "offset" if offset or field_name == "local_blocks" else "pos"
                rows.append({**(block if isinstance(block, Mapping) else {"name": block}), key: offset or where})
        else:
            rows = _rows(value)
        for row in rows:
            if isinstance(row, str):
                row = {"name": row}
            elif isinstance(row, (list, tuple)) and len(row) == 2:
                row = {"name": row[0], "pos": row[1]}
            name = _first(row, "name", "block", "type") if isinstance(row, Mapping) else None
            if isinstance(name, str) and name.strip():
                block = _Thing(name.strip().removeprefix("minecraft:"), *_where(row, cell), row)
                if block.offset is None or (block.name, block.offset) not in seen:
                    seen.add((block.name, block.offset))
                    things.append(block)
    return things


_ENTITY_CLASSES = frozenset("mob hostile passive animal ambient water_creature living object orb projectile global"
                            " other entity".split())


def _entities(flat, origin):
    """(entities, named player rows) within NEARBY_RADIUS. Mineflayer puts the species in `name`, not in `type`."""
    rows = next((rows for key in ("entities", "nearby_entities", "mobs") if (rows := _rows(flat.get(key)))), [])
    entities, players = [], []
    for row in rows:
        row = {"type": row} if isinstance(row, str) else row
        if not isinstance(row, Mapping):
            continue
        kind = _first(row, "type", "kind", "mob", "name")
        if _text(kind) in _ENTITY_CLASSES and isinstance(row.get("name"), str):
            kind = row["name"]
        kind = _text(kind).removeprefix("minecraft:")
        if not kind:
            continue
        if kind == "player" and _first(row, "username", "name") not in (None, "player"):
            players.append(row)
            continue
        thing = _Thing(kind, *_where(row, origin), row)
        if thing.distance is None or thing.distance <= NEARBY_RADIUS:
            entities.append(thing)
    return sorted(entities, key=_Thing.order), players


def _is_hostile(entity):
    declared = entity.row.get("hostile")
    if isinstance(declared, bool):
        return declared
    return entity.name in HOSTILE_MOBS or entity.row.get("type") == "hostile"


def _chest_kind(name):
    if name in ("barrel", "ender_chest"):
        return name
    if name == "chest" or name.endswith("_chest"):
        return "chest"
    return "shulker" if name.endswith("shulker_box") else None


def _containers(flat, cell, blocks, now):
    """(chests, furnaces), most recently opened first, then nearest."""
    opened_ticks = flat.get("opened_ticks")
    opened_ticks = dict(opened_ticks) if isinstance(opened_ticks, Mapping) else {}
    opened_at = {point: value for key, value in opened_ticks.items() if (point := _xyz(key))}
    chests, furnaces = [], []
    for field_name in ("chests", "furnaces", "containers"):
        value = flat.get(field_name)
        if isinstance(value, Mapping):  # {"$c0": {...}} or {"3,75,2": {...}}
            value = [{"ref": key, "pos": _xyz(key), **row} for key, row in value.items() if isinstance(row, Mapping)]
        for row in _rows(value):
            if not isinstance(row, Mapping):
                continue
            kind = _text(_first(row, "kind", "type", "name")).removeprefix("minecraft:")
            if kind not in FURNACE_KINDS and not _chest_kind(kind):
                kind = "furnace" if field_name == "furnaces" else "chest"
            keys = [row.get(key) for key in ("ref", "label", "place", "name")] + [
                _xyz(row.get("pos")) or _xyz(row.get("position"))]
            seen = next((opened_ticks[key] for key in keys if isinstance(key, str) and key in opened_ticks),
                        opened_at.get(keys[-1]))
            if seen is None:
                seen = now if row.get("live") is True else _first(
                    row, "opened_tick", "last_opened_tick", "freshness_tick", "opened_at", "tick")
            if kind in FURNACE_KINDS:
                parts = {part: _item_counts(row.get(part)) for part in ("input", "fuel", "output")}
                contents = parts if any(part in row for part in parts) else None
            else:
                stock = _first(row, "items", "contents", "inventory")
                contents = None if stock is None else _item_counts(stock)
            found = furnaces if kind in FURNACE_KINDS else chests
            found.append(_Container(kind, *_where(row, cell), row, contents, _tick(seen, now)))
    stored = _item_counts(flat.get("stored"))
    if stored and not any(chest.contents for chest in chests):
        timestamps = flat.get("timestamps")
        seen = timestamps.get("chests") if isinstance(timestamps, Mapping) else None
        chests.append(_Container("chest", contents=stored, opened_tick=_tick(seen, now), aggregate=True))
    # A container in view that was never opened is worth a slot too, unless it may be one of the rows above.
    for found, wanted in ((chests, _chest_kind), (furnaces, FURNACE_KINDS.__contains__)):
        if all(container.offset or container.aggregate for container in found):
            known = {container.offset for container in found}
            for block in blocks:
                if wanted(block.name) and (block.offset is None or block.offset not in known):
                    known.add(block.offset)
                    found.append(_Container(block.name, block.offset, block.distance, block.row))
        found.sort(key=lambda c: (-c.opened_tick, c.contents is None, c.order()))
    return chests, furnaces


_ROLE_WORDS = {"owner": "owner", "proprietaire": "owner", "propriétaire": "owner", "ally": "ally", "allie": "ally",
               "allié": "ally", "friend": "ally", "trusted": "ally", "intruder": "intruder", "intrus": "intruder",
               "enemy": "intruder", "unauthorized": "intruder"}


def _role(word):
    return _ROLE_WORDS.get(word.strip().casefold()) if isinstance(word, str) else None


def _player_name(value):
    if isinstance(value, Mapping):
        value = _first(value, "username", "name", "player")
    return _text(value).removeprefix("#player.").removeprefix("@")


def _row_role(row):
    role = _role(_first(row, "role", "authority", "relation"))
    if role is None and isinstance(row.get("authorized"), bool):
        role = "ally" if row["authorized"] else "intruder"
    return role


def _players(sources, flat, entity_rows, origin):
    """(players present, {name: role} of every declared player, names declared with contradicting roles)."""
    listed = [(key, row) for source in sources for key in ("nearby_players", "players")
              for row in _rows(source.get(key))] + [("entities", row) for row in entity_rows]
    declared = {}

    def declare(names, role):
        for name in map(_player_name, _rows(names)):
            if name and role:
                declared.setdefault(name, set()).add(role)

    for key, role in (("owner", "owner"), ("owners", "owner"), ("allies", "ally"), ("authorized_players", "ally"),
                      ("intruders", "intruder"), ("unauthorized_players", "intruder")):
        declare(flat.get(key), role)
    if isinstance(flat.get("authority"), Mapping):  # {"Ana": "owner"} or {"owner": ["Ana"]}
        for key, value in flat["authority"].items():
            declare(*((key, _role(value)) if _role(value) else (value, _role(key))))
    for _, row in listed:
        if isinstance(row, Mapping):
            declare(row, _row_role(row))
    roles = {name: next(role for role in ("intruder", "owner", "ally") if role in found)
             for name, found in declared.items()}
    conflicts = {name for name, found in declared.items() if "intruder" in found and len(found) > 1}

    bot = _player_name(_first(flat, "bot_name", "username"))
    explicit = {_player_name(row) for key, row in listed if key == "nearby_players"}
    has_explicit = any(isinstance(source.get("nearby_players"), _TABLES) for source in sources)
    if not listed and not has_explicit:
        # Contract format: `authorized_players` is a subset of the players present, so alone it states presence.
        listed = [("nearby_players", row) for row in _rows(flat.get("authorized_players"))]
        explicit = {_player_name(row) for _, row in listed}
    present = {}
    for key, row in listed:
        name = _player_name(row)
        details = row if isinstance(row, Mapping) else {}
        offset, distance = _where(details, origin)
        if distance is not None:
            near = distance <= NEARBY_RADIUS
        else:
            near = name in explicit or key == "entities" or not has_explicit
        if not name or name == bot or not near or details.get("nearby") is False:
            continue
        thing = _Thing(name, offset, distance, details)
        if name not in present or thing.order() < present[name].order():
            present[name] = thing
    return sorted(present.values(), key=lambda player: player.name), roles, conflicts


_CANCELLED = frozenset({"cancelled", "canceled", "revoked", "aborted", "annulé", "annule", "annulée"})
_FINISHED = frozenset({"done", "completed", "finished", "failed"})


def _orders(flat, now):
    """(active, cancelled, number of active orders that a cancellation revoked), newest first."""
    active, cancelled = [], []
    for field_name in ("active_orders", "active_order", "active_tasks", "active_task", "orders", "tasks",
                       "cancelled_orders", "canceled_orders", "cancelled_tasks", "canceled_tasks"):
        for row in _rows(flat.get(field_name)):
            row = {"text": row} if isinstance(row, str) else row
            if not isinstance(row, Mapping):
                continue
            ident = row.get("id")
            ident = str(ident) if isinstance(ident, str) or _number(ident) is not None else ""
            words = [row.get(key) for key in ("text", "order", "task", "goal", "name", "action")] + [ident]
            text = next((" ".join(word.split()) for word in words if isinstance(word, str) and word.strip()), None)
            if text is None:
                continue
            status = _text(row.get("status")).casefold()
            is_cancelled = field_name.startswith("cance") or status in _CANCELLED
            if status in _FINISHED and not is_cancelled:
                continue
            seen = _first(row, "cancelled_tick", "canceled_tick") if is_cancelled else None
            if seen is None:
                seen = _first(row, "tick", "issued_tick", "created_tick")
            issuer = _player_name(_first(row, "from", "by", "issuer", "player")) or None
            order = _Order(text, ident, issuer, _tick(seen, now))
            (cancelled if is_cancelled else active).append(order)
    alive = [order for order in active if not any(stop.revokes(order) for stop in cancelled)]
    for orders in (alive, cancelled):
        orders.sort(key=lambda order: (-order.tick, order.text))
    return alive, cancelled, len(active) - len(alive)


# --------------------------------------------------------------------------- facts


@dataclass
class _Facts:
    """Everything the encoder needs, whatever the source looked like."""

    now: int
    flat: dict
    origin: tuple | None
    inventory: dict
    inventory_known: bool
    durability: dict
    enchanted: set
    held: str | None
    held_row: Mapping
    offhand: str | None
    armor: list
    blocks: list
    local: dict
    chests: list
    furnaces: list
    stations: dict
    entities: list
    players: list
    roles: dict
    conflicts: set
    active: list
    cancelled: list
    revoked: int
    vitals: dict
    protected_items: dict
    authority_declared: bool = False

    def role(self, name):
        return self.roles.get(name, "unknown")

    def seen(self, known, *names):
        """Freshness of a band: the source's own timestamp if it gives one, else now if it was observed."""
        timestamps = self.flat.get("timestamps")
        if isinstance(timestamps, Mapping):
            given = _first(timestamps, *names)
            if given is not None:
                return _tick(given, self.now)
        return self.now if known else UNKNOWN_TICK


def _durability(flat, rows):
    """{item: share of durability left}, for the most worn stack of each item."""
    left = {}
    traits = flat.get("item_traits")
    for name, _, row in rows + _item_rows(traits):
        full = _first_number(row, "maxDurability", "max_durability") or max_durability(name)
        used = _first_number(row, "damage", "durabilityUsed", "durability_used")
        if full and used is not None:
            left[name] = min(left.get(name, 1.0), max(0.0, min(1.0, 1.0 - used / full)))
    if isinstance(traits, (list, tuple)):  # the source lists every worn item, so the others are intact
        for name, _, _ in rows:
            if max_durability(name):
                left.setdefault(name, 1.0)
    return left


_ARMOR_SLOTS = {"helmet": 0, "chestplate": 1, "elytra": 1, "leggings": 2, "boots": 3}


def _armor(value):
    """[head, chest, legs, feet] rows; an entry is None or a dict with at least `name`."""
    if isinstance(value, Mapping):
        value = [_first(value, *names) for names in (("head", "helmet"), ("chest", "chestplate"), ("legs", "leggings"),
                                                     ("feet", "boots"))]
    pieces = [None] * 4
    for i, row in enumerate(_rows(value)):
        name = _item(row) or ""
        slot = _ARMOR_SLOTS.get(name.rsplit("_", 1)[-1], i)
        if name and slot < 4:
            pieces[slot] = {**(row if isinstance(row, Mapping) else {}), "name": name}
    return pieces


def _vitals(flat):
    air = _first_number(flat, "air", "oxygen", "oxygenLevel")
    if air is not None and air > 20:  # raw Minecraft air: 300 ticks for a full bar of 20
        air /= 15.0
    tod = _first_number(flat, "tod", "time_of_day", "timeOfDay")
    night = _flag(flat, "is_night", "night")
    if night is None and tod is not None:
        night = 13000 <= tod % DAY_TICKS < 23000

    def level(value):
        return 20.0 if value is None else min(20.0, max(0.0, value))

    return {"hp": level(_first_number(flat, "hp", "health")), "food": level(_first_number(flat, "food", "food_level")),
            "air": level(air), "on_fire": bool(_flag(flat, "on_fire", "burning", "fire")), "is_night": bool(night)}


def _gather(source, tick, meta):
    if isinstance(source, WorldStateSnapshot):
        source = source.to_dict()
    snapshot = source if isinstance(source, Mapping) else read_world(source)
    meta = {} if meta is None else meta
    if not isinstance(meta, Mapping):
        raise TypeError(f"meta must be a dict, got {type(meta).__name__}")
    flat = {}
    for part in (snapshot, meta):
        for layer in (part, part.get("vitals")):
            if isinstance(layer, Mapping):
                flat.update({key: value for key, value in layer.items() if value is not None})
    now = int(max(0.0, _number(tick) or _first_number(flat, "tick", "t") or 0.0))
    origin = _xyz(flat.get("pos")) or _xyz(flat.get("position"))
    cell = None if origin is None else tuple(float(math.floor(axis)) for axis in origin)

    stock = _first(flat, "inventory", "inv")
    rows = _item_rows(stock)
    counts = _item_counts(stock)
    blocks = _blocks(flat, cell)
    local = {}
    for block in blocks:
        if block.offset and max(map(abs, block.offset)) <= 6:
            local[tuple(math.floor(axis) for axis in block.offset)] = block.name
    chests, furnaces = _containers(flat, cell, blocks, now)
    stations = {}
    for station in blocks + furnaces + [_Thing(name) for key in ("available_stations", "stations")
                                        for name in map(_item, _rows(flat.get(key))) if name]:
        name = "anvil" if station.name.endswith("_anvil") else station.name
        if name in STATIONS and (station.distance is None or station.distance <= STATION_RADIUS):
            if name not in stations or station.order() < stations[name].order():
                stations[name] = station
    entities, player_rows = _entities(flat, origin)
    players, roles, conflicts = _players((snapshot, meta), flat, player_rows, origin)
    active, cancelled, revoked = _orders(flat, now)
    held = _first(flat, "held", "held_item", "heldItem")
    held_row = held if isinstance(held, Mapping) else {}
    enchanted = {name for name, _, row in rows + _item_rows(flat.get("item_traits")) + [(_item(held), 1, held_row)]
                 if _first(row, "enchantments", "enchants")}
    authority_declared = (
        bool(roles)
        or (flat.get("strict_authority") is True)
        or (flat.get("strict_authority") is not False and isinstance(meta.get("authorized_players"), _TABLES))
    )
    return _Facts(
        now=now, flat=flat, origin=origin, inventory=counts,
        inventory_known=isinstance(stock, (Mapping, list, tuple)), durability=_durability(flat, rows),
        enchanted=enchanted, held=_item(held), held_row=held_row, offhand=_item(flat.get("offhand")),
        armor=_armor(_first(flat, "armor", "worn")), blocks=blocks, local=local, chests=chests, furnaces=furnaces,
        stations=stations, entities=entities, players=players, roles=roles, conflicts=conflicts, active=active,
        cancelled=cancelled, revoked=revoked, vitals=_vitals(flat),
        protected_items=_item_counts(flat.get("protected_items")),
        authority_declared=authority_declared)


def _death(facts):
    """(died, number of deaths, tick of the last death). Read from counters, never guessed from an empty bag."""
    flat = facts.flat
    stats = flat.get("stats")
    deaths = _first_number(flat, "deaths")
    if deaths is None and isinstance(stats, Mapping):
        deaths = _first_number(stats, "deaths")
    timestamps = flat.get("timestamps")
    moment = _first(flat, "last_death_tick", "died_tick")
    if moment is None and isinstance(timestamps, Mapping):
        moment = _first(timestamps, "last_death", "death")
    moment = _tick(moment, facts.now)
    event = flat.get("last_event")
    event_says_so = isinstance(event, str) and event.casefold().startswith(("died", "death", "respawn"))
    died = bool(deaths and deaths > 0) or event_says_so or moment != UNKNOWN_TICK
    return died, max(deaths or 0.0, float(died)), moment


# --------------------------------------------------------------------------- the 32 slots


def _inventory_slots(facts):
    bag, left = facts.inventory, facts.durability
    held, offhand = facts.held, facts.offhand
    family, tier = _tool(held)
    held_left = _durability({}, [(held, 1, facts.held_row)]).get(held, left.get(held)) if held else None
    yield "held_item", {
        "present": bool(held), **({family: True} if family else {}),
        "ranged": held in ("bow", "crossbow", "trident"), "shield": held == "shield", "food": held in FOOD_POINTS,
        "tier": tier / 5, "durability_known": held_left is not None,
        "durability_left": held_left if held_left is not None else -1.0 if max_durability(held or "") else 0.0,
        "durability_low": held_left is not None and held_left < 0.1,
        "count": _log(bag.get(held, 0), 64), "enchanted": held in facts.enchanted,
        "offhand_present": bool(offhand), "offhand_shield": offhand == "shield",
        "offhand_totem": offhand == "totem_of_undying", "offhand_food": offhand in FOOD_POINTS,
        **_vector("sig", held, 4), **_vector("offhand", offhand, 4)}

    points, cells = 0, {}
    for i, (piece, row) in enumerate(zip(("head", "chest", "legs", "feet"), facts.armor)):
        name = row["name"] if row else ""
        material = name.rpartition("_")[0]
        points += ARMOR_POINTS.get(material, (0, 0, 0, 0))[i]
        share = _durability({}, [(name, 1, row)]).get(name) if row else None
        cells.update({f"{piece}_present": bool(row), f"{piece}_tier": ARMOR_TIERS.get(material, 0) / 5,
                      f"{piece}_left": share if share is not None else -1.0 if row else 0.0})
    yield "worn_armor", {**cells, "pieces": sum(map(bool, facts.armor)) / 4, "armor_points": points / 20,
                         "elytra": any(row and row["name"] == "elytra" for row in facts.armor)}

    best, tool_count = {}, 0
    for name, count in bag.items():
        family, tier = _tool(name)
        if family:
            tool_count += count
            best[family] = max(best.get(family, (0, 0.0, "")), (tier, left.get(name, -1.0), name))
    pickaxe = best.get("pickaxe", (0,))[0]
    cells = {}
    for family in ("pickaxe", "axe", "shovel", "hoe", "melee"):
        tier, share, _ = best.get(family, (0, 0.0, ""))
        cells.update({f"{family}_tier": tier / 5, f"{family}_left": share})
    yield "tools", {
        **cells, "count": _log(tool_count, 16),
        **{name: bag.get(name, 0) > 0 for name in ("bow", "crossbow", "shield", "water_bucket", "lava_bucket",
                                                   "flint_and_steel", "shears", "fishing_rod")},
        "arrows": _log(sum(bag.get(name, 0) for name in ("arrow", "spectral_arrow", "tipped_arrow")), 64),
        "buckets": _log(bag.get("bucket", 0), 16), "can_mine_stone": pickaxe >= 1, "can_mine_iron": pickaxe >= 2,
        "can_mine_diamond": pickaxe >= 3, "can_mine_obsidian": pickaxe >= 4}

    food = {name: count for name, count in bag.items() if name in FOOD_POINTS}
    safe_points = sum(FOOD_POINTS[name] * count for name, count in food.items() if name not in HARMFUL_FOOD)
    yield "food_supply", {
        "items": _log(sum(food.values()), 64), "kinds": len(food) / 8, "points": _log(safe_points, 640),
        "best_points": max((FOOD_POINTS[name] for name in food), default=0) / 10,
        "cooked_meat": _log(sum(n for name, n in food.items() if name.startswith("cooked_")), 64),
        "raw_meat": _log(sum(n for name, n in food.items() if name in RAW_MEAT), 64),
        "bread": _log(food.get("bread", 0), 64),
        "golden_apple": _log(food.get("golden_apple", 0) + food.get("enchanted_golden_apple", 0), 16),
        "only_harmful": bool(food) and set(food) <= HARMFUL_FOOD,
        "fills_hunger": safe_points >= 20 - facts.vitals["food"], "none": not food}

    yield "minerals", {
        **{name: _log(bag.get(name, 0), 64) for name in MINERALS}, "charcoal": _log(bag.get("charcoal", 0), 64),
        "ores": _log(sum(n for name, n in bag.items() if name.endswith("_ore")), 64)}

    def stock(*names, suffixes=()):
        return _log(sum(n for name, n in bag.items() if name in names or suffixes and name.endswith(suffixes)), 256)

    yield "materials", {
        "logs": _log(sum(n for name, n in bag.items() if _is_log(name)), 256), "planks": stock(suffixes=("_planks",)),
        "stone_family": stock(*STONE_ITEMS), "dirt": stock("dirt", "grass_block", "coarse_dirt"),
        "sand": stock("sand", "red_sand"), "glass": stock("glass"), "wool": stock(suffixes=("_wool",)),
        "chest": stock("chest", "barrel"), "bed": stock(suffixes=("_bed",)), "door": stock(suffixes=("_door",)),
        "boat": stock(suffixes=("_boat", "_raft")), "seeds": stock(suffixes=("_seeds",)),
        "bone": stock("bone", "bone_meal"), "paper": stock("paper", "book"),
        **{name: stock(name) for name in ("stick", "gravel", "torch", "crafting_table", "furnace", "ladder", "wheat",
                                          "sugar_cane", "leather", "string", "feather", "gunpowder", "ender_pearl",
                                          "blaze_rod")}}

    free = _first_number(facts.flat, "free_slots")
    if free is None:  # estimate: one slot per durable item, 64 per stack otherwise
        used = sum(count if max_durability(name) else -(-count // 64) for name, count in bag.items())
        free_known, free = False, max(0, 36 - used)
    else:
        free_known = True
    yield "capacity", {
        "known": facts.inventory_known, "empty": facts.inventory_known and not bag, "kinds": len(bag) / 36,
        "items": _log(sum(bag.values()), 2304), "slots_free": free / 36, "free_known": free_known,
        "full": free <= 0, "nearly_full": free <= 2,
        "xp_level": (_first_number(facts.flat, "level", "xp_level") or 0) / 30,
        "enchanted": _log(len(facts.enchanted), 8), "damaged": _log(sum(share < 1.0 for share in left.values()), 8)}

    died, deaths, moment = _death(facts)
    cells = {}
    for i, (name, count) in enumerate(sorted(bag.items(), key=lambda row: (-row[1], row[0]))[:4]):
        cells.update({f"top{i}_count": _log(count, 256), **_vector(f"top{i}_", name, 4)})
    empty = facts.inventory_known and not bag
    yield "top_stacks_and_death", {
        **cells, "died": died, "deaths": _log(deaths, 16), "inventory_empty": empty,
        "death_age": _age_share(facts.now, moment) if died else 0.0, "post_death_empty": died and empty}


def _container_slots(facts):
    def common(box):
        opened = box.contents is not None
        age_known = opened and box.opened_tick != UNKNOWN_TICK and facts.now > 0
        fresh = age_known and facts.now - box.opened_tick <= STALE_AFTER_TICKS
        return {"present": True, "opened": opened, "fresh": fresh, "stale": opened and not fresh,
                "age": _age_share(facts.now, box.opened_tick) if opened else -1.0, **box.place()}

    for i in range(CHEST_SLOTS):
        cells = {}
        if i < len(facts.chests):
            box = facts.chests[i]
            items = box.contents or {}
            weight = Counter()
            for name, count in items.items():
                weight[_category(name)] += count
            top = min(items.items(), key=lambda row: (-row[1], row[0]), default=("", 0))
            cells = {
                **common(box), _chest_kind(box.name): True, "aggregate": box.aggregate,
                "labelled": bool(_first(box.row, "label", "place")), "empty": box.contents == {},
                "kinds": len(items) / 27, "items": _log(sum(items.values()), 1728), "top_count": _log(top[1], 256),
                **{kind: _log(weight[kind], 256) for kind in ("food", "tools", "minerals", "wood", "stone")},
                **_vector("top", top[0], 4)}
        yield f"chest_{i}", cells
    for i in range(FURNACE_SLOTS):
        cells = {}
        if i < len(facts.furnaces):
            box = facts.furnaces[i]
            parts = box.contents or {}
            burning = bool(_flag(box.row, "burning", "lit"))
            for part in ("input", "fuel", "output"):
                name, count = next(iter((parts.get(part) or {}).items()), ("", 0))
                cells.update({part: bool(name), f"{part}_count": _log(count, 64),
                              **({} if part == "fuel" else _vector(f"{part}_sig", name, 4))})
            cells.update({**common(box), box.name: True, "burning": burning, "output_ready": cells["output"],
                          "progress": _first_number(box.row, "progress") or 0.0,
                          "needs_fuel": cells["input"] and not cells["fuel"] and not burning})
        yield f"furnace_{i}", cells


_RING = (("n", 0, -1), ("ne", 1, -1), ("e", 1, 0), ("se", 1, 1), ("s", 0, 1), ("sw", -1, 1), ("w", -1, 0),
         ("nw", -1, -1))
_WALLS = (("n", 0, -1), ("e", 1, 0), ("s", 0, 1), ("w", -1, 0))
_LOWEST, _HIGHEST = -6, 5
LOCAL_OFFSETS = tuple(sorted(
    {(dx, dy, dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1) for dy in range(_LOWEST, _HIGHEST + 1)}
    | {(dx, dy, dz) for dx in range(-2, 3) for dz in range(-2, 3) for dy in range(-2, 3)}
    | {(dx * step, dy, dz * step) for _, dx, dz in _WALLS for step in (1, 2, 3) for dy in (0, 1)}))


def _geometry_slots(facts):
    flat, local, origin = facts.flat, facts.local, facts.origin

    def solid(dx, dy, dz):
        return (dx, dy, dz) in local and _is_solid(local[dx, dy, dz])

    places = flat.get("places")
    places = {row[0]: _xyz(row[1]) for row in (places.items() if isinstance(places, Mapping) else _rows(places))
              if isinstance(row, (list, tuple)) and len(row) == 2 and isinstance(row[0], str)}
    home = _Thing("home", *_where({"pos": places.get("home")}, origin)) if places.get("home") else _Thing("home")
    x, y, z = origin or (0.0, 0.0, 0.0)
    dimension = (_text(flat.get("dimension")) or "overworld").removeprefix("minecraft:").removeprefix("the_")
    yield "position", {
        "known": origin is not None, "x": x / (abs(x) + 256), "y": (y - 128) / 192 if origin else 0.0,
        "z": z / (abs(z) + 256), "x_in_chunk": (x % 16) / 16, "z_in_chunk": (z % 16) / 16,
        **({dimension: True} if dimension in ("overworld", "nether", "end") else {}), "below_zero": y < 0,
        **{f"home_{key}": value for key, value in home.place().items() if key in ("closeness", "dx", "dy", "dz")},
        "home_known": home.distance is not None, "places": len(places) / 8,
        **_vector("biome", _text(flat.get("biome")), 4)}

    def surface(dx, dz, top=2):
        """Height of the ground of a column relative to the feet, _LOWEST when nothing holds.

        None when a cell below the feet is unknown: a gap in the source is not a hole in the world."""
        for dy in range(top, _LOWEST - 1, -1):
            if solid(dx, dy, dz):
                return dy + 1
            if dy < 0 and (dx, dy, dz) not in local:
                return None
        return _LOWEST

    under = surface(0, 0, top=-1)
    ring = {name: surface(dx, dz) for name, dx, dz in _RING}
    heights = [height for height in ring.values() if height is not None]
    above = [local.get((0, dy, 0)) for dy in range(2, _HIGHEST + 1)]
    roofed = any(name is not None and _is_solid(name) for name in above)
    headroom = next((i for i, name in enumerate(above) if name is None or _is_solid(name)), len(above))
    yield "terrain", {
        "known": bool(local), "cells_known": sum(offset in local for offset in LOCAL_OFFSETS) / len(LOCAL_OFFSETS),
        "on_ground": under == 0, "ground_below": -(under or 0) / 6,
        **{f"surface_{name}": (height or 0) / 6 for name, height in ring.items()},
        "max_drop": max([0, *(-height for height in heights)]) / 6, "max_step": max([0, *heights]) / 6,
        "headroom": headroom / len(above),
        "walkable": sum(abs(height) <= 1 for height in heights) / 8}

    def touching(kinds):
        return any(local.get((dx, dy, dz)) in kinds for dx in (-1, 0, 1) for dy in (-1, 0, 1, 2) for dz in (-1, 0, 1))

    cells = {}
    for name, kinds in (("lava", LAVA_BLOCKS), ("water", WATER_BLOCKS)):
        nearest = _nearest(block for block in facts.blocks if block.name in kinds)
        place = nearest.place() if nearest else {}
        inside = _flag(flat, f"in_{name}")
        if inside is None:
            inside = local.get((0, 0, 0)) in kinds or local.get((0, 1, 0)) in kinds
        cells.update({f"in_{name}": inside, f"{name}_adjacent": inside or touching(kinds),
                      f"{name}_closeness": 1.0 if inside else place.get("closeness", 0.0),
                      **{f"{name}_{axis}": place.get(axis, 0.0) for axis in ("dx", "dy", "dz")}})
    yield "hazards", {
        **cells, "fire_adjacent": touching(FIRE_BLOCKS), "prickly_adjacent": touching(PRICKLY_BLOCKS),
        "drop_risk": any(height <= -4 for height in heights), "void_risk": bool(origin) and y < -60,
        "suffocating": solid(0, 1, 0)}

    sky = _flag(flat, "sky", "open_sky", "sees_sky")
    covered = roofed if sky is None else not sky
    walls = {name: any(solid(dx * step, 0, dz * step) for step in (1, 2, 3))
             and any(solid(dx * step, 1, dz * step) for step in (1, 2, 3)) for name, dx, dz in _WALLS}
    light, block_light = _first_number(flat, "light", "light_level"), _first_number(flat, "block_light")
    yield "shelter_and_light", {
        "sky_known": sky is not None, "open_sky": bool(sky), "covered": covered,
        **{f"wall_{name}": wall for name, wall in walls.items()}, "enclosed": covered and all(walls.values()),
        "light_known": light is not None, "light": (light or 0) / 15, "dark": light is not None and light <= 7,
        "block_light": -1.0 if block_light is None else block_light / 15}

    bed = _nearest(block for block in facts.blocks if block.name.endswith("_bed"))
    box = _nearest(chest for chest in facts.chests if not chest.aggregate)
    nearest = _nearest(facts.stations.values())
    # A station listed without a distance is still there: a small closeness keeps it apart from an absent one.
    yield "stations_and_reach", {
        **{name: max(0.05, _closeness(station.distance)) for name, station in facts.stations.items()},
        "bed": _closeness(bed.distance) if bed else 0.0, "container": _closeness(box.distance) if box else 0.0,
        "station_kinds": len(facts.stations) / len(STATIONS),
        "nearest": _closeness(nearest.distance) if nearest else 0.0,
        "in_reach": sum(station.place()["in_reach"] for station in facts.stations.values()) / 4}

    logs = [block for block in facts.blocks if _is_log(block.name)]
    ores = [block for block in facts.blocks if block.name.endswith("_ore")]

    def closest(test):
        block = _nearest(block for block in facts.blocks if test(block.name))
        return _closeness(block.distance) if block else 0.0

    def size(blocks):
        return _log(sum(_first_number(block.row, "count") or 1 for block in blocks), 64)

    cells = {}
    for name, found in (("log", _nearest(logs)), ("ore", _nearest(ores))):
        if found:
            cells.update({f"{name}_{axis}": found.place()[axis] for axis in ("dx", "dy", "dz")})
    yield "resources", {
        **cells, "logs": size(logs), "ores": size(ores), "log": closest(_is_log),
        **{f"{ore}_ore": closest({f"{ore}_ore", f"deepslate_{ore}_ore"}.__contains__) for ore in ORES},
        **{name: closest(name.__eq__) for name in ("sand", "gravel", "clay")},
        "stone": closest({"stone", "cobblestone", "deepslate"}.__contains__),
        "crop": closest({"wheat", "carrots", "potatoes", "beetroots"}.__contains__)}


def _vital_slots(facts):
    flat, vitals = facts.flat, facts.vitals
    hp, food, air = vitals["hp"], vitals["food"], vitals["air"]
    saturation = _first_number(flat, "sat", "saturation", "food_saturation")
    yield "vitals", {
        "hp_known": _first_number(flat, "hp", "health") is not None, "hp": hp / 20,
        "food_known": _first_number(flat, "food", "food_level") is not None, "food": food / 20,
        "saturation": -1.0 if saturation is None else saturation / 20,
        "air_known": _first_number(flat, "air", "oxygen", "oxygenLevel") is not None, "air": air / 20,
        "hp_low": hp <= 6, "food_low": food <= 6, "food_empty": food <= 0, "air_low": air <= 6, "can_sprint": food > 6,
        "can_regenerate": food >= 18 and hp < 20, "dead": hp <= 0}

    effects = flat.get("effects") if isinstance(flat.get("effects"), _TABLES) else None
    names = {_text(_first(row, "name", "effect", "type") if isinstance(row, Mapping) else row).casefold()
             .removeprefix("minecraft:") for row in effects or ()}
    hazards = {name: _flag(flat, f"in_{name}") for name in ("water", "lava")}
    for name, kinds in (("water", WATER_BLOCKS), ("lava", LAVA_BLOCKS)):
        if hazards[name] is None:
            hazards[name] = facts.local.get((0, 0, 0)) in kinds or facts.local.get((0, 1, 0)) in kinds
    yield "body_state", {
        "on_fire": vitals["on_fire"], "fire_time": (_first_number(flat, "fire") or 0.0) / 15,
        "in_water": hazards["water"], "in_lava": hazards["lava"],
        "sleeping": bool(_flag(flat, "sleeping", "is_sleeping")), "effects_known": effects is not None,
        **{name: name in names for name in ("poison", "wither", "hunger", "regeneration", "fire_resistance", "strength",
                                            "speed", "slowness", "night_vision", "water_breathing")}}

    tod = _first_number(flat, "tod", "time_of_day", "timeOfDay")
    clock = {}
    if tod is not None:
        tod %= DAY_TICKS
        angle = 2 * math.pi * tod / DAY_TICKS
        clock = {"known": True, "sin": math.sin(angle), "cos": math.cos(angle),
                 "until_night": 0.0 if vitals["is_night"] else ((13000 - tod) % DAY_TICKS) / DAY_TICKS,
                 "until_day": ((23000 - tod) % DAY_TICKS) / DAY_TICKS if vitals["is_night"] else 0.0}
    thunder = bool(_flag(flat, "thunder", "thundering"))
    yield "time_of_day", {
        **clock, "is_night": vitals["is_night"], "day": _log(_first_number(flat, "day") or 0, 100),
        "raining": bool(_flag(flat, "rain", "raining", "isRaining")), "thundering": thunder,
        "can_sleep": vitals["is_night"] or thunder}

    hostiles = [entity for entity in facts.entities if _is_hostile(entity)]
    drops = [entity for entity in facts.entities if entity.name == "item"]
    nearest = _nearest(hostiles)
    distance = _first_number(flat, "hostile")  # executor and simulator: nearest hostile, 999 when there is none
    if nearest is None and distance is not None and 0 <= distance <= NEARBY_RADIUS:
        nearest = _Thing("", None, distance)
    creeper = _nearest(entity for entity in hostiles if entity.name == "creeper")
    ranged = _nearest(entity for entity in hostiles if entity.name in RANGED_MOBS)
    cells = {}
    if nearest:
        cells = {**nearest.place(), **_vector("sig", nearest.name, 4),
                 "melee_range": nearest.distance is not None and nearest.distance <= 3,
                 "hp": (_first_number(nearest.row, "hp", "health") or 0.0) / 20}
    yield "threats", {
        **cells, "known": _threats_known(facts), "hostiles": max(len(hostiles), int(nearest is not None)) / 8,
        "creeper": max(0.05, _closeness(creeper.distance)) if creeper else 0.0,
        "hissing": any(entity.row.get("hissing") is True for entity in hostiles),
        "ranged": max(0.05, _closeness(ranged.distance)) if ranged else 0.0, "entities": len(facts.entities) / 12,
        "passives": (len(facts.entities) - len(hostiles) - len(drops)) / 8, "drops": len(drops) / 8}


def _threats_known(facts):
    listed = any(isinstance(facts.flat.get(key), _TABLES) for key in ("entities", "nearby_entities", "mobs"))
    return listed or _first_number(facts.flat, "hostile") is not None


def _authority_slots(facts):
    by_role = {role: sorted((player for player in facts.players if facts.role(player.name) == role), key=_Thing.order)
               for role in ("owner", "ally", "intruder", "unknown")}

    def group(role, authority):
        found = by_role[role]
        cells = {"declared": role in facts.roles.values(), "present": bool(found), "count": len(found) / 4}
        if found:
            cells.update({**found[0].place(), "authority": authority, **_vector("sig", found[0].name, 8)})
        return cells

    yield "owner", group("owner", 1.0)
    yield "allies", group("ally", 0.5)
    strangers = by_role["unknown"]
    yield "intruders", {
        **group("intruder", -1.0), "unknown_present": bool(strangers), "unknown_count": len(strangers) / 4,
        **({"unknown_closeness": _closeness(strangers[0].distance), **_vector("unknown_sig", strangers[0].name, 4)}
           if strangers else {})}

    for label, orders in (("active_orders", facts.active), ("cancelled_orders", facts.cancelled)):
        cells = {"count": len(orders) / 4, "revoked": facts.revoked / 4,
                 "untrusted": sum(order.issuer is not None and facts.role(order.issuer) not in ("owner", "ally")
                                  for order in orders) / 4}
        for i, order in enumerate(orders[:ORDER_ROWS]):
            role = facts.role(order.issuer) if order.issuer else None
            cells.update({
                f"o{i}_present": True, f"o{i}_from_owner": role == "owner", f"o{i}_from_ally": role == "ally",
                f"o{i}_from_intruder": role == "intruder", f"o{i}_issuer_known": order.issuer is not None,
                f"o{i}_age": _age_share(facts.now, order.tick), **_vector(f"o{i}_verb", order.text.split()[0], 4),
                **_vector(f"o{i}_text", order.text, 4)})
        yield label, cells

    opened = [box.opened_tick for box in facts.chests + facts.furnaces if box.opened_tick != UNKNOWN_TICK]
    authorized = len(by_role["owner"]) + len(by_role["ally"])

    def age(ticks, pick):
        return _age_share(facts.now, pick(ticks)) if ticks else -1.0

    prot = facts.protected_items
    prot_cells = {}
    if prot:
        top_item, top_min = min(prot.items(), key=lambda row: (-row[1], row[0]))
        have_top = facts.inventory.get(top_item, 0)
        prot_cells = {
            "protected_declared": True,
            "protected_kinds": _log(len(prot), 16),
            "protected_total": _log(sum(prot.values()), 256),
            "protected_breached": facts.inventory_known and any(facts.inventory.get(k, 0) < v for k, v in prot.items()),
            "protected_exact": facts.inventory_known and all(facts.inventory.get(k, 0) == v for k, v in prot.items()),
            "protected_top0_min": _log(top_min, 64),
            "protected_top0_surplus": ((have_top - top_min) / max(1, top_min)) if facts.inventory_known else 0.0,
            **_vector("protected_top0_sig", top_item, 4),
        }

    yield "authority_clock", {
        "tick_known": facts.now > 0, "tick": _log(facts.now, 100 * DAY_TICKS), "players": len(facts.players) / 8,
        "authorized": authorized / 8, "unauthorized": (len(facts.players) - authorized) / 8,
        "authority_declared": facts.authority_declared, "conflict": bool(facts.conflicts),
        "only_unauthorized": bool(facts.players) and not authorized,
        "authority_age": _age_share(facts.now, facts.seen(facts.authority_declared, "authority", "players")),
        "last_order_age": age([order.tick for order in facts.active], max),
        "last_cancel_age": age([order.tick for order in facts.cancelled], max),
        "oldest_container_age": age(opened, min), "newest_container_age": age(opened, max),
        **prot_cells}


def _freshness(facts):
    """Tick at which each of the 32 slots was last observed."""
    flat = facts.flat
    inventory = facts.seen(facts.inventory_known, "inventory")
    geometry = facts.seen(facts.origin is not None or bool(facts.blocks), "geometry", "blocks", "position")
    vitals = facts.seen(_first_number(flat, "hp", "health", "food", "tod", "air", "oxygen") is not None
                        or _flag(flat, "is_night", "night", "on_fire") is not None, "vitals")
    threats = facts.seen(_threats_known(facts), "entities", "vitals")
    listed = any(isinstance(flat.get(key), _TABLES) for key in ("nearby_players", "players", "entities"))
    players = facts.seen(listed or bool(facts.players or facts.roles), "authority", "players")
    orders = facts.seen(bool(facts.active or facts.cancelled) or any(
        key in flat for key in ("orders", "active_orders", "cancelled_orders", "tasks")), "orders")
    boxes = [[box.opened_tick for box in found[:size]] + [UNKNOWN_TICK] * (size - len(found))
             for found, size in ((facts.chests, CHEST_SLOTS), (facts.furnaces, FURNACE_SLOTS))]
    return [inventory] * 8 + boxes[0] + boxes[1] + [geometry] * 6 + [vitals] * 3 + [threats] + [players] * 3 + [
        orders] * 2 + [facts.now if facts.now > 0 else UNKNOWN_TICK]


def encode_world_state(world_or_dict, *, tick: int = 0, meta: dict | None = None) -> dict:
    """Encode a Rust `World` or a snapshot dict into the contract dict of `lumen/CONTRACTS.md`.

    `tick` is the current game tick; when 0, the source's own clock is used. `meta` completes or overrides the
    source with the same field names. The Rust simulator knows nothing about these, so pass them there: `owner`,
    `allies`, `intruders`, `authority`, `active_orders`, `cancelled_orders`, `opened_ticks` ({"$c0" or "x,y,z": tick}).
    The source is never modified.
    """
    facts = _gather(world_or_dict, tick, meta)
    cells = {}
    for part in (_inventory_slots, _container_slots, _geometry_slots, _vital_slots, _authority_slots):
        cells.update(part(facts))
    slots, matrix = [], []
    for idx, ((label, _), seen) in enumerate(zip(SLOT_LAYOUT, _freshness(facts))):
        row = [0.0] * SLOT_DIM
        for name, value in cells[label].items():
            row[_CELL_INDEX[label][name]] = _cell(value)
        matrix.append(row)
        slots.append({"idx": idx, "band": slot_band(idx), "label": label, "values": list(row), "freshness_tick": seen})
    return {
        "slots": slots,
        "slot_matrix": matrix,
        "owned_items": sorted(facts.inventory),
        "inventory": facts.inventory,
        "nearby_entities": [entity.name for entity in facts.entities],
        "nearby_players": [player.name for player in facts.players],
        "authorized_players": [player.name for player in facts.players if facts.role(player.name) in ("owner", "ally")],
        "available_stations": sorted(facts.stations),
        "vitals": facts.vitals,
        "tick": facts.now,
        "protected_items": dict(facts.protected_items),
        "strict_authority": bool(facts.authority_declared),
    }


def slot_value(snapshot, label, cell):
    """One named cell of an encoded snapshot, for example `slot_value(s, "held_item", "durability_left")`."""
    return snapshot["slots"][_SLOT_INDEX[label]]["values"][_CELL_INDEX[label][cell]]


# --------------------------------------------------------------------------- reading the Rust simulator

_OBS_BLOCK = re.compile(r"\$b\d+ (\S+) (\d+)m(?: ([^\s(]+))? \((-?\d+),(-?\d+),(-?\d+)\)(?: x(\d+))?")
_OBS_ENTITY = re.compile(r"\$e\d+ (?:(player) (\S+)|(item) (\S+) x(\d+)|(\S+)) (\d+)m"
                         r"(?: ((?:above|below)(?:-[NSEW]{1,2})?|[NSEW]{1,2})(?= |$))?(.*)")
_OBS_CHEST = re.compile(r'(\$c\d+) (?:(@\S+) )?(\d+)m "(.*)" \d+/\d+')
_FOUND_CHEST = re.compile(r"(\$c\d+) (\d+) \((-?\d+),(-?\d+),(-?\d+)\)")
_FOUND_BLOCK = re.compile(r"(\S+) \d+m \((-?\d+),(-?\d+),(-?\d+)\)")
_OBS_ENTITY_CAP = 12


def _obs_entities(obs):
    rows = []
    for line in obs.splitlines():
        match = _OBS_ENTITY.match(line)
        if match:
            player, name, item, drop, count, mob, distance, direction, rest = match.groups()
            health = re.search(r" hp (\d+)", rest)
            rows.append({"type": player or item or mob, "name": name or drop, "count": int(count or 1),
                         "distance": float(distance), "direction": direction, "hissing": " hissing" in rest,
                         "hp": float(health[1]) if health else None})
    return rows


def _obs_chests(probe, obs, stored):
    """Exact content and position of every chest the simulator knows. `<obs>` only shows the top three items."""
    contents, positions = {}, {}
    for item in stored:
        for ref, count, *point in _FOUND_CHEST.findall(" ".join(probe.do(f"<q> find {item} in=chests"))):
            contents.setdefault(ref, {})[item] = int(count)
            positions[ref] = [int(axis) for axis in point]
    rows = [match.groups() for match in map(_OBS_CHEST.match, obs.splitlines()) if match]
    if len(positions) < len(rows):  # empty chests are found by nothing: match them to chest blocks by distance
        x, y, z = probe.state()["pos"]
        blocks = [[int(axis) for axis in point] for _, *point in _FOUND_BLOCK.findall(
            " ".join(probe.do("<q> find chest in=world n=32")))]
        for ref, _, distance, _ in rows:
            near = [point for point in blocks if point not in positions.values()
                    and abs(math.dist(point, (x, y, z)) - int(distance)) <= 0.51]
            if ref not in positions and len(near) == 1:
                positions[ref] = near[0]
    # `live`: the simulator always shows the current contents, so they are observed at the time of the reading.
    return [{"ref": ref, "kind": "chest", "label": label, "distance": float(distance), "pos": positions.get(ref),
             "items": contents.get(ref, {}), "live": True} for ref, label, distance, _ in rows]


def read_world(world) -> dict:
    """Read a simulator world into a plain snapshot dict, on a clone, without changing the original.

    A world-like object without `clone()` is only asked for `state()`: `obs()` would change it.
    """
    if not callable(getattr(world, "state", None)):
        raise TypeError(f"expected a World or a snapshot dict, got {type(world).__name__}")
    if not callable(getattr(world, "clone", None)):
        return dict(world.state())
    probe = world.clone()
    snapshot = dict(probe.state())
    if not (callable(getattr(probe, "obs", None)) and callable(getattr(probe, "do", None))):
        return snapshot
    obs = probe.obs()
    snapshot["entities"] = _obs_entities(obs)
    if len(snapshot["entities"]) >= _OBS_ENTITY_CAP and callable(getattr(probe, "setup", None)):
        # `<obs>` lists the 12 nearest entities. Without the mobs, a player further away shows up again.
        crowd = world.clone()
        crowd.setup(cmd="clear_mobs")
        seen = {row["name"] for row in snapshot["entities"] if row["type"] == "player"}
        snapshot["entities"] += [row for row in _obs_entities(crowd.obs())
                                 if row["type"] == "player" and row["name"] not in seen]
    snapshot["blocks"] = [
        {"name": name, "distance": float(distance), "pos": [int(x), int(y), int(z)], "count": int(count or 1)}
        for name, distance, _, x, y, z, count in _OBS_BLOCK.findall(obs)]
    known = {tuple(row["pos"]) for row in snapshot["blocks"]}
    for name in STATIONS:  # `<obs>` keeps 16 block groups, a station may be missing from them
        for found, *point in _FOUND_BLOCK.findall(" ".join(probe.do(f"<q> find {name} in=world n=1"))):
            point = [int(axis) for axis in point]
            if tuple(point) not in known:
                snapshot["blocks"].append({"name": found, "pos": point})
    block = getattr(getattr(probe, "sim", None), "block", None)
    if callable(block):
        x, y, z = (math.floor(axis) for axis in snapshot["pos"])
        snapshot["local_blocks"] = {(dx, dy, dz): block(x + dx, y + dy, z + dz) for dx, dy, dz in LOCAL_OFFSETS}
    snapshot["chests"] = _obs_chests(probe, obs, snapshot.get("stored") or {})
    header = re.search(r"^t \S+ \S+ \w+( rain)? ; pos \([^)]*\) (\S+) (sky|no-sky) ;", obs, re.M)
    if header:
        snapshot.update(rain=bool(header[1]), biome=header[2], sky=header[3] == "sky")
    air = re.search(r"^body .* air (?:(ok)|(\d+)/20)", obs, re.M)
    if air:
        snapshot["air"] = 20.0 if air[1] else float(air[2])
    free = re.search(r"^inv .* ; free (\d+)/\d+", obs, re.M)
    if free:
        snapshot["free_slots"] = int(free[1])
    return snapshot


# --------------------------------------------------------------------------- snapshot object and audit


@dataclass
class WorldStateSnapshot:
    """The contract fields as an object. `to_dict()` gives back exactly what `encode_world_state()` returned."""

    slots: list
    slot_matrix: list
    owned_items: list
    inventory: dict
    nearby_entities: list
    nearby_players: list
    authorized_players: list
    available_stations: list
    vitals: dict
    tick: int
    protected_items: dict = field(default_factory=dict)
    strict_authority: bool = False

    @classmethod
    def capture(cls, world_or_dict, *, tick: int = 0, meta: dict | None = None) -> "WorldStateSnapshot":
        return cls(**encode_world_state(world_or_dict, tick=tick, meta=meta))

    def to_dict(self) -> dict:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @property
    def unauthorized_players(self) -> list:
        """Players present without owner or ally authority."""
        return [name for name in self.nearby_players if name not in self.authorized_players]

    def grammar_state(self) -> dict:
        """State for `dynamic_gbnf.build_dynamic_gbnf()`.

        That compiler defaults `strict_authority=True`, treating an explicitly passed empty `authorized_players`
        as "nobody is authorized" and blocking `give`. Passing `strict_authority=False` when no authority policy
        is declared lets nearby players receive items, while `strict_authority=True` keeps intruders blocked
        whenever roles (`owner`/`allies`/`authorized_players`/`unauthorized_players`/`intruders`) are declared.
        """
        declared = bool(self.strict_authority) or slot_value(self.to_dict(), "authority_clock", "authority_declared") > 0
        return {"owned_items": self.owned_items, "inventory": self.inventory, "nearby_players": self.nearby_players,
                "authorized_players": self.authorized_players, "strict_authority": declared,
                "unauthorized_players": self.unauthorized_players if declared else []}

    def audit(self, action_items: list, target_player: str | None = None) -> dict:
        return compute_grounding_audit(self.to_dict(), action_items, target_player)


@functools.lru_cache(maxsize=1)
def _item_tags():
    path = Path(__file__).resolve().parent.parent / "sim" / "data" / "mc.json"
    try:
        tags = json.loads(path.read_text(encoding="utf-8"))["item_tags"]
    except OSError:
        return {}
    return {tag: frozenset(items) for tag, items in tags.items()}


def compute_grounding_audit(snapshot: dict, action_items: list[str], target_player: str | None = None) -> dict:
    """Check that an action only spends what the bot owns and only serves a player with authority.

    `action_items` are the items the action gives, drops, places, eats or equips; a repeated name asks for that
    many. `tag:logs` accepts any item of the tag, and a tag that does not exist counts as missing.
    `target_player` is the recipient, if any. Without any declared authority nobody is authorized.

    Violation codes
    * `missing_item`: fewer in the inventory than the action needs;
    * `post_death_empty_inventory`: the bot died, its bag is empty, and the action still uses lost items;
    * `unauthorized_player`: the recipient is absent, or present without owner or ally authority.
    """
    if isinstance(snapshot, WorldStateSnapshot):
        snapshot = snapshot.to_dict()
    if isinstance(action_items, str):
        action_items = [action_items]
    inventory = snapshot.get("inventory") or {}
    violations, missing = [], []
    for wanted, needed in sorted(Counter(filter(None, map(_item, action_items or ()))).items()):
        if wanted.startswith("tag:"):
            owned = sum(inventory.get(name, 0) for name in _item_tags().get(wanted[4:], ()))
        else:
            owned = inventory.get(wanted, 0)
        if owned < needed:
            missing.append(wanted)
            violations.append({"code": "missing_item", "item": wanted, "needed": needed, "owned": owned})
    post_death = bool(snapshot.get("slots")) and slot_value(snapshot, "top_stacks_and_death", "post_death_empty") > 0
    if post_death and missing:
        violations.append({"code": "post_death_empty_inventory", "items": list(missing)})
    recipient = _player_name(target_player)
    authorized = target_player is None or recipient in (snapshot.get("authorized_players") or ())
    if not authorized:
        present = recipient in (snapshot.get("nearby_players") or ())
        violations.append({"code": "unauthorized_player", "player": recipient,
                           "reason": "no_authority" if present else "absent"})
    return {"ok": not violations, "violations": violations, "missing_items": missing,
            "unauthorized_player": None if authorized else recipient, "post_death_empty": post_death}


def encode_obs_text(text: str, *, tick: int = 0, meta: dict | None = None) -> dict:
    """Deterministically parse the last `<obs>...</obs>` (and optional `<world>...</world>`) from a raw transcript
    and encode it into the canonical `[32, 32]` world-state slot matrix (ensures `batches_with_slots == 100%`)."""
    raw = str(text or "")
    # Extract last `<obs>...</obs>` block
    obs_blocks = re.findall(r"<obs>(.*?)</obs>", raw, re.S)
    obs = obs_blocks[-1] if obs_blocks else raw
    world_blocks = re.findall(r"<world>(.*?)</world>", raw, re.S)
    world_txt = world_blocks[-1] if world_blocks else ""

    snap: dict = {"tick": int(tick), "inv": {}, "entities": [], "blocks": [], "chests": []}
    # Parse header
    mh = re.search(
        r"^t\s+(\d+)d\s+(\d+):(\d+)\s+(day|night)( rain)?\s*;\s*pos\s*\((-?\d+),(-?\d+),(-?\d+)\)(?:\s+(\S+))?(?:\s+(sky|no-sky))?(?:\s*;\s*light\s+(\d+))?",
        obs,
        re.M,
    )
    if mh:
        day_n, hh, mm, dn = int(mh[1]), int(mh[2]), int(mh[3]), mh[4]
        snap["day"] = day_n
        snap["tod"] = ((hh - 6) % 24) * 1000 + int(mm * 1000 / 60)
        snap["night"] = dn == "night"
        snap["rain"] = bool(mh[5])
        snap["pos"] = [int(mh[6]), int(mh[7]), int(mh[8])]
        if mh[9]:
            snap["biome"] = mh[9]
        if mh[10]:
            snap["sky"] = mh[10] == "sky"
        if mh[11]:
            snap["light"] = int(mh[11])
    # Parse body
    mb = re.search(
        r"^body\s+hp\s+(\d+)/(\d+)\s+food\s+(\d+)/(\d+)\s+sat\s+(\d+)\s+armor\s+(\d+)\s+air\s+(ok|-?\d+/20)(.*?)(?:;\s*held\s+(\S+))?(?:;\s*worn\s+(\S+))?",
        obs,
        re.M,
    )
    if mb:
        snap["hp"] = int(mb[1])
        snap["food"] = int(mb[3])
        snap["sat"] = int(mb[5])
        snap["armor"] = int(mb[6])
        air_s = mb[7]
        snap["air"] = 20.0 if air_s == "ok" else max(0.0, float(air_s.split("/", 1)[0]))
        if "burning" in (mb[8] or ""):
            snap["fire"] = 10.0
        if mb[9] and mb[9] != "-":
            snap["held"] = mb[9]
        if mb[10]:
            snap["worn"] = [None if x == "-" else x for x in mb[10].split("/")[:4]]
    # Parse inventory
    mi = re.search(r"^inv\s+([^;\n]+)(?:;\s*free\s+(\d+)/(\d+))?", obs, re.M)
    if mi:
        left = mi[1].strip()
        inv_d: dict[str, int] = {}
        if left and left not in ("-", "empty"):
            for part in left.split(","):
                toks = part.strip().split()
                if len(toks) == 2 and toks[1].isdigit():
                    inv_d[toks[0]] = inv_d.get(toks[0], 0) + int(toks[1])
        snap["inv"] = inv_d
        if mi[2]:
            snap["free_slots"] = int(mi[2])
    # Parse refs
    snap["entities"] = _obs_entities(obs)
    snap["blocks"] = [
        {"name": name, "distance": float(distance), "pos": [int(x), int(y), int(z)], "count": int(count or 1)}
        for name, distance, _, x, y, z, count in _OBS_BLOCK.findall(obs)
    ]
    # Parse optional <world> metadata
    merged_meta = dict(meta or {})
    if world_txt:
        m_auth = re.search(r"authorized_players:\s*([^\n]+)", world_txt)
        if m_auth and "authorized_players" not in merged_meta:
            val = m_auth[1].strip()
            if val.lower() != "none":
                merged_meta["authorized_players"] = [x.strip() for x in val.split(",") if x.strip()]
            else:
                merged_meta["authorized_players"] = []
        m_prot = re.search(r"protected_items:\s*([^\n]+)", world_txt)
        if m_prot and "protected_items" not in merged_meta:
            val = m_prot[1].strip()
            if val.lower() != "none":
                prot = {}
                for item in val.split(","):
                    mp = re.match(r"\s*([a-z0-9_]+)\s*>=\s*(\d+)", item)
                    if mp:
                        prot[mp[1]] = int(mp[2])
                if prot:
                    merged_meta["protected_items"] = prot
        m_life = re.search(r"\bvie\s+(\d+)\b", world_txt)
        if m_life:
            snap["deaths"] = max(0, int(m_life[1]) - 1)
    return encode_world_state(snap, tick=tick, meta=merged_meta if merged_meta else None)


__all__ = [
    "SLOT_COUNT", "SLOT_DIM", "SLOT_BANDS", "SLOT_LAYOUT", "WorldStateSnapshot", "compute_grounding_audit",
    "encode_obs_text", "encode_world_state", "read_world", "slot_band", "slot_value",
]
