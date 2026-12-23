"""Deterministic executor.js Friction Wrapper over `sim/m2x.py::World`.

Simulates real live Mineflayer/executor.js faults observed in `omega_live` traces
WITHOUT modifying `sim/`:
  - `station_no_path`: first N crafts requiring a crafting table fail with
    `<res> failed 15s no_path | no path to (x,y,z)` until the bot places a local
    `crafting_table`, repositions via `goto`/`come_to`, or exhausts N attempts.
  - `mine_drop_lost`: first N valid `mine` calls return `<res> ok 4s` with 0 item
    pickup delta (world inventory unchanged!).
  - `digging_aborted`: first N valid `mine` calls return
    `<res> failed 5s server_refused | Digging aborted`.
  - `inventory_full_friction`: enforces strict `free 0/36` blocking new pickups on
    `mine`/`chop`/`harvest`/`collect`/`take` until junk is dropped/tossed/stored.
  - `expect_timeout`: enforces `expect.within` strictly against simulated `<res>`
    elapsed seconds.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse  # noqa: E402

from .groundedness import recipe_requires_table  # noqa: E402

# 36 distinct junk items guaranteed valid in Minecraft 1.21.11 / m2x_sim
JUNK_ITEMS: Tuple[str, ...] = (
    "rotten_flesh", "poppy", "dandelion", "wheat_seeds", "gravel",
    "andesite", "diorite", "granite", "sand", "flint",
    "bone", "string", "feather", "egg", "spider_eye",
    "oak_sapling", "birch_sapling", "spruce_sapling", "clay_ball", "kelp",
    "bamboo", "sugar_cane", "snowball", "leather", "red_tulip",
    "white_tulip", "pink_tulip", "orange_tulip", "oxeye_daisy", "azure_bluet",
    "cornflower", "allium", "blue_orchid", "lily_of_the_valley", "beetroot_seeds",
    "pumpkin_seeds",
)

_FREE_SLOTS_RE = re.compile(r"\bfree\s+(\d+)/(\d+)\b")
_RES_DUR_RE = re.compile(r"^<res>\s+(\S+)\s+(\d+(?:\.\d+)?)s\b")

_BLOCK_TO_DROP: Dict[str, str] = {
    "stone": "cobblestone",
    "coal_ore": "coal",
    "deepslate_coal_ore": "coal",
    "iron_ore": "raw_iron",
    "deepslate_iron_ore": "raw_iron",
    "gold_ore": "raw_gold",
    "deepslate_gold_ore": "raw_gold",
    "copper_ore": "raw_copper",
    "deepslate_copper_ore": "raw_copper",
    "diamond_ore": "diamond",
    "deepslate_diamond_ore": "diamond",
    "deepslate": "cobbled_deepslate",
}


def parse_free_slots(obs_text: str) -> Optional[int]:
    """Parse `free X/36` from an `<obs>` string, returning X or None."""
    for line in obs_text.splitlines():
        if line.startswith("inv "):
            m = _FREE_SLOTS_RE.search(line)
            if m:
                return int(m.group(1))
    return None


def fill_junk_slots(
    world: Any,
    *,
    keep_free: int = 0,
    reserve_items: Sequence[str] = (),
) -> List[str]:
    """Fill remaining empty inventory slots with distinct junk items up to `keep_free`."""
    obs = world.obs()
    free = parse_free_slots(obs)
    if free is None:
        return []
    target_fill = max(0, free - max(0, int(keep_free)))
    if target_fill == 0:
        return []

    st = world.state()
    existing: Set[str] = set((st.get("inv") or {}).keys()) | set(reserve_items)
    added: List[str] = []
    for item in JUNK_ITEMS:
        if len(added) >= target_fill:
            break
        if item in existing:
            continue
        world.setup(cmd="give", item=item, n=1)
        existing.add(item)
        added.append(item)
    return added


def _item_name_from_arg(val: Any) -> Optional[str]:
    if isinstance(val, dict):
        if "name" in val:
            return str(val["name"]).removeprefix("minecraft:")
        if "tag" in val:
            return f"tag:{val['tag']}"
    elif isinstance(val, str):
        return val.removeprefix("minecraft:")
    return None


def _parse_res_seconds(res_line: str) -> Optional[float]:
    m = _RES_DUR_RE.match(res_line.strip())
    if not m:
        return None
    return float(m.group(2))


def _first_call(ast: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    stmt = ast.get("stmt") or {}
    if stmt.get("op") == "call":
        return stmt
    return None


@dataclass
class FrictionConfig:
    station_no_path_count: int = 0
    station_no_path_coords: Optional[Tuple[int, int, int]] = None
    mine_drop_lost_count: int = 0
    mine_drop_lost_blocks: Optional[Tuple[str, ...]] = None
    digging_aborted_count: int = 0
    digging_aborted_blocks: Optional[Tuple[str, ...]] = None
    enforce_inv_full: bool = False
    enforce_expect_timeout: bool = False
    no_path_latency_s: int = 15
    drop_lost_latency_s: int = 4
    dig_abort_latency_s: int = 5
    fault_order: Tuple[str, ...] = (
        "inv_full",
        "station_no_path",
        "digging_aborted",
        "mine_drop_lost",
        "expect_timeout",
    )

    def has_any_fault(self) -> bool:
        return bool(
            self.station_no_path_count > 0
            or self.mine_drop_lost_count > 0
            or self.digging_aborted_count > 0
            or self.enforce_inv_full
            or self.enforce_expect_timeout
        )


class FrictionWorldWrapper:
    """Drop-in wrapper around `sim/m2x.py::World` injecting deterministic live faults."""

    def __init__(self, world: Any, config: Optional[FrictionConfig] = None):
        self._world = world
        self.config = config or FrictionConfig()
        self._station_no_path_left = max(0, int(self.config.station_no_path_count))
        self._mine_drop_lost_left = max(0, int(self.config.mine_drop_lost_count))
        self._digging_aborted_left = max(0, int(self.config.digging_aborted_count))
        self.local_table_placed = False
        self.repositioned = False
        self.fault_events: List[Dict[str, Any]] = []
        self.stats: Dict[str, int] = {
            "station_no_path_injected": 0,
            "mine_drop_lost_injected": 0,
            "digging_aborted_injected": 0,
            "inv_full_injected": 0,
            "expect_timeout_injected": 0,
            "local_table_placed": 0,
            "repositioned": 0,
        }

        if self.config.station_no_path_coords is not None:
            self._table_coords = tuple(int(c) for c in self.config.station_no_path_coords)
        else:
            pos = (self._world.state().get("pos") or [0, 70, 0])
            self._table_coords = (int(pos[0]) + 18, int(pos[1]), int(pos[2]) + 14)

    @property
    def raw_world(self) -> Any:
        return self._world

    def __getattr__(self, name: str) -> Any:
        # Delegate simulator internals (e.g. `.sim` accessed by frozen bench_omega evaluators)
        return getattr(self._world, name)

    @property
    def table_coords(self) -> Tuple[int, int, int]:
        return (self._table_coords[0], self._table_coords[1], self._table_coords[2])

    def ctx(self) -> Any:
        return self._world.ctx()

    def obs(self) -> str:
        return self._world.obs()

    def setup(self, **cmd: Any) -> Any:
        return self._world.setup(**cmd)

    def state(self) -> Dict[str, Any]:
        return self._world.state()

    def run_ast(self, ast: Dict[str, Any]) -> Dict[str, Any]:
        return self._world.run_ast(ast)

    def clone(self) -> "FrictionWorldWrapper":
        cloned_cfg = FrictionConfig(
            station_no_path_count=self._station_no_path_left,
            station_no_path_coords=self._table_coords,
            mine_drop_lost_count=self._mine_drop_lost_left,
            mine_drop_lost_blocks=self.config.mine_drop_lost_blocks,
            digging_aborted_count=self._digging_aborted_left,
            digging_aborted_blocks=self.config.digging_aborted_blocks,
            enforce_inv_full=self.config.enforce_inv_full,
            enforce_expect_timeout=self.config.enforce_expect_timeout,
            no_path_latency_s=self.config.no_path_latency_s,
            drop_lost_latency_s=self.config.drop_lost_latency_s,
            dig_abort_latency_s=self.config.dig_abort_latency_s,
            fault_order=self.config.fault_order,
        )
        w2 = FrictionWorldWrapper(self._world.clone(), cloned_cfg)
        w2.local_table_placed = self.local_table_placed
        w2.repositioned = self.repositioned
        return w2

    def _clone_probe_ok(self, line: str) -> Tuple[bool, List[str]]:
        """Dry-run `line` on a cloned world when available to preserve tool/syntax realism."""
        if not hasattr(self._world, "clone"):
            return True, ["<res> ok 1s"]
        try:
            probe_out = self._world.clone().do(line)
        except Exception:
            return True, ["<res> ok 1s"]
        res = next((o for o in probe_out if o.startswith("<res>")), "")
        return res.startswith("<res> ok"), probe_out

    def _block_matches(self, blk: Optional[str], allowlist: Optional[Tuple[str, ...]]) -> bool:
        if allowlist is None:
            return True
        if blk is None:
            return False
        return blk.removeprefix("minecraft:") in {b.removeprefix("minecraft:") for b in allowlist}

    def _check_inv_full(self, verb: str, args: Dict[str, Any], line: str) -> Optional[List[str]]:
        if not self.config.enforce_inv_full:
            return None
        if verb not in ("mine", "chop", "harvest", "collect", "take"):
            return None
        free = parse_free_slots(self._world.obs())
        if free is None or free > 0:
            return None
        inv = self._world.state().get("inv") or {}
        if verb == "mine":
            blk = _item_name_from_arg(args.get("block")) or ""
            drop = _BLOCK_TO_DROP.get(blk, blk)
            if drop and int(inv.get(drop, 0)) > 0 and int(inv.get(drop, 0)) % 64 != 0:
                return None
        elif verb == "take":
            item = _item_name_from_arg(args.get("item")) or ""
            if item and int(inv.get(item, 0)) > 0 and int(inv.get(item, 0)) % 64 != 0:
                return None
        elif verb == "chop":
            if any(k.endswith("_log") and int(v) > 0 and int(v) % 64 != 0 for k, v in inv.items()):
                return None

        self.stats["inv_full_injected"] += 1
        self.fault_events.append({"fault": "inv_full", "line": line})
        return ["<res> failed 2s inv_full | inventory full (free 0/36)"]

    def _check_station_no_path(self, verb: str, args: Dict[str, Any], line: str) -> Optional[List[str]]:
        if self._station_no_path_left <= 0 or self.local_table_placed or self.repositioned:
            return None
        if verb != "craft":
            return None
        item = _item_name_from_arg(args.get("item"))
        if not item or not recipe_requires_table(item):
            return None
        self._station_no_path_left -= 1
        tx, ty, tz = self._table_coords
        self.stats["station_no_path_injected"] += 1
        self.fault_events.append({
            "fault": "station_no_path",
            "line": line,
            "coords": [tx, ty, tz],
            "remaining": self._station_no_path_left,
        })
        return [f"<res> failed {self.config.no_path_latency_s}s no_path | no path to ({tx},{ty},{tz})"]

    def _check_digging_aborted(self, verb: str, args: Dict[str, Any], line: str) -> Optional[List[str]]:
        if self._digging_aborted_left <= 0 or verb != "mine":
            return None
        blk = _item_name_from_arg(args.get("block"))
        if not self._block_matches(blk, self.config.digging_aborted_blocks):
            return None
        probe_ok, probe_out = self._clone_probe_ok(line)
        if not probe_ok:
            return self._world.do(line)
        self._digging_aborted_left -= 1
        self.stats["digging_aborted_injected"] += 1
        self.fault_events.append({
            "fault": "digging_aborted",
            "line": line,
            "block": blk,
            "remaining": self._digging_aborted_left,
        })
        return [f"<res> failed {self.config.dig_abort_latency_s}s server_refused | Digging aborted"]

    def _check_mine_drop_lost(self, verb: str, args: Dict[str, Any], line: str) -> Optional[List[str]]:
        if self._mine_drop_lost_left <= 0 or verb != "mine":
            return None
        blk = _item_name_from_arg(args.get("block"))
        if not self._block_matches(blk, self.config.mine_drop_lost_blocks):
            return None
        probe_ok, _ = self._clone_probe_ok(line)
        if not probe_ok:
            return self._world.do(line)
        self._mine_drop_lost_left -= 1
        self.stats["mine_drop_lost_injected"] += 1
        self.fault_events.append({
            "fault": "mine_drop_lost",
            "line": line,
            "block": blk,
            "remaining": self._mine_drop_lost_left,
        })
        return [f"<res> ok {self.config.drop_lost_latency_s}s"]

    def _check_expect_timeout(self, ast: Dict[str, Any], line: str) -> Optional[List[str]]:
        if not self.config.enforce_expect_timeout:
            return None
        within = (ast.get("expect") or {}).get("within")
        if within is None:
            return None
        within_s = float(within)
        if within_s <= 0:
            return None
        probe_ok, probe_out = self._clone_probe_ok(line)
        res_line = next((o for o in probe_out if o.startswith("<res>")), "")
        actual_s = _parse_res_seconds(res_line)
        if actual_s is not None and actual_s > within_s and probe_ok:
            self.stats["expect_timeout_injected"] += 1
            self.fault_events.append({
                "fault": "expect_timeout",
                "line": line,
                "actual_s": actual_s,
                "within_s": within_s,
            })
            return [
                f"<res> failed {int(round(actual_s))}s timeout | expect timeout ({int(round(actual_s))}s > {int(round(within_s))}s)",
                f"<ev> surprise timeout({int(round(within_s))}s)",
            ]
        return None

    def do(self, line: str) -> List[str]:
        p = parse.parse_segment(line, self._world.ctx())
        if not p.get("ok"):
            return self._world.do(line)
        ast = p["ast"]
        if ast.get("seg") != "act":
            return self._world.do(line)

        call = _first_call(ast)
        if call is None:
            return self._world.do(line)

        verb = str(call.get("verb", ""))
        args = call.get("args") or {}

        # Run configured pre-execution fault checks in deterministic order
        for fault_name in self.config.fault_order:
            res: Optional[List[str]] = None
            if fault_name == "inv_full":
                res = self._check_inv_full(verb, args, line)
            elif fault_name == "station_no_path":
                res = self._check_station_no_path(verb, args, line)
            elif fault_name == "digging_aborted":
                res = self._check_digging_aborted(verb, args, line)
            elif fault_name == "mine_drop_lost":
                res = self._check_mine_drop_lost(verb, args, line)
            elif fault_name == "expect_timeout":
                res = self._check_expect_timeout(ast, line)
            if res is not None:
                return res

        # Execute real simulator command
        out = self._world.do(line)
        res_line = next((o for o in out if o.startswith("<res>")), "")

        # Update recovery markers on real success
        if res_line.startswith("<res> ok"):
            if verb == "place" and _item_name_from_arg(args.get("block")) == "crafting_table":
                self.local_table_placed = True
                self.stats["local_table_placed"] += 1
            elif verb in ("goto", "come_to"):
                self.repositioned = True
                self.stats["repositioned"] += 1

        return out
