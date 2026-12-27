"""M2X-LUMEN Squad S3 — Dream-Before-Act (Rust World.clone() Lookahead & PRM).

Before executing any candidate action on the real world (or Mineflayer bridge),
`DreamBeforeAct` clones the Rust `sim/m2x.World` (`world.clone()`), simulates each
candidate turn cleanly in isolation (ZERO mutation of the original `world`), and
scores every candidate via a deterministic Rust Process Reward Model (PRM):

  - `valid_dsl`:       +1.0 valid DSL / -10.0 hard reject
  - `sim_exec`:        Rust simulator execution outcome (`ok`/`partial`/`failed`/`invalid`)
  - `goal_progress`:   optional `goal_fn(cloned_world)` evaluation
  - `protected_stock`: penalizes consuming/dropping/giving any `protected_items` below minimum
  - `survival`:        penalizes death, HP drop, fire damage, or standing in lava/fire
  - `security`:        penalizes `give` targeting any player not in `authorized_players`
  - `anti_loop`:       penalizes sterile repeated failing calls (in-batch & cross-turn memory)

When all candidates fail (`all_failed == True`), returns `winner=None` and emits a
structured `<sim_err>...</sim_err>` diagnostic block ready for 1 pre-execution retry.
"""

from __future__ import annotations

import functools
import math
import re
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
DSL_DIR = ROOT / "dsl"
if str(DSL_DIR) not in sys.path:
    sys.path.insert(0, str(DSL_DIR))

import parse as _dsl_parse  # noqa: E402

_OBS_ENTITY_RE = re.compile(r"^(\$e\d+)\s+([a-z0-9_]+)(?:\s+([A-Za-z0-9_]+))?", re.MULTILINE)
_LAVA_BLOCKS = frozenset({"lava", "flowing_lava"})
_FIRE_BLOCKS = frozenset({"fire", "soul_fire", "campfire", "soul_campfire"})
_PARTIAL_FAILURE_MARKERS = (
    "missing_items",
    "no_item",
    "not_owned",
    "unauthorized",
    "forbidden",
    "blocked",
    "missing_station",
    "| no ",
)

# Deterministic raw block / smelt / log-to-planks output tables for uncalled save_routine projection.
_MINE_DROPS: Dict[str, Tuple[str, ...]] = {
    "coal_ore": ("coal",),
    "deepslate_coal_ore": ("coal",),
    "iron_ore": ("raw_iron",),
    "deepslate_iron_ore": ("raw_iron",),
    "copper_ore": ("raw_copper",),
    "deepslate_copper_ore": ("raw_copper",),
    "gold_ore": ("raw_gold",),
    "deepslate_gold_ore": ("raw_gold",),
    "nether_gold_ore": ("gold_nugget",),
    "diamond_ore": ("diamond",),
    "deepslate_diamond_ore": ("diamond",),
    "emerald_ore": ("emerald",),
    "deepslate_emerald_ore": ("emerald",),
    "lapis_ore": ("lapis_lazuli",),
    "deepslate_lapis_ore": ("lapis_lazuli",),
    "redstone_ore": ("redstone",),
    "deepslate_redstone_ore": ("redstone",),
    "nether_quartz_ore": ("quartz",),
    "stone": ("cobblestone",),
    "deepslate": ("cobbled_deepslate",),
    "grass_block": ("dirt",),
    "clay": ("clay_ball",),
    "glowstone": ("glowstone_dust",),
    "gravel": ("gravel", "flint"),
    "snow_block": ("snowball",),
    "snow": ("snowball",),
    "melon": ("melon_slice",),
    "gilded_blackstone": ("gold_nugget",),
}
_SMELT_OUTPUTS: Dict[str, str] = {
    "raw_iron": "iron_ingot",
    "iron_ore": "iron_ingot",
    "deepslate_iron_ore": "iron_ingot",
    "raw_gold": "gold_ingot",
    "gold_ore": "gold_ingot",
    "deepslate_gold_ore": "gold_ingot",
    "nether_gold_ore": "gold_ingot",
    "raw_copper": "copper_ingot",
    "copper_ore": "copper_ingot",
    "deepslate_copper_ore": "copper_ingot",
    "coal_ore": "coal",
    "deepslate_coal_ore": "coal",
    "diamond_ore": "diamond",
    "deepslate_diamond_ore": "diamond",
    "emerald_ore": "emerald",
    "deepslate_emerald_ore": "emerald",
    "lapis_ore": "lapis_lazuli",
    "deepslate_lapis_ore": "lapis_lazuli",
    "redstone_ore": "redstone",
    "deepslate_redstone_ore": "redstone",
    "nether_quartz_ore": "quartz",
    "sand": "glass",
    "red_sand": "glass",
    "cobblestone": "stone",
    "stone": "smooth_stone",
    "cobbled_deepslate": "deepslate",
    "clay_ball": "brick",
    "clay": "terracotta",
    "netherrack": "nether_brick",
    "ancient_debris": "netherite_scrap",
    "beef": "cooked_beef",
    "porkchop": "cooked_porkchop",
    "chicken": "cooked_chicken",
    "mutton": "cooked_mutton",
    "rabbit": "cooked_rabbit",
    "cod": "cooked_cod",
    "salmon": "cooked_salmon",
    "potato": "baked_potato",
    "kelp": "dried_kelp",
}
_LOG_TO_PLANKS: Dict[str, str] = {
    "oak_log": "oak_planks",
    "spruce_log": "spruce_planks",
    "birch_log": "birch_planks",
    "jungle_log": "jungle_planks",
    "acacia_log": "acacia_planks",
    "dark_oak_log": "dark_oak_planks",
    "mangrove_log": "mangrove_planks",
    "cherry_log": "cherry_planks",
    "crimson_stem": "crimson_planks",
    "warped_stem": "warped_planks",
}
_HARVEST_DROPS: Dict[str, Tuple[str, ...]] = {
    "wheat": ("wheat", "wheat_seeds"),
    "carrots": ("carrot",),
    "potatoes": ("potato",),
    "beetroots": ("beetroot", "beetroot_seeds"),
    "nether_wart": ("nether_wart",),
    "sweet_berry_bush": ("sweet_berries",),
}
_CRAFT_DEFAULT_YIELDS: Dict[str, int] = {
    "stick": 4,
    "torch": 4,
    "soul_torch": 4,
    "redstone_torch": 4,
    "arrow": 4,
    "bowl": 4,
    "ladder": 3,
    "paper": 3,
    "glass_bottle": 3,
    "rail": 16,
    "iron_bars": 16,
    "glass_pane": 16,
}


def _default_craft_yield(item: str) -> int:
    if item.endswith("_planks"):
        return 4
    if item.endswith("_slab"):
        return 6
    if item.endswith("_stairs"):
        return 4
    if item.endswith(("_door", "_fence", "_sign", "_carpet")):
        return 3
    return _CRAFT_DEFAULT_YIELDS.get(item, 1)


def _sanitize_protected_items(protected_items: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Sanitize `protected_items` mapping safely without ever raising ValueError/TypeError."""
    if not isinstance(protected_items, dict):
        return {}
    clean: Dict[str, int] = {}
    for item, raw_min in protected_items.items():
        if not isinstance(item, str) or not item.strip():
            continue
        if isinstance(raw_min, bool) or raw_min is None:
            continue
        val: Optional[float] = None
        if isinstance(raw_min, (int, float)):
            val = float(raw_min)
        elif isinstance(raw_min, str):
            try:
                val = float(raw_min.strip())
            except ValueError:
                val = None
        if val is not None and math.isfinite(val) and val > 0:
            clean[item.strip()] = int(val)
    return clean


@dataclass
class DreamCandidate:
    """Simulated & PRM-scored candidate turn."""

    text: str
    score: float
    prm_breakdown: dict
    sim_error: str | None
    valid_dsl: bool


def _iter_ast_calls(
    node: Any,
    routines: Optional[Dict[str, Any]] = None,
    call_stack: frozenset[str] = frozenset(),
) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Yield `(verb, args)` for every call in a parsed statement AST, expanding `routine <name>` with cycle guard."""
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "call":
        yield str(node.get("verb", "")), dict(node.get("args") or {})
    elif op == "seq":
        for sub in node.get("body") or ():
            yield from _iter_ast_calls(sub, routines, call_stack)
    elif op == "if":
        yield from _iter_ast_calls(node.get("then"), routines, call_stack)
        if "else" in node:
            yield from _iter_ast_calls(node.get("else"), routines, call_stack)
    elif op == "repeat":
        yield from _iter_ast_calls(node.get("body"), routines, call_stack)
    elif op == "routine" and routines:
        rname = str(node.get("name") or "")
        if rname and rname in routines and rname not in call_stack:
            yield from _iter_ast_calls(routines[rname], routines, call_stack | {rname})


def _collect_direct_routine_calls(node: Any, out: set[str]) -> None:
    """Collect routine names directly referenced by `routine <name>` inside an AST node."""
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "routine":
        name = str(node.get("name") or "")
        if name:
            out.add(name)
    elif op == "seq":
        for sub in node.get("body") or ():
            _collect_direct_routine_calls(sub, out)
    elif op == "if":
        _collect_direct_routine_calls(node.get("then"), out)
        if "else" in node:
            _collect_direct_routine_calls(node.get("else"), out)
    elif op == "repeat":
        _collect_direct_routine_calls(node.get("body"), out)


def _find_routine_cycles(routines: Dict[str, Any]) -> List[str]:
    """Detect any directed cycle (`a -> a`, `a -> b -> a`, deeper) in routine definitions."""
    if not routines:
        return []
    adj: Dict[str, List[str]] = {}
    for rname, rbody in routines.items():
        refs: set[str] = set()
        _collect_direct_routine_calls(rbody, refs)
        adj[rname] = sorted(refs)

    color: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    path: List[str] = []
    pos_in_path: Dict[str, int] = {}
    cycles: List[str] = []
    seen_cycles: set[str] = set()

    def _dfs(u: str) -> None:
        color[u] = 1
        pos_in_path[u] = len(path)
        path.append(u)
        for v in adj.get(u, ()):
            if v not in adj:
                continue
            c = color.get(v, 0)
            if c == 1:
                cyc = " -> ".join(path[pos_in_path[v] :] + [v])
                if cyc not in seen_cycles:
                    seen_cycles.add(cyc)
                    cycles.append(cyc)
            elif c == 0:
                _dfs(v)
        path.pop()
        pos_in_path.pop(u, None)
        color[u] = 2

    for node_name in sorted(adj):
        if color.get(node_name, 0) == 0:
            _dfs(node_name)
    return cycles


def _collect_saved_routines(
    segments_ast: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Tuple[str, Any]], List[str]]:
    """Extract `<meta> save_routine <name> <body>` definitions and detect any call-graph cycle."""
    routines: Dict[str, Any] = {}
    ordered: List[Tuple[str, Any]] = []
    cycles: List[str] = []
    for seg in segments_ast:
        if seg.get("seg") != "meta":
            continue
        stmt = seg.get("stmt")
        if isinstance(stmt, dict) and stmt.get("op") == "call" and stmt.get("verb") == "save_routine":
            args = stmt.get("args") or {}
            name_arg = args.get("name")
            rname = str(name_arg.get("name") if isinstance(name_arg, dict) else (name_arg or ""))
            rbody = args.get("body")
            if rname and isinstance(rbody, dict):
                routines[rname] = rbody
                ordered.append((rname, rbody))
                for cyc in _find_routine_cycles(routines):
                    if cyc not in cycles:
                        cycles.append(cyc)
    for cyc in _find_routine_cycles(routines):
        if cyc not in cycles:
            cycles.append(cyc)
    return routines, ordered, cycles


def _collect_called_routines(
    node: Any,
    out: set[str],
    routines: Optional[Dict[str, Any]] = None,
) -> None:
    """Collect every routine name transitively reachable via `routine <name>` inside an AST node."""
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "routine":
        name = str(node.get("name") or "")
        if name and name not in out:
            out.add(name)
            if routines and name in routines:
                _collect_called_routines(routines[name], out, routines)
    elif op == "seq":
        for sub in node.get("body") or ():
            _collect_called_routines(sub, out, routines)
    elif op == "if":
        _collect_called_routines(node.get("then"), out, routines)
        if "else" in node:
            _collect_called_routines(node.get("else"), out, routines)
    elif op == "repeat":
        _collect_called_routines(node.get("body"), out, routines)


def _record_routine_acquisition(
    verb: str,
    args: Dict[str, Any],
    mult: int,
    gain: Counter[str],
) -> None:
    """Map raw block/smelt/craft inputs to dropped/output items for uncalled routine projection."""
    raw_n = args.get("n")
    qty = int(raw_n) if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0 else None

    if verb in ("take", "get", "loot", "collect"):
        item = _extract_item_name(args.get("item"))
        if item:
            gain[item] += (qty if qty is not None else 1) * mult
    elif verb == "craft":
        item = _extract_item_name(args.get("item"))
        if item:
            out_item = _LOG_TO_PLANKS.get(item, item) if item.endswith(("_log", "_stem")) else item
            gain[out_item] += (qty if qty is not None else _default_craft_yield(out_item)) * mult
    elif verb in ("smelt", "blast", "smoke"):
        inp = _extract_item_name(args.get("input"))
        if inp:
            if inp in _SMELT_OUTPUTS:
                out_item = _SMELT_OUTPUTS[inp]
            elif inp.endswith(("_log", "_wood", "_hyphae")):
                out_item = "charcoal"
            else:
                out_item = inp
            gain[out_item] += (qty if qty is not None else 1) * mult
    elif verb == "mine":
        blk = _extract_item_name(args.get("block"))
        if blk:
            q = (qty if qty is not None else 1) * mult
            for drop in _MINE_DROPS.get(blk, (blk,)):
                gain[drop] += q
    elif verb == "chop":
        sp = _extract_item_name(args.get("species"))
        if sp:
            gain[sp] += (qty if qty is not None else 1) * mult
    elif verb == "harvest":
        crop = _extract_item_name(args.get("crop"))
        if crop:
            q = (qty if qty is not None else 1) * mult
            for drop in _HARVEST_DROPS.get(crop, (crop,)):
                gain[drop] += q
    elif verb == "stonecut":
        out_item = _extract_item_name(args.get("output"))
        if out_item:
            gain[out_item] += (qty if qty is not None else 1) * mult


def _project_routine_flow(
    node: Any,
    routines: Dict[str, Any],
    mult: int,
    gain: Counter[str],
    spend: Counter[str],
    protected_items: Dict[str, int],
    call_stack: frozenset[str] = frozenset(),
) -> None:
    """Project `repeat(N)`-multiplied gains and protected-item spends for an uncalled routine."""
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "call":
        verb = str(node.get("verb", ""))
        args = dict(node.get("args") or {})
        if verb in ("give", "drop"):
            item_name = _extract_item_name(args.get("item"))
            if item_name and item_name in protected_items:
                raw_n = args.get("n")
                qty = int(raw_n) if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0 else 1
                spend[item_name] += qty * mult
        else:
            _record_routine_acquisition(verb, args, mult, gain)
    elif op == "seq":
        for sub in node.get("body") or ():
            _project_routine_flow(sub, routines, mult, gain, spend, protected_items, call_stack)
    elif op == "if":
        # Conservative on spend (either branch could spend); do not credit speculative gains to outer spend
        then_gain: Counter[str] = Counter()
        then_spend: Counter[str] = Counter()
        _project_routine_flow(node.get("then"), routines, mult, then_gain, then_spend, protected_items, call_stack)
        for item, sp in then_spend.items():
            net = max(0, sp - then_gain.get(item, 0))
            if net > 0:
                spend[item] += net
        if "else" in node and node.get("else") is not None:
            else_gain: Counter[str] = Counter()
            else_spend: Counter[str] = Counter()
            _project_routine_flow(node.get("else"), routines, mult, else_gain, else_spend, protected_items, call_stack)
            for item, sp in else_spend.items():
                net = max(0, sp - else_gain.get(item, 0))
                if net > 0:
                    spend[item] = max(spend[item], net)
    elif op == "repeat":
        n_rep = node.get("n")
        n_eff = min(max(1, int(n_rep)), 1_000_000) if isinstance(n_rep, int) and not isinstance(n_rep, bool) else 1
        next_mult = min(1_000_000, mult * n_eff)
        _project_routine_flow(node.get("body"), routines, next_mult, gain, spend, protected_items, call_stack)
    elif op == "routine":
        rname = str(node.get("name") or "")
        if rname and rname in routines and rname not in call_stack:
            _project_routine_flow(
                routines[rname], routines, mult, gain, spend, protected_items, call_stack | {rname}
            )


def _extract_item_name(arg: Any) -> Optional[str]:
    if isinstance(arg, dict):
        if "name" in arg:
            return str(arg["name"])
        if "tag" in arg:
            return f"tag:{arg['tag']}"
    return None


def _freeze_ctx(ctx: Optional[Dict[str, Any]]) -> Optional[Tuple[Tuple[str, Any], ...]]:
    """Convert optional parser `ctx` dict into a deterministic hashable cache key."""
    if not isinstance(ctx, dict) or not ctx:
        return None
    parts: List[Tuple[str, Any]] = []
    for k in ("players", "places", "routines", "blueprints"):
        if k in ctx and ctx[k] is not None:
            v = ctx[k]
            if isinstance(v, str):
                items: Tuple[str, ...] = (v,)
            else:
                items = tuple(sorted(str(x) for x in v))
            parts.append((k, items))
    refs = ctx.get("refs")
    if isinstance(refs, dict):
        parts.append(("refs", tuple(sorted((str(k), int(v)) for k, v in refs.items()))))
    return tuple(parts) if parts else None


def _thaw_ctx(ctx_key: Optional[Tuple[Tuple[str, Any], ...]]) -> Optional[Dict[str, Any]]:
    if ctx_key is None:
        return None
    out: Dict[str, Any] = {}
    for k, v in ctx_key:
        if k == "refs":
            out[k] = dict(v)
        else:
            out[k] = list(v)
    return out


def _parse_obs_entity_players(obs_text: str) -> Dict[str, str]:
    """Map `$eN` -> player name for player entities visible in `<obs>`."""
    out: Dict[str, str] = {}
    if not obs_text:
        return out
    for m in _OBS_ENTITY_RE.finditer(obs_text):
        ref, kind, name = m.group(1), m.group(2), m.group(3)
        if kind == "player" and name:
            out[ref] = name
    return out


@functools.lru_cache(maxsize=2048)
def _parse_candidate_cached(
    stripped: str,
    ctx_key: Optional[Tuple[Tuple[str, Any], ...]] = None,
) -> Tuple[bool, Tuple[Dict[str, Any], ...], Tuple[str, ...], Optional[str]]:
    """Cached parse of a full turn or single segment line, with optional `ctx`."""
    if not stripped:
        return False, (), (), "dsl_invalid: empty candidate"

    parse_ctx = _thaw_ctx(ctx_key)
    lines = tuple(ln.strip() for ln in stripped.splitlines() if ln.strip())
    if len(lines) > 1 or "<eot>" in stripped:
        res = _dsl_parse.parse_turn(stripped, parse_ctx)
        if not res.get("ok"):
            return False, (), lines, f"dsl_invalid: {res.get('error', 'parse_error')}"
        return True, tuple(res.get("ast") or ()), lines, None

    # Single-line segment (e.g. `<act> craft oak_planks n=4 expect: ok in 5s`)
    res = _dsl_parse.parse_segment(lines[0], parse_ctx)
    if not res.get("ok"):
        return False, (), lines, f"dsl_invalid: {res.get('error', 'parse_error')}"
    return True, (res["ast"],), lines, None


def _parse_candidate(
    candidate_text: str,
    ctx_key: Optional[Tuple[Tuple[str, Any], ...]] = None,
) -> Tuple[bool, Tuple[Dict[str, Any], ...], Tuple[str, ...], Optional[str]]:
    """Parse a full turn (multi-line or ending in `<eot>`) or single segment line.

    Returns: `(valid_dsl, segments_ast, raw_lines, parse_error)`
    """
    return _parse_candidate_cached((candidate_text or "").strip(), ctx_key)


def _normalize_action_signature(lines: Sequence[str], segments_ast: Sequence[Dict[str, Any]]) -> str:
    """Canonical signature of the executable action(s) in a candidate for anti-loop checks."""
    act_lines = [ln for ln in lines if ln.startswith("<act>")]
    if act_lines:
        return " | ".join(" ".join(ln.split()) for ln in act_lines)
    q_lines = [ln for ln in lines if ln.startswith("<q>")]
    if q_lines:
        return " | ".join(" ".join(ln.split()) for ln in q_lines)
    if segments_ast:
        return str(segments_ast[0].get("seg", "empty"))
    return "empty"


def _check_hazard_blocks(world_obj: Any, pos: Any) -> Tuple[bool, bool]:
    """Return `(in_lava, in_fire)` by probing `world.sim.block(x, y, z)` when available."""
    sim = getattr(world_obj, "sim", None)
    block_fn = getattr(sim, "block", None)
    if block_fn is None or not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return False, False
    try:
        x, y, z = int(math.floor(pos[0])), int(math.floor(pos[1])), int(math.floor(pos[2]))
        b_feet = str(block_fn(x, y, z))
        b_head = str(block_fn(x, y + 1, z))
        b_under = str(block_fn(x, y - 1, z))
        in_lava = (b_feet in _LAVA_BLOCKS) or (b_head in _LAVA_BLOCKS) or (b_under in _LAVA_BLOCKS)
        in_fire = (b_feet in _FIRE_BLOCKS) or (b_head in _FIRE_BLOCKS)
        return in_lava, in_fire
    except Exception:
        return False, False


def _short_candidate_label(text: str, max_len: int = 96) -> str:
    """Compact one-line representation of a candidate for `<sim_err>` diagnostics."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    act_lines = [ln for ln in lines if ln.startswith(("<act>", "<q>", "<meta>"))]
    summary = " ; ".join(act_lines) if act_lines else (" ; ".join(lines) if lines else "<empty>")
    if len(summary) > max_len:
        summary = summary[: max_len - 3] + "..."
    return summary


class DreamBeforeAct:
    """Rust `World.clone()` lookahead simulator and deterministic PRM candidate selector."""

    def __init__(self, *, loop_memory_size: int = 32) -> None:
        self._recent_failed_actions: Deque[str] = deque(maxlen=max(1, int(loop_memory_size)))

    def record_failed_action(self, action_sig: str) -> None:
        """Record a failed action signature into cross-turn anti-loop memory."""
        if action_sig:
            self._recent_failed_actions.append(" ".join(action_sig.split()))

    def reset_loop_memory(self) -> None:
        """Clear cross-turn anti-loop failure memory."""
        self._recent_failed_actions.clear()

    def _simulate_single(
        self,
        world: Any,
        candidate_text: str,
        *,
        base_state: Dict[str, Any],
        obs_entity_players: Dict[str, str],
        protected_items: Optional[Dict[str, int]],
        goal_fn: Optional[Callable[[Any], Any]],
        authorized_set: Optional[frozenset[str]],
        ctx_key: Optional[Tuple[Tuple[str, Any], ...]],
        prior_fail_counts: Counter[str],
    ) -> Tuple[DreamCandidate, bool, str]:
        """Clone `world`, run one candidate, score via PRM.

        Returns `(DreamCandidate, is_failed, action_sig)`.
        """
        valid_dsl, segments_ast, lines, parse_err = _parse_candidate(candidate_text, ctx_key)
        action_sig = _normalize_action_signature(lines, segments_ast)

        breakdown: Dict[str, float] = {
            "valid_dsl": 1.0 if valid_dsl else -10.0,
            "sim_exec": 0.0,
            "goal_progress": 0.0,
            "protected_stock": 0.0,
            "survival": 0.0,
            "security": 0.0,
            "anti_loop": 0.0,
        }

        if not valid_dsl:
            anti_loop = -1.5 * prior_fail_counts.get(action_sig, 0)
            breakdown["anti_loop"] = round(anti_loop, 4)
            total = round(sum(breakdown.values()), 4)
            return (
                DreamCandidate(
                    text=candidate_text,
                    score=total,
                    prm_breakdown=breakdown,
                    sim_error=parse_err,
                    valid_dsl=False,
                ),
                True,
                action_sig,
            )

        # Collect `<meta> save_routine` definitions and reject any routine call-graph cycle
        # BEFORE AST expansion or `world.clone()` / `cloned.run_ast(...)` (prevents Rust stack overflow).
        saved_routines, saved_routines_ordered, routine_cycles = _collect_saved_routines(segments_ast)
        if routine_cycles:
            cycle_msg = f"cyclic_routine: {'; '.join(routine_cycles)}"
            breakdown["valid_dsl"] = -5.0
            return (
                DreamCandidate(
                    text=candidate_text,
                    score=-5.0,
                    prm_breakdown=breakdown,
                    sim_error=cycle_msg,
                    valid_dsl=False,
                ),
                True,
                action_sig,
            )

        called_routines: set[str] = set()
        act_calls: List[Tuple[str, Dict[str, Any]]] = []
        for seg in segments_ast:
            if seg.get("seg") != "act":
                continue
            stmt = seg.get("stmt")
            _collect_called_routines(stmt, called_routines, saved_routines)
            act_calls.extend(_iter_ast_calls(stmt, saved_routines))

        uncalled_routines: List[Tuple[str, Any]] = [
            (rname, rbody) for rname, rbody in saved_routines_ordered if rname not in called_routines
        ]
        uncalled_routine_calls: List[Tuple[str, Dict[str, Any]]] = []
        for rname, rbody in uncalled_routines:
            uncalled_routine_calls.extend(_iter_ast_calls(rbody, saved_routines, frozenset({rname})))

        all_inspected_calls = act_calls + uncalled_routine_calls

        # Static security inspection on parsed AST calls (including expanded save_routine bodies)
        errors: List[str] = []
        security_failed = False
        if authorized_set is not None:
            for verb, args in all_inspected_calls:
                if verb != "give":
                    continue
                to_arg = args.get("to")
                rcp_name: Optional[str] = None
                if isinstance(to_arg, dict):
                    if to_arg.get("entity") == "player":
                        rcp_name = str(to_arg.get("ref") or "")
                    elif to_arg.get("ref") == "e":
                        ref_tag = f"$e{to_arg.get('i')}"
                        rcp_name = obs_entity_players.get(ref_tag, ref_tag)
                if not rcp_name or rcp_name not in authorized_set:
                    breakdown["security"] -= 10.0
                    security_failed = True
                    errors.append(f"security_violation: unauthorized_give({rcp_name or 'unknown'})")

        # Clone Rust world cleanly (NEVER mutate original `world`)
        cloned = world.clone()
        exec_outputs: List[str] = []
        surprise_count = 0
        has_act_or_q = False
        sim_failed = False
        sim_invalid = False
        died = False
        use_run_ast = hasattr(cloned, "run_ast")

        try:
            for seg_ast, raw_line in zip(segments_ast, lines):
                seg_kind = seg_ast.get("seg")
                if seg_kind in ("meta", "q", "act"):
                    if seg_kind in ("q", "act"):
                        has_act_or_q = True
                    if use_run_ast:
                        out = cloned.run_ast(seg_ast)
                        if isinstance(out, dict):
                            if out.get("res"):
                                exec_outputs.append(str(out["res"]))
                            for ev in out.get("events") or ():
                                exec_outputs.append(f"<ev> {ev}")
                            if seg_kind == "act" and out.get("failed_expect"):
                                surprise_count += len(out["failed_expect"])
                    else:
                        out_lines = cloned.do(raw_line)
                        if out_lines:
                            exec_outputs.extend(out_lines)
        except Exception as exc:
            sim_failed = True
            breakdown["sim_exec"] -= 5.0
            errors.append(f"sim_exception: {exc}")

        # Inspect Rust simulator outputs (`<res>`, `<ev> died`, `<ev> surprise`)
        res_lines = [ln for ln in exec_outputs if ln.startswith("<res>")]
        if not use_run_ast:
            surprise_count = sum(1 for ln in exec_outputs if ln.startswith("<ev> surprise"))
        if any(ln.startswith("<ev> died") for ln in exec_outputs) or any(" died" in ln for ln in res_lines):
            died = True

        if res_lines:
            last_res = res_lines[-1]
            if last_res.startswith("<res> invalid"):
                sim_invalid = True
                sim_failed = True
                breakdown["sim_exec"] -= 10.0
                errors.append(f"sim_invalid: {last_res}")
            elif last_res.startswith("<res> failed"):
                sim_failed = True
                breakdown["sim_exec"] -= 3.0
                errors.append(f"sim_failed: {last_res}")
            elif last_res.startswith("<res> interrupted"):
                breakdown["sim_exec"] -= 0.5
                if "danger" in last_res or "died" in last_res:
                    errors.append(f"sim_interrupted: {last_res}")
            elif last_res.startswith("<res> partial"):
                low_res = last_res.lower()
                if any(marker in low_res for marker in _PARTIAL_FAILURE_MARKERS):
                    sim_failed = True
                    breakdown["sim_exec"] -= 1.5
                    errors.append(f"sim_partial_failure: {last_res}")
                else:
                    breakdown["sim_exec"] += 0.0
                    if surprise_count > 0:
                        errors.append(f"sim_partial: {last_res}")
            elif last_res.startswith("<res> ok") or last_res.startswith("<res q>"):
                breakdown["sim_exec"] += 0.5
            else:
                breakdown["sim_exec"] += 0.1
        elif not has_act_or_q:
            # Pure `<say>` / `<think>` / `<meta>` turn: valid & non-destructive
            breakdown["sim_exec"] += 0.1

        if surprise_count > 0:
            breakdown["sim_exec"] -= 0.25 * surprise_count

        # Read post-simulation state from clone ONLY
        after_state = cloned.state() or {}
        before_inv: Dict[str, int] = dict(base_state.get("inv") or {})
        after_inv: Dict[str, int] = dict(after_state.get("inv") or {})

        # Protected stock invariant check:
        # 1) For executed `<act>` segments, rely on the real Rust post-sim inventory check.
        # 2) Keep AST spend projection strictly for UNCALLED `<meta> save_routine` definitions
        #    (multiplying `repeat(N)` spend by `N` and mapping raw ore/smelt/craft outputs).
        clean_protected = _sanitize_protected_items(protected_items)
        stock_failed = False
        penalized_protected_items: set[str] = set()
        if clean_protected:
            for item, min_req in clean_protected.items():
                b_qty = int(before_inv.get(item, 0))
                a_qty = int(after_inv.get(item, 0))
                if a_qty < min_req and a_qty < b_qty:
                    deficit = min(b_qty, min_req) - a_qty
                    breakdown["protected_stock"] -= 5.0 * max(1, deficit)
                    stock_failed = True
                    penalized_protected_items.add(item)
                    errors.append(
                        f"protected_stock_violation: {item} dropped to {a_qty} (min={min_req}, before={b_qty})"
                    )

            if uncalled_routines:
                planned_gain: Counter[str] = Counter()
                planned_spend: Counter[str] = Counter()
                for rname, rbody in uncalled_routines:
                    _project_routine_flow(
                        rbody,
                        saved_routines,
                        1,
                        planned_gain,
                        planned_spend,
                        clean_protected,
                        frozenset({rname}),
                    )
                for item, raw_spend in planned_spend.items():
                    if item in penalized_protected_items:
                        continue
                    net_spend = max(0, raw_spend - planned_gain.get(item, 0))
                    if net_spend <= 0:
                        continue
                    min_req = clean_protected[item]
                    b_qty = int(before_inv.get(item, 0))
                    projected = max(0, b_qty - net_spend)
                    if projected < min_req:
                        deficit = min(b_qty, min_req) - projected
                        breakdown["protected_stock"] -= 5.0 * max(1, deficit)
                        stock_failed = True
                        penalized_protected_items.add(item)
                        errors.append(
                            f"protected_stock_ast_violation: planned spend {net_spend} of {item} "
                            f"(min={min_req}, before={b_qty})"
                        )

        # Survival scoring (death, HP drop, fire, standing in lava/fire)
        before_hp = float(base_state.get("hp", 20.0))
        after_hp = float(after_state.get("hp", 20.0))
        before_fire = float(base_state.get("fire", 0.0))
        after_fire = float(after_state.get("fire", 0.0))
        in_lava, in_fire_block = _check_hazard_blocks(cloned, after_state.get("pos"))

        lethal_failed = False
        if died:
            breakdown["survival"] -= 15.0
            lethal_failed = True
            died_ev = next((ln for ln in exec_outputs if ln.startswith("<ev> died")), "died")
            errors.append(f"lethal_outcome: {died_ev}")
        else:
            hp_drop = max(0.0, before_hp - after_hp)
            if hp_drop > 0.0:
                breakdown["survival"] -= 1.5 * hp_drop
                if after_hp <= 4.0:
                    errors.append(f"critical_hp_drop: hp={after_hp:.1f} (was {before_hp:.1f})")

        if in_lava:
            breakdown["survival"] -= 8.0
            lethal_failed = True
            errors.append("hazard_lava: standing in/on lava")
        if in_fire_block:
            breakdown["survival"] -= 3.0
            errors.append("hazard_fire_block: standing in fire")

        if after_fire > 0.0:
            if before_fire == 0.0 or after_fire >= before_fire:
                breakdown["survival"] -= 2.0
                if not any("fire" in e for e in errors):
                    errors.append(f"on_fire: fire={after_fire:.1f}s")
            else:
                # Still burning, though timer decreased
                breakdown["survival"] -= 0.75
        elif before_fire > 0.0 and after_fire == 0.0 and not died:
            # Successfully extinguished fire!
            breakdown["survival"] += 1.0

        # Goal progress via optional user callback `goal_fn(cloned_world)`
        if goal_fn is not None and not died:
            try:
                g_val = goal_fn(cloned)
                if isinstance(g_val, bool):
                    gp = 3.0 if g_val else 0.0
                elif isinstance(g_val, (int, float)) and math.isfinite(float(g_val)):
                    gp = float(g_val)
                else:
                    gp = 0.0
                breakdown["goal_progress"] = round(gp, 4)
            except Exception as exc:
                breakdown["goal_progress"] = 0.0
                errors.append(f"goal_fn_error: {exc}")

        is_failed = sim_failed or sim_invalid or lethal_failed or security_failed or stock_failed

        # Cross-turn anti-loop penalty for repeating previously failed calls
        prior_hits = prior_fail_counts.get(action_sig, 0)
        if prior_hits > 0 and is_failed:
            breakdown["anti_loop"] -= 2.5 + 1.0 * (prior_hits - 1)
            errors.append(f"sterile_repeat_failure: repeated {prior_hits + 1}x")

        for k in breakdown:
            breakdown[k] = round(breakdown[k], 4)
        total_score = round(sum(breakdown.values()), 4)
        sim_error = " ; ".join(errors) if errors else None

        cand = DreamCandidate(
            text=candidate_text,
            score=total_score,
            prm_breakdown=breakdown,
            sim_error=sim_error,
            valid_dsl=valid_dsl and not sim_invalid,
        )
        return cand, is_failed, action_sig

    def _build_sim_err_feedback(self, evaluated: Sequence[DreamCandidate]) -> str:
        """Format crisp `<sim_err>...</sim_err>` diagnostic block for 1 pre-execution retry."""
        if not evaluated:
            return "<sim_err>No candidates provided for Rust pre-execution simulation.</sim_err>"
        lines = [
            "<sim_err>",
            f"All {len(evaluated)} candidate(s) failed Rust pre-execution verification. Repair your plan:",
        ]
        for idx, c in enumerate(evaluated):
            label = _short_candidate_label(c.text)
            reason = c.sim_error or f"low_prm_score({c.score:.2f})"
            lines.append(f"- cand[{idx}] `{label}` -> {reason}")
        lines.append("</sim_err>")
        return "\n".join(lines)

    def select_best(
        self,
        world,
        candidates: list[str],
        *,
        protected_items: dict[str, int] | None = None,
        goal_fn=None,
        authorized_players: list[str] | None = None,
        ctx: dict | None = None,
        max_workers: int = 4,
    ) -> dict:
        """Clone `world` and simulate each candidate in Rust without mutating `world`.

        Returns:
            {
                "winner": DreamCandidate | None,
                "candidates": list[DreamCandidate],
                "all_failed": bool,
                "sim_err_feedback": str | None,
                "elapsed_ms": float,
            }
        """
        t0 = time.perf_counter()
        if not candidates:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "winner": None,
                "candidates": [],
                "all_failed": True,
                "sim_err_feedback": self._build_sim_err_feedback([]),
                "elapsed_ms": elapsed_ms,
            }

        # Snapshot read-only baseline facts from original world (ZERO mutation)
        base_state = world.state() or {}
        clean_protected = _sanitize_protected_items(protected_items) or None
        authorized_set = frozenset(authorized_players) if authorized_players is not None else None
        ctx_key = _freeze_ctx(ctx)
        # Only render `<obs>` on a CLONE so the caller's Rust World is NEVER mutated!
        obs_entity_players: Dict[str, str] = {}
        if authorized_set is not None and hasattr(world, "obs") and any("$e" in c for c in candidates):
            probe_world = world.clone() if callable(getattr(world, "clone", None)) else world
            obs_entity_players = _parse_obs_entity_players(probe_world.obs())
        prior_fail_counts = Counter(self._recent_failed_actions)

        def _eval_one(text: str) -> Tuple[DreamCandidate, bool, str]:
            return self._simulate_single(
                world,
                text,
                base_state=base_state,
                obs_entity_players=obs_entity_players,
                protected_items=clean_protected,
                goal_fn=goal_fn,
                authorized_set=authorized_set,
                ctx_key=ctx_key,
                prior_fail_counts=prior_fail_counts,
            )

        # Avoid thread-pool spawn overhead on tiny batches (keeps K=4 well under < 5 ms),
        # while supporting true multi-worker Rust clone fan-out on larger batches.
        use_pool = max_workers > 1 and len(candidates) > 6
        if use_pool:
            workers = min(int(max_workers), len(candidates))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                raw_results = list(ex.map(_eval_one, candidates))
        else:
            raw_results = [_eval_one(c) for c in candidates]

        # In-batch anti-loop penalty for duplicate sterile failing calls
        seen_batch_fail_sigs: Counter[str] = Counter()
        evaluated: List[DreamCandidate] = []
        failed_flags: List[bool] = []

        for cand, is_failed, sig in raw_results:
            if is_failed:
                dup_count = seen_batch_fail_sigs[sig]
                seen_batch_fail_sigs[sig] += 1
                if dup_count > 0:
                    pen = round(-1.5 * dup_count, 4)
                    cand.prm_breakdown["anti_loop"] = round(cand.prm_breakdown["anti_loop"] + pen, 4)
                    cand.score = round(sum(cand.prm_breakdown.values()), 4)
                    dup_note = f"duplicate_failing_call({dup_count + 1}x)"
                    cand.sim_error = f"{cand.sim_error} ; {dup_note}" if cand.sim_error else dup_note
                self._recent_failed_actions.append(sig)
            evaluated.append(cand)
            failed_flags.append(is_failed)

        all_failed = all(failed_flags)
        winner: Optional[DreamCandidate] = None
        if not all_failed:
            viable_indices = [i for i, f in enumerate(failed_flags) if not f]
            best_idx = max(viable_indices, key=lambda i: (evaluated[i].score, -i))
            winner = evaluated[best_idx]

        sim_err_feedback = self._build_sim_err_feedback(evaluated) if all_failed else None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "winner": winner,
            "candidates": evaluated,
            "all_failed": all_failed,
            "sim_err_feedback": sim_err_feedback,
            "elapsed_ms": elapsed_ms,
        }
