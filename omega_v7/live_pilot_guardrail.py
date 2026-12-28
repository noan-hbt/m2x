"""M2X OMEGA v9 — Ultra-Fast (`<2 ms`) Deterministic Pre-Execution Live Pilot Guardrail.

Sits directly between LLM turn output and the Mineflayer executor to reject doomed
turns BEFORE wasting a 15–30s Minecraft RPC timeout or triggering silent hallucinations.

Checks (all pure-Python, LRU-cached, zero subprocesses on the hot path):
  1. `dsl_invalid`            — syntax / verb / arg / expect validation via `dsl/parse.py`
  2. `place_missing_item`     — `place <block>` with 0 in inventory
  3. `build_missing_materials`— `build <plan>` exceeding inventory vs known blueprint BOM
  4. `give_missing_item`      — `give #player.<X> <item> n=<k>` with `have < k`
  5. `double_give`            — idempotency ledger blocking duplicate `give` for same order
  6. `tool_too_weak`          — `mine <block>` when best owned tool < MC 1.21.11 harvest tier
  7. `durability_zero_risk`   — `mine <high-value block>` with best eligible tool durability <= 1
  8. `ungrounded_qty_claim`   — `<say>` claiming owned item count mismatching world inventory

Emits canonical synthetic feedback so the brain self-corrects in 1 turn:
    <res> failed <reason> | hint: <minimal_next_step>
"""

from __future__ import annotations

import functools
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import parse as dsl_parse  # noqa: E402

# ---------------------------------------------------------------------------
# Canonical MC 1.21.11 Tool-Tier & High-Value Block Tables
# ---------------------------------------------------------------------------

TOOL_TIER_RANK: Dict[str, int] = {
    "wooden": 1,
    "golden": 1,
    "stone": 2,
    "copper": 2,
    "iron": 3,
    "diamond": 4,
    "netherite": 5,
}

# Minimum pickaxe tier rank required to drop the block (MC 1.21.11)
BLOCK_MIN_PICKAXE_TIER: Dict[str, Tuple[int, str]] = {
    "stone": (1, "wooden_pickaxe"),
    "cobblestone": (1, "wooden_pickaxe"),
    "deepslate": (1, "wooden_pickaxe"),
    "cobbled_deepslate": (1, "wooden_pickaxe"),
    "coal_ore": (1, "wooden_pickaxe"),
    "deepslate_coal_ore": (1, "wooden_pickaxe"),
    "copper_ore": (2, "stone_pickaxe"),
    "deepslate_copper_ore": (2, "stone_pickaxe"),
    "iron_ore": (2, "stone_pickaxe"),
    "deepslate_iron_ore": (2, "stone_pickaxe"),
    "lapis_ore": (2, "stone_pickaxe"),
    "deepslate_lapis_ore": (2, "stone_pickaxe"),
    "gold_ore": (3, "iron_pickaxe"),
    "deepslate_gold_ore": (3, "iron_pickaxe"),
    "redstone_ore": (3, "iron_pickaxe"),
    "deepslate_redstone_ore": (3, "iron_pickaxe"),
    "diamond_ore": (3, "iron_pickaxe"),
    "deepslate_diamond_ore": (3, "iron_pickaxe"),
    "emerald_ore": (3, "iron_pickaxe"),
    "deepslate_emerald_ore": (3, "iron_pickaxe"),
    "obsidian": (4, "diamond_pickaxe"),
    "crying_obsidian": (4, "diamond_pickaxe"),
    "ancient_debris": (4, "diamond_pickaxe"),
    "netherite_block": (4, "diamond_pickaxe"),
}

HIGH_VALUE_BLOCKS: frozenset[str] = frozenset({
    "iron_ore",
    "deepslate_iron_ore",
    "gold_ore",
    "deepslate_gold_ore",
    "diamond_ore",
    "deepslate_diamond_ore",
    "emerald_ore",
    "deepslate_emerald_ore",
    "ancient_debris",
    "obsidian",
    "crying_obsidian",
    "netherite_block",
})

# Lightweight FR/EN aliases for <say> groundedness check
ITEM_ALIASES: Dict[str, str] = {
    "diamond": "diamond",
    "diamonds": "diamond",
    "diamant": "diamond",
    "diamants": "diamond",
    "iron": "iron_ingot",
    "iron_ingot": "iron_ingot",
    "iron_ingots": "iron_ingot",
    "lingot": "iron_ingot",
    "lingots": "iron_ingot",
    "raw_iron": "raw_iron",
    "gold_ingot": "gold_ingot",
    "gold_ingots": "gold_ingot",
    "raw_gold": "raw_gold",
    "coal": "coal",
    "charbon": "coal",
    "charbons": "coal",
    "bread": "bread",
    "pain": "bread",
    "pains": "bread",
    "torch": "torch",
    "torches": "torch",
    "torche": "torch",
    "cobblestone": "cobblestone",
    "cobble": "cobblestone",
    "oak_log": "oak_log",
    "oak_logs": "oak_log",
    "oak_planks": "oak_planks",
    "spruce_planks": "spruce_planks",
    "birch_planks": "birch_planks",
    "stick": "stick",
    "sticks": "stick",
    "baton": "stick",
    "batons": "stick",
    "emerald": "emerald",
    "emeralds": "emerald",
    "emeraude": "emerald",
    "emeraudes": "emerald",
}

_ALIAS_PATTERN = "|".join(sorted(ITEM_ALIASES.keys(), key=len, reverse=True))
_OWNERSHIP_CLAIM_RE = re.compile(
    rf"\b(?:j['’]ai|jai|i\s+have|i['’]ve\s+got|got|voici|tiens|here\s+are|on\s+a|je\s+te\s+donne|je\s+passe)\s+(\d{{1,3}})\s+({_ALIAS_PATTERN})\b",
    re.IGNORECASE,
)
_FUTURE_OR_NEG_RE = re.compile(
    r"\b(?:manque|missing|need|besoin|vais|will|pour|for|zero|aucun|pas\s+de|no\s+|without|sans|reste|left\s+to|should|faut|craft|mine)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Cached Parser & Idempotency Ledger
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4096)
def _cached_parse_segment(line: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    res = dsl_parse.parse_segment(line, None)
    if res.get("ok"):
        return True, "", res.get("ast")
    return False, str(res.get("error", "parse_error")), None


@functools.lru_cache(maxsize=1)
def _load_mc_data() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, float], frozenset[str]]:
    """Lazy-load craft recipes, fuels, and edible foods from `sim/data/mc.json` (graceful fallback)."""
    path = ROOT / "sim" / "data" / "mc.json"
    if not path.is_file():
        return {}, {}, frozenset()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}, {}, frozenset()
    recipes_by_out: Dict[str, List[Dict[str, Any]]] = {}
    for rec in raw.get("recipes") or []:
        out = rec.get("out")
        if isinstance(out, str) and out:
            recipes_by_out.setdefault(out, []).append(rec)
    fuels: Dict[str, float] = {}
    for entry in raw.get("fuel") or []:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            fuels[str(entry[0])] = float(entry[1])
    raw_food = raw.get("food")
    foods: set[str] = set()
    if isinstance(raw_food, dict):
        foods.update(str(k) for k in raw_food.keys())
    elif isinstance(raw_food, list):
        for entry in raw_food:
            if isinstance(entry, (list, tuple)) and entry:
                foods.add(str(entry[0]))
            elif isinstance(entry, str):
                foods.add(entry)
    if not foods:
        try:
            from lumen.world_state_encoder import FOOD_POINTS
            foods.update(FOOD_POINTS.keys())
        except Exception:
            pass
    return recipes_by_out, fuels, frozenset(foods)


def _recipe_rank(rec: Dict[str, Any], sim_inv: Dict[str, int]) -> int:
    """Rank recipe variants matching `executor.js:_rankRecipe` (prefer held / oak / cobble / stick / coal)."""
    score = 0
    for ing_name, _ in rec.get("in") or []:
        k = str(ing_name)
        if int(sim_inv.get(k, 0)) > 0 or (
            k.endswith("_planks") and int(sim_inv.get(k[:-7] + "_log", 0)) > 0
        ):
            continue
        if k.startswith("oak_") or k in ("cobblestone", "stick", "coal"):
            score += 1
        else:
            score += 2
    return score


_TOOL_SUFFIXES: Tuple[str, ...] = ("_pickaxe", "_axe", "_shovel", "_sword", "_hoe")


def _resolve_block_name(blk_arg: Dict[str, Any], blocks_map: Dict[str, str]) -> str:
    if not isinstance(blk_arg, dict):
        return ""
    if blk_arg.get("name"):
        return str(blk_arg["name"])
    ref = blk_arg.get("ref")
    if ref is not None:
        if "i" in blk_arg:
            r_str = f"${ref}{blk_arg['i']}"
        else:
            r_str = str(ref)
            if not r_str.startswith("$"):
                r_str = f"${r_str}"
        return str(blocks_map.get(r_str, blocks_map.get(str(ref), "")))
    return ""


def _terminal_effect_label(stmt: Any, blocks_map: Dict[str, str]) -> str:
    """Return canonical `<verb>:<primary>` matching `cognitive_pilot.LoopDetector`."""
    def _term(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        op = node.get("op")
        if op == "seq":
            body = node.get("body") or []
            for sub in reversed(body):
                t = _term(sub)
                if isinstance(t, dict) and t.get("verb") not in ("say", "whisper"):
                    return t
            return _term(body[-1]) if body else node
        if op == "repeat":
            return _term(node.get("body"))
        if op == "if":
            return _term(node.get("then"))
        return node

    t = _term(stmt)
    if not isinstance(t, dict):
        return ""
    if t.get("op") == "routine":
        return f"routine:{t.get('name', '')}"
    verb = str(t.get("verb", ""))
    args = t.get("args") or {}
    primary = ""
    for k in ("item", "block", "plan", "target", "input", "species", "to", "from", "food", "at", "chest"):
        if k in args and args[k] is not None:
            v = args[k]
            if isinstance(v, dict):
                if v.get("name"):
                    primary = str(v["name"])
                elif v.get("ref") is not None:
                    r_str = f"${v['ref']}{v['i']}" if "i" in v else str(v["ref"])
                    if not r_str.startswith("$"):
                        r_str = f"${r_str}"
                    primary = str(blocks_map.get(r_str, r_str))
                elif v.get("tag"):
                    primary = f"tag:{v['tag']}"
                elif v.get("entity"):
                    primary = f"#{v['entity']}"
                else:
                    primary = str(v)
            else:
                primary = str(v)
            break
    return f"{verb}:{primary}" if primary else verb


def _pickaxe_rank(name: str) -> int:
    if not name.endswith("_pickaxe"):
        return 0
    prefix = name[:-8]
    return TOOL_TIER_RANK.get(prefix, 0)


def _best_pickaxe_in_inv(inv: Dict[str, int]) -> Tuple[Optional[str], int]:
    best_name: Optional[str] = None
    best_rank = 0
    for item, qty in inv.items():
        if qty <= 0:
            continue
        r = _pickaxe_rank(item)
        if r > best_rank:
            best_rank = r
            best_name = item
    return best_name, best_rank


def _inv_count(inv: Dict[str, int], item_or_tag: Dict[str, Any]) -> int:
    if "name" in item_or_tag:
        return int(inv.get(str(item_or_tag["name"]), 0))
    if "tag" in item_or_tag:
        tag = str(item_or_tag["tag"])
        if tag == "planks":
            return sum(int(q) for k, q in inv.items() if k.endswith("_planks"))
        if tag == "logs":
            return sum(int(q) for k, q in inv.items() if k.endswith("_log"))
        if tag == "beds":
            return sum(int(q) for k, q in inv.items() if k.endswith("_bed"))
        return sum(int(q) for k, q in inv.items() if tag in k)
    return 0


def _item_label(arg: Any) -> str:
    if isinstance(arg, dict):
        if "name" in arg:
            return str(arg["name"])
        if "tag" in arg:
            return f"tag:{arg['tag']}"
        if "ref" in arg:
            return str(arg["ref"])
        if "entity" in arg:
            return f"#{arg['entity']}" + (f".{arg['ref']}" if arg.get("ref") else "")
    return str(arg or "?")


def _iter_calls(stmt: Any, in_seq: bool = False) -> Iterable[Tuple[str, Dict[str, Any], bool]]:
    if not isinstance(stmt, dict):
        return
    op = stmt.get("op")
    if op == "call":
        yield str(stmt.get("verb", "")), dict(stmt.get("args") or {}), in_seq
    elif op == "seq":
        for sub in stmt.get("body") or []:
            yield from _iter_calls(sub, in_seq=True)
    elif op == "repeat":
        yield from _iter_calls(stmt.get("body"), in_seq=in_seq)
    elif op == "if":
        # Conservative: only pre-check unconditional `then` branch when condition unknown
        yield from _iter_calls(stmt.get("then"), in_seq=in_seq)


def _resolve_qty(val: Any, default: int = 1) -> int:
    if isinstance(val, (int, float)):
        return max(1, int(val))
    return default


class GiveLedger:
    """Idempotency ledger preventing duplicate `give` actions for the same order."""

    def __init__(self, *, max_entries: int = 256) -> None:
        self.max_entries = max(16, int(max_entries))
        self._records: Dict[Tuple[str, str, str, int], float] = {}

    @staticmethod
    def _key(order_id: str, recipient: str, item: str, qty: int) -> Tuple[str, str, str, int]:
        return (str(order_id or "default").strip().lower(), str(recipient).strip().lower(), str(item).strip().lower(), int(qty))

    def has_given(self, order_id: str, recipient: str, item: str, qty: int) -> bool:
        return self._key(order_id, recipient, item, qty) in self._records

    def record(self, order_id: str, recipient: str, item: str, qty: int) -> None:
        k = self._key(order_id, recipient, item, qty)
        self._records[k] = time.monotonic()
        if len(self._records) > self.max_entries:
            oldest = min(self._records, key=self._records.get)  # type: ignore[arg-type]
            self._records.pop(oldest, None)

    def clear(self) -> None:
        self._records.clear()


@dataclass(frozen=True)
class GuardrailViolation:
    reason: str
    hint: str
    detail: str
    line: str

    def to_feedback(self) -> str:
        return f"<res> failed 0s {self.reason} | hint: {self.hint}"


@dataclass
class GuardrailDecision:
    allowed: bool
    violations: List[GuardrailViolation] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def feedback(self) -> str:
        if not self.violations:
            return ""
        return self.violations[0].to_feedback()

    @property
    def primary_reason(self) -> str:
        return self.violations[0].reason if self.violations else ""


class LivePilotGuardrail:
    """Fast deterministic pre-execution guardrail for live Mineflayer turns."""

    def __init__(self, *, ledger: Optional[GiveLedger] = None) -> None:
        self.ledger = ledger if ledger is not None else GiveLedger()
        # Pre-warm MC recipe/fuel tables outside hot path so p95 stays < 1 ms
        _load_mc_data()

    def check_turn(
        self,
        lines: Sequence[str],
        world_state: Dict[str, Any],
        *,
        order_id: str = "default",
        phase: str = "pre",
    ) -> GuardrailDecision:
        """Validate a model turn in `<2 ms`.

        `world_state` accepts:
          - `inv`: `{item_name: int}`
          - `tool_durability`: `{item_name: int | list[int]}` (optional; remaining uses)
          - `blueprints`: `{plan_name: {item_name: int}}` (optional; BOM counts)
          - `nearby_stations`: `iterable[str] | None` (optional; if `None`, station-presence checks skipped)
          - `blocks`: `dict[str, str]` (optional; `$bN -> block_name` map from latest `<obs>`)
          - `blocked_effects`: `iterable[str]` (optional; zone-scoped TTL loop-blocked `<verb>:<target>` keys)
          - `food`: `int | None` (optional; bot food level 0..20)
          - `hp`: `int | None` (optional; bot health level 0..20)
          - `places`: `iterable[str] | None` (optional; known `@place` names)
        """
        t0 = time.perf_counter()
        inv: Dict[str, int] = {str(k): int(v) for k, v in (world_state.get("inv") or {}).items()}
        dur_map: Dict[str, Any] = dict(world_state.get("tool_durability") or {})
        blueprints: Dict[str, Dict[str, int]] = dict(world_state.get("blueprints") or {})
        raw_stations = world_state.get("nearby_stations")
        nearby_stations: Optional[set[str]] = None if raw_stations is None else {str(x) for x in raw_stations}
        blocks_map: Dict[str, str] = {str(k): str(v) for k, v in (world_state.get("blocks") or {}).items()}
        blocked_effects: set[str] = {str(x) for x in (world_state.get("blocked_effects") or ())}
        raw_places = world_state.get("places")
        known_places: Optional[set[str]] = None if raw_places is None else {str(x) for x in raw_places}
        food_level = world_state.get("food")
        hp_level = world_state.get("hp")
        recipes_by_out, fuels_map, food_set = _load_mc_data()
        violations: List[GuardrailViolation] = []

        # Virtual inventory delta across seq[...] so craft->place / craft->give aren't falsely flagged
        sim_inv = dict(inv)
        # Track `<meta> mark <name>` emitted earlier inside the same turn
        local_places = set(known_places) if known_places is not None else None
        # Verbs whose physical preconditions are deterministically verified by this guardrail;
        # when all preconditions pass, `loop_blocked` MUST NOT permanently lock them out.
        _DET_PRECOND_VERBS = frozenset({
            "craft", "place", "eat", "smelt", "blast", "smoke", "plant", "stonecut",
            "equip", "drop", "give", "build",
        })

        for raw in lines:
            line = str(raw).strip()
            if not line:
                continue

            # 1. DSL Syntax Check (cached pure-Python parse.py)
            if line.startswith(("<act>", "<meta>", "<q>", "<say>", "<say @", "<think>", "<eot>")):
                ok, err, ast = _cached_parse_segment(line)
                if not ok:
                    violations.append(
                        GuardrailViolation(
                            reason="dsl_invalid",
                            hint=f"corrige la syntaxe ({err[:72]})",
                            detail=err,
                            line=line,
                        )
                    )
                    continue
            else:
                violations.append(
                    GuardrailViolation(
                        reason="dsl_invalid",
                        hint="commence la ligne par <think>, <say>, <q>, <meta>, <act> ou <eot>",
                        detail="unknown_prefix",
                        line=line,
                    )
                )
                continue

            if line.startswith("<meta>") and ast and ast.get("seg") == "meta":
                m_stmt = ast.get("stmt") or {}
                if m_stmt.get("verb") == "mark" and local_places is not None:
                    nv = (m_stmt.get("args") or {}).get("name")
                    pname = nv.get("name") if isinstance(nv, dict) else str(nv or "")
                    if pname:
                        local_places.add(pname)

            # 8. Ungrounded quantity claim in <say>
            if line.startswith("<say") and ast and ast.get("seg") == "say":
                say_text = str(ast.get("text", ""))
                for m in _OWNERSHIP_CLAIM_RE.finditer(say_text):
                    # Skip clauses referring to deficits, crafting plans, or future goals
                    ctx_start = max(0, m.start() - 28)
                    if _FUTURE_OR_NEG_RE.search(say_text[ctx_start:m.start()]):
                        continue
                    claimed_qty = int(m.group(1))
                    alias = m.group(2).lower()
                    canon_item = ITEM_ALIASES.get(alias, alias)
                    actual_qty = int(inv.get(canon_item, 0))
                    if claimed_qty > actual_qty:
                        violations.append(
                            GuardrailViolation(
                                reason="ungrounded_qty_claim",
                                hint=f"indique le vrai stock de {canon_item} ({actual_qty}, pas {claimed_qty})",
                                detail=f"claimed={claimed_qty} {canon_item} actual={actual_qty}",
                                line=line,
                            )
                        )
                        break

            # Action-level pre-execution checks (deterministic physical checks run BEFORE loop_blocked!)
            if phase != "post" and ast and ast.get("seg") == "act":
                act_viols_before = len(violations)
                for verb, args, in_seq in _iter_calls(ast.get("stmt")):
                    if verb == "place":
                        blk = args.get("block") or {}
                        blk_name = _item_label(blk)
                        if (
                            in_seq
                            and blk_name == "crafting_table"
                            and nearby_stations is not None
                            and "crafting_table" in nearby_stations
                        ):
                            continue
                        have = _inv_count(sim_inv, blk)
                        if have <= 0:
                            violations.append(
                                GuardrailViolation(
                                    reason="place_missing_item",
                                    hint=f"fabrique ou recupere {blk_name} avant de le poser (stock 0)",
                                    detail=f"place {blk_name} with 0 in inv",
                                    line=line,
                                )
                            )
                        elif "name" in blk:
                            sim_inv[blk["name"]] = have - 1

                    elif verb == "build":
                        plan = str((args.get("plan") or {}).get("name") or "")
                        bom = blueprints.get(plan)
                        if isinstance(bom, dict) and bom:
                            missing: List[str] = []
                            for mat, need in bom.items():
                                have = int(sim_inv.get(mat, 0))
                                if have < int(need):
                                    missing.append(f"{int(need) - have} {mat}")
                            if missing:
                                miss_s = ", ".join(missing[:4])
                                violations.append(
                                    GuardrailViolation(
                                        reason="build_missing_materials",
                                        hint=f"recupere ce qui manque : {miss_s}",
                                        detail=f"build {plan} missing {miss_s}",
                                        line=line,
                                    )
                                )

                    elif verb == "give":
                        item_arg = args.get("item") or {}
                        item_name = _item_label(item_arg)
                        qty = _resolve_qty(args.get("n"), default=1)
                        to_arg = args.get("to") or {}
                        recipient = str(to_arg.get("ref") or to_arg.get("entity") or to_arg.get("name") or "player")

                        if self.ledger.has_given(order_id, recipient, item_name, qty):
                            violations.append(
                                GuardrailViolation(
                                    reason="double_give",
                                    hint=f"deja donne {qty} {item_name} a {recipient}",
                                    detail=f"duplicate give ({order_id}, {recipient}, {item_name}, {qty})",
                                    line=line,
                                )
                            )
                            continue

                        have = _inv_count(sim_inv, item_arg)
                        if have < qty:
                            violations.append(
                                GuardrailViolation(
                                    reason="give_missing_item",
                                    hint=f"recupere {qty - have} {item_name} de plus avant de donner (stock {have}/{qty})",
                                    detail=f"give {item_name} n={qty} with {have}",
                                    line=line,
                                )
                            )
                        elif "name" in item_arg:
                            sim_inv[item_arg["name"]] = have - qty

                    elif verb == "eat":
                        if isinstance(food_level, (int, float)) and food_level >= 20 and (
                            not isinstance(hp_level, (int, float)) or hp_level >= 20
                        ):
                            violations.append(
                                GuardrailViolation(
                                    reason="eat_not_hungry",
                                    hint="faim deja pleine, passe a une autre action",
                                    detail=f"eat with food={food_level}, hp={hp_level}",
                                    line=line,
                                )
                            )
                            continue
                        food_arg = args.get("food")
                        if isinstance(food_arg, dict) and food_arg.get("name"):
                            fname = str(food_arg["name"])
                            if int(sim_inv.get(fname, 0)) <= 0 or (food_set and fname not in food_set):
                                violations.append(
                                    GuardrailViolation(
                                        reason="eat_missing_food",
                                        hint=f"pas de {fname} comestible en stock : chasse ou recolte d'abord",
                                        detail=f"eat {fname} missing or inedible",
                                        line=line,
                                    )
                                )
                            else:
                                sim_inv[fname] = int(sim_inv.get(fname, 0)) - 1
                        else:
                            has_food = any(
                                int(q) > 0 and (k in food_set if food_set else False)
                                for k, q in sim_inv.items()
                            )
                            if not has_food:
                                violations.append(
                                    GuardrailViolation(
                                        reason="eat_missing_food",
                                        hint="aucune nourriture en inventaire : chasse ou recolte d'abord",
                                        detail="eat with 0 edible items",
                                        line=line,
                                    )
                                )

                    elif verb == "plant":
                        seed_arg = args.get("seed") or args.get("item") or args.get("crop") or {}
                        if isinstance(seed_arg, dict) and (seed_arg.get("name") or seed_arg.get("tag")):
                            if _inv_count(sim_inv, seed_arg) <= 0:
                                sname = _item_label(seed_arg)
                                violations.append(
                                    GuardrailViolation(
                                        reason="plant_missing_item",
                                        hint=f"recupere {sname} avant de planter",
                                        detail=f"plant {sname} with 0 in inv",
                                        line=line,
                                    )
                                )

                    elif verb == "stonecut":
                        inp_arg = args.get("input") or args.get("item") or {}
                        if isinstance(inp_arg, dict) and inp_arg.get("name") and _inv_count(sim_inv, inp_arg) <= 0:
                            iname = _item_label(inp_arg)
                            violations.append(
                                GuardrailViolation(
                                    reason="stonecut_missing_input",
                                    hint=f"recupere {iname} avant d'utiliser un tailleur de pierre",
                                    detail=f"stonecut {iname} with 0 in inv",
                                    line=line,
                                )
                            )
                        elif nearby_stations is not None and "stonecutter" not in nearby_stations:
                            violations.append(
                                GuardrailViolation(
                                    reason="stonecut_missing_station",
                                    hint="pose un stonecutter proche avant de tailler",
                                    detail="stonecut needs stonecutter nearby",
                                    line=line,
                                )
                            )

                    elif verb in ("equip", "drop"):
                        it_arg = args.get("item") or {}
                        if isinstance(it_arg, dict) and (it_arg.get("name") or it_arg.get("tag")):
                            if _inv_count(sim_inv, it_arg) <= 0:
                                iname = _item_label(it_arg)
                                reason = "equip_missing_item" if verb == "equip" else "drop_missing_item"
                                violations.append(
                                    GuardrailViolation(
                                        reason=reason,
                                        hint=f"tu n'as pas {iname} en inventaire",
                                        detail=f"{verb} {iname} with 0 in inv",
                                        line=line,
                                    )
                                )

                    elif verb == "goto":
                        tgt = args.get("to") or args.get("target") or {}
                        if isinstance(tgt, dict) and tgt.get("place") and local_places is not None:
                            pname = str(tgt["place"])
                            if pname not in local_places:
                                violations.append(
                                    GuardrailViolation(
                                        reason="unknown_place",
                                        hint=f"lieu @{pname} inconnu, utilise des coordonnees ou marque-le d'abord",
                                        detail=f"goto @{pname} unknown",
                                        line=line,
                                    )
                                )

                    elif verb == "mine":
                        blk_arg = args.get("block") or {}
                        blk_name = _resolve_block_name(blk_arg, blocks_map)
                        if blk_name in BLOCK_MIN_PICKAXE_TIER:
                            req_rank, req_tool = BLOCK_MIN_PICKAXE_TIER[blk_name]
                            explicit_tool = (args.get("tool") or {}).get("name")
                            if explicit_tool:
                                best_name, best_rank = str(explicit_tool), _pickaxe_rank(str(explicit_tool))
                            else:
                                best_name, best_rank = _best_pickaxe_in_inv(sim_inv)
                            if best_rank < req_rank:
                                violations.append(
                                    GuardrailViolation(
                                        reason="tool_too_weak",
                                        hint=f"fabrique {req_tool} avant de miner {blk_name} (actuel: {best_name or 'main'})",
                                        detail=f"mine {blk_name} needs {req_tool}, have {best_name or 'none'}",
                                        line=line,
                                    )
                                )
                                continue
                            # 7. Durability zero risk on high-value blocks
                            if blk_name in HIGH_VALUE_BLOCKS and dur_map:
                                eligible_durs: List[int] = []
                                for t_name, t_qty in sim_inv.items():
                                    if t_qty <= 0 or _pickaxe_rank(t_name) < req_rank:
                                        continue
                                    d_val = dur_map.get(t_name)
                                    if isinstance(d_val, (list, tuple)):
                                        eligible_durs.extend(int(x) for x in d_val)
                                    elif isinstance(d_val, (int, float)):
                                        eligible_durs.append(int(d_val))
                                if eligible_durs and max(eligible_durs) <= 1:
                                    violations.append(
                                        GuardrailViolation(
                                            reason="durability_zero_risk",
                                            hint=f"fabrique une nouvelle {req_tool} avant de miner {blk_name} (durabilite<={max(eligible_durs)})",
                                            detail=f"mine {blk_name} with max_dur={max(eligible_durs)}",
                                            line=line,
                                        )
                                    )

                    elif verb == "craft":
                        out_name = (args.get("item") or {}).get("name")
                        if not out_name:
                            continue
                        out_name = str(out_name)
                        want = _resolve_qty(args.get("n"), 1)
                        # Only reuse nearby crafting_table inside multi-step seq[...];
                        # standalone `craft crafting_table` must verify real ingredients!
                        if (
                            in_seq
                            and out_name == "crafting_table"
                            and want == 1
                            and nearby_stations is not None
                            and "crafting_table" in nearby_stations
                        ):
                            continue
                        # Redundant tool craft cap
                        if any(out_name.endswith(sfx) for sfx in _TOOL_SUFFIXES):
                            if int(sim_inv.get(out_name, 0)) >= 2:
                                violations.append(
                                    GuardrailViolation(
                                        reason="redundant_tool_craft",
                                        hint=f"tu as deja {sim_inv.get(out_name, 0)} {out_name} ; utilise-le",
                                        detail=f"craft {out_name} redundant (>=2)",
                                        line=line,
                                    )
                                )
                                continue
                            if out_name.endswith("_pickaxe"):
                                target_rank = _pickaxe_rank(out_name)
                                best_name, best_rank = _best_pickaxe_in_inv(sim_inv)
                                if best_rank > target_rank:
                                    violations.append(
                                        GuardrailViolation(
                                            reason="redundant_tool_craft",
                                            hint=f"tu as deja mieux ({best_name}) ; pas besoin de {out_name}",
                                            detail=f"craft {out_name} downgraded vs {best_name}",
                                            line=line,
                                        )
                                    )
                                    continue
                        if recipes_by_out:
                            recs = recipes_by_out.get(out_name)
                            if not recs:
                                violations.append(
                                    GuardrailViolation(
                                        reason="craft_invalid",
                                        hint=f"{out_name} ne se fabrique pas",
                                        detail=f"unknown recipe for {out_name}",
                                        line=line,
                                    )
                                )
                                continue
                            satisfied_rec = None
                            satisfied_crafts = 1
                            best_miss: Optional[List[str]] = None
                            best_key: Tuple[int, int] = (10**9, 10**9)
                            for rec in recs:
                                per_craft = max(1, int(rec.get("n") or 1))
                                crafts = max(1, math.ceil(want / per_craft))
                                miss: List[str] = []
                                miss_tot = 0
                                for ing_name, ing_cnt in rec.get("in") or []:
                                    need_cnt = int(ing_cnt) * crafts
                                    have_cnt = int(sim_inv.get(str(ing_name), 0))
                                    if have_cnt < need_cnt:
                                        diff = need_cnt - have_cnt
                                        miss.append(f"{diff} {ing_name}")
                                        miss_tot += diff
                                if not miss:
                                    satisfied_rec = rec
                                    satisfied_crafts = crafts
                                    break
                                cand_key = (miss_tot, _recipe_rank(rec, sim_inv))
                                if cand_key < best_key:
                                    best_key = cand_key
                                    best_miss = miss
                            if satisfied_rec is None:
                                miss_s = ", ".join((best_miss or [])[:4])
                                violations.append(
                                    GuardrailViolation(
                                        reason="craft_missing_items",
                                        hint=f"il manque {miss_s} pour fabriquer {out_name}",
                                        detail=f"craft {out_name} n={want} missing {miss_s}",
                                        line=line,
                                    )
                                )
                                continue
                            if (
                                satisfied_rec.get("table")
                                and nearby_stations is not None
                                and "crafting_table" not in nearby_stations
                            ):
                                hint = (
                                    f"pose ta crafting_table avant de fabriquer {out_name}"
                                    if int(sim_inv.get("crafting_table", 0)) > 0
                                    else f"fabrique et pose une crafting_table avant de fabriquer {out_name}"
                                )
                                violations.append(
                                    GuardrailViolation(
                                        reason="craft_missing_table",
                                        hint=hint,
                                        detail=f"craft {out_name} needs crafting_table",
                                        line=line,
                                    )
                                )
                                continue
                            for ing_name, ing_cnt in satisfied_rec.get("in") or []:
                                k = str(ing_name)
                                sim_inv[k] = max(0, int(sim_inv.get(k, 0)) - int(ing_cnt) * satisfied_crafts)
                            per_craft = max(1, int(satisfied_rec.get("n") or 1))
                            sim_inv[out_name] = int(sim_inv.get(out_name, 0)) + per_craft * satisfied_crafts
                        else:
                            sim_inv[out_name] = int(sim_inv.get(out_name, 0)) + want

                    elif verb in ("smelt", "blast", "smoke"):
                        inp_arg = args.get("input") or {}
                        inp_name = str(inp_arg.get("name") or "")
                        if inp_name and _inv_count(sim_inv, inp_arg) <= 0:
                            violations.append(
                                GuardrailViolation(
                                    reason="smelt_missing_input",
                                    hint=f"recupere {inp_name} avant de cuire",
                                    detail=f"{verb} {inp_name} with 0 in inv",
                                    line=line,
                                )
                            )
                            continue
                        st_name = "blast_furnace" if verb == "blast" else ("smoker" if verb == "smoke" else "furnace")
                        if nearby_stations is not None and st_name not in nearby_stations:
                            hint = (
                                f"pose {st_name} avant de cuire"
                                if int(sim_inv.get(st_name, 0)) > 0
                                else f"fabrique et pose {st_name} avant de cuire"
                            )
                            violations.append(
                                GuardrailViolation(
                                    reason="smelt_missing_furnace",
                                    hint=hint,
                                    detail=f"{verb} needs {st_name}",
                                    line=line,
                                )
                            )
                            continue
                        if fuels_map:
                            has_fuel = any(
                                int(q) > 0 and k in fuels_map and k != inp_name
                                for k, q in sim_inv.items()
                            )
                            if not has_fuel:
                                violations.append(
                                    GuardrailViolation(
                                        reason="smelt_missing_fuel",
                                        hint="trouve du combustible (charbon, planches ou buches) avant de cuire",
                                        detail=f"{verb} {inp_name or '?'} has no fuel in inv",
                                        line=line,
                                    )
                                )

                # Apply zone-scoped TTL `loop_blocked` ONLY when:
                #   1) no deterministic physical violation already explained the failure, AND
                #   2) the terminal verb is NOT a deterministic-precondition verb whose prereqs passed!
                if len(violations) == act_viols_before and blocked_effects:
                    eff = _terminal_effect_label(ast.get("stmt"), blocks_map)
                    term_verb = eff.split(":", 1)[0] if eff else ""
                    if eff and eff in blocked_effects and term_verb not in _DET_PRECOND_VERBS:
                        violations.append(
                            GuardrailViolation(
                                reason="loop_blocked",
                                hint=f"change d'approche pour {eff} (echec recent dans cette zone)",
                                detail=f"blocked effect {eff}",
                                line=line,
                            )
                        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GuardrailDecision(
            allowed=len(violations) == 0,
            violations=violations,
            elapsed_ms=round(elapsed_ms, 4),
        )

    def record_executed_give(self, order_id: str, recipient: str, item: str, qty: int) -> None:
        self.ledger.record(order_id, recipient, item, qty)
