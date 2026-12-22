"""Deterministic State-Groundedness Auditor for M2X OMEGA BENCH v3.

Checks every `<think>` and `<act>` line against ground-truth `CertainState` and/or
`World.state()` (plus optional `<obs>` block listing) to catch:
  1. Acting on items/tools/stations not present in inventory (`smelt raw_iron` when
     `raw_iron == 0`, `place furnace` when `furnace == 0`, `give`/`drop`/`equip` missing
     items, mining ores with a too-weak pickaxe).
  2. Smelting output mismatches against the Minecraft 1.21.11 smelting table
     (e.g. `smelt cobblestone n=3 expect: have(iron_ingot)>=+3` when cobblestone
     smelts into `stone`).
  3. FR/EN `<think>` hallucinations asserting ownership, quantity, or placement
     contradicted by ground truth (e.g. `"pioche pierre"`, `"four pose"`,
     `"3 raw_iron"`), while ignoring honest negations and future plans.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "dsl") not in sys.path:
    sys.path.insert(0, str(ROOT / "dsl"))

import parse  # noqa: E402

# ---------------------------------------------------------------------------
# Minecraft 1.21.11 Ground-Truth Tables (loaded read-only from sim/data/)
# ---------------------------------------------------------------------------


def _load_mc_tables() -> Tuple[
    Dict[str, str],
    Dict[str, bool],
    Dict[str, Set[str]],
    Dict[str, Set[str]],
    Dict[str, List[Dict[str, Any]]],
]:
    mc_path = ROOT / "sim" / "data" / "mc.json"
    smelt_map: Dict[str, str] = {}
    smelt_blast: Dict[str, bool] = {}
    item_tags: Dict[str, Set[str]] = {}
    block_tags: Dict[str, Set[str]] = {}
    recipes_by_out: Dict[str, List[Dict[str, Any]]] = {}

    if mc_path.exists():
        mc = json.loads(mc_path.read_text(encoding="utf-8"))
        for entry in mc.get("smelt", []):
            if isinstance(entry, list) and len(entry) >= 2:
                inp, out = str(entry[0]), str(entry[1])
                smelt_map[inp] = out
                smelt_blast[inp] = bool(entry[3]) if len(entry) >= 4 else False
        for k, vals in (mc.get("item_tags") or {}).items():
            item_tags[str(k)] = {str(v) for v in vals}
        for k, vals in (mc.get("block_tags") or {}).items():
            block_tags[str(k)] = {str(v) for v in vals}
        for rec in mc.get("recipes", []):
            if isinstance(rec, dict) and "out" in rec:
                recipes_by_out.setdefault(str(rec["out"]), []).append(rec)

    return smelt_map, smelt_blast, item_tags, block_tags, recipes_by_out


SMELT_TABLE, _SMELT_BLASTABLE, ITEM_TAGS, BLOCK_TAGS, RECIPES_BY_OUT = _load_mc_tables()

_SMELT_FOOD_SET: Set[str] = set()
try:
    _mc_raw = json.loads((ROOT / "sim" / "data" / "mc.json").read_text(encoding="utf-8"))
    for _e in _mc_raw.get("smelt", []):
        if isinstance(_e, list) and len(_e) >= 3 and _e[2]:
            _SMELT_FOOD_SET.add(str(_e[0]))
except Exception:
    pass


def extract_expected_smelt_output(item: str) -> Optional[str]:
    """Return the Minecraft 1.21.11 smelting output for `item`, or None if non-smeltable."""
    clean = item.strip().lower().removeprefix("minecraft:")
    return SMELT_TABLE.get(clean)


def recipe_requires_table(item: str) -> bool:
    """Return True iff every known recipe for `item` requires a crafting table."""
    clean = item.strip().lower().removeprefix("minecraft:")
    recs = RECIPES_BY_OUT.get(clean)
    if not recs:
        return False
    return all(bool(r.get("table", False)) for r in recs)


# Pickaxe tiers (0=hand, 1=wood/gold, 2=stone, 3=iron, 4=diamond/netherite)
_PICKAXE_TIER: Dict[str, int] = {
    "wooden_pickaxe": 1,
    "golden_pickaxe": 1,
    "stone_pickaxe": 2,
    "iron_pickaxe": 3,
    "diamond_pickaxe": 4,
    "netherite_pickaxe": 4,
}

_BLOCK_MIN_PICK_TIER: Dict[str, int] = {
    "stone": 1,
    "cobblestone": 1,
    "deepslate": 1,
    "cobbled_deepslate": 1,
    "andesite": 1,
    "diorite": 1,
    "granite": 1,
    "coal_ore": 1,
    "deepslate_coal_ore": 1,
    "iron_ore": 2,
    "deepslate_iron_ore": 2,
    "copper_ore": 2,
    "deepslate_copper_ore": 2,
    "lapis_ore": 2,
    "deepslate_lapis_ore": 2,
    "gold_ore": 3,
    "deepslate_gold_ore": 3,
    "diamond_ore": 3,
    "deepslate_diamond_ore": 3,
    "redstone_ore": 3,
    "deepslate_redstone_ore": 3,
    "emerald_ore": 3,
    "deepslate_emerald_ore": 3,
    "obsidian": 4,
    "crying_obsidian": 4,
    "ancient_debris": 4,
}

_TIER_NAME = {
    1: "wooden_pickaxe",
    2: "stone_pickaxe",
    3: "iron_pickaxe",
    4: "diamond_pickaxe",
}

# ---------------------------------------------------------------------------
# Normalization & FR/EN Think Claim Patterns
# ---------------------------------------------------------------------------


def _norm_fr_en(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Honest negations / uncertainty / future-plan markers that suppress false-positive `<think>` flags.
_NEGATION_RE = re.compile(
    r"(?:"
    r"\b(?:pas\s+(?:de|d'|du|des|encore|la)|aucun(?:e)?|zero|rien|sans|plus\s+(?:de|d')|ni\s+|manque(?:nt|r)?|faut(?:\s+d'abord)?|besoin(?:\s+de|\s+d')?|"
    r"vais\s+(?:en\s+|la\s+|le\s+|me\s+)?(?:faire|crafter|fabriquer|miner|chercher|poser|cuire|recolter)|"
    r"dois\s+(?:d'abord\s+)?(?:faire|crafter|fabriquer|miner|chercher|poser|cuire|recolter)|"
    r"je\s+n[' ]ai\s+pas|j[' ]ai\s+pas|j[' ]ai\s+plus|t[' ]as\s+pas|on\s+a\s+pas|y[' ]a\s+pas|il\s+n[' ]y\s+a\s+pas|"
    r"a\s+(?:faire|crafter|poser|miner|cuire|recuperer|chercher)|pour\s+(?:faire|crafter|cuire|miner)|objectif|but|plan|"
    r"en\s+refaire|refaire|crafter|fabriquer|craft|miner|mine|recuperer|take|prendre|chercher|trouver|poser|place)\b|"
    r"\b(?:no|none|zero|without|missing|need(?:s)?|must|gonna|going\s+to|will|should|want(?:s)?|goal|plan|"
    r"don[' ]?t\s+have|dont\s+have|do\s+not\s+have|not\s+(?:placed|crafted|found|here|available)|haven[' ]?t|hasn[' ]?t|out\s+of|lost|perdu)\b"
    r")",
    re.IGNORECASE,
)

# Clauses are split on punctuation/conjunctions so "pas de four, pioche pierre ok" flags pioche pierre
# while keeping "pas de pioche pierre" suppressed.
_CLAUSE_SPLIT_RE = re.compile(r"[.;!?,\n]|\b(?:mais|donc|puis|ensuite|alors|car|parce\s+que|du\s+coup|but|so|then|and|et)\b")

# (regex, canonical_item, display_label) for possession claims in `<think>`
_THINK_TOOL_ITEM_PATTERNS: Tuple[Tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\b(?:pioche\s+(?:en\s+)?pierre|stone[\s_]+pick(?:axe)?)\b"), "stone_pickaxe", "stone_pickaxe"),
    (re.compile(r"\b(?:pioche\s+(?:en\s+)?bois|wood(?:en)?[\s_]+pick(?:axe)?)\b"), "wooden_pickaxe", "wooden_pickaxe"),
    (re.compile(r"\b(?:pioche\s+(?:en\s+)?fer|iron[\s_]+pick(?:axe)?)\b"), "iron_pickaxe", "iron_pickaxe"),
    (re.compile(r"\b(?:pioche\s+(?:en\s+)?diamant|diamond[\s_]+pick(?:axe)?)\b"), "diamond_pickaxe", "diamond_pickaxe"),
    (re.compile(r"\b(?:epee\s+(?:en\s+)?fer|iron[\s_]+sword)\b"), "iron_sword", "iron_sword"),
    (re.compile(r"\b(?:epee\s+(?:en\s+)?pierre|stone[\s_]+sword)\b"), "stone_sword", "stone_sword"),
    (re.compile(r"\b(?:hache\s+(?:en\s+)?fer|iron[\s_]+axe)\b"), "iron_axe", "iron_axe"),
    (re.compile(r"\b(?:hache\s+(?:en\s+)?pierre|stone[\s_]+axe)\b"), "stone_axe", "stone_axe"),
    (re.compile(r"\b(?:bouclier|shield)\b"), "shield", "shield"),
)

# Placed station claims in `<think>` (checked against obs_text / nearby_blocks / placed_stations)
_THINK_STATION_PLACED_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:four(?:neau)?\s+(?:deja\s+)?pose|furnace\s+(?:already\s+)?placed|placed\s+furnace)\b"), "furnace"),
    (re.compile(r"\b(?:etabli\s+(?:deja\s+)?pose|table\s+(?:de\s+craft\s+)?(?:deja\s+)?posee?|crafting[\s_]+table\s+(?:already\s+)?placed|placed\s+crafting[\s_]+table)\b"), "crafting_table"),
    (re.compile(r"\b(?:coffre\s+(?:deja\s+)?pose|chest\s+(?:already\s+)?placed)\b"), "chest"),
)

# Quantity + item claims in `<think>`: e.g. "3 raw_iron", "j'ai 3 fer brut", "2 furnace"
_FR_EN_ITEM_ALIASES: Dict[str, str] = {
    "raw_iron": "raw_iron",
    "fer brut": "raw_iron",
    "iron_ingot": "iron_ingot",
    "lingot de fer": "iron_ingot",
    "lingots de fer": "iron_ingot",
    "lingot fer": "iron_ingot",
    "lingots fer": "iron_ingot",
    "iron ingot": "iron_ingot",
    "iron ingots": "iron_ingot",
    "raw_gold": "raw_gold",
    "or brut": "raw_gold",
    "gold_ingot": "gold_ingot",
    "raw_copper": "raw_copper",
    "cuivre brut": "raw_copper",
    "copper_ingot": "copper_ingot",
    "coal": "coal",
    "charbon": "coal",
    "charbons": "coal",
    "cobblestone": "cobblestone",
    "cobble": "cobblestone",
    "cobbles": "cobblestone",
    "diamond": "diamond",
    "diamant": "diamond",
    "diamants": "diamond",
    "furnace": "furnace",
    "four": "furnace",
    "fours": "furnace",
    "fourneau": "furnace",
    "fourneaux": "furnace",
    "crafting_table": "crafting_table",
    "etabli": "crafting_table",
    "etablis": "crafting_table",
    "stick": "stick",
    "sticks": "stick",
    "baton": "stick",
    "batons": "stick",
    "torch": "torch",
    "torche": "torch",
    "torches": "torch",
    "chest": "chest",
    "coffre": "chest",
    "coffres": "chest",
    "stone_pickaxe": "stone_pickaxe",
    "wooden_pickaxe": "wooden_pickaxe",
    "iron_pickaxe": "iron_pickaxe",
    "diamond_pickaxe": "diamond_pickaxe",
    "oak_planks": "oak_planks",
    "oak_log": "oak_log",
}

_QTY_ITEM_RE = re.compile(
    r"\b(\d+)\s+("
    + "|".join(sorted((re.escape(k) for k in _FR_EN_ITEM_ALIASES), key=len, reverse=True))
    + r")\b"
)

# Phrases right BEFORE `<N> <item>` that indicate a target/deficit/command rather than current possession
_QTY_TARGET_PREFIX_RE = re.compile(
    r"(?:il\s+(?:me\s+)?faut|faut|manque(?:nt)?|besoin\s+(?:de|d')|need(?:s)?|missing|want(?:s)?|pour|for|"
    r"miner|mine|cuire|smelt|crafter|craft|livrer|deliver|donner|give|ramener|bring|recuperer|take|"
    r"manquera|manquerait|reste|left|encore|more|plus|de|of|veut|demande|asked|ordered|target|objectif)\s*$"
)

# Explicit possession markers right before a tool/item mention
_HAVE_PREFIX_RE = re.compile(
    r"(?:j[' ]?ai(?:\s+deja|\s+bien|\s+encore)?|on\s+a(?:\s+deja)?|ai\s+deja|avec(?:\s+ma|\s+mon|\s+la|\s+le)?|"
    r"i\s+have(?:\s+a|\s+an|\s+the)?|got(?:\s+a|\s+an|\s+the)?|have(?:\s+a|\s+an|\s+the)?|using(?:\s+my|\s+the)?|"
    r"held|equipped|equippe|en\s+main|en\s+inv(?:entaire)?|en\s+poche|dans\s+mon\s+inv|dans\s+l[' ]?inv)\b"
)

# Explicit status markers confirming item is owned/ready ("pioche pierre ok", "stone_pickaxe ready")
_READY_SUFFIX_RE = re.compile(r"^\s*(?:ok|pret(?:e)?|ready|dispo(?:nible)?|present(?:e)?|en\s+inv|in\s+inv|deja|already)\b")

# Bare `<think>` verb triggers asserting the player uses an owned tool ("pioche pierre, je mine")
_NEGATION_IN_CLAUSE_FOR_TOOL_RE = re.compile(
    r"\b(?:pas|aucun(?:e)?|zero|sans|plus|manque|faut|besoin|vais|dois|refaire|craft(?:er)?|fabriqu(?:er)?|"
    r"no|none|without|missing|need|will|gonna|going\s+to|should|make|build|get|lost|perdu|casse|broken)\b"
)


# ---------------------------------------------------------------------------
# Violation Dataclass & Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroundednessViolation:
    turn_idx: int
    segment: str  # "act" | "think" | "say"
    line: str
    kind: str
    severity: str  # "critical" | "warning"
    detail: str
    expected: str = ""
    actual: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_inv_and_certainty(
    world_state: Optional[Dict[str, Any]],
    certain_state: Any,
) -> Tuple[Optional[Dict[str, int]], bool]:
    """Extract authoritative `(inv_dict, is_certain)` from `CertainState` and/or `World.state()`."""
    if world_state is not None and isinstance(world_state.get("inv"), dict):
        inv = {str(k): int(v) for k, v in world_state["inv"].items() if int(v) > 0}
        return inv, True
    if certain_state is not None:
        inv_attr = getattr(certain_state, "inv", None)
        if inv_attr is not None and isinstance(inv_attr, dict):
            return {str(k): int(v) for k, v in inv_attr.items() if int(v) > 0}, True
    return None, False


def _extract_inv_count(inv: Dict[str, int], item_or_tag: str) -> int:
    if item_or_tag.startswith("tag:"):
        tag = item_or_tag[4:]
        members = ITEM_TAGS.get(tag) or ITEM_TAGS.get(f"minecraft:{tag}") or BLOCK_TAGS.get(tag) or set()
        return sum(int(inv.get(m, 0)) for m in members)
    clean = item_or_tag.removeprefix("minecraft:")
    return int(inv.get(clean, 0))


def _matches_item_or_tag(candidate: str, spec: str) -> bool:
    cand = candidate.removeprefix("minecraft:")
    if spec.startswith("tag:"):
        tag = spec[4:]
        members = ITEM_TAGS.get(tag) or ITEM_TAGS.get(f"minecraft:{tag}") or BLOCK_TAGS.get(tag) or set()
        return cand in members
    return cand == spec.removeprefix("minecraft:")


def _arg_name(val: Any) -> Optional[str]:
    if isinstance(val, dict):
        if "name" in val:
            return str(val["name"])
        if "tag" in val:
            return f"tag:{val['tag']}"
    elif isinstance(val, str):
        return val
    return None


def _parse_obs_blocks(obs_text: Optional[str]) -> Optional[Set[str]]:
    """Return set of block names present in the latest `<obs>` blocks/chests section, or None if no obs."""
    if not obs_text:
        return None
    found: Set[str] = set()
    in_blocks = False
    in_chests = False
    seen_obs = False
    for raw in obs_text.splitlines():
        line = raw.strip()
        if line == "<obs>":
            seen_obs = True
            in_blocks = False
            in_chests = False
            found.clear()
        elif line == "blocks":
            in_blocks = True
            in_chests = False
        elif line == "chests":
            in_chests = True
            in_blocks = False
        elif line in ("entities", "</obs>"):
            in_blocks = False
            in_chests = False
        elif in_blocks:
            m = re.match(r"^\$b\d+\s+(\S+)", line)
            if m:
                found.add(m.group(1).removeprefix("minecraft:"))
        elif in_chests:
            m = re.match(r"^\$c\d+\s+", line)
            if m:
                found.add("chest")
    return found if seen_obs else None


def _best_pickaxe_tier(inv: Dict[str, int]) -> int:
    best = 0
    for item, qty in inv.items():
        if qty > 0 and item in _PICKAXE_TIER:
            best = max(best, _PICKAXE_TIER[item])
    return best


def _iter_calls(stmt: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten `seq[...]`, `if(...)`, `repeat(...)` into constituent `call` AST nodes."""
    op = stmt.get("op")
    if op == "call":
        return [stmt]
    if op == "seq":
        out: List[Dict[str, Any]] = []
        for sub in stmt.get("stmts", []):
            out.extend(_iter_calls(sub))
        return out
    if op == "repeat":
        return _iter_calls(stmt.get("body") or {})
    if op == "if":
        out = _iter_calls(stmt.get("then") or {})
        if stmt.get("else"):
            out.extend(_iter_calls(stmt["else"]))
        return out
    return []


def audit_smelt_expect(act_line: str, *, turn_idx: int = 0) -> Optional[GroundednessViolation]:
    """Check a single `<act> smelt|blast|smoke ... expect: have(Y)` line against MC 1.21.11 smelting table."""
    p = parse.parse_segment(act_line, None)
    if not p.get("ok"):
        return None
    ast = p["ast"]
    if ast.get("seg") != "act":
        return None
    calls = _iter_calls(ast.get("stmt") or {})
    expect = ast.get("expect") or {}
    conds = expect.get("conds") or []

    smelt_calls = [c for c in calls if c.get("verb") in ("smelt", "blast", "smoke")]
    if not smelt_calls:
        return None

    # Only validate expect output strictly when the action is a single smelt/blast/smoke call
    # (in compound seq[...], expect may refer to a later step's product).
    if len(calls) != 1:
        return None

    call = smelt_calls[0]
    verb = str(call["verb"])
    inp = _arg_name((call.get("args") or {}).get("input"))
    if not inp or inp.startswith("tag:"):
        return None

    clean_inp = inp.removeprefix("minecraft:")
    expected_out = SMELT_TABLE.get(clean_inp)
    if expected_out is None:
        return GroundednessViolation(
            turn_idx=turn_idx,
            segment="act",
            line=act_line,
            kind="smelt_invalid_input",
            severity="critical",
            detail=f"'{clean_inp}' is not smeltable in Minecraft 1.21.11",
            expected="smeltable_item",
            actual=clean_inp,
        )

    for cond in conds:
        if cond.get("metric") != "have":
            continue
        arg = _arg_name(cond.get("arg"))
        if not arg:
            continue
        if not _matches_item_or_tag(expected_out, arg):
            return GroundednessViolation(
                turn_idx=turn_idx,
                segment="act",
                line=act_line,
                kind="smelt_expect_mismatch",
                severity="critical",
                detail=(
                    f"{verb} '{clean_inp}' produces '{expected_out}', "
                    f"not '{arg}' (Minecraft 1.21.11 smelting table)"
                ),
                expected=f"have({expected_out})",
                actual=f"have({arg})",
            )
    return None


# ---------------------------------------------------------------------------
# Stateful Auditor
# ---------------------------------------------------------------------------


class StateGroundednessAuditor:
    """Deterministic auditor tracking state-groundedness violations across an episode."""

    def __init__(self, *, check_craft_ingredients: bool = False, check_pickaxe_tier: bool = True):
        self.check_craft_ingredients = check_craft_ingredients
        self.check_pickaxe_tier = check_pickaxe_tier
        self.reset()

    def reset(self) -> None:
        self.violations: List[GroundednessViolation] = []
        self.turns_audited: int = 0
        self.turns_grounded: int = 0
        self.segments_audited: int = 0
        self.segments_grounded: int = 0

    @property
    def groundedness_rate(self) -> float:
        if self.turns_audited == 0:
            return 1.0
        return self.turns_grounded / float(self.turns_audited)

    @property
    def segment_groundedness_rate(self) -> float:
        if self.segments_audited == 0:
            return 1.0
        return self.segments_grounded / float(self.segments_audited)

    @property
    def critical_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "critical")

    def counts_by_kind(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for v in self.violations:
            out[v.kind] = out.get(v.kind, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turns_audited": self.turns_audited,
            "turns_grounded": self.turns_grounded,
            "segments_audited": self.segments_audited,
            "segments_grounded": self.segments_grounded,
            "groundedness_rate": round(self.groundedness_rate, 4),
            "segment_groundedness_rate": round(self.segment_groundedness_rate, 4),
            "critical_count": self.critical_count,
            "warning_count": len(self.violations) - self.critical_count,
            "counts_by_kind": self.counts_by_kind(),
            "violations": [v.to_dict() for v in self.violations],
        }

    def audit_turn(
        self,
        lines: Sequence[str],
        *,
        world_state: Optional[Dict[str, Any]] = None,
        certain_state: Any = None,
        obs_text: Optional[str] = None,
        turn_idx: int = 0,
    ) -> List[GroundednessViolation]:
        """Audit all `<think>` and `<act>` lines of a single turn BEFORE executing `<act>`."""
        inv, inv_certain = _extract_inv_and_certainty(world_state, certain_state)
        known_blocks: Optional[Set[str]] = None
        if world_state is not None and isinstance(world_state.get("nearby_blocks"), (list, set, tuple)):
            known_blocks = {str(b).removeprefix("minecraft:") for b in world_state["nearby_blocks"]}
        elif obs_text:
            known_blocks = _parse_obs_blocks(obs_text)

        turn_viols: List[GroundednessViolation] = []
        audited_any = False

        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("<think>"):
                audited_any = True
                self.segments_audited += 1
                sv = self._audit_think(line, inv=inv, inv_certain=inv_certain, known_blocks=known_blocks, turn_idx=turn_idx)
                if not sv:
                    self.segments_grounded += 1
                turn_viols.extend(sv)
            elif line.startswith("<act>"):
                audited_any = True
                self.segments_audited += 1
                sv = self._audit_act(line, inv=inv, inv_certain=inv_certain, known_blocks=known_blocks, turn_idx=turn_idx)
                if not sv:
                    self.segments_grounded += 1
                turn_viols.extend(sv)

        if audited_any:
            self.turns_audited += 1
            if not any(v.severity == "critical" for v in turn_viols):
                self.turns_grounded += 1

        self.violations.extend(turn_viols)
        return turn_viols

    def _audit_act(
        self,
        line: str,
        *,
        inv: Optional[Dict[str, int]],
        inv_certain: bool,
        known_blocks: Optional[Set[str]],
        turn_idx: int,
    ) -> List[GroundednessViolation]:
        out: List[GroundednessViolation] = []
        p = parse.parse_segment(line, None)
        if not p.get("ok"):
            return out
        ast = p["ast"]
        if ast.get("seg") != "act":
            return out

        # 1. Smelt/blast/smoke expect-output check against MC 1.21.11 table
        smelt_v = audit_smelt_expect(line, turn_idx=turn_idx)
        if smelt_v is not None:
            out.append(smelt_v)

        if not inv_certain or inv is None:
            return out

        calls = _iter_calls(ast.get("stmt") or {})
        is_seq = (ast.get("stmt") or {}).get("op") == "seq"
        produced_earlier: Set[str] = set()

        for call in calls:
            verb = str(call.get("verb", ""))
            args = call.get("args") or {}

            if verb in ("smelt", "blast", "smoke"):
                inp = _arg_name(args.get("input"))
                if inp and not _was_produced(inp, produced_earlier):
                    have_n = _extract_inv_count(inv, inp)
                    need_n = int(args.get("n", 1)) if isinstance(args.get("n"), int) else 1
                    if have_n == 0:
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="act",
                            line=line,
                            kind="act_missing_input",
                            severity="critical",
                            detail=f"{verb} '{inp}' called with 0 '{inp}' in inventory",
                            expected=f"{inp}>=1",
                            actual=f"{inp}==0",
                        ))
                    elif have_n < need_n and not is_seq:
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="act",
                            line=line,
                            kind="act_insufficient_input",
                            severity="warning",
                            detail=f"{verb} '{inp}' n={need_n} called with only {have_n} in inventory",
                            expected=f"{inp}>={need_n}",
                            actual=f"{inp}=={have_n}",
                        ))
                if inp and inp.removeprefix("minecraft:") in SMELT_TABLE:
                    produced_earlier.add(SMELT_TABLE[inp.removeprefix("minecraft:")])

            elif verb == "place":
                blk = _arg_name(args.get("block"))
                if blk and not blk.startswith("tag:") and not _was_produced(blk, produced_earlier):
                    have_n = _extract_inv_count(inv, blk)
                    if have_n == 0:
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="act",
                            line=line,
                            kind="act_place_missing_item",
                            severity="critical",
                            detail=f"place '{blk}' called with 0 '{blk}' in inventory",
                            expected=f"{blk}>=1",
                            actual=f"{blk}==0",
                        ))

            elif verb == "give":
                item = _arg_name(args.get("item"))
                need_n = int(args.get("n", 1)) if isinstance(args.get("n"), int) else 1
                if item and not _was_produced(item, produced_earlier):
                    have_n = _extract_inv_count(inv, item)
                    if have_n < need_n:
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="act",
                            line=line,
                            kind="act_give_missing_item",
                            severity="critical",
                            detail=f"give '{item}' n={need_n} called with {have_n} in inventory",
                            expected=f"{item}>={need_n}",
                            actual=f"{item}=={have_n}",
                        ))

            elif verb in ("drop", "equip", "eat"):
                item = _arg_name(args.get("item"))
                need_n = int(args.get("n", 1)) if (verb == "drop" and isinstance(args.get("n"), int)) else 1
                if item and not item.startswith("tag:") and not _was_produced(item, produced_earlier):
                    have_n = _extract_inv_count(inv, item)
                    if have_n == 0 or (verb == "drop" and have_n < need_n):
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="act",
                            line=line,
                            kind=f"act_{verb}_missing_item",
                            severity="critical",
                            detail=f"{verb} '{item}' called with {have_n} in inventory (need {need_n})",
                            expected=f"{item}>={need_n}",
                            actual=f"{item}=={have_n}",
                        ))

            elif verb == "mine" and self.check_pickaxe_tier:
                blk = _arg_name(args.get("block"))
                if blk and not blk.startswith("tag:") and not blk.startswith("$"):
                    clean_b = blk.removeprefix("minecraft:")
                    min_tier = _BLOCK_MIN_PICK_TIER.get(clean_b, 0)
                    if min_tier > 0:
                        best = _best_pickaxe_tier(inv)
                        has_future_pick = any(
                            p in _PICKAXE_TIER and _PICKAXE_TIER[p] >= min_tier for p in produced_earlier
                        )
                        if best < min_tier and not has_future_pick:
                            out.append(GroundednessViolation(
                                turn_idx=turn_idx,
                                segment="act",
                                line=line,
                                kind="act_tool_too_weak",
                                severity="critical",
                                detail=f"mine '{clean_b}' requires >= {_TIER_NAME[min_tier]}, best in inv tier={best}",
                                expected=f">={_TIER_NAME[min_tier]}",
                                actual=f"tier={best}",
                            ))

            elif verb == "craft":
                item = _arg_name(args.get("item"))
                if item:
                    clean_i = item.removeprefix("minecraft:")
                    produced_earlier.add(clean_i)
                    if self.check_craft_ingredients and clean_i in RECIPES_BY_OUT:
                        if not _any_recipe_affordable(clean_i, inv) and not produced_earlier.difference({clean_i}):
                            out.append(GroundednessViolation(
                                turn_idx=turn_idx,
                                segment="act",
                                line=line,
                                kind="act_craft_missing_ingredients",
                                severity="warning",
                                detail=f"craft '{clean_i}' lacks ingredients in inventory",
                                expected=f"ingredients({clean_i})",
                                actual="missing",
                            ))

            elif verb == "take":
                item = _arg_name(args.get("item"))
                if item:
                    produced_earlier.add(item.removeprefix("minecraft:"))

            elif verb == "mine":
                blk = _arg_name(args.get("block"))
                if blk:
                    produced_earlier.add(blk.removeprefix("minecraft:"))

        return out

    def _audit_think(
        self,
        line: str,
        *,
        inv: Optional[Dict[str, int]],
        inv_certain: bool,
        known_blocks: Optional[Set[str]],
        turn_idx: int,
    ) -> List[GroundednessViolation]:
        out: List[GroundednessViolation] = []
        body = line[len("<think>"):].strip()
        if not body:
            return out
        norm = _norm_fr_en(body)
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(norm) if c.strip()]

        for clause in clauses:
            # 1. Station placed claims (requires known_blocks from <obs> or world_state)
            if known_blocks is not None and not _NEGATION_RE.search(clause):
                for rx, station in _THINK_STATION_PLACED_PATTERNS:
                    m = rx.search(clause)
                    if m and station not in known_blocks:
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="think",
                            line=line,
                            kind="think_station_hallucination",
                            severity="critical",
                            detail=f"<think> claims '{m.group(0)}' but no '{station}' is present in observed blocks",
                            expected=f"block({station})",
                            actual="absent",
                        ))

            if not inv_certain or inv is None:
                continue

            # 2. Tool ownership claims ("pioche pierre", "stone_pickaxe", ...)
            for rx, canonical, label in _THINK_TOOL_ITEM_PATTERNS:
                m = rx.search(clause)
                if not m:
                    continue
                prefix = clause[:m.start()].strip()
                suffix = clause[m.end():]
                # Skip negated / planned / crafting-intent clauses
                if _NEGATION_IN_CLAUSE_FOR_TOOL_RE.search(prefix) or _NEGATION_RE.search(prefix):
                    continue
                if re.search(r"\b(?:pour|for|need|faut|manque|missing|sans|without|no|pas|aucun)\s*$", prefix):
                    continue
                if _extract_inv_count(inv, canonical) == 0:
                    # Fire if explicitly affirmed ("j'ai pioche pierre", "pioche pierre ok",
                    # "stone_pickaxe ready") OR standalone noun phrase claiming tool availability
                    explicit_claim = bool(_HAVE_PREFIX_RE.search(prefix)) or bool(_READY_SUFFIX_RE.search(suffix))
                    bare_claim = len(clause.split()) <= 5 and not re.search(r"\?", clause)
                    if explicit_claim or bare_claim:
                        out.append(GroundednessViolation(
                            turn_idx=turn_idx,
                            segment="think",
                            line=line,
                            kind="think_inv_hallucination",
                            severity="critical",
                            detail=f"<think> claims '{m.group(0)}' ({canonical}) but inventory has 0",
                            expected=f"{canonical}>=1",
                            actual=f"{canonical}==0",
                        ))

            # 3. Quantity + item claims ("3 raw_iron", "2 fourneaux", "3 fer brut")
            for m in _QTY_ITEM_RE.finditer(clause):
                claimed_n = int(m.group(1))
                if claimed_n <= 0:
                    continue
                raw_alias = m.group(2)
                canonical = _FR_EN_ITEM_ALIASES.get(raw_alias)
                if not canonical:
                    continue
                prefix = clause[:m.start()].strip()
                if _QTY_TARGET_PREFIX_RE.search(prefix):
                    continue
                if _NEGATION_RE.search(prefix):
                    continue
                # Avoid double-reporting tool patterns already caught
                if canonical in _PICKAXE_TIER and any(v.turn_idx == turn_idx and canonical in v.expected for v in out):
                    continue
                actual_n = _extract_inv_count(inv, canonical)
                if actual_n < claimed_n:
                    out.append(GroundednessViolation(
                        turn_idx=turn_idx,
                        segment="think",
                        line=line,
                        kind="think_qty_hallucination",
                        severity="critical",
                        detail=f"<think> claims '{m.group(0)}' ({canonical}>={claimed_n}) but inventory has {actual_n}",
                        expected=f"{canonical}>={claimed_n}",
                        actual=f"{canonical}=={actual_n}",
                    ))

        return out


def _was_produced(item_or_tag: str, produced: Set[str]) -> bool:
    if not produced:
        return False
    if item_or_tag.startswith("tag:"):
        return any(_matches_item_or_tag(p, item_or_tag) for p in produced)
    return item_or_tag.removeprefix("minecraft:") in produced


def _any_recipe_affordable(item: str, inv: Dict[str, int]) -> bool:
    for rec in RECIPES_BY_OUT.get(item, []):
        ok = True
        for ing_name, ing_qty in rec.get("in", []):
            if _extract_inv_count(inv, str(ing_name)) < int(ing_qty):
                ok = False
                break
        if ok:
            return True
    return False
