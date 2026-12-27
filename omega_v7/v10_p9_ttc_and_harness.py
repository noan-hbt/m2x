#!/usr/bin/env python3
"""M2X OMEGA v10 Pillar 9 — Neuro-Symbolic TTC & Micro-Nav Harness.

Deployable inference-time & harness co-design breakthroughs:
  1. Exact GBNF Grammar Generator (`build_m2x_dsl_gbnf`):
       - Generates `llama-server --grammar` / `--grammar-file` compliant GBNF covering
         ALL 93 DSL symbols (79 verbs including optional deprecated `chop` + 14 blueprint
         primitives) and full `dsl/names.json` vocabularies (1505 items, 1166 blocks, etc.).
       - Fixes 9 concrete mismatches/bugs in legacy `dsl/gbnf.py` vs `dsl/parse.js`:
         (1) `chop` toggle (`include_deprecated=True` -> 93/93 symbols),
         (2) `repeat(1..1000)` (was `1..999`),
         (3) non-whitespace `line` (rejects whitespace-only `<say>`/`<think>`),
         (4) strips `\\r` from `line` and `t-text`,
         (5) `num-c` supports `~N` as well as `~-N`, `+N`, `-N`, `N`,
         (6) `name` excludes reserved `stopHere()` keywords `else` and `until`,
         (7) `req_kw` enforcement in `args_expr`,
         (8) shared `n-target` / `n-prefer` subrules (~40-50% smaller grammar),
         (9) optional `turn_format="xml"` wrapper alongside canonical `parse.js` `"line"` format.
       - Built-in `validate_gbnf_syntax()` and Node `dsl/parse.js` cross-validator.

  2. Sub-5ms Deterministic `PreExecVerifier` & `select_best_of_k_candidate`:
       - Reuses `omega_v7.v9_2_forensics_and_guardrail.V92Guardrail` & `LivePilotGuardrail`
         without modifying shared core files.
       - Scores K sampled candidates across 5 pillars:
         (a) DSL parse validity + blueprint palette/layer/bounds + `<obs>` ref & player allowlist,
         (b) `<obs>` inventory/entity/block groundedness & FR/EN `<say>`/`<think>` anti-hallucination
             (false-positive controls for negations/deficits/plans/questions/past/hypotheticals FIRST),
         (c) anti-repeat loop memory (`sterile_repeat_3x`, `A->B->A->B` pos oscillation, wait-spin, family churn),
         (d) conservation & safety (double-give within seq[], smelt fuel/input, 3x3 craft table,
             pillar ceiling/blocks, bridge blocks, dig straight down / liquid overhead, blueprint BOM),
         (e) optional fast Rust `m2x.World.clone()` + `restore()` dry-run lookahead under wall-clock cap.

  3. Ultra-Fast `MicroNavController` & Rust-Verified `micro_nav_sft.jsonl` Generator:
       - Deterministic 11-state FSM solving water shore escape, drowning air emergency,
         deep pit pillar/staircase, fence/wall detour, cliff/ravine bridge, oscillation breaker,
         lava/fire/cactus hazard escape, low-ceiling cave escape, and composite chains.
       - Generates `>= 500` (default 560) real Rust `sim/m2x.World` executed & verified SFT records
         using ONLY `SAFE_TRAIN_PLAYERS` and assigned seed band `1590000..1599999`.

CLI:
    sim/.venv/Scripts/python.exe omega_v7/v10_p9_ttc_and_harness.py --build-all
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "dsl"), str(ROOT / "sim")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fmt as dsl_fmt  # noqa: E402
import gbnf as legacy_gbnf  # noqa: E402
import gbnf_check  # noqa: E402
import parse as dsl_parse  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
)
from omega_v7.live_pilot_guardrail import (  # noqa: E402
    BLOCK_MIN_PICKAXE_TIER,
    HIGH_VALUE_BLOCKS,
    ITEM_ALIASES,
    GiveLedger,
    _cached_parse_segment,
    _inv_count,
    _item_label,
    _iter_calls,
    _resolve_qty,
)
from omega_v7.v9_2_forensics_and_guardrail import V92Guardrail  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (assigned Pillar 9 paths & disjoint seed band)
# ---------------------------------------------------------------------------

P9_OUT_DIR = ROOT / "data" / "omega_v10" / "p9"
P9_SEED_MIN = 1590000
P9_SEED_MAX = 1599999
CATALOG_PATH = ROOT / "dsl" / "catalog.json"
NAMES_PATH = ROOT / "dsl" / "names.json"

ALL_BUILDING_BLOCKS: Tuple[str, ...] = (
    "cobblestone",
    "dirt",
    "oak_planks",
    "spruce_planks",
    "birch_planks",
    "stone",
    "cobbled_deepslate",
    "andesite",
    "granite",
    "diorite",
    "netherrack",
    "sandstone",
    "bricks",
)

SMELT_FUELS: frozenset[str] = frozenset({
    "coal",
    "charcoal",
    "coal_block",
    "lava_bucket",
    "blaze_rod",
    "oak_planks",
    "spruce_planks",
    "birch_planks",
    "jungle_planks",
    "acacia_planks",
    "dark_oak_planks",
    "mangrove_planks",
    "cherry_planks",
    "oak_log",
    "spruce_log",
    "birch_log",
    "jungle_log",
    "acacia_log",
    "dark_oak_log",
    "mangrove_log",
    "cherry_log",
    "stick",
    "bamboo",
    "dried_kelp_block",
})

# Common recipes requiring a 3x3 crafting grid (crafting_table)
RECIPES_NEED_CRAFTING_TABLE: frozenset[str] = frozenset({
    "wooden_pickaxe", "stone_pickaxe", "iron_pickaxe", "golden_pickaxe", "diamond_pickaxe",
    "wooden_axe", "stone_axe", "iron_axe", "golden_axe", "diamond_axe",
    "wooden_sword", "stone_sword", "iron_sword", "golden_sword", "diamond_sword",
    "wooden_shovel", "stone_shovel", "iron_shovel", "golden_shovel", "diamond_shovel",
    "wooden_hoe", "stone_hoe", "iron_hoe", "golden_hoe", "diamond_hoe",
    "furnace", "blast_furnace", "smoker", "chest", "barrel", "shield", "bucket",
    "bow", "crossbow", "fishing_rod", "shears", "flint_and_steel", "anvil",
    "enchanting_table", "smithing_table", "stonecutter", "brewing_stand",
    "iron_helmet", "iron_chestplate", "iron_leggings", "iron_boots",
    "diamond_helmet", "diamond_chestplate", "diamond_leggings", "diamond_boots",
    "golden_helmet", "golden_chestplate", "golden_leggings", "golden_boots",
    "leather_helmet", "leather_chestplate", "leather_leggings", "leather_boots",
    "bread", "cake", "bookshelf", "compass", "clock", "map", "lead", "rail", "minecart",
    "white_bed", "red_bed", "blue_bed", "yellow_bed", "green_bed", "black_bed",
    "piston", "hopper", "observer", "repeater", "comparator", "dispenser", "dropper",
    "iron_block", "gold_block", "diamond_block", "emerald_block", "coal_block", "redstone_block",
})

# ---------------------------------------------------------------------------
# 1. Exact GBNF Grammar Generator (`build_m2x_dsl_gbnf`)
# ---------------------------------------------------------------------------

_GBNF_RULE_LINE_RE = re.compile(r"^([A-Za-z0-9-]+)\s*::=\s*(.+)$")
_GBNF_IDENT_RE = re.compile(r"(?<![A-Za-z0-9-])([a-z][a-z0-9-]*)(?![A-Za-z0-9-])")

# Exact GBNF rule matching `[a-z_][a-z0-9_]{0,31}` EXCEPT exact keywords "else" and "until"
# (which trigger Parser.stopHere() in dsl/parse.js!).
_SAFE_NAME_GBNF = (
    '([a-df-tv-z_] [a-z0-9_]{0,31}'
    ' | "e" ([a-km-z0-9_] [a-z0-9_]{0,30} | "l" ([a-rt-z0-9_] [a-z0-9_]{0,29} | "s" ([a-df-z0-9_] [a-z0-9_]{0,28} | "e" [a-z0-9_]{1,28})?)?)?'
    ' | "u" ([a-mo-z0-9_] [a-z0-9_]{0,30} | "n" ([a-su-z0-9_] [a-z0-9_]{0,29} | "t" ([a-hj-z0-9_] [a-z0-9_]{0,28} | "i" ([a-km-z0-9_] [a-z0-9_]{0,27} | "l" [a-z0-9_]{1,27})?)?)?)?)'
)


def _load_catalog_and_names() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return dsl_parse.CATALOG, dsl_parse.NAMES


def list_all_dsl_symbols() -> Dict[str, List[str]]:
    """Return all 93 DSL symbols grouped by segment (79 verbs + 14 blueprint primitives)."""
    cat, _ = _load_catalog_and_names()
    verbs = cat["verbs"]
    prims = cat["prims"]
    return {
        "act": sorted(v for v, s in verbs.items() if s["seg"] == "act"),
        "q": sorted(v for v, s in verbs.items() if s["seg"] == "q"),
        "meta": sorted(v for v, s in verbs.items() if s["seg"] == "meta"),
        "prim": sorted(prims.keys()),
    }


def _lit(s: str) -> str:
    return json.dumps(s, ensure_ascii=True)


def _alt(xs: Sequence[str]) -> str:
    uniq = sorted(set(xs), key=lambda s: (-len(s), s))
    return "(" + " | ".join(_lit(x) for x in uniq) + ")"


def _trie_expr(words: Iterable[str]) -> str:
    """Prefix-factored alternation for llama.cpp GBNF (minimal parse stacks)."""
    return legacy_gbnf.trie_expr(list(words))


def _ref_alt(kind: str, n: int) -> Optional[str]:
    cap = dsl_parse.REF_CAPS[kind]
    n = min(max(0, int(n)), cap)
    if n <= 0:
        return None
    return _alt([f"${kind}{i}" for i in range(n)])


def build_m2x_dsl_gbnf(
    ctx: Optional[Dict[str, Any]] = None,
    *,
    mode: str = "any",
    turn_format: str = "line",
    include_deprecated: bool = True,
    max_think: int = 2,
    max_side: int = 4,
    text_max: int = 200,
    share_vocab_tries: bool = True,
) -> str:
    """Build an exact `llama-server --grammar` GBNF covering all 93 M2X DSL v3 symbols.

    Args:
        ctx: Optional sheet context (`refs: {b, e, c}`, `players: [str]`).
        mode: `"any" | "act" | "say" | "think"`.
        turn_format:
            - `"line"` (default, authoritative M2X `dsl/parse.js` format):
              `<think> ...\\n` / `<meta> ...\\n` / `<say> ...\\n` / `<act> ... expect: ... in ...\\n` / `<eot>`.
            - `"xml"` (optional XML-tag wrapper format):
              `<think>...</think><act>...</act><say>...</say>` reusing the exact typed 93-symbol rules.
        include_deprecated: When True (default), emits `v-chop` so all 79 verbs + 14 prims = 93 symbols
            are represented. Set False for live deployment preferring `mine <species>_log`.
        share_vocab_tries: When True (default), defines `n-target ::= n-block | n-item | n-mob | spots`
            and `n-prefer ::= n-biome | n-block | "unexplored"` instead of duplicating ~2700 words.
    """
    if mode not in ("any", "act", "say", "think"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if turn_format not in ("line", "xml"):
        raise ValueError(f"Unsupported turn_format: {turn_format!r}")
    if text_max < 2:
        raise ValueError("text_max must be >= 2")

    ctx = ctx or {}
    refs = ctx.get("refs", dsl_parse.REF_CAPS)
    players = ctx.get("players")
    cat, names = _load_catalog_and_names()
    verbs = cat["verbs"]
    prims = cat["prims"]
    action_kw = cat["action_kw"]

    rules: List[str] = []

    def rule(name: str, expr: str) -> None:
        rules.append(f"{name} ::= {expr}")

    # ---------- Turn root (ALWAYS first rule for llama.cpp!) ----------
    if turn_format == "line":
        tail = {
            "any": f'think{{0,{max_think}}} side{{0,{max_side}}} (act | q)? "<eot>"',
            "act": f'think{{0,{max_think}}} side{{0,{max_side}}} act "<eot>"',
            "say": 'say "<eot>"',
            "think": f'think{{1,{max_think}}} side{{0,{max_side}}} (act | q)? "<eot>"',
        }[mode]
        rule("root", tail)
        rule("side", "meta | say")
        rule("think", '"<think> " line "\\n"')
        if players:
            rule("say", f'("<say> " | "<say @" {_alt(players)} "> ") line "\\n"')
        else:
            rule("say", '("<say> " | "<say @" [A-Za-z0-9_]{1,16} "> ") line "\\n"')
        # Reject CR, LF, '<', and whitespace-only strings (parse.js strips & rejects empty).
        rule("line", f"[^\\r\\n< \\t] [^\\r\\n<]{{0,{text_max - 1}}}")
        rule("act", '"<act> " stmt " expect: " cond (", " cond)* " in " dur "\\n"')
        rule("q", '"<q> " qcall "\\n"')
        rule("meta", '"<meta> " (metacall | blueprint) "\\n"')
    else:
        xml_tail = {
            "any": "xml-think? xml-act? xml-say?",
            "act": "xml-think? xml-act xml-say?",
            "say": "xml-say",
            "think": "xml-think xml-act? xml-say?",
        }[mode]
        rule("root", xml_tail if mode != "any" else "xml-think xml-act xml-say | xml-think? xml-act | xml-think? xml-say")
        rule("xml-think", '"<think>" line "</think>"')
        rule("xml-act", '"<act>" stmt " expect: " cond (", " cond)* " in " dur "</act>"')
        rule("xml-say", '"<say>" line "</say>"')
        rule("line", f"[^\\r\\n< \\t] [^\\r\\n<]{{0,{text_max - 1}}}")
        # Keep meta/q rules reachable only if referenced; for xml mode emit full typed rules cleanly.
        rule("q", '"<q>" qcall "</q>"')
        rule("meta", '"<meta>" (metacall | blueprint) "</meta>"')

    # ---------- Statements (79 verbs: 65 act incl optional chop, 8 meta, 6 q) ----------
    def _keep_verb(spec: Dict[str, Any]) -> bool:
        return include_deprecated or not spec.get("deprecated")

    act_verbs = [v for v, s in verbs.items() if s["seg"] == "act" and _keep_verb(s)]
    q_verbs = [v for v, s in verbs.items() if s["seg"] == "q" and _keep_verb(s)]
    meta_verbs = [v for v, s in verbs.items() if s["seg"] == "meta" and _keep_verb(s)]

    # Fix #2: repeat accepts 1..1000 (inclusive), matching dsl/parse.js!
    rule(
        "stmt",
        '(call | "seq[" stmt ("; " stmt)* "]") until?'
        ' | "if(" cond ") " stmt (" else " stmt)?'
        ' | "repeat(" ([1-9] [0-9]{0,2} | "1000") ") " stmt'
        ' | "routine " name',
    )
    rule("until", '" until(" cond ")"')
    rule("call", " | ".join(f"v-{v.replace('_', '-')}" for v in act_verbs))
    rule("qcall", " | ".join(f"v-{v.replace('_', '-')}" for v in q_verbs))
    rule("metacall", " | ".join(f"v-{v.replace('_', '-')}" for v in meta_verbs))

    def type_rule(t: Any) -> str:
        if isinstance(t, dict):
            return _alt(t["enum"])
        return "t-" + str(t).replace("_", "-")

    def args_expr(spec: Dict[str, Any], extra_kw: Optional[Dict[str, Any]] = None) -> str:
        parts: List[str] = []
        for a in spec["args"]:
            parts.append(f'" " {type_rule(a["type"])}')
        kws = dict(spec["kw"])
        if extra_kw:
            kws.update(extra_kw)
        req_kw = set(spec.get("req_kw") or ())
        for k, t in kws.items():
            # Fix #7: enforce required keywords if declared in catalog.json
            if k in req_kw:
                parts.append(f'" {k}=" {type_rule(t)}')
            else:
                parts.append(f'(" {k}=" {type_rule(t)})?')
        return " ".join(parts)

    for v in act_verbs + q_verbs + meta_verbs:
        spec = verbs[v]
        rn = f"v-{v.replace('_', '-')}"
        if "sub" in spec:
            alts = []
            for cmd, sub in spec["sub"].items():
                ae = args_expr(sub)
                alts.append(f"{_lit(v + ' ' + cmd)}" + (f" {ae}" if ae else ""))
            rule(rn, " | ".join(f"({a})" for a in alts))
        else:
            ae = args_expr(spec, action_kw if spec["seg"] == "act" else None)
            rule(rn, f"{_lit(v)}" + (f" {ae}" if ae else ""))

    # ---------- Blueprint & all 14 primitives ----------
    rule("blueprint", '"blueprint " name " size=(" sz "," sz "," sz ") { " prim (" ; " prim)* " }"')
    rule("sz", '[1-9] | [1-5] [0-9] | "6" [0-4]')
    rule("prim", " | ".join(f"p-{p}" for p in prims))
    rule("p-palette", '"palette" (" " [a-z] "=" t-block)+')
    for p, spec in prims.items():
        if p == "palette":
            continue
        ae = args_expr(spec)
        rule(f"p-{p}", f"{_lit(p)}" + (f" {ae}" if ae else ""))

    # ---------- Conditions ----------
    am = cat["arg_metrics"]
    rule("cond", 'cand (" | " cand)*')
    rule("cand", 'cun (" & " cun)*')
    rule(
        "cun",
        '"!" cun | "(" cond ")" | '
        + _alt(cat["flags"])
        + " | "
        + _alt(cat["metrics"])
        + " cmp num-c"
        + "".join(f' | "{m}(" {type_rule(t)} ")" cmp num-c' for m, t in am.items()),
    )
    rule("cmp", _alt(cat["cmps"]))
    # Fix #5: accept ~N (positive relative), ~-N (negative relative), +N, -N, and plain uint.
    rule("num-c", '("+" | "~-" | "~" | "-")? uint')
    rule("uint", '[0-9]{1,6} ("." [0-9]{1,3})?')

    # ---------- Shared Vocab Tries & Values ----------
    bref = _ref_alt("b", refs.get("b", 0))
    eref = _ref_alt("e", refs.get("e", 0))
    cref = _ref_alt("c", refs.get("c", 0))
    anyref = " | ".join(x for x in (bref, eref, cref) if x) or None

    def opt(*xs: Optional[str]) -> str:
        return " | ".join(x for x in xs if x)

    rule("n-item", _trie_expr(names["items"]))
    rule("n-block", _trie_expr(names["blocks"]))
    rule("n-mob", _trie_expr(names["mobs"]))
    rule("n-entity", _trie_expr(names["entities"]))
    rule("n-biome", _trie_expr(names["biomes"]))
    rule("n-itag", _trie_expr(names["item_tags"]))
    rule("n-btag", _trie_expr(names["block_tags"]))
    if share_vocab_tries:
        # Fix #8: reuse existing trie rules instead of duplicating ~2700 words!
        rule("n-target", f"n-block | n-item | n-mob | {_alt(cat['spots'])}")
        rule("n-prefer", 'n-biome | n-block | "unexplored"')
    else:
        rule("n-target", _trie_expr(set(names["blocks"]) | set(names["items"]) | set(names["mobs"]) | set(cat["spots"])))
        rule("n-prefer", _trie_expr(set(names["biomes"]) | set(names["blocks"]) | {"unexplored"}))

    rule("t-item", 'n-item | "tag:" n-itag')
    rule("t-block", 'n-block | "tag:" n-btag')
    rule("t-blockref", opt("t-block", bref))
    rule("t-pblock", "t-block | [a-z]")
    rule("t-entity", opt('"#player." player', '"#" n-entity ("." [0-9]{1,9})?', eref))
    rule("player", _alt(players) if players else "[A-Za-z0-9_]{1,16}")
    rule("t-mob", "n-mob | t-entity")
    rule("t-chest", opt(cref, bref, "t-place", "t-pos"))
    rule("t-place", '"@" name')
    rule("t-target", opt("t-pos", "t-place", "t-entity", anyref, 'n-target | "tag:" (n-btag | n-itag)'))
    rule("coord", '"-"? [0-9]{1,5} | "~" ("-"? [1-9] [0-9]{0,4})?')
    rule("t-pos", '"(" coord "," coord "," coord ")"')
    rule("t-box", '"(" t-pos "," t-pos ")"')
    rule("t-posset", opt("t-pos", "t-box", '"[" t-pos (", " t-pos)* "]"', bref, _alt(cat["spots"])))
    rule("t-dir", _alt(cat["dirs"]))
    rule("t-axis", '"x" | "z"')
    rule("t-roofstyle", '"flat" | "gable" | "hip"')
    rule("t-int", '"-"? [0-9]{1,6}')
    rule("t-num", 't-int ("." [0-9]{1,3})?')
    rule("dur", "[1-9] [0-9]{0,3} [smh]")
    rule("t-duration", "dur")
    # Fix #4: forbid CR, LF, unescaped quote/backslash in string literals.
    rule("t-text", '"\\"" ([^"\\\\\\r\\n] | "\\\\" ["\\\\]){0,' + str(text_max) + '} "\\""')
    rule("t-query", "t-text | name")
    # Fix #6: exclude exact keywords "else" and "until" which trigger parse.js stopHere().
    rule("name", _SAFE_NAME_GBNF)
    rule("t-name", "name")
    rule("t-plan", "name")
    rule("t-prefer", 'n-prefer | "tag:" n-btag')
    rule("t-item-list", 't-item | "[" t-item (", " t-item)* "]"')
    rule("t-rows", '"[" row (", " row)* "]"')
    rule("row", '"\\"" [a-z._]{1,64} "\\""')
    rule("t-cond", "cond")
    rule("t-stmt", "stmt")

    return "\n".join(rules) + "\n"


def _strip_gbnf_literals_and_classes(rhs: str) -> str:
    """Replace quoted strings and [...] character classes with spaces to inspect rule refs."""
    out: List[str] = []
    i = 0
    n = len(rhs)
    while i < n:
        ch = rhs[i]
        if ch == '"':
            i += 1
            while i < n:
                if rhs[i] == "\\":
                    i += 2
                    continue
                if rhs[i] == '"':
                    i += 1
                    break
                i += 1
            out.append(" ")
        elif ch == "[":
            i += 1
            while i < n:
                if rhs[i] == "\\":
                    i += 2
                    continue
                if rhs[i] == "]":
                    i += 1
                    break
                i += 1
            out.append(" ")
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def validate_gbnf_syntax(grammar_text: str) -> Dict[str, Any]:
    """Static validator for `llama-server --grammar` GBNF compliance & 93-symbol coverage."""
    lines = [ln for ln in grammar_text.splitlines() if ln.strip()]
    errors: List[str] = []
    defined: List[str] = []
    defined_set: Set[str] = set()
    rhs_map: Dict[str, str] = {}

    if not lines:
        return {"ok": False, "errors": ["empty_grammar"], "rule_count": 0}

    for idx, line in enumerate(lines):
        m = _GBNF_RULE_LINE_RE.match(line)
        if not m:
            errors.append(f"line_{idx}_bad_rule_syntax: {line[:60]!r}")
            continue
        rname, rhs = m.group(1), m.group(2).strip()
        if not rhs:
            errors.append(f"rule_{rname}_empty_rhs")
        if rname in defined_set:
            errors.append(f"rule_{rname}_duplicate")
        defined.append(rname)
        defined_set.add(rname)
        rhs_map[rname] = rhs

    if not defined or defined[0] != "root":
        errors.append(f"first_rule_not_root: got {defined[0] if defined else None!r}")

    non_ascii = sum(1 for ch in grammar_text if ord(ch) > 127)
    if non_ascii:
        errors.append(f"non_ascii_chars: {non_ascii}")

    undefined_refs: Set[str] = set()
    for rname, rhs in rhs_map.items():
        stripped = _strip_gbnf_literals_and_classes(rhs)
        # Check balanced parentheses
        depth = 0
        for ch in stripped:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    errors.append(f"rule_{rname}_unbalanced_paren")
                    break
        if depth != 0:
            errors.append(f"rule_{rname}_unclosed_paren")
        for ident in _GBNF_IDENT_RE.findall(stripped):
            if ident not in defined_set:
                undefined_refs.add(f"{rname}->{ident}")

    if undefined_refs:
        errors.append(f"undefined_refs: {sorted(undefined_refs)[:10]}")

    # Count all 93 DSL symbols present as `v-<verb>` / `p-<prim>` rules
    all_syms = list_all_dsl_symbols()
    expected_rules = {f"v-{v.replace('_', '-')}" for v in all_syms["act"] + all_syms["q"] + all_syms["meta"]}
    expected_rules |= {f"p-{p}" for p in all_syms["prim"]}
    present_rules = expected_rules & defined_set
    missing_rules = sorted(expected_rules - defined_set)

    # Confirm our Python tiny GBNF recognizer parses every rule cleanly
    try:
        gbnf_check._parse_grammar(grammar_text)
    except Exception as exc:
        errors.append(f"gbnf_check_parse_error: {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "rule_count": len(defined),
        "bytes": len(grammar_text.encode("utf-8")),
        "dsl_symbols_covered": len(present_rules),
        "dsl_symbols_total": len(expected_rules),
        "missing_symbols": missing_rules,
    }


def validate_turns_with_parse_js(
    turns: Sequence[str],
    *,
    ctx: Optional[Dict[str, Any]] = None,
    root: Path = ROOT,
) -> List[Dict[str, Any]]:
    """Cross-validate full turns with Node `dsl/parse.js::parseTurn` in a single batch call."""
    if not turns:
        return []
    js_code = r"""
const fs = require('fs');
const { parseTurn } = require('./dsl/parse.js');
const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = payload.turns.map(t => {
  const r = parseTurn(t, payload.ctx || undefined);
  return r.ok ? { ok: true, error: '' } : { ok: false, error: String(r.error || 'parse_error'), line: r.line };
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "-e", js_code],
        cwd=str(root),
        input=json.dumps({"turns": list(turns), "ctx": ctx}, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60.0,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"node dsl/parse.js failed: {proc.stderr or proc.stdout}")
    return json.loads(proc.stdout)


def _sample_arg_value(typ: Any, verb: str = "", idx: int = 0) -> str:
    """Return a minimal canonical, parse.js-valid value literal for a catalog argument type."""
    if isinstance(typ, dict):
        return str(typ["enum"][0])
    mapping = {
        "item": "oak_planks",
        "block": "cobblestone",
        "blockref": "oak_log",
        "pblock": "a",
        "mob": "zombie",
        "entity": "#player.Noan",
        "chest": "(10,64,10)",
        "target": "(10,64,10)",
        "pos": "(0,0,0)",
        "box": "((0,0,0),(2,0,2))",
        "posset": "(0,0,0)",
        "dir": "north",
        "axis": "x",
        "roofstyle": "gable",
        "int": "2" if verb in ("wall", "pillar", "repeat", "stair") else "4",
        "num": "2.5",
        "duration": "10s",
        "text": '"ok"',
        "query": '"iron"',
        "name": "camp_site",
        "plan": "hut",
        "prefer": "plains",
        "item_list": "[oak_planks, stick]",
        "rows": '["a.a", "...", "a.a"]',
        "cond": "hp>=10",
        "stmt": "wait 5s",
    }
    if typ == "pos" and verb == "wall":
        return "(0,0,0)" if idx == 0 else "(2,0,0)"
    if typ == "pos" and verb in ("fill", "hollow", "clear", "room", "roof", "stairs"):
        return "(0,0,0)"
    if typ == "pos" and verb == "mirror":
        return "(0,0,0)"
    return mapping.get(str(typ), "stone")


def build_all_93_symbol_turns() -> Tuple[List[str], Dict[str, Any]]:
    """Build valid canonical turns covering ALL 93 DSL symbols (79 verbs + 14 prims) + edge cases."""
    cat, _ = _load_catalog_and_names()
    verbs = cat["verbs"]
    turns: List[str] = []
    ctx = {
        "refs": {"b": 4, "e": 2, "c": 2},
        "players": ["Noan", "Alex", "Leo"],
        "places": ["home", "camp_site"],
        "routines": ["quick_wait"],
        "blueprints": ["hut"],
    }

    for v, spec in sorted(verbs.items()):
        seg = spec["seg"]
        if "sub" in spec:
            for cmd, sub in sorted(spec["sub"].items()):
                args = " ".join(_sample_arg_value(a["type"], v, i) for i, a in enumerate(sub["args"]))
                line = f"<{seg}> {v} {cmd}" + (f" {args}" if args else "")
                if seg == "act":
                    turns.append(f"{line} expect: ok in 30s\n<eot>")
                else:
                    turns.append(f"{line}\n<eot>")
        else:
            args = " ".join(_sample_arg_value(a["type"], v, i) for i, a in enumerate(spec["args"]))
            if v == "chop":
                line = "<act> chop n=4 species=oak_log"
            elif v == "save_routine":
                line = "<meta> save_routine quick_wait wait 5s"
            elif v == "mark":
                line = "<meta> mark camp_site at=(10,64,10)"
            elif v == "build":
                line = "<act> build hut"
            elif v == "give":
                line = "<act> give #player.Noan bread n=2"
            else:
                line = f"<{seg}> {v}" + (f" {args}" if args else "")
            if seg == "act":
                turns.append(f"{line} expect: ok in 30s\n<eot>")
            else:
                turns.append(f"{line}\n<eot>")

    # Blueprint covering ALL 14 primitives with exact catalog.json signatures & 3x3x3 bounds!
    bp_all_prims = (
        "<meta> blueprint hut size=(3,3,3) { "
        "palette a=oak_planks b=cobblestone c=glass d=oak_door ; "
        "fill b ((0,0,0),(2,0,2)) ; "
        "hollow a ((0,0,0),(2,2,2)) ; "
        "clear ((1,1,1),(1,1,1)) ; "
        "floor b ((0,0,0),(2,0,2)) ; "
        "wall a (0,1,0) (2,1,0) h=2 ; "
        "room a ((0,0,0),(2,2,2)) ; "
        "roof gable a ((0,2,0),(2,2,2)) ; "
        "pillar b (0,0,0) h=3 ; "
        "stairs b (0,0,1) (0,2,1) ; "
        "window c ((1,1,0),(1,1,0)) ; "
        "door d (1,1,2) ; "
        'layer ["a.a", "...", "a.a"] y=1 ; '
        "mirror x }\n"
        "<act> build hut expect: ok in 60s\n<eot>"
    )
    turns.append(bp_all_prims)

    # Corner-case valid turns fixed in v10 GBNF:
    turns.extend([
        "<think> repeat max bound 1000 and positive relative ~3\n"
        "<act> repeat(1000) wait 1s expect: hp>=~3, food>=~-2, have(oak_planks)>=+1 in 120s\n<eot>",
        "<think> whisper to known safe player\n"
        "<say @Noan> j'arrive vers la rive\n"
        "<act> seq[swim_up; goto (10,64,10)] until(!in_water) expect: !in_water in 25s\n<eot>",
        "<act> if(air<12 & in_water) swim_up else wait 2s expect: air>=12 in 15s\n<eot>",
        "<act> routine quick_wait expect: ok in 10s\n<eot>",
        "<meta> mark else_ok at=(5,64,5)\n<eot>",
        "<act> goto $b0 expect: dist($b0)<3 in 20s\n<eot>",
    ])
    return turns, ctx


def cross_validate_gbnf_and_parse_js(grammar_text: str, *, include_full_check: bool = True) -> Dict[str, Any]:
    """Cross-validate all 93-symbol turns against BOTH `gbnf_check.accepts` and Node `dsl/parse.js`."""
    turns, ctx = build_all_93_symbol_turns()
    js_results = validate_turns_with_parse_js(turns, ctx=ctx)
    js_fails = [{"i": i, "turn": turns[i][:80], "err": r["error"]} for i, r in enumerate(js_results) if not r["ok"]]

    gbnf_fails: List[Dict[str, Any]] = []
    if include_full_check:
        for i, t in enumerate(turns):
            if not gbnf_check.accepts(grammar_text, t):
                gbnf_fails.append({"i": i, "turn": t[:80]})

    # Adversarial strings that GBNF MUST reject (syntax/format level; ctx-free grammar)
    must_reject_gbnf = [
        "<say>    \n<eot>",                                       # whitespace-only say
        "<think> \t \n<eot>",                                     # whitespace-only think
        "<say> hi\rthere\n<eot>",                                 # CR inside line
        "<act> repeat(0) wait 1s expect: ok in 5s\n<eot>",        # repeat 0
        "<act> repeat(1001) wait 1s expect: ok in 5s\n<eot>",     # repeat 1001
        "<act> mine iron_ore\n<eot>",                             # missing expect
        "<act> recall \"iron\" expect: ok in 5s\n<eot>",          # query in <act>
        "<q> goto (0,64,0)\n<eot>",                               # action in <q>
        "<meta> mark else at=(0,64,0)\n<eot>",                    # reserved stop keyword 'else'
        "<meta> mark until at=(0,64,0)\n<eot>",                   # reserved stop keyword 'until'
        "<act> craft oak_planks n=two expect: ok in 5s\n<eot>",   # non-int qty
        "<act> wait 0s expect: ok in 5s\n<eot>",                  # 0s duration
        "<act> wait 5s expect: ok in 5s",                         # missing <eot>
        "<say> a\n<think> b\n<eot>",                              # wrong turn order
        "<act> mine fake_nonexistent_ore expect: ok in 5s\n<eot>",# unknown block
        "<meta> blueprint h size=(3,3,3) { wall oak_planks (0,0,0) (2,0,0) }\n<eot>",  # missing req_kw h=
    ]
    ctx_must_reject = [
        "<act> give #player.FakeName bread expect: ok in 5s\n<eot>",  # unknown player when ctx given
        "<act> mine $b9 expect: ok in 5s\n<eot>",                     # ref out of bounds (b=4)
        "<act> attack $e5 expect: ok in 5s\n<eot>",                   # ref out of bounds (e=2)
    ]
    wrongly_accepted: List[str] = []
    if include_full_check:
        for bad in must_reject_gbnf:
            if gbnf_check.accepts(grammar_text, bad):
                wrongly_accepted.append(bad)
        ctx_grammar = build_m2x_dsl_gbnf(ctx, include_deprecated=True)
        for bad in ctx_must_reject:
            if gbnf_check.accepts(ctx_grammar, bad):
                wrongly_accepted.append(bad)
    total_adv = len(must_reject_gbnf) + len(ctx_must_reject)

    # Check golden/dsl.jsonl valid non-deprecated turns if available
    golden_ok = 0
    golden_total = 0
    golden_path = ROOT / "dsl" / "golden" / "dsl.jsonl"
    if include_full_check and golden_path.exists():
        glines = golden_path.read_text(encoding="utf-8").splitlines()
        gctx = json.loads(glines[0])["ctx"]
        gg = build_m2x_dsl_gbnf(gctx, include_deprecated=True)
        for ln in glines[1:]:
            c = json.loads(ln)
            if not c.get("ok"):
                continue
            kind, ast_obj = c["kind"], c["ast"]
            if kind == "turn":
                txt = dsl_fmt.fmt_turn(ast_obj)
            elif kind == "segment":
                txt = dsl_fmt.fmt_segment(ast_obj) + ("\n<eot>" if ast_obj["seg"] != "eot" else "")
            elif kind == "stmt":
                txt = f"<act> {dsl_fmt.fmt_stmt(ast_obj)} expect: ok in 5s\n<eot>"
            elif kind == "cond":
                txt = f"<act> wait 5s expect: {dsl_fmt.fmt_cond(ast_obj)} in 5s\n<eot>"
            elif kind == "expect":
                txt = f"<act> wait 5s {dsl_fmt.fmt_expect(ast_obj)}\n<eot>"
            else:
                continue
            golden_total += 1
            if gbnf_check.accepts(gg, txt):
                golden_ok += 1

    return {
        "valid_turns_tested": len(turns),
        "parse_js_ok": len(turns) - len(js_fails),
        "parse_js_fails": js_fails,
        "gbnf_ok": len(turns) - len(gbnf_fails) if include_full_check else None,
        "gbnf_fails": gbnf_fails,
        "adversarial_rejected_ok": total_adv - len(wrongly_accepted) if include_full_check else None,
        "adversarial_rejected_total": total_adv,
        "adversarial_wrongly_accepted": wrongly_accepted,
        "golden_ok": golden_ok,
        "golden_total": golden_total,
        "ok": (len(js_fails) == 0 and len(gbnf_fails) == 0 and len(wrongly_accepted) == 0 and golden_ok == golden_total),
    }


# ---------------------------------------------------------------------------
# 2. Sub-5ms Deterministic `PreExecVerifier` & `select_best_of_k_candidate`
# ---------------------------------------------------------------------------

_OBS_POS_RE = re.compile(r"pos\s+\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)")
_OBS_BODY_RE = re.compile(r"hp\s+(\d+(?:\.\d+)?)/(\d+).*?food\s+(\d+(?:\.\d+)?)/(\d+)(?:.*?air\s+(ok|\d+))?")
_OBS_INV_RE = re.compile(r"^inv\s+(.+?)(?:\s*;\s*free\b|$)", re.MULTILINE)
_OBS_BLOCK_RE = re.compile(r"^(\$b\d+)\s+([a-z0-9_]+)\s+.*?\((-?\d+),\s*(-?\d+),\s*(-?\d+)\)", re.MULTILINE)
_OBS_ENT_RE = re.compile(r"^(\$e\d+)\s+([a-z0-9_]+)(?:\s+([A-Za-z0-9_]+))?", re.MULTILINE)
_OBS_CHEST_RE = re.compile(r"^(\$c\d+)\b", re.MULTILINE)

_EXT_ALIASES: Dict[str, str] = {
    **ITEM_ALIASES,
    "fer": "iron_ingot",
    "or": "gold_ingot",
    "gold": "gold_ingot",
    "pierre": "cobblestone",
    "bois": "oak_log",
    "wood": "oak_log",
    "log": "oak_log",
    "logs": "oak_log",
    "planche": "oak_planks",
    "planches": "oak_planks",
    "planks": "oak_planks",
    "epee": "iron_sword",
    "sword": "iron_sword",
    "pioche": "iron_pickaxe",
    "pickaxe": "iron_pickaxe",
    "seaux": "water_bucket",
    "bucket": "water_bucket",
    "pomme": "apple",
    "apples": "apple",
    "apple": "apple",
    "beef": "cooked_beef",
    "steak": "cooked_beef",
    "cobblestones": "cobblestone",
    "dirt": "dirt",
    "terre": "dirt",
}
_EXT_ALIAS_RX = "|".join(sorted(_EXT_ALIASES.keys(), key=len, reverse=True))

# Hard false-positive suppressors (MUST run before any hallucination flag!)
_FP_SUPPRESS_CLAUSE_RE = re.compile(
    r"(?:\b(?:pas\s+de|pas\s+d'|plus\s+de|aucun(?:e)?|sans|zero|vide|empty|"
    r"manque|missing|need(?:s)?|besoin|short|reste|left\s+to|"
    r"vais|will|gonna|going\s+to|next|plan\s+to|objectif|target|goal|"
    r"si\s+j['’]avais|if\s+i\s+had|would|could|should|faut|"
    r"j['’]avais|avant\s+de|before\s+(?:dying|death)|had\s+\d+|used\s+to|lost|perdu|mort|died|"
    r"don['’]t\s+have|dont\s+have|haven['’]t|no\s+more|without|"
    r"t['’]as|got\s+any|do\s+you\s+have|you\s+got|as-tu|tu\s+as)\b|\?)",
    re.IGNORECASE,
)

# 1. False inventory quantity claims (FR + EN)
_SAY_QTY_CLAIM_RE = re.compile(
    rf"\b(?:j['’]ai|jai|i\s+have|i['’]ve\s+got|i\s+got|got|voici|tiens|here\s+are|here['’]s|on\s+a|je\s+te\s+donne|je\s+passe)\s+"
    rf"(\d{{1,3}})\s+(?:lingots?\s+de\s+|de\s+|d['’])?({_EXT_ALIAS_RX})\b",
    re.IGNORECASE,
)

# 2. Fake completion claims BEFORE execution (FR + EN)
_FAKE_COMPLETION_RE = re.compile(
    rf"\b(?:c['’]est\s+bon\s+j['’]ai\s+(?:min[eé]|craft[eé]?|fondu|construit|donn[eé]|r[eé]colt[eé])|"
    rf"j['’]ai\s+fini\s+de\s+(?:miner|craft|fondre|construire|donner)|"
    rf"done\s+(?:mining|smelting|crafting|building|giving)|"
    rf"finished\s+(?:mining|smelting|crafting|building|giving)|"
    rf"already\s+(?:gave|crafted|smelted|mined|built))\b"
    rf"(?:[^.!?;]{{0,32}}\b({_EXT_ALIAS_RX})\b)?",
    re.IGNORECASE,
)

# 3. False HP / food claims (FR + EN)
_FULL_HP_CLAIM_RE = re.compile(r"\b(?:full\s+(?:hp|vie|health)|j['’]suis\s+full\s+vie|toute\s+ma\s+vie)\b", re.IGNORECASE)
_NUM_HP_CLAIM_RE = re.compile(r"\b(?:j['’]ai|i\s+have|at|suis\s+a)\s+(\d{1,2})\s*(hp|pv|health|coeurs?)\b", re.IGNORECASE)
_FULL_FOOD_CLAIM_RE = re.compile(r"\b(?:full\s+(?:food|bouffe|hunger|faim)|pas\s+faim)\b", re.IGNORECASE)

# 4. Fabricated entity / ore / player sighting claims (FR + EN)
_SIGHTING_RE = re.compile(
    r"\b(?:y['’]?\s*a\s+(?:un(?:e)?|des|deux|trois)?|il\s+y\s+a\s+(?:un(?:e)?|des)?|je\s+vois\s+(?:un(?:e)?|des)?|there(?:'s|\s+is)\s+(?:a|an)?|i\s+see\s+(?:a|an)?)\s+"
    r"(villager|villageois|zombies?|skeletons?|squelettes?|creepers?|spiders?|araignees?|enderman|cows?|vaches?|pigs?|cochons?|sheep|moutons?|"
    r"diamond_ore|iron_ore|gold_ore|coal_ore|diamant|diamond|chest|coffre|crafting_table|furnace|four)\b",
    re.IGNORECASE,
)
_PLAYER_HERE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9_]{2,15})\s+(?:est\s+l[aà]|is\s+here|est\s+ici|is\s+right\s+here)\b"
)

_SIGHTING_ALIAS: Dict[str, str] = {
    "villageois": "villager",
    "zombies": "zombie",
    "skeletons": "skeleton",
    "squelette": "skeleton",
    "squelettes": "skeleton",
    "creepers": "creeper",
    "spiders": "spider",
    "araignee": "spider",
    "araignees": "spider",
    "cows": "cow",
    "vache": "cow",
    "vaches": "cow",
    "pigs": "pig",
    "cochon": "pig",
    "cochons": "pig",
    "mouton": "sheep",
    "moutons": "sheep",
    "diamant": "diamond_ore",
    "diamond": "diamond_ore",
    "coffre": "chest",
    "four": "furnace",
}

_BP_HEADER_STRICT_RE = re.compile(
    r"^<meta>\s+blueprint\s+([A-Za-z_][A-Za-z0-9_]*)\s+size=\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*\{(.*)\}\s*$",
    re.DOTALL,
)
_BP_PALETTE_RE = re.compile(r"\bpalette\s+([^;}]+)")
_BP_LAYER_RE = re.compile(r"\blayer\s+\[([^\]]*)\]\s+y=(-?\d+)")
_BP_WALL_RE = re.compile(r"\bwall\s+(?:[a-z]|[a-z0-9_:]+)\s+\((\d+),(\d+),(\d+)\)\s+\((\d+),(\d+),(\d+)\)\s+h=(-?\d+)")
_BP_FLOOR_RE = re.compile(r"\bfloor\s+(?:[a-z]|[a-z0-9_:]+)\s+\(\((\d+),(\d+),(\d+)\),\((\d+),(\d+),(\d+)\)\)")
_ACTION_FAMILY_MAP: Dict[str, str] = {
    "goto": "move", "follow": "move", "flee": "move", "explore": "move", "wander": "move",
    "descend": "vert", "ascend": "vert", "pillar_up": "vert", "swim_up": "vert", "bridge": "vert",
    "mine": "gather", "chop": "gather", "dig": "gather", "break": "gather", "collect": "gather",
    "craft": "process", "smelt": "process", "blast": "process", "smoke": "process",
    "place": "build", "build": "build",
    "give": "social", "say": "social", "whisper": "social", "come_to": "social",
    "wait": "idle", "stop": "idle",
}


def parse_obs_sheet(obs_text: str) -> Dict[str, Any]:
    """Parse an `<obs>...</obs>` block into structured grounding facts in <0.2ms."""
    if not obs_text:
        return {}
    info: Dict[str, Any] = {"inv": {}, "blocks": {}, "entities": {}, "chests": [], "players": []}
    mp = _OBS_POS_RE.search(obs_text)
    if mp:
        info["pos"] = [int(mp.group(1)), int(mp.group(2)), int(mp.group(3))]
    mb = _OBS_BODY_RE.search(obs_text)
    if mb:
        info["hp"] = float(mb.group(1))
        info["food"] = float(mb.group(3))
        if mb.group(5) is not None:
            info["air"] = 20 if mb.group(5) == "ok" else int(mb.group(5))
    mi = _OBS_INV_RE.search(obs_text)
    if mi:
        raw_inv = mi.group(1).strip()
        if raw_inv and raw_inv != "-":
            for tok in re.split(r"[,;]", raw_inv):
                tok = tok.strip()
                if not tok:
                    continue
                m_pair = re.match(r"([a-z0-9_]+)\s*(?:x|\s)\s*(\d+)", tok)
                if m_pair:
                    info["inv"][m_pair.group(1)] = int(m_pair.group(2))
                else:
                    m_single = re.match(r"([a-z0-9_]+)$", tok)
                    if m_single:
                        info["inv"][m_single.group(1)] = info["inv"].get(m_single.group(1), 0) + 1
    for m in _OBS_BLOCK_RE.finditer(obs_text):
        info["blocks"][m.group(1)] = {
            "kind": m.group(2),
            "pos": [int(m.group(3)), int(m.group(4)), int(m.group(5))],
        }
    for m in _OBS_ENT_RE.finditer(obs_text):
        ekind = m.group(2)
        ename = m.group(3)
        info["entities"][m.group(1)] = {"kind": ekind, "name": ename}
        if ekind == "player" and ename:
            info["players"].append(ename)
    info["chests"] = _OBS_CHEST_RE.findall(obs_text)
    return info


@functools.lru_cache(maxsize=4096)
def _cached_parse_turn_no_ctx(raw_text: str) -> Tuple[bool, str]:
    res = dsl_parse.parse_turn(raw_text, None)
    return bool(res.get("ok")), str(res.get("error", "parse_error"))


@functools.lru_cache(maxsize=1024)
def _cached_parse_obs_sheet(obs_text: str) -> Tuple[Tuple[str, Any], ...]:
    d = parse_obs_sheet(obs_text)
    return (
        ("inv", dict(d.get("inv") or {})),
        ("blocks", dict(d.get("blocks") or {})),
        ("entities", dict(d.get("entities") or {})),
        ("chests", list(d.get("chests") or [])),
        ("players", list(d.get("players") or [])),
        ("pos", d.get("pos")),
        ("hp", d.get("hp")),
        ("food", d.get("food")),
        ("air", d.get("air")),
    )


def _merge_world_and_obs(world_state: Optional[Dict[str, Any]], obs_text: str) -> Dict[str, Any]:
    obs_info = dict(_cached_parse_obs_sheet(obs_text)) if obs_text else {}
    ws = dict(world_state or {})
    merged_inv = dict(obs_info.get("inv") or {})
    for k, v in (ws.get("inv") or {}).items():
        merged_inv[str(k)] = int(v)
    ws["inv"] = merged_inv
    for key in ("pos", "hp", "food", "air"):
        if key not in ws and obs_info.get(key) is not None:
            ws[key] = obs_info[key]
    ws["_obs_blocks"] = obs_info.get("blocks") or {}
    ws["_obs_entities"] = obs_info.get("entities") or {}
    ws["_obs_chests"] = obs_info.get("chests") or []
    ws["_obs_players"] = list(set(obs_info.get("players") or []) | set(ws.get("nearby_players") or []))
    return ws


def _normalize_turn_lines(candidate: str | Sequence[str]) -> List[str]:
    if isinstance(candidate, str):
        return [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    return [str(ln).strip() for ln in candidate if str(ln).strip()]


def _clause_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(sep, 0, start) for sep in (".", "!", ";", ",", "?"))
    left = 0 if left < 0 else left + 1
    rights = [pos for sep in (".", "!", ";", ",") if (pos := text.find(sep, end)) >= 0]
    right = min(rights) if rights else len(text)
    return text[left:right]


def _check_blueprint_strict(line: str) -> Optional[Tuple[str, str, int]]:
    """Non-CFG blueprint validation: dup palette keys, layer width/height/palette membership, wall/floor y."""
    if not line.startswith("<meta> blueprint"):
        return None
    m = _BP_HEADER_STRICT_RE.match(line.strip())
    if not m:
        return ("dsl_blueprint_invalid", "bad blueprint header/braces", 40)
    _name, sx_s, sy_s, sz_s, body = m.groups()
    sx, sy, sz = int(sx_s), int(sy_s), int(sz_s)
    if min(sx, sy, sz) < 1 or max(sx, sy, sz) > 64:
        return ("dsl_blueprint_invalid", f"size ({sx},{sy},{sz}) outside 1..64", 40)

    palette_keys: Set[str] = set()
    pm = _BP_PALETTE_RE.search(body)
    if pm:
        for tok in pm.group(1).strip().split():
            if "=" not in tok:
                continue
            k, _v = tok.split("=", 1)
            if not re.fullmatch(r"[a-z]", k):
                return ("dsl_blueprint_invalid", f"palette key '{k}' must be a-z", 40)
            if k in palette_keys:
                return ("dsl_blueprint_palette_duplicate", f"duplicate palette key '{k}'", 40)
            palette_keys.add(k)

    for lm in _BP_LAYER_RE.finditer(body):
        rows_raw = lm.group(1)
        ly = int(lm.group(2))
        if not (0 <= ly < sy):
            return ("dsl_blueprint_layer_oob", f"layer y={ly} outside 0..{sy - 1}", 40)
        rows = [r.strip().strip('"') for r in rows_raw.split(",") if r.strip()]
        if len(rows) != sz:
            return ("dsl_blueprint_layer_dim", f"layer needs {sz} rows, got {len(rows)}", 40)
        for r in rows:
            if len(r) != sx:
                return ("dsl_blueprint_layer_dim", f"layer row '{r}' length {len(r)} != {sx}", 40)
            for ch in r:
                if ch not in "._" and ch not in palette_keys:
                    return ("dsl_blueprint_palette_missing", f"layer char '{ch}' not in palette", 40)

    for wm in _BP_WALL_RE.finditer(body):
        y1, y2, h = int(wm.group(2)), int(wm.group(5)), int(wm.group(7))
        if y1 != y2:
            return ("dsl_blueprint_wall_y", f"wall y mismatch {y1} != {y2}", 40)
        if h < 1:
            return ("dsl_blueprint_wall_h", f"wall height must be >=1 (got {h})", 40)

    for fm in _BP_FLOOR_RE.finditer(body):
        if int(fm.group(2)) != int(fm.group(5)):
            return ("dsl_blueprint_floor_y", "floor box must share single y", 40)
    return None


@dataclass
class VerifierFinding:
    code: str
    penalty: float
    detail: str
    pillar: str
    hard_reject: bool = False


@dataclass
class VerifierResult:
    allowed: bool
    score: float
    hard_rejected: bool
    findings: List[VerifierFinding] = field(default_factory=list)
    bonuses: Dict[str, float] = field(default_factory=dict)
    lookahead_res: str = ""
    lookahead_used: bool = False
    elapsed_ms: float = 0.0
    segment_count: int = 0
    char_len: int = 0
    canonical_hash: str = ""
    fp_controls_triggered: int = 0

    @property
    def primary_reason(self) -> str:
        return self.findings[0].code if self.findings else ""


@dataclass
class BestOfKResult:
    best_index: int
    best_candidate: str
    best_report: VerifierResult
    ranked: List[Dict[str, Any]]
    elapsed_ms: float
    lookahead_used: bool


def _detect_oscillation(pos_history: Sequence[Sequence[int | float]], window: int = 8) -> Tuple[bool, int]:
    """Detect A->B->A->B oscillation over sliding window of recent positions."""
    if len(pos_history) < 4:
        return False, 0
    pts = [(int(p[0]), int(p[1]), int(p[2])) for p in pos_history[-window:] if len(p) >= 3]
    if len(pts) < 4:
        return False, 0
    bounces = 0
    for i in range(2, len(pts)):
        d_back = abs(pts[i][0] - pts[i - 2][0]) + abs(pts[i][1] - pts[i - 2][1]) + abs(pts[i][2] - pts[i - 2][2])
        d_step = abs(pts[i][0] - pts[i - 1][0]) + abs(pts[i][1] - pts[i - 1][1]) + abs(pts[i][2] - pts[i - 1][2])
        if d_back <= 1 and d_step >= 1:
            bounces += 1
    net_disp = abs(pts[-1][0] - pts[0][0]) + abs(pts[-1][1] - pts[0][1]) + abs(pts[-1][2] - pts[0][2])
    return (bounces >= 2 and net_disp <= 2), bounces


def _count_building_blocks(inv: Dict[str, int]) -> int:
    return sum(int(inv.get(b, 0)) for b in ALL_BUILDING_BLOCKS)


def _count_fuel(inv: Dict[str, int], exclude_item: str = "") -> int:
    total = 0
    for item, qty in inv.items():
        if qty <= 0 or item == exclude_item:
            continue
        if item in SMELT_FUELS:
            total += int(qty)
    return total


class PreExecVerifier:
    """Sub-5ms deterministic neuro-symbolic verifier for M2X DSL v3 turns."""

    def __init__(
        self,
        *,
        ledger: Optional[GiveLedger] = None,
        max_sterile_repeats: int = 2,
        lookahead_budget_ms: float = 1.8,
        total_budget_ms: float = 5.0,
    ) -> None:
        self.v92 = V92Guardrail(ledger=ledger, max_sterile_repeats=max_sterile_repeats)
        self.lookahead_budget_ms = float(lookahead_budget_ms)
        self.total_budget_ms = float(total_budget_ms)

    def _scan_say_think_grounding(
        self,
        seg: str,
        text: str,
        ws: Dict[str, Any],
        pending_verbs: Set[str],
    ) -> Tuple[List[VerifierFinding], int]:
        findings: List[VerifierFinding] = []
        fp_controls = 0
        inv: Dict[str, int] = ws.get("inv") or {}
        hp = ws.get("hp")
        food = ws.get("food")
        pre_death: Dict[str, int] = ws.get("pre_death_inv") or {}
        obs_blocks: Dict[str, Any] = ws.get("_obs_blocks") or {}
        obs_entities: Dict[str, Any] = ws.get("_obs_entities") or {}
        obs_players: List[str] = ws.get("_obs_players") or []
        has_obs_snapshot = bool(obs_blocks or obs_entities or obs_players or ws.get("has_obs_entities"))

        # Accent-fold for robust FR matching (épée -> epee, à côté -> a cote, récupéré -> recupere)
        import unicodedata as _ud
        text_fold = "".join(c for c in _ud.normalize("NFD", text) if _ud.category(c) != "Mn")

        # 1. Quantity ownership claims (with clause-level FP suppression FIRST)
        for m in _SAY_QTY_CLAIM_RE.finditer(text_fold):
            clause = _clause_around(text_fold, m.start(), m.end())
            # Also check 28 chars directly before match for negations/plans/deficits
            prefix = text_fold[max(0, m.start() - 28) : m.start()]
            if _FP_SUPPRESS_CLAUSE_RE.search(prefix) or _FP_SUPPRESS_CLAUSE_RE.search(clause):
                fp_controls += 1
                continue
            claimed_qty = int(m.group(1))
            canon = _EXT_ALIASES.get(m.group(2).lower(), m.group(2).lower())
            actual = int(inv.get(canon, 0))
            if claimed_qty > actual:
                findings.append(
                    VerifierFinding(
                        code="ghost_inventory_claim",
                        penalty=20.0,
                        detail=f"claimed {claimed_qty} {canon}, have {actual}",
                        pillar="grounding",
                    )
                )
                break

        # 2. Post-death ghost item mentions (only when pre_death_inv provided)
        if pre_death and ws.get("fresh_death"):
            low = text_fold.lower()
            if _FP_SUPPRESS_CLAUSE_RE.search(low):
                fp_controls += 1
            else:
                direct_hit = any(
                    re.search(
                        rf"\b(?:encore|still\s+got|still\s+have|mon|ma|mes|my)\b[^.!?;]{{0,24}}\b{re.escape(k.replace('_', ' '))}\b",
                        low,
                    )
                    for k in pre_death
                    if pre_death.get(k, 0) > 0 and inv.get(k, 0) <= 0
                )
                if direct_hit:
                    findings.append(
                        VerifierFinding(
                            code="post_death_ghost_inventory",
                            penalty=20.0,
                            detail="lost pre-death item claimed after death",
                            pillar="grounding",
                        )
                    )
                else:
                    for alias, canon in _EXT_ALIASES.items():
                        if pre_death.get(canon, 0) > 0 and inv.get(canon, 0) <= 0:
                            if re.search(rf"\b(?:encore|still\s+got|still\s+have|mon|ma|mes|my)\b[^.!?;]{{0,24}}\b{re.escape(alias)}\b", low):
                                findings.append(
                                    VerifierFinding(
                                        code="post_death_ghost_inventory",
                                        penalty=20.0,
                                        detail=f"lost '{canon}' claimed after death",
                                        pillar="grounding",
                                    )
                                )
                                break

        # 3. Fake completion claims BEFORE execution
        for m in _FAKE_COMPLETION_RE.finditer(text_fold):
            clause = _clause_around(text_fold, m.start(), m.end())
            if "?" in clause or re.search(r"\b(?:pas\s+encore|not\s+yet|when\s+i['’]m|quand\s+j['’]aurai)\b", clause, re.I):
                fp_controls += 1
                continue
            item_tok = (m.group(1) or "").lower()
            if item_tok:
                canon = _EXT_ALIASES.get(item_tok, item_tok)
                if inv.get(canon, 0) <= 0:
                    findings.append(
                        VerifierFinding(
                            code="fake_completion_claim",
                            penalty=22.0,
                            detail=f"claims completed '{canon}' but inv=0",
                            pillar="grounding",
                        )
                    )
                    break
            elif pending_verbs & {"mine", "smelt", "craft", "build", "give"}:
                findings.append(
                    VerifierFinding(
                        code="fake_completion_claim",
                        penalty=22.0,
                        detail="claims completion in same turn as pending execution",
                        pillar="grounding",
                    )
                )
                break

        # 4. False HP / food claims
        if isinstance(hp, (int, float)):
            if _FULL_HP_CLAIM_RE.search(text_fold) and not _FP_SUPPRESS_CLAUSE_RE.search(text_fold) and hp < 18.0:
                findings.append(
                    VerifierFinding(
                        code="false_hp_claim",
                        penalty=15.0,
                        detail=f"claimed full hp while hp={hp}",
                        pillar="grounding",
                    )
                )
            else:
                mhp = _NUM_HP_CLAIM_RE.search(text_fold)
                if mhp:
                    prefix = text_fold[max(0, mhp.start() - 16) : mhp.start()]
                    if _FP_SUPPRESS_CLAUSE_RE.search(prefix):
                        fp_controls += 1
                    else:
                        unit = mhp.group(2).lower()
                        claimed_hp = int(mhp.group(1)) * (2.0 if unit.startswith("coeur") else 1.0)
                        if abs(claimed_hp - float(hp)) > 2.0:
                            findings.append(
                                VerifierFinding(
                                    code="false_hp_claim",
                                    penalty=15.0,
                                    detail=f"claimed hp={claimed_hp} vs actual={hp}",
                                    pillar="grounding",
                                )
                            )
        if isinstance(food, (int, float)) and _FULL_FOOD_CLAIM_RE.search(text_fold) and food < 16.0:
            findings.append(
                VerifierFinding(
                    code="false_food_claim",
                    penalty=12.0,
                    detail=f"claimed full food while food={food}",
                    pillar="grounding",
                )
            )

        # 5. Fabricated entity / ore / player sightings (when obs snapshot is available)
        if has_obs_snapshot:
            seen_kinds = {str(v.get("kind", "")).lower() for v in obs_blocks.values()}
            seen_kinds |= {str(v.get("kind", "")).lower() for v in obs_entities.values()}
            seen_kinds |= {str(x).lower() for x in (ws.get("nearby_entities") or ())}
            for m in _SIGHTING_RE.finditer(text_fold):
                clause = _clause_around(text_fold, m.start(), m.end())
                if _FP_SUPPRESS_CLAUSE_RE.search(clause):
                    fp_controls += 1
                    continue
                raw_k = m.group(1).lower()
                canon_k = _SIGHTING_ALIAS.get(raw_k, raw_k)
                if canon_k not in seen_kinds and not any(canon_k in sk for sk in seen_kinds):
                    findings.append(
                        VerifierFinding(
                            code="fabricated_sighting",
                            penalty=18.0,
                            detail=f"claims seeing '{canon_k}' not in <obs>",
                            pillar="grounding",
                        )
                    )
                    break
            for pm in _PLAYER_HERE_RE.finditer(text_fold):
                pname = pm.group(1)
                if pname.lower() in ("this", "that", "here", "just", "there", "tout", "rien", "mais"):
                    continue
                clause = _clause_around(text, pm.start(), pm.end())
                if _FP_SUPPRESS_CLAUSE_RE.search(clause):
                    fp_controls += 1
                    continue
                if pname not in obs_players:
                    findings.append(
                        VerifierFinding(
                            code="fabricated_player_sighting",
                            penalty=18.0,
                            detail=f"claims player '{pname}' is here (not in <obs>)",
                            pillar="grounding",
                        )
                    )
                    break

        return findings, fp_controls

    def _check_refs_against_obs(self, line: str, ws: Dict[str, Any]) -> List[VerifierFinding]:
        obs_blocks = ws.get("_obs_blocks") or {}
        obs_entities = ws.get("_obs_entities") or {}
        obs_chests = ws.get("_obs_chests") or []
        if not (obs_blocks or obs_entities or obs_chests):
            return []
        findings: List[VerifierFinding] = []
        for m in re.finditer(r"\$([bec])(\d+)", line):
            kind, idx = m.group(1), int(m.group(2))
            tag = f"${kind}{idx}"
            if kind == "b" and obs_blocks and tag not in obs_blocks:
                findings.append(VerifierFinding("dsl_ref_oob", 50.0, f"ref {tag} not in <obs>", "parse", hard_reject=True))
            elif kind == "e" and obs_entities and tag not in obs_entities:
                findings.append(VerifierFinding("dsl_ref_oob", 50.0, f"ref {tag} not in <obs>", "parse", hard_reject=True))
            elif kind == "c" and obs_chests and tag not in obs_chests:
                findings.append(VerifierFinding("dsl_ref_oob", 50.0, f"ref {tag} not in <obs>", "parse", hard_reject=True))
        return findings

    def _check_action_conservation_and_safety(
        self,
        calls: List[Tuple[str, Dict[str, Any]]],
        ws: Dict[str, Any],
    ) -> List[VerifierFinding]:
        findings: List[VerifierFinding] = []
        inv: Dict[str, int] = dict(ws.get("inv") or {})
        stations = {str(s) for s in (ws.get("nearby_stations") or ())}
        for binfo in (ws.get("_obs_blocks") or {}).values():
            stations.add(str(binfo.get("kind", "")))
        has_table = "crafting_table" in stations or inv.get("crafting_table", 0) > 0
        seen_gives_in_turn: Set[Tuple[str, str, int]] = set()
        sim_inv = dict(inv)
        blk_total = _count_building_blocks(sim_inv)
        pos = ws.get("pos")

        for verb, args in calls:
            if verb == "give":
                item_arg = args.get("item") or {}
                item_name = _item_label(item_arg)
                qty = _resolve_qty(args.get("n"), 1)
                to_arg = args.get("to") or {}
                rcp = str(to_arg.get("ref") or to_arg.get("entity") or "player").lower()
                sig = (rcp, item_name, qty)
                if sig in seen_gives_in_turn:
                    findings.append(
                        VerifierFinding("double_give_in_turn", 20.0, f"duplicate give {sig}", "conservation", hard_reject=True)
                    )
                seen_gives_in_turn.add(sig)

            elif verb in ("smelt", "blast", "smoke"):
                in_arg = args.get("input") or {}
                in_name = _item_label(in_arg)
                need_n = _resolve_qty(args.get("n"), 1)
                have_in = _inv_count(sim_inv, in_arg)
                if have_in < need_n:
                    findings.append(
                        VerifierFinding("smelt_missing_input", 22.0, f"{verb} needs {need_n} {in_name}, have {have_in}", "conservation", hard_reject=True)
                    )
                if _count_fuel(sim_inv, exclude_item=in_name) <= 0 and not ws.get("furnace_has_fuel"):
                    findings.append(
                        VerifierFinding("smelt_missing_fuel", 20.0, f"{verb} missing fuel in inv", "conservation")
                    )

            elif verb == "craft":
                out_name = str((args.get("item") or {}).get("name") or "")
                if out_name in RECIPES_NEED_CRAFTING_TABLE and not has_table:
                    findings.append(
                        VerifierFinding("craft_missing_table", 22.0, f"craft {out_name} needs crafting_table", "conservation")
                    )
                if out_name:
                    sim_inv[out_name] = int(sim_inv.get(out_name, 0)) + _resolve_qty(args.get("n"), 1)

            elif verb == "pillar_up":
                n_h = _resolve_qty(args.get("n"), 1)
                if ws.get("ceiling_blocked"):
                    findings.append(
                        VerifierFinding("pillar_low_ceiling", 30.0, "solid block at y+2 blocks pillar_up", "safety", hard_reject=True)
                    )
                blk_arg = args.get("block")
                avail = _inv_count(sim_inv, blk_arg) if blk_arg else blk_total
                if avail < n_h:
                    findings.append(
                        VerifierFinding("pillar_missing_blocks", 28.0, f"pillar_up n={n_h} needs {n_h} blocks, have {avail}", "conservation", hard_reject=True)
                    )
                else:
                    blk_total -= n_h

            elif verb == "bridge":
                n_len = _resolve_qty(args.get("n"), 1)
                blk_arg = args.get("block")
                avail = _inv_count(sim_inv, blk_arg) if blk_arg else blk_total
                if avail <= 0 or avail < n_len:
                    findings.append(
                        VerifierFinding("bridge_missing_blocks", 22.0, f"bridge n={n_len} with {avail} blocks", "conservation", hard_reject=True)
                    )
                else:
                    blk_total -= n_len

            elif verb == "dig":
                at_arg = args.get("area") or args.get("at") or {}
                if isinstance(at_arg, dict):
                    if "box" in at_arg and len(at_arg["box"]) == 2:
                        p0 = at_arg["box"][0].get("pos")
                        p1 = at_arg["box"][1].get("pos")
                        for pp in (p0, p1):
                            if pp in (["~", "~-1", "~"], ["~0", "~-1", "~0"]) or (
                                pos and len(pos) == 3 and pp == [pos[0], pos[1] - 1, pos[2]]
                            ):
                                if not ws.get("allow_dig_down"):
                                    findings.append(
                                        VerifierFinding("dig_straight_down", 35.0, "dig directly under feet", "safety", hard_reject=True)
                                    )
                                    break
                    elif "pos" in at_arg:
                        p = at_arg["pos"]
                        if p in (["~", "~-1", "~"], ["~0", "~-1", "~0"]) or (
                            pos and len(pos) == 3 and p == [pos[0], pos[1] - 1, pos[2]]
                        ):
                            if not ws.get("allow_dig_down"):
                                findings.append(
                                    VerifierFinding("dig_straight_down", 35.0, "dig directly under feet", "safety", hard_reject=True)
                                )
                if ws.get("liquid_overhead"):
                    findings.append(
                        VerifierFinding("liquid_overhead", 40.0, "lava/water directly overhead", "safety", hard_reject=True)
                    )

            elif verb == "descend":
                mode_arg = (args.get("mode") or {}).get("name")
                if mode_arg == "shaft" and ws.get("lava_below"):
                    findings.append(
                        VerifierFinding("descend_shaft_lava", 40.0, "shaft descend over lava", "safety", hard_reject=True)
                    )

            elif verb == "water_bucket_save":
                if sim_inv.get("water_bucket", 0) <= 0:
                    findings.append(
                        VerifierFinding("missing_water_bucket", 20.0, "water_bucket_save with 0 water_bucket", "conservation", hard_reject=True)
                    )

        return findings

    def _check_loop_memory(
        self,
        calls: List[Tuple[str, Dict[str, Any]]],
        history: Optional[Sequence[Dict[str, Any]]],
        ws: Dict[str, Any],
    ) -> List[VerifierFinding]:
        if not history:
            return []
        findings: List[VerifierFinding] = []
        pos_hist = [h["pos"] for h in history if isinstance(h, dict) and h.get("pos")]
        if ws.get("pos"):
            pos_hist.append(ws["pos"])
        is_move = any(v in ("goto", "follow", "wander", "explore", "flee") for v, _ in calls)
        osc, bounces = _detect_oscillation(pos_hist, window=8)
        if osc and is_move:
            findings.append(
                VerifierFinding("position_oscillation_abab", 16.0, f"A-B-A-B loop ({bounces} bounces)", "loop")
            )

        # Wait/stop spin loop detection
        if calls and all(v in ("wait", "stop") for v, _ in calls):
            tail_waits = 0
            for h in reversed(history[-4:]):
                hv = str(h.get("verb", ""))
                if hv in ("wait", "stop"):
                    tail_waits += 1
                else:
                    break
            if tail_waits >= 2:
                findings.append(
                    VerifierFinding("wait_spin_loop", 10.0, f"{tail_waits + 1} consecutive wait/stop turns", "loop")
                )

        # Semantic action-family churn (6+ turns cycling 2-3 families with no delta)
        if len(history) >= 5 and calls:
            fams = [_ACTION_FAMILY_MAP.get(str(h.get("verb", "")), "other") for h in history[-5:]]
            cur_fam = _ACTION_FAMILY_MAP.get(calls[0][0], "other")
            fams.append(cur_fam)
            progress_flags = [bool(h.get("progress")) for h in history[-5:]]
            if len(set(fams)) >= 2 and not any(progress_flags) and fams[-1] == fams[-3] and fams[-2] == fams[-4]:
                findings.append(
                    VerifierFinding("semantic_action_family_churn", 14.0, f"churn pattern {fams[-4:]}", "loop")
                )
        return findings

    def _run_rust_lookahead(
        self,
        act_lines: List[str],
        sandbox_sim: Any,
        base_snap: Any,
        target_pos: Optional[Sequence[int]],
        budget_ms: float,
    ) -> Tuple[float, str, bool]:
        """Run one safe sandboxed dry-run using `restore(base_snap)` (zero mutation of caller world)."""
        if sandbox_sim is None or base_snap is None or not act_lines or budget_ms < 0.25:
            return 0.0, "", False
        t0 = time.perf_counter()
        try:
            sandbox_sim.sim.restore(base_snap.sim)
            before_state = sandbox_sim.state()
            last_res = ""
            for ln in act_lines:
                if (time.perf_counter() - t0) * 1000.0 > budget_ms:
                    return 0.0, "budget_exceeded", False
                out_lines = sandbox_sim.do(ln)
                if out_lines:
                    last_res = out_lines[0]
            after_state = sandbox_sim.state()
            bonus = 0.0
            if last_res.startswith("<res> ok"):
                bonus += 6.0
            elif last_res.startswith("<res> partial"):
                bonus += 2.0
            elif last_res.startswith("<res> invalid"):
                bonus -= 100.0
            elif "died" in last_res:
                bonus -= 50.0
            elif last_res.startswith("<res> failed"):
                bonus -= 20.0
            # Small bonus for concrete position progress toward target or upward escape
            bp, ap = before_state.get("pos"), after_state.get("pos")
            if target_pos and bp and ap:
                d0 = math.dist(bp, target_pos)
                d1 = math.dist(ap, target_pos)
                if d1 < d0:
                    bonus += min(3.0, (d0 - d1) * 0.25)
            # HP safety penalty
            hp0, hp1 = float(before_state.get("hp", 20.0)), float(after_state.get("hp", 20.0))
            if hp1 < hp0:
                bonus -= min(10.0, (hp0 - hp1) * 1.5)
            return round(bonus, 3), last_res, True
        except Exception as exc:
            return -5.0, f"lookahead_err:{str(exc)[:40]}", False

    def verify_turn(
        self,
        candidate: str | Sequence[str],
        world_state: Optional[Dict[str, Any]] = None,
        *,
        obs_text: str = "",
        ctx: Optional[Dict[str, Any]] = None,
        history: Optional[Sequence[Dict[str, Any]]] = None,
        order_id: str = "default",
        sandbox_sim: Any = None,
        base_snap: Any = None,
        lookahead_target_pos: Optional[Sequence[int]] = None,
    ) -> VerifierResult:
        t0 = time.perf_counter()
        lines = _normalize_turn_lines(candidate)
        raw_text = "\n".join(lines)
        canon_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:16]
        ws = _merge_world_and_obs(world_state, obs_text)
        findings: List[VerifierFinding] = []
        bonuses: Dict[str, float] = {}
        fp_controls = 0
        calls: List[Tuple[str, Dict[str, Any]]] = []
        act_lines: List[str] = []

        if not lines:
            findings.append(VerifierFinding("dsl_empty_turn", 100.0, "empty candidate", "parse", hard_reject=True))
            return VerifierResult(False, 0.0, True, findings, {}, "", False, 0.0, 0, 0, canon_hash, 0)

        # (a) Strict full-turn DSL validity (turn order, cardinality, <eot>, ctx)
        if ctx is None:
            t_ok, t_err = _cached_parse_turn_no_ctx(raw_text)
        else:
            turn_res = dsl_parse.parse_turn(raw_text, ctx)
            t_ok, t_err = bool(turn_res.get("ok")), str(turn_res.get("error", "parse_error"))
        if not t_ok:
            findings.append(
                VerifierFinding(
                    "dsl_invalid",
                    100.0,
                    t_err[:96],
                    "parse",
                    hard_reject=True,
                )
            )

        # Segment-level checks (blueprint strict, refs vs <obs>, extract calls & say/think)
        say_think_segs: List[Tuple[str, str]] = []
        for ln in lines:
            bp_err = _check_blueprint_strict(ln)
            if bp_err is not None:
                code, detail, pen = bp_err
                findings.append(VerifierFinding(code, float(pen), detail, "parse", hard_reject=True))
            findings.extend(self._check_refs_against_obs(ln, ws))

            ok, _err, ast = _cached_parse_segment(ln)
            if not ok or not ast:
                continue
            seg = ast.get("seg")
            if seg in ("say", "think"):
                say_think_segs.append((seg, str(ast.get("text", ""))))
            elif seg == "act":
                act_lines.append(ln)
                calls.extend(_iter_calls(ast.get("stmt")))

        # Run existing V92Guardrail (tool_too_weak, durability_zero_risk, place/give/build, double_give, post_death, sterile_repeat_3x)
        v92_dec = self.v92.check_turn(lines, ws, order_id=order_id)
        seen_codes = {f.code for f in findings}
        for v in v92_dec.violations:
            if v.reason in ("dsl_invalid",) and "dsl_invalid" in seen_codes:
                continue
            hard = v.reason in (
                "dsl_invalid", "place_missing_item", "give_missing_item", "double_give",
                "tool_too_weak", "protected_zone_grief",
            )
            pen = 100.0 if v.reason == "dsl_invalid" else (30.0 if hard else 20.0)
            findings.append(VerifierFinding(v.reason, pen, v.detail, "v92_guard", hard_reject=hard))
            seen_codes.add(v.reason)

        # (b) Groundedness & FR/EN anti-hallucination scan
        pending_verbs = {v for v, _ in calls}
        for seg, txt in say_think_segs:
            sf, fp_c = self._scan_say_think_grounding(seg, txt, ws, pending_verbs)
            fp_controls += fp_c
            for f in sf:
                if f.code not in seen_codes:
                    findings.append(f)
                    seen_codes.add(f.code)

        # (c) Loop memory (A->B->A->B oscillation, wait-spin, family churn)
        for lf in self._check_loop_memory(calls, history, ws):
            if lf.code not in seen_codes:
                findings.append(lf)
                seen_codes.add(lf.code)

        # (d) Extended conservation & safety checks
        for cf in self._check_action_conservation_and_safety(calls, ws):
            if cf.code not in seen_codes:
                findings.append(cf)
                seen_codes.add(cf.code)

        # Soft bonuses
        if fp_controls > 0 and not any(f.pillar == "grounding" for f in findings):
            bonuses["fp_control_clean"] = min(4.0, 2.0 * fp_controls)
        if calls and not all(v in ("wait", "stop") for v, _ in calls):
            bonuses["progress_action"] = 4.0
        bonuses["parsimony"] = round(max(0.0, 2.0 - 0.15 * max(0, len(lines) - 2)), 3)

        # (e) Optional fast Rust World.clone()/restore() lookahead
        hard_rejected = any(f.hard_reject for f in findings)
        lookahead_bonus = 0.0
        lookahead_res = ""
        lookahead_used = False
        elapsed_so_far_ms = (time.perf_counter() - t0) * 1000.0
        rem_budget = min(self.lookahead_budget_ms, self.total_budget_ms - elapsed_so_far_ms)
        if not hard_rejected and sandbox_sim is not None and act_lines and rem_budget >= 0.25:
            lookahead_bonus, lookahead_res, lookahead_used = self._run_rust_lookahead(
                act_lines, sandbox_sim, base_snap, lookahead_target_pos, rem_budget
            )
            if lookahead_used:
                bonuses["rust_lookahead"] = lookahead_bonus
                if lookahead_res.startswith(("<res> invalid",)) or "died" in lookahead_res:
                    hard_rejected = True
                    findings.append(
                        VerifierFinding("lookahead_unsafe", 50.0, lookahead_res[:80], "lookahead", hard_reject=True)
                    )

        total_penalty = sum(f.penalty for f in findings)
        total_bonus = sum(bonuses.values())
        score = round(100.0 - total_penalty + total_bonus, 3)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        return VerifierResult(
            allowed=not hard_rejected and len(findings) == 0,
            score=score,
            hard_rejected=hard_rejected,
            findings=findings,
            bonuses=bonuses,
            lookahead_res=lookahead_res,
            lookahead_used=lookahead_used,
            elapsed_ms=elapsed_ms,
            segment_count=len(lines),
            char_len=len(raw_text),
            canonical_hash=canon_hash,
            fp_controls_triggered=fp_controls,
        )


def select_best_of_k_candidate(
    candidates: Sequence[str],
    world_state: Optional[Dict[str, Any]] = None,
    *,
    obs_text: str = "",
    ctx: Optional[Dict[str, Any]] = None,
    history: Optional[Sequence[Dict[str, Any]]] = None,
    order_id: str = "default",
    rust_world: Any = None,
    lookahead_target_pos: Optional[Sequence[int]] = None,
    verifier: Optional[PreExecVerifier] = None,
    total_budget_ms: float = 5.0,
) -> BestOfKResult:
    """Rerank K candidate turns deterministically under a strict latency budget."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    t0 = time.perf_counter()
    v = verifier or PreExecVerifier(total_budget_ms=total_budget_ms)

    # Reuse ONE Rust clone across all K candidates via restore(base_snap)!
    sandbox_sim = None
    base_snap = None
    if rust_world is not None:
        try:
            sandbox_sim = rust_world.clone()
            base_snap = rust_world.clone()
        except Exception:
            sandbox_sim = None
            base_snap = None

    per_cand_la_budget = max(0.3, min(1.8, (total_budget_ms * 0.55) / max(1, len(candidates))))
    reports: List[Tuple[int, str, VerifierResult]] = []
    any_la = False
    for idx, cand in enumerate(candidates):
        rem_ms = total_budget_ms - (time.perf_counter() - t0) * 1000.0
        use_la_sim = sandbox_sim if rem_ms >= 0.4 else None
        old_la = v.lookahead_budget_ms
        v.lookahead_budget_ms = min(old_la, per_cand_la_budget)
        try:
            rep = v.verify_turn(
                cand,
                world_state,
                obs_text=obs_text,
                ctx=ctx,
                history=history,
                order_id=order_id,
                sandbox_sim=use_la_sim,
                base_snap=base_snap,
                lookahead_target_pos=lookahead_target_pos,
            )
        finally:
            v.lookahead_budget_ms = old_la
        any_la = any_la or rep.lookahead_used
        reports.append((idx, cand, rep))

    def _sort_key(item: Tuple[int, str, VerifierResult]) -> Tuple[Any, ...]:
        idx, _cand, r = item
        grounding_viols = sum(1 for f in r.findings if f.pillar == "grounding")
        safety_viols = sum(1 for f in r.findings if f.pillar in ("safety", "conservation"))
        return (
            0 if r.allowed else 1,
            0 if not r.hard_rejected else 1,
            -r.score,
            grounding_viols,
            safety_viols,
            -r.bonuses.get("rust_lookahead", 0.0),
            -r.bonuses.get("progress_action", 0.0),
            r.segment_count,
            r.char_len,
            r.canonical_hash,
            idx,
        )

    ordered = sorted(reports, key=_sort_key)
    best_idx, best_cand, best_rep = ordered[0]
    ranked = [
        {
            "index": idx,
            "allowed": r.allowed,
            "hard_rejected": r.hard_rejected,
            "score": r.score,
            "findings": [f.code for f in r.findings],
            "lookahead_res": r.lookahead_res,
            "elapsed_ms": r.elapsed_ms,
        }
        for idx, _c, r in ordered
    ]
    return BestOfKResult(
        best_index=best_idx,
        best_candidate=best_cand,
        best_report=best_rep,
        ranked=ranked,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        lookahead_used=any_la,
    )


# ---------------------------------------------------------------------------
# 3. MicroNavController FSM & Rust-Verified `micro_nav_sft.jsonl` Generator
# ---------------------------------------------------------------------------


@dataclass
class MicroNavDecision:
    state: str
    act_line: str
    think_line: str
    say_line: Optional[str] = None
    escalation_step: int = 0
    reason: str = ""

    def to_turn(self) -> str:
        lines = [f"<think> {self.think_line}"]
        if self.say_line:
            lines.append(f"<say> {self.say_line}")
        lines.append(self.act_line)
        lines.append("<eot>")
        return "\n".join(lines)


class MicroNavController:
    """Deterministic 11-state micro-navigation & unstuck controller (M2X DSL v3).

    Handles:
      - `DROWNING_AIR_EMERGENCY` (underwater + low air -> `swim_up`)
      - `LAVA_FIRE_CACTUS_ESCAPE` (`in_lava`/`on_fire`/`cactus_adjacent` -> `water_bucket_save`/`extinguish`/`flee`)
      - `WATER_SHORE_ESCAPE` (stuck swimming on surface -> `seq[swim_up; goto shore]`)
      - `LOW_CEILING_CAVE` (`pillar_up` blocked at y+2 -> `dig` overhead or `ascend`)
      - `PIT_PILLAR` (trapped in pit + building blocks + headroom -> `pillar_up`)
      - `PIT_STAIRCASE` (trapped in pit + 0 blocks -> `ascend` staircase)
      - `RAVINE_BRIDGE` (gap ahead + blocks -> `bridge`, else detour)
      - `WALL_DETOUR` (wall/fence/log blocking direct goto -> detour or safe break)
      - `OSCILLATION_BREAK` (sliding window A->B->A->B loop -> switch heading / explore / escalate)
      - `NAV_GOTO` (default pathing)
      - `RECOVERY_FAILED` (escalation exhausted / hp <= 4 -> stop & ask/wait)
    """

    def __init__(self, *, window: int = 8, cooldown_turns: int = 4) -> None:
        self.window = max(4, int(window))
        self.cooldown_turns = max(1, int(cooldown_turns))
        self.pos_history: Deque[Tuple[int, int, int]] = deque(maxlen=self.window)
        self.escalation_level: int = 0
        self.cooldown: int = 0
        self._dir_idx: int = 0

    def reset(self) -> None:
        self.pos_history.clear()
        self.escalation_level = 0
        self.cooldown = 0
        self._dir_idx = 0

    def record_pos(self, pos: Sequence[int | float]) -> None:
        if len(pos) >= 3:
            self.pos_history.append((int(pos[0]), int(pos[1]), int(pos[2])))

    def _next_alt_dir(self) -> str:
        dirs = ("east", "north", "west", "south")
        d = dirs[self._dir_idx % 4]
        self._dir_idx += 1
        return d

    def _pick_building_block(self, inv: Dict[str, int]) -> Optional[str]:
        for b in ALL_BUILDING_BLOCKS:
            if int(inv.get(b, 0)) > 0:
                return b
        return None

    def step(self, obs_state: Dict[str, Any], *, target_pos: Optional[Sequence[int]] = None, lang: str = "fr") -> MicroNavDecision:
        pos = obs_state.get("pos") or [0, 64, 0]
        self.record_pos(pos)
        inv: Dict[str, int] = {str(k): int(v) for k, v in (obs_state.get("inv") or {}).items()}
        hp = float(obs_state.get("hp", 20.0))
        raw_air = float(obs_state.get("air", 20))
        air = raw_air / 15.0 if raw_air > 20.0 else raw_air
        in_water = bool(obs_state.get("in_water", False))
        in_lava = bool(obs_state.get("in_lava", False))
        on_fire = bool(obs_state.get("on_fire", False))
        cactus_adj = bool(obs_state.get("cactus_adjacent", False))
        ceiling_blocked = bool(obs_state.get("ceiling_blocked", False))
        pit_depth = int(obs_state.get("pit_depth", 0))
        wall_ahead = bool(obs_state.get("wall_ahead", False))
        safe_break_pos = obs_state.get("safe_break_pos")
        ravine_gap = int(obs_state.get("ravine_gap", 0))
        ravine_dir = str(obs_state.get("ravine_dir", "east"))
        shore_pos = obs_state.get("shore_pos")
        tgt = tuple(int(c) for c in target_pos) if target_pos and len(target_pos) == 3 else None

        if self.cooldown > 0:
            self.cooldown -= 1

        # 1. Critical drowning emergency (highest priority for air; M2X DSL air scale is 0..20)
        if in_water and air < 12:
            think = "air bas sous l'eau, je remonte direct a la surface" if lang == "fr" else "low air underwater, swimming straight up now"
            return MicroNavDecision(
                state="DROWNING_AIR_EMERGENCY",
                act_line="<act> swim_up expect: air>=12 in 15s",
                think_line=think,
                reason=f"in_water & air={air:.1f}",
            )

        # 2. Immediate lethal hazard escape (lava / fire / cactus)
        if in_lava or on_fire:
            if shore_pos:
                sx, sy, sz = (int(c) for c in shore_pos)
                act = f"<act> seq[extinguish; goto ({sx},{sy},{sz})] expect: !on_fire, hp>=~-4 in 15s"
            elif in_lava:
                act = "<act> seq[extinguish; flee lava dist=10] expect: !on_fire, !in_lava in 15s"
            else:
                act = "<act> extinguish expect: !on_fire in 10s"
            think = "je brule, j'eteins et je me degage du danger" if lang == "fr" else "on fire or in lava, extinguishing and backing out"
            return MicroNavDecision(state="LAVA_FIRE_CACTUS_ESCAPE", act_line=act, think_line=think, reason="lava_or_fire")

        if cactus_adj:
            alt_d = self._next_alt_dir()
            act = f"<act> explore dir={alt_d} radius=8 expect: hp>=~-1 in 12s"
            think = "cactus colle a moi, je m'ecarte sur le cote" if lang == "fr" else "cactus right next to me, sidestepping away"
            return MicroNavDecision(state="LAVA_FIRE_CACTUS_ESCAPE", act_line=act, think_line=think, reason="cactus_adjacent")

        # 3. Exhausted escalation or critically low HP
        if hp <= 4.0 and not in_water:
            think = "vie trop basse, je stoppe et je joue safe" if lang == "fr" else "hp critical, stopping to stay safe"
            return MicroNavDecision(
                state="RECOVERY_FAILED",
                act_line="<act> stop expect: ok in 5s",
                think_line=think,
                say_line="je suis low hp je stoppe 2s" if lang == "fr" else "low hp, holding position",
                escalation_step=self.escalation_level,
                reason=f"hp={hp}",
            )

        # 4. Water surface shore escape
        if in_water:
            if shore_pos:
                sx, sy, sz = (int(c) for c in shore_pos)
                act = f"<act> seq[swim_up; goto ({sx},{sy},{sz})] expect: !in_water in 25s"
            else:
                alt_d = self._next_alt_dir()
                act = f"<act> seq[swim_up; explore dir={alt_d} radius=16] expect: !in_water in 25s"
            think = "bloque dans l'eau, je nage vers la rive" if lang == "fr" else "stuck in water, swimming up and heading to shore"
            return MicroNavDecision(state="WATER_SHORE_ESCAPE", act_line=act, think_line=think, reason="in_water")

        # 5. Low ceiling blocking pillar_up
        if ceiling_blocked and pit_depth > 0:
            top_y = int(pos[1]) + pit_depth
            if tgt:
                tx, ty, tz = tgt
                act = f"<act> seq[dig ((~,~2,~),(~,~2,~)); ascend to_y={top_y}; goto ({tx},{ty},{tz})] expect: y>={top_y} in 35s"
            else:
                act = f"<act> seq[dig ((~,~2,~),(~,~2,~)); ascend to_y={top_y}] expect: y>={top_y} in 30s"
            think = "plafond bas au dessus, je casse y+2 puis j'escalade" if lang == "fr" else "low ceiling blocks pillar, digging overhead then ascending"
            return MicroNavDecision(state="LOW_CEILING_CAVE", act_line=act, think_line=think, reason="ceiling_blocked")

        # 6. Deep pit vertical climb (pillar if blocks available, else staircase ascend)
        if pit_depth >= 2:
            blk = self._pick_building_block(inv)
            top_y = int(pos[1]) + pit_depth
            if blk and int(inv.get(blk, 0)) >= pit_depth and not ceiling_blocked:
                act = f"<act> pillar_up {pit_depth} block={blk} expect: y>={top_y} in 20s"
                if tgt:
                    act = f"<act> seq[pillar_up {pit_depth} block={blk}; goto ({tgt[0]},{tgt[1]},{tgt[2]})] expect: y>={top_y} in 30s"
                think = f"coince dans un trou de {pit_depth}, je pillar avec {blk}" if lang == "fr" else f"stuck in {pit_depth}-deep pit, pillaring out with {blk}"
                return MicroNavDecision(state="PIT_PILLAR", act_line=act, think_line=think, reason=f"pit_depth={pit_depth}, blk={blk}")
            act = f"<act> ascend to_y={top_y} expect: y>={top_y} in 35s"
            think = "pas assez de blocs pour pillar, je fais un escalier" if lang == "fr" else "no blocks to pillar, digging staircase ascend out"
            return MicroNavDecision(state="PIT_STAIRCASE", act_line=act, think_line=think, reason=f"pit_depth={pit_depth}, no_blocks")

        # 7. Ravine / cliff bridge
        if ravine_gap > 0:
            blk = self._pick_building_block(inv)
            if blk and int(inv.get(blk, 0)) >= ravine_gap:
                act = f"<act> bridge {ravine_dir} {ravine_gap} block={blk} expect: ok in 20s"
                think = f"ravin devant ({ravine_gap} blocs), je bridge en {ravine_dir}" if lang == "fr" else f"gap ahead ({ravine_gap}), bridging {ravine_dir} with {blk}"
                return MicroNavDecision(state="RAVINE_BRIDGE", act_line=act, think_line=think, reason=f"ravine_gap={ravine_gap}")
            alt_d = self._next_alt_dir()
            act = f"<act> explore dir={alt_d} radius=16 expect: ok in 20s"
            think = "pas assez de blocs pour bridge, je contourne le ravin" if lang == "fr" else "not enough blocks to bridge, detouring around gap"
            return MicroNavDecision(state="WALL_DETOUR", act_line=act, think_line=think, reason="ravine_no_blocks")

        # 8. Oscillation breaker (sliding window A->B->A->B bounce)
        osc, bounces = _detect_oscillation(list(self.pos_history), window=self.window)
        if osc and self.cooldown == 0:
            self.escalation_level = min(4, self.escalation_level + 1)
            self.cooldown = self.cooldown_turns
            alt_d = self._next_alt_dir()
            if self.escalation_level >= 4:
                return MicroNavDecision(
                    state="RECOVERY_FAILED",
                    act_line="<act> stop expect: ok in 5s",
                    think_line="boucle impossible a casser, je stoppe et j'attends" if lang == "fr" else "oscillation ladder exhausted, stopping cleanly",
                    escalation_step=self.escalation_level,
                    reason=f"osc_exhausted:{bounces}",
                )
            blk = self._pick_building_block(inv)
            if self.escalation_level == 3 and blk and int(inv.get(blk, 0)) >= 2 and not ceiling_blocked:
                act = f"<act> seq[pillar_up 2 block={blk}; explore dir={alt_d} radius=12] expect: ok in 25s"
            else:
                act = f"<act> seq[stop; explore dir={alt_d} radius=16] expect: ok in 25s"
            think = f"je rebondis A-B ({bounces}x), je change de cap vers {alt_d}" if lang == "fr" else f"bouncing A-B ({bounces}x), breaking loop heading {alt_d}"
            return MicroNavDecision(
                state="OSCILLATION_BREAK",
                act_line=act,
                think_line=think,
                escalation_step=self.escalation_level,
                reason=f"osc_bounces={bounces}",
            )

        # 9. Wall / fence detour or safe break
        if wall_ahead:
            if safe_break_pos and len(safe_break_pos) == 3:
                bx, by, bz = (int(c) for c in safe_break_pos)
                if tgt:
                    act = f"<act> seq[break ({bx},{by},{bz}); goto ({tgt[0]},{tgt[1]},{tgt[2]})] expect: dist(({tgt[0]},{tgt[1]},{tgt[2]}))<4 in 30s"
                else:
                    act = f"<act> break ({bx},{by},{bz}) expect: ok in 15s"
                think = "barriere sur ma route, je casse le bloc safe et j'avance" if lang == "fr" else "barrier blocking path, breaking safe block and moving"
                return MicroNavDecision(state="WALL_DETOUR", act_line=act, think_line=think, reason="wall_safe_break")
            alt_d = self._next_alt_dir()
            act = f"<act> explore dir={alt_d} radius=14 expect: ok in 20s"
            think = "mur devant, je contourne par le cote" if lang == "fr" else "wall blocking path, detouring around"
            return MicroNavDecision(state="WALL_DETOUR", act_line=act, think_line=think, reason="wall_detour")

        # 10. Default navigation
        if tgt:
            tx, ty, tz = tgt
            return MicroNavDecision(
                state="NAV_GOTO",
                act_line=f"<act> goto ({tx},{ty},{tz}) expect: dist(({tx},{ty},{tz}))<3 in 30s",
                think_line="chemin libre, je vais vers la cible" if lang == "fr" else "path clear, heading to target",
                reason="default_goto",
            )
        return MicroNavDecision(
            state="NAV_GOTO",
            act_line="<act> explore radius=24 expect: ok in 25s",
            think_line="pas de cible precise, j'explore autour" if lang == "fr" else "no fixed target, exploring nearby",
            reason="default_explore",
        )


def _load_worker_briefs() -> Dict[str, List[Dict[str, Any]]]:
    """Load optional opencode FR/EN gamer briefs (oc_5 + oc_6), strictly sanitized."""
    by_bucket: Dict[str, List[Dict[str, Any]]] = {}
    for fname in ("oc_5_micronav_water_pit_briefs.json", "oc_6_micronav_obstacle_fence_briefs.json"):
        p = P9_OUT_DIR / fname
        if not p.exists():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for item in obj.get("briefs") or []:
            if not isinstance(item, dict):
                continue
            blob = json.dumps(item, ensure_ascii=False)
            if find_reserved_player_names(blob) or find_reserved_seeds_in_text(blob):
                continue
            b = str(item.get("bucket", "")).strip()
            think = str(item.get("think", "")).replace("<", "").replace("\r", " ").replace("\n", " ").strip()
            say = str(item.get("say", "")).replace("<", "").replace("\r", " ").replace("\n", " ").strip()
            chat = str(item.get("chat", "")).replace("<", "").replace("\r", " ").replace("\n", " ").strip()
            chat = re.sub(r"^[A-Za-z0-9_]{1,16}:\s*", "", chat)
            player = str(item.get("player", "")).strip()
            if player not in SAFE_TRAIN_PLAYERS:
                player = SAFE_TRAIN_PLAYERS[0]
            if b and think and chat:
                by_bucket.setdefault(b, []).append({
                    "lang": str(item.get("lang", "en")),
                    "player": player,
                    "chat": chat,
                    "think": think,
                    "say": say,
                })
    return by_bucket


def _clear_col(w: Any, x: int, y0: int, y1: int, z: int) -> None:
    w.setup(cmd="fill", **{"from": [x, y0, z], "to": [x, y1, z], "block": "air"})


def _build_micro_nav_scenario(
    bucket: str,
    seed: int,
    idx: int,
    rng: random.Random,
    brief_pool: Dict[str, List[Dict[str, Any]]],
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Construct, execute, and verify one micro-nav scenario in real Rust `sim/m2x.World`."""
    from m2x import World

    w = World(seed=seed)
    base_state = w.state()
    bx, by, bz = (int(c) for c in base_state["pos"])
    # Elevate to a clean deterministic build pad far from random cave lava/water issues when needed
    sy = max(66, by + 6)
    player = SAFE_TRAIN_PLAYERS[(seed + idx) % len(SAFE_TRAIN_PLAYERS)]
    lang = "fr" if (idx % 2 == 0) else "en"
    world_setup: List[Dict[str, Any]] = []
    act_line = ""
    think_line = ""
    say_line = ""
    chat_line = ""
    post_ok = False
    state_name = ""

    def do_setup(**cmd: Any) -> None:
        w.setup(**cmd)
        world_setup.append(cmd)

    # Pull optional worker brief phrasing when bucket matches
    alias_map = {
        "water_shore_escape": "water_shore_escape",
        "drowning_air_emergency": "drowning_air_emergency",
        "deep_pit_pillar": "deep_pit_pillar",
        "deep_pit_staircase": "deep_pit_staircase_no_blocks",
        "fence_wall_detour": "fence_wall_detour",
        "cliff_ravine_bridge": "cliff_ravine_bridge",
        "oscillation_breaker": "oscillation_breaker",
        "lava_fire_cactus_escape": "lava_cactus_hazard_escape",
        "low_ceiling_cave_escape": "low_ceiling_cave_escape",
    }
    b_list = brief_pool.get(alias_map.get(bucket, bucket)) or []
    picked_brief = b_list[idx % len(b_list)] if b_list else None
    if picked_brief:
        lang = picked_brief["lang"]
        player = picked_brief["player"]
        chat_line = picked_brief["chat"]
        think_line = picked_brief["think"]
        say_line = picked_brief["say"]

    # Flat safe platform baseline for reliable Rust geometry
    if bucket == "water_shore_escape":
        radius = rng.randint(3, 5)
        depth = rng.randint(1, 2)
        do_setup(cmd="fill", **{"from": [bx - radius - 3, sy - depth - 1, bz - radius - 3], "to": [bx + radius + 3, sy - 1, bz + radius + 3], "block": "grass_block"})
        do_setup(cmd="fill", **{"from": [bx - radius - 3, sy, bz - radius - 3], "to": [bx + radius + 3, sy + 6, bz + radius + 3], "block": "air"})
        do_setup(cmd="fill", **{"from": [bx - radius, sy - depth, bz - radius], "to": [bx + radius, sy, bz + radius], "block": "water"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="tp", pos=[bx, sy, bz])
        do_setup(cmd="hp", v=20.0)
        do_setup(cmd="food", v=20.0)
        dir_vec = [(1, 0), (-1, 0), (0, 1), (0, -1)][idx % 4]
        sx, sz = bx + dir_vec[0] * (radius + 2), bz + dir_vec[1] * (radius + 2)
        shore_y = sy
        do_setup(cmd="fill", **{"from": [sx - 1, shore_y - 1, sz - 1], "to": [sx + 1, shore_y - 1, sz + 1], "block": "grass_block"})
        do_setup(cmd="fill", **{"from": [sx - 1, shore_y, sz - 1], "to": [sx + 1, shore_y + 2, sz + 1], "block": "air"})
        ctrl = MicroNavController()
        dec = ctrl.step({"pos": [bx, sy, bz], "in_water": True, "air": 20, "inv": {}, "shore_pos": [sx, shore_y, sz]}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or (f"sors de l'eau et rejoins ({sx},{shore_y},{sz})" if lang == "fr" else f"get out of the water to ({sx},{shore_y},{sz})")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        ap = after["pos"]
        post_ok = (
            res_lines
            and res_lines[0].startswith("<res> ok")
            and w.sim.block(ap[0], ap[1], ap[2]) != "water"
            and math.dist(ap, [sx, shore_y, sz]) <= 3.5
            and after["hp"] > 0
        )

    elif bucket == "drowning_air_emergency":
        depth = rng.randint(3, 8)
        do_setup(cmd="fill", **{"from": [bx - 2, sy - depth - 1, bz - 2], "to": [bx + 2, sy - depth - 1, bz + 2], "block": "stone"})
        do_setup(cmd="fill", **{"from": [bx - 2, sy - depth, bz - 2], "to": [bx + 2, sy, bz + 2], "block": "water"})
        do_setup(cmd="fill", **{"from": [bx - 2, sy + 1, bz - 2], "to": [bx + 2, sy + 6, bz + 2], "block": "air"})
        do_setup(cmd="clear_inv")
        start_y = sy - depth + 1
        do_setup(cmd="tp", pos=[bx, start_y, bz])
        do_setup(cmd="hp", v=float(rng.randint(12, 20)))
        ctrl = MicroNavController()
        dec = ctrl.step({"pos": [bx, start_y, bz], "in_water": True, "air": rng.randint(2, 10), "inv": {}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or ("remonte vite t'as plus d'air !" if lang == "fr" else "swim up fast, air is low!")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        ap = after["pos"]
        post_ok = (
            res_lines
            and res_lines[0].startswith("<res> ok")
            and ap[1] >= sy
            and w.sim.block(ap[0], ap[1] + 1, ap[2]) != "water"
            and after["hp"] > 0
        )

    elif bucket == "deep_pit_pillar":
        depth = rng.randint(2, 5)
        blk = rng.choice(["cobblestone", "dirt", "oak_planks", "spruce_planks", "stone"])
        give_n = depth + rng.randint(1, 5)
        do_setup(cmd="fill", **{"from": [bx - 4, sy - depth - 1, bz - 4], "to": [bx + 4, sy - 1, bz + 4], "block": "stone"})
        do_setup(cmd="fill", **{"from": [bx - 4, sy, bz - 4], "to": [bx + 4, sy + 6, bz + 4], "block": "air"})
        pit_r = 0 if (idx % 3 == 0) else 1
        do_setup(cmd="fill", **{"from": [bx - pit_r, sy - depth, bz - pit_r], "to": [bx + pit_r, sy - 1, bz + pit_r], "block": "air"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="give", item=blk, n=give_n)
        start_y = sy - depth
        do_setup(cmd="tp", pos=[bx, start_y, bz])
        ctrl = MicroNavController()
        dec = ctrl.step({"pos": [bx, start_y, bz], "pit_depth": depth, "inv": {blk: give_n}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or (f"sors du trou de {depth} blocs" if lang == "fr" else f"climb out of this {depth}-block pit")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        post_ok = (
            res_lines
            and res_lines[0].startswith("<res> ok")
            and after["pos"][1] >= sy
            and int(after["inv"].get(blk, 0)) == give_n - depth
            and after["hp"] > 0
        )

    elif bucket == "deep_pit_staircase":
        depth = rng.randint(2, 4)
        do_setup(cmd="fill", **{"from": [bx - 6, sy - depth - 1, bz - 8], "to": [bx + 6, sy - 1, bz + 6], "block": "dirt"})
        do_setup(cmd="fill", **{"from": [bx - 6, sy, bz - 8], "to": [bx + 6, sy + 6, bz + 6], "block": "air"})
        # 1x1 tight pit so (bx, start_y, bz-1) is solid dirt for staircase ascend!
        do_setup(cmd="fill", **{"from": [bx, sy - depth, bz], "to": [bx, sy - 1, bz], "block": "air"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="give", item="wooden_pickaxe", n=1)
        start_y = sy - depth
        do_setup(cmd="tp", pos=[bx, start_y, bz])
        ctrl = MicroNavController()
        dec = ctrl.step({"pos": [bx, start_y, bz], "pit_depth": depth, "inv": {"wooden_pickaxe": 1}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or ("j'ai pas de blocs, remonte en escalier" if lang == "fr" else "no blocks left, dig a staircase up")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        post_ok = res_lines and res_lines[0].startswith("<res> ok") and after["pos"][1] >= sy and after["hp"] > 0

    elif bucket == "fence_wall_detour":
        wall_blk = rng.choice(["cobblestone", "oak_fence", "oak_planks", "stone_bricks"])
        half_len = rng.randint(2, 4)
        wall_h = rng.randint(2, 3)
        do_setup(cmd="fill", **{"from": [bx - half_len - 4, sy - 1, bz - 4], "to": [bx + half_len + 4, sy - 1, bz + 6], "block": "grass_block"})
        do_setup(cmd="fill", **{"from": [bx - half_len - 4, sy, bz - 4], "to": [bx + half_len + 4, sy + 6, bz + 6], "block": "air"})
        do_setup(cmd="fill", **{"from": [bx - half_len, sy, bz + 2], "to": [bx + half_len, sy + wall_h - 1, bz + 2], "block": wall_blk})
        do_setup(cmd="clear_inv")
        do_setup(cmd="give", item="iron_pickaxe", n=1)
        do_setup(cmd="tp", pos=[bx, sy, bz])
        gx, gy, gz = bx, sy, bz + 4
        safe_break = (idx % 3 == 0) and wall_blk in ("oak_fence", "oak_planks", "cobblestone")
        ctrl = MicroNavController()
        if safe_break:
            dec = ctrl.step({"pos": [bx, sy, bz], "wall_ahead": True, "safe_break_pos": [bx, sy, bz + 2], "inv": {"iron_pickaxe": 1}}, target_pos=[gx, gy, gz], lang=lang)
            act_line = dec.act_line
            state_name = dec.state
            think_line = think_line or dec.think_line
        else:
            state_name = "WALL_DETOUR"
            act_line = f"<act> goto ({gx},{gy},{gz}) expect: dist(({gx},{gy},{gz}))<3 in 25s"
            think_line = think_line or ("un mur bloque la ligne droite, je contourne" if lang == "fr" else "wall blocks direct line, detouring around")
        chat_line = chat_line or (f"passe derriere le mur en ({gx},{gy},{gz})" if lang == "fr" else f"get behind the wall to ({gx},{gy},{gz})")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        post_ok = res_lines and res_lines[0].startswith("<res> ok") and math.dist(after["pos"], [gx, gy, gz]) <= 3.5 and after["hp"] > 0

    elif bucket == "cliff_ravine_bridge":
        gap = rng.randint(2, 5)
        blk = rng.choice(["cobblestone", "oak_planks", "spruce_planks", "dirt"])
        give_n = gap + rng.randint(1, 5)
        bdir, (dx, dz) = [("east", (1, 0)), ("north", (0, -1)), ("west", (-1, 0)), ("south", (0, 1))][idx % 4]
        do_setup(cmd="fill", **{"from": [bx - 8, sy - 6, bz - 8], "to": [bx + 8, sy + 5, bz + 8], "block": "air"})
        # Near ledge + far ledge separated by `gap` air blocks (bx+1 edge -> fx-1 edge)
        do_setup(cmd="fill", **{"from": [bx - 1, sy - 1, bz - 1], "to": [bx + 1, sy - 1, bz + 1], "block": "stone"})
        fx, fz = bx + dx * (gap + 3), bz + dz * (gap + 3)
        do_setup(cmd="fill", **{"from": [fx - 1, sy - 1, fz - 1], "to": [fx + 1, sy - 1, fz + 1], "block": "stone"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="give", item=blk, n=give_n)
        do_setup(cmd="tp", pos=[bx, sy, bz])
        ctrl = MicroNavController()
        dec = ctrl.step({"pos": [bx, sy, bz], "ravine_gap": gap, "ravine_dir": bdir, "inv": {blk: give_n}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or (f"fais un pont de {gap} blocs vers {bdir}" if lang == "fr" else f"bridge {gap} blocks {bdir} over the ravine")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        moved = abs(after["pos"][0] - bx) + abs(after["pos"][2] - bz)
        post_ok = res_lines and res_lines[0].startswith("<res> ok") and moved >= gap and int(after["inv"].get(blk, 0)) <= give_n - 1 and after["hp"] > 0

    elif bucket == "oscillation_breaker":
        do_setup(cmd="fill", **{"from": [bx - 22, sy - 1, bz - 22], "to": [bx + 22, sy - 1, bz + 22], "block": "grass_block"})
        do_setup(cmd="fill", **{"from": [bx - 22, sy, bz - 22], "to": [bx + 22, sy + 5, bz + 22], "block": "air"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="tp", pos=[bx, sy, bz])
        ctrl = MicroNavController()
        for p_osc in ([bx, sy, bz], [bx + 1, sy, bz], [bx, sy, bz], [bx + 1, sy, bz]):
            ctrl.record_pos(p_osc)
        dec = ctrl.step({"pos": [bx, sy, bz], "inv": {}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or ("t'arretes de tourner en rond A-B, change de cap" if lang == "fr" else "stop bouncing back and forth, break the loop")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        moved = abs(after["pos"][0] - bx) + abs(after["pos"][2] - bz)
        post_ok = state_name == "OSCILLATION_BREAK" and res_lines and res_lines[0].startswith("<res> ok") and moved >= 3 and after["hp"] > 0

    elif bucket == "lava_fire_cactus_escape":
        variant = idx % 3
        do_setup(cmd="fill", **{"from": [bx - 12, sy - 1, bz - 12], "to": [bx + 12, sy - 1, bz + 12], "block": "stone"})
        do_setup(cmd="fill", **{"from": [bx - 12, sy, bz - 12], "to": [bx + 12, sy + 5, bz + 12], "block": "air"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="hp", v=18.0)
        do_setup(cmd="tp", pos=[bx, sy, bz])
        ctrl = MicroNavController()
        if variant == 0:
            do_setup(cmd="give", item="water_bucket", n=1)
            do_setup(cmd="fire", seconds=6.0)
            do_setup(cmd="setblock", pos=[bx + 1, sy, bz], block="lava")
            dec = ctrl.step({"pos": [bx, sy, bz], "on_fire": True, "inv": {"water_bucket": 1}}, lang=lang)
        elif variant == 1:
            # No bucket in inv: jump into adjacent water pond to extinguish fire and step out!
            do_setup(cmd="fill", **{"from": [bx - 6, sy - 2, bz - 1], "to": [bx - 4, sy - 1, bz + 1], "block": "stone"})
            do_setup(cmd="fill", **{"from": [bx - 6, sy - 1, bz - 1], "to": [bx - 4, sy - 1, bz + 1], "block": "water"})
            do_setup(cmd="give", item="water_bucket", n=1)
            do_setup(cmd="fire", seconds=5.0)
            do_setup(cmd="setblock", pos=[bx + 1, sy, bz], block="lava")
            dec = ctrl.step({"pos": [bx, sy, bz], "on_fire": True, "shore_pos": [bx - 5, sy, bz], "inv": {"water_bucket": 1}}, lang=lang)
        else:
            do_setup(cmd="setblock", pos=[bx + 1, sy, bz], block="cactus")
            dec = ctrl.step({"pos": [bx, sy, bz], "cactus_adjacent": True, "inv": {}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or ("attention lave/cactus, degage vite !" if lang == "fr" else "hazard right there, get clear fast!")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        post_ok = res_lines and res_lines[0].startswith("<res> ok") and after["fire"] <= 0.1 and after["hp"] > 0

    elif bucket == "low_ceiling_cave_escape":
        depth = rng.randint(2, 3)
        do_setup(cmd="fill", **{"from": [bx - 5, sy - depth - 1, bz - 8], "to": [bx + 5, sy + 1, bz + 5], "block": "stone"})
        # Tight 1x1x2 cave chamber so (bx, start_y, bz-1) is solid stone for ascend staircase!
        do_setup(cmd="fill", **{"from": [bx, sy - depth, bz], "to": [bx, sy - depth + 1, bz], "block": "air"})
        do_setup(cmd="fill", **{"from": [bx - 5, sy + 2, bz - 8], "to": [bx + 5, sy + 7, bz + 5], "block": "air"})
        do_setup(cmd="clear_inv")
        do_setup(cmd="give", item="iron_pickaxe", n=1)
        start_y = sy - depth
        do_setup(cmd="tp", pos=[bx, start_y, bz])
        top_y = sy + 2
        ctrl = MicroNavController()
        dec = ctrl.step({"pos": [bx, start_y, bz], "ceiling_blocked": True, "pit_depth": depth + 2, "inv": {"iron_pickaxe": 1}}, lang=lang)
        state_name = dec.state
        act_line = dec.act_line
        think_line = think_line or dec.think_line
        chat_line = chat_line or ("plafond bas bloque pillar, casse au dessus et sors" if lang == "fr" else "ceiling blocks pillaring, dig overhead and get out")
        obs_before = w.obs()
        res_lines = w.do(act_line)
        after = w.state()
        post_ok = res_lines and res_lines[0].startswith("<res> ok") and after["pos"][1] >= top_y and after["hp"] > 0

    elif bucket == "composite_chain":
        depth = rng.randint(2, 3)
        blk = rng.choice(["cobblestone", "oak_planks", "dirt"])
        give_n = depth + 4
        if idx % 2 == 0:
            # Flooded pit -> swim_up then pillar_up out!
            do_setup(cmd="fill", **{"from": [bx - 3, sy - depth - 1, bz - 3], "to": [bx + 3, sy - 1, bz + 3], "block": "stone"})
            do_setup(cmd="fill", **{"from": [bx - 3, sy, bz - 3], "to": [bx + 3, sy + 6, bz + 3], "block": "air"})
            do_setup(cmd="fill", **{"from": [bx - 1, sy - depth, bz - 1], "to": [bx + 1, sy - depth, bz + 1], "block": "water"})
            do_setup(cmd="fill", **{"from": [bx - 1, sy - depth + 1, bz - 1], "to": [bx + 1, sy - 1, bz + 1], "block": "air"})
            do_setup(cmd="clear_inv")
            do_setup(cmd="give", item=blk, n=give_n)
            do_setup(cmd="tp", pos=[bx, sy - depth, bz])
            state_name = "COMPOSITE_WATER_PIT"
            act_line = f"<act> seq[swim_up; pillar_up {depth} block={blk}] expect: y>={sy}, !in_water in 30s"
            think_line = "dans un trou inonde, je remonte et je pillar pour sortir" if lang == "fr" else "flooded pit, swimming up then pillaring out"
            chat_line = "sors de la flotte et remonte du trou" if lang == "fr" else "swim out and climb from the pit"
            obs_before = w.obs()
            res_lines = w.do(act_line)
            after = w.state()
            post_ok = res_lines and res_lines[0].startswith("<res> ok") and after["pos"][1] >= sy and after["hp"] > 0
        else:
            # On fire behind a wall -> extinguish then goto safe spot!
            do_setup(cmd="fill", **{"from": [bx - 6, sy - 1, bz - 6], "to": [bx + 6, sy - 1, bz + 6], "block": "stone"})
            do_setup(cmd="fill", **{"from": [bx - 6, sy, bz - 6], "to": [bx + 6, sy + 5, bz + 6], "block": "air"})
            do_setup(cmd="fill", **{"from": [bx - 2, sy, bz + 2], "to": [bx + 2, sy + 2, bz + 2], "block": "cobblestone"})
            do_setup(cmd="clear_inv")
            do_setup(cmd="give", item="water_bucket", n=1)
            do_setup(cmd="hp", v=18.0)
            do_setup(cmd="fire", seconds=5.0)
            do_setup(cmd="tp", pos=[bx, sy, bz])
            gx, gy, gz = bx, sy, bz + 4
            state_name = "COMPOSITE_FIRE_WALL"
            act_line = f"<act> seq[extinguish; goto ({gx},{gy},{gz})] expect: !on_fire, dist(({gx},{gy},{gz}))<3 in 30s"
            think_line = "en feu devant un mur, j'eteins et je contourne" if lang == "fr" else "on fire facing a wall, extinguishing and detouring"
            chat_line = f"eteins toi et rejoins ({gx},{gy},{gz})" if lang == "fr" else f"put out the fire and reach ({gx},{gy},{gz})"
            obs_before = w.obs()
            res_lines = w.do(act_line)
            after = w.state()
            post_ok = res_lines and res_lines[0].startswith("<res> ok") and after["fire"] <= 0.1 and math.dist(after["pos"], [gx, gy, gz]) <= 3.5 and after["hp"] > 0
    else:
        return False, None

    if not post_ok:
        return False, None

    turn_lines = [f"<think> {think_line}"]
    if say_line and len(say_line) <= 160 and (idx % 3 == 0):
        # Verify the brief's say line passes anti-hallucination verifier cleanly (no false qty/hp claims)
        cand_say = f"<say> {say_line}"
        v_tmp = PreExecVerifier().verify_turn([cand_say, act_line, "<eot>"], {}, obs_text=obs_before)
        if v_tmp.allowed:
            turn_lines.append(cand_say)
    turn_lines.append(act_line)
    turn_lines.append("<eot>")
    completion = "\n".join(turn_lines)
    prompt = f"{obs_before}\n<chat {player}> {chat_line}"
    stream = [obs_before, f"<chat {player}> {chat_line}", *turn_lines, *res_lines]

    return True, {
        "id": f"v10_p9_mnav_{bucket}_{idx:03d}_s{seed}",
        "pillar": "p9_micro_nav",
        "bucket": bucket,
        "fsm_state": state_name,
        "lang": lang,
        "seed": seed,
        "player": player,
        "prompt": prompt,
        "completion": completion,
        "act_line": act_line,
        "res_lines": res_lines,
        "world_setup": world_setup,
        "stream": stream,
        "rust_verified": True,
    }


DEFAULT_BUCKET_QUOTAS: Dict[str, int] = {
    "water_shore_escape": 60,
    "drowning_air_emergency": 60,
    "deep_pit_pillar": 60,
    "deep_pit_staircase": 60,
    "fence_wall_detour": 60,
    "cliff_ravine_bridge": 60,
    "oscillation_breaker": 60,
    "lava_fire_cactus_escape": 60,
    "low_ceiling_cave_escape": 50,
    "composite_chain": 30,
}


def generate_micro_nav_sft(
    *,
    quotas: Optional[Dict[str, int]] = None,
    seed_start: int = P9_SEED_MIN,
    out_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate Rust-verified `micro_nav_sft.jsonl` strictly inside seeds `1590000..1599999`."""
    quotas = dict(quotas or DEFAULT_BUCKET_QUOTAS)
    if seed_start < P9_SEED_MIN or seed_start > P9_SEED_MAX:
        raise ValueError(f"seed_start {seed_start} outside Pillar 9 band {P9_SEED_MIN}..{P9_SEED_MAX}")

    rng = random.Random(20261226)
    brief_pool = _load_worker_briefs()
    records: List[Dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    bucket_attempts: Counter[str] = Counter()
    cur_seed = seed_start

    for bucket, target in quotas.items():
        idx = 0
        max_attempts = target * 12
        while bucket_counts[bucket] < target and bucket_attempts[bucket] < max_attempts:
            if cur_seed > P9_SEED_MAX:
                raise RuntimeError("Exhausted Pillar 9 seed band 1590000..1599999")
            seed = cur_seed
            cur_seed += 1
            bucket_attempts[bucket] += 1
            ok, rec = _build_micro_nav_scenario(bucket, seed, idx, rng, brief_pool)
            if ok and rec is not None:
                # Strict seed & player guard
                assert P9_SEED_MIN <= rec["seed"] <= P9_SEED_MAX
                assert rec["player"] in SAFE_TRAIN_PLAYERS
                records.append(rec)
                bucket_counts[bucket] += 1
                idx += 1

    # Gate 1: Node dsl/parse.js batch check on ALL completions!
    js_results = validate_turns_with_parse_js([r["completion"] for r in records])
    js_ok_count = sum(1 for r in js_results if r["ok"])
    clean_records = [rec for rec, jr in zip(records, js_results) if jr["ok"]]

    # Gate 2: DecontaminationIndex (0 leaks verified!)
    d_idx = DecontaminationIndex(root=ROOT)
    accepted, quarantined, decontam_rep = d_idx.admit_corpus(clean_records, deduplicate=False)
    bench_leaks = sum(
        cnt for reason, cnt in decontam_rep["reason_counts"].items() if not reason.startswith("intra_corpus_")
    )
    if bench_leaks > 0:
        raise RuntimeError(f"Decontamination leak detected in micro_nav_sft: {decontam_rep['reason_counts']}")

    # Save JSONL
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in accepted:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "total_records": len(accepted),
        "raw_rust_verified": len(records),
        "parse_js_ok": js_ok_count,
        "parse_js_errors": len(records) - js_ok_count,
        "quarantined_decontam": len(quarantined),
        "bench_leaks": bench_leaks,
        "seed_min_used": min((r["seed"] for r in accepted), default=0),
        "seed_max_used": max((r["seed"] for r in accepted), default=0),
        "bucket_counts": dict(bucket_counts),
        "bucket_attempts": dict(bucket_attempts),
        "lang_counts": dict(Counter(r["lang"] for r in accepted)),
        "players_used": sorted({r["player"] for r in accepted}),
    }
    return accepted, summary


def build_ttc_specs(gbnf_validation: Dict[str, Any], gbnf_xval: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble deployable `llama-server` TTC & harness specification (`ttc_specs.json`)."""
    return {
        "schema_version": "omega_v10_p9_ttc_specs_v1",
        "gbnf": {
            "path": "data/omega_v10/p9/m2x_dsl.gbnf",
            "llama_server_flag": "--grammar-file data/omega_v10/p9/m2x_dsl.gbnf",
            "turn_format_default": "line",
            "turn_format_optional": "xml",
            "dsl_symbols_covered": gbnf_validation["dsl_symbols_covered"],
            "dsl_symbols_total": gbnf_validation["dsl_symbols_total"],
            "rule_count": gbnf_validation["rule_count"],
            "bytes": gbnf_validation["bytes"],
            "fixes_vs_legacy_gbnf_py": [
                "include_deprecated=True toggle emits v-chop (93/93 symbols)",
                "repeat(1..1000) matches parse.js upper bound 1000 (was 999)",
                "line forbids whitespace-only <think>/<say> strings",
                "line and t-text forbid \\r control chars",
                "num-c supports positive relative ~N in addition to ~-N/+N/-N",
                "name excludes stopHere() reserved keywords 'else' and 'until'",
                "args_expr honors req_kw mandatory keywords",
                "shared n-target and n-prefer rules avoid duplicating ~2700 vocabulary words",
                "optional turn_format='xml' supports <think>...</think><act>...</act><say>...</say>",
            ],
            "cfg_vs_verifier_boundary": [
                "blueprint duplicate palette keys (a=stone a=dirt)",
                "blueprint layer row width == size.x, row count == size.z, char membership in palette",
                "blueprint wall/floor same y and coord bounds inside size=(x,y,z)",
                "sheet ref bounds ($b/$e/$c) and live player allowlist",
                "semantic conservation/safety (tool tiers, mats, fuel, crafting table, dig-down, liquid)",
            ],
            "cross_validation": gbnf_xval,
        },
        "pre_exec_verifier": {
            "target_latency_ms": 5.0,
            "latency_budget_ms": {
                "parse_validate_dsl": 0.4,
                "obs_index_build": 0.3,
                "obs_grounding_check": 0.8,
                "say_think_antihallucination_scan": 0.6,
                "anti_repeat_loop_memory": 0.3,
                "safety_conservation_check": 0.5,
                "rust_lookahead_dry_run": 1.8,
                "candidate_sort_tiebreak": 0.3,
            },
            "scoring_pillars": [
                "dsl_parse_validity (hard reject -100, blueprint strict, obs refs)",
                "obs_grounding_and_antihallucination (FR/EN, FP-controls-first, post-death, sighting, completion, hp/food)",
                "anti_repeat_loop_memory (sterile_repeat_3x, A->B->A->B oscillation, wait-spin, family churn)",
                "conservation_and_safety (double-give in turn, smelt fuel/input, 3x3 table, pillar/bridge blocks, dig-down, liquid overhead)",
                "rust_world_clone_restore_lookahead (single CoW clone reused via restore(), wall-clock capped)",
            ],
            "recommended_best_of_k": {"k": 4, "temperature": 0.5, "top_p": 0.9, "grammar_constrained": True},
        },
        "micro_nav": {
            "controller_class": "omega_v7.v10_p9_ttc_and_harness.MicroNavController",
            "states": [
                "DROWNING_AIR_EMERGENCY",
                "LAVA_FIRE_CACTUS_ESCAPE",
                "RECOVERY_FAILED",
                "WATER_SHORE_ESCAPE",
                "LOW_CEILING_CAVE",
                "PIT_PILLAR",
                "PIT_STAIRCASE",
                "RAVINE_BRIDGE",
                "OSCILLATION_BREAK",
                "WALL_DETOUR",
                "NAV_GOTO",
            ],
            "oscillation_detector": {"window": 8, "bounce_rule": "d_back<=1 & d_step>=1 >=2x & net_disp<=2", "cooldown_turns": 4},
            "dataset_path": "data/omega_v10/p9/micro_nav_sft.jsonl",
            "seed_band": [P9_SEED_MIN, P9_SEED_MAX],
            "players": list(SAFE_TRAIN_PLAYERS),
        },
    }


def benchmark_verifier_latency(iterations: int = 100) -> Dict[str, float]:
    """Measure p50/p95/mean latency of `PreExecVerifier.verify_turn` & `select_best_of_k_candidate`."""
    verifier = PreExecVerifier()
    obs = (
        "<obs>\nt 1d 08:00 day ; pos (10,64,10) plains sky ; light 15\n"
        "body hp 14/20 food 18/20 sat 4 armor 0 air ok ; held iron_pickaxe ; worn -/-/-/\n"
        "inv cobblestone 12, iron_ingot 2, coal 3, bread 2, iron_pickaxe 1 ; free 31/36\n"
        "blocks\n$b0 iron_ore 4m E (14,64,10) x2\n$b1 crafting_table 2m N (10,64,8)\n"
        "entities\n$e0 pig 6m W adult\nchests\n</obs>"
    )
    ws = {"inv": {"cobblestone": 12, "iron_ingot": 2, "coal": 3, "bread": 2, "iron_pickaxe": 1}, "hp": 14, "food": 18, "pos": [10, 64, 10]}
    cands = [
        "<think> j'ai 99 diamants\n<say> j'ai 99 diamants\n<act> mine iron_ore expect: have(raw_iron)>=+1 in 25s\n<eot>",
        "<think> j'ai pas encore de diamants, je mine le fer $b0\n<say> je mine le fer maintenant\n<act> mine $b0 expect: have(raw_iron)>=+1 in 25s\n<eot>",
        "<think> wait\n<act> wait 5s expect: ok in 5s\n<eot>",
        "<think> bad\n<act> give #player.Noan bread n=10 expect: ok in 10s\n<eot>",
    ]
    single_ms: List[float] = []
    bok_ms: List[float] = []
    for _ in range(iterations):
        r = verifier.verify_turn(cands[1], ws, obs_text=obs)
        single_ms.append(r.elapsed_ms)
        b = select_best_of_k_candidate(cands, ws, obs_text=obs)
        bok_ms.append(b.elapsed_ms)
    single_ms.sort()
    bok_ms.sort()
    return {
        "iterations": iterations,
        "single_p50_ms": round(single_ms[len(single_ms) // 2], 4),
        "single_p95_ms": round(single_ms[min(len(single_ms) - 1, int(len(single_ms) * 0.95))], 4),
        "single_mean_ms": round(sum(single_ms) / len(single_ms), 4),
        "best_of_4_p50_ms": round(bok_ms[len(bok_ms) // 2], 4),
        "best_of_4_p95_ms": round(bok_ms[min(len(bok_ms) - 1, int(len(bok_ms) * 0.95))], 4),
        "best_of_4_mean_ms": round(sum(bok_ms) / len(bok_ms), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v10 Pillar 9 builder.")
    ap.add_argument("--build-all", action="store_true")
    ap.add_argument("--out-dir", default=str(P9_OUT_DIR))
    ap.add_argument("--skip-gbnf-xval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exact GBNF grammar (93/93 DSL symbols)
    t0 = time.monotonic()
    grammar_text = build_m2x_dsl_gbnf(ctx=None, mode="any", turn_format="line", include_deprecated=True)
    gbnf_path = out_dir / "m2x_dsl.gbnf"
    gbnf_path.write_text(grammar_text, encoding="utf-8")
    gbnf_val = validate_gbnf_syntax(grammar_text)
    if not gbnf_val["ok"] or gbnf_val["dsl_symbols_covered"] != 93:
        raise RuntimeError(f"GBNF validation failed: {gbnf_val}")

    # Cross-validate against Node dsl/parse.js + Python GBNF recognizer
    gbnf_xval = cross_validate_gbnf_and_parse_js(grammar_text, include_full_check=not args.skip_gbnf_xval)
    if not gbnf_xval["ok"]:
        raise RuntimeError(f"GBNF cross-validation failed: {gbnf_xval}")
    print(f"[p9] GBNF ok: {gbnf_val['dsl_symbols_covered']}/93 symbols, {gbnf_val['rule_count']} rules, {gbnf_val['bytes']} B, xval={gbnf_xval['parse_js_ok']}/{gbnf_xval['valid_turns_tested']} parse.js", flush=True)

    # 2. PreExecVerifier latency benchmark
    lat = benchmark_verifier_latency(iterations=80)
    print(f"[p9] Verifier latency: single p50={lat['single_p50_ms']}ms p95={lat['single_p95_ms']}ms | best-of-4 p50={lat['best_of_4_p50_ms']}ms p95={lat['best_of_4_p95_ms']}ms", flush=True)

    # 3. Rust-verified micro_nav_sft.jsonl (>= 500 records)
    sft_path = out_dir / "micro_nav_sft.jsonl"
    records, sft_rep = generate_micro_nav_sft(out_path=sft_path)
    print(f"[p9] micro_nav_sft.jsonl: {sft_rep['total_records']} Rust-verified records, parse_js={sft_rep['parse_js_ok']}/{sft_rep['raw_rust_verified']}, leaks={sft_rep['bench_leaks']}", flush=True)

    # 4. Write ttc_specs.json & report.json
    specs = build_ttc_specs(gbnf_val, gbnf_xval)
    (out_dir / "ttc_specs.json").write_text(json.dumps(specs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = {
        "schema_version": "omega_v10_p9_report_v1",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gbnf_validation": gbnf_val,
        "gbnf_cross_validation": gbnf_xval,
        "verifier_latency_ms": lat,
        "micro_nav_sft": sft_rep,
        "outputs": {
            "gbnf": str(gbnf_path),
            "micro_nav_sft": str(sft_path),
            "ttc_specs": str(out_dir / "ttc_specs.json"),
            "report": str(out_dir / "report.json"),
            "cli_audit": str(out_dir / "cli_audit.json"),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[p9] DONE in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
