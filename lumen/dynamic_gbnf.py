"""M2X-LUMEN Squad S3 — Dynamic State-Aware GBNF Compiler (< 0.2 ms target).

Compiles a state-conditioned M2X DSL v3 GBNF grammar (llama.cpp `--grammar` compliant)
in sub-0.2 ms by precompiling all static catalog/Minecraft vocabulary tries once at import
time and substituting only the compact state-dependent rules per turn:

  - Restricts `give`, `drop`, `equip`, and `use` item tokens to real `owned_items`
    (with safe `"__none__"` sentinel and disabled `give`/`drop`/`equip` branches in
    `call` when inventory is empty -> zero phantom gifts or drops).
  - Restricts `give` recipient players to real `authorized_players` (if marked) or
    `nearby_players` (with safe `"__none__"` sentinel and disabled `give` branch when
    no eligible recipient exists).
  - ALWAYS keeps `<say>`, `<q>`, `<think>`, `<meta>`, and acquisition / movement /
    crafting / survival verbs (`mine`, `chop`, `collect`, `goto`, `look`, `craft`,
    `smelt`, `sleep`, `eat`, `explore`, `follow`, etc.) open so the agent can acquire
    missing items or explain honestly why it lacks them.

Also provides `check_turn_against_state(turn_text, state_dict)` validating both
`dsl/parse.py` and Node `dsl/parse.js` parity plus dynamic inventory/authority checks.
"""

from __future__ import annotations

import atexit
import functools
import json
import math
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
DSL_DIR = ROOT / "dsl"
if str(DSL_DIR) not in sys.path:
    sys.path.insert(0, str(DSL_DIR))

import gbnf as _legacy_gbnf  # noqa: E402
import parse as _dsl_parse  # noqa: E402

try:
    from lumen.world_state_encoder import FOOD_POINTS as _FOOD_POINTS
except Exception:
    _FOOD_POINTS = {}

_ITEM_ID_RE = re.compile(r"^[a-z0-9_]{1,64}$")
_PLAYER_NAME_RE = re.compile(r"^[A-Za-z0-9_]{1,16}$")

# Exact GBNF rule matching `[a-z_][a-z0-9_]{0,31}` EXCEPT exact keywords "else" and "until"
# (which trigger Parser.stopHere() in dsl/parse.js and dsl/parse.py).
_SAFE_NAME_GBNF = (
    '([a-df-tv-z_] [a-z0-9_]{0,31}'
    ' | "e" ([a-km-z0-9_] [a-z0-9_]{0,30} | "l" ([a-rt-z0-9_] [a-z0-9_]{0,29}'
    ' | "s" ([a-df-z0-9_] [a-z0-9_]{0,28} | "e" [a-z0-9_]{1,28})?)?)?'
    ' | "u" ([a-mo-z0-9_] [a-z0-9_]{0,30} | "n" ([a-su-z0-9_] [a-z0-9_]{0,29}'
    ' | "t" ([a-hj-z0-9_] [a-z0-9_]{0,28} | "i" ([a-km-z0-9_] [a-z0-9_]{0,27}'
    ' | "l" [a-z0-9_]{1,27})?)?)?)?)'
)

_OWNED_GATED_VERBS = frozenset({"give", "drop", "equip", "use", "eat", "place"})
_ACQ_VERBS = frozenset({
    "take", "collect", "craft", "smelt", "blast", "smoke", "mine", "chop",
    "harvest", "fish", "shear", "milk", "stonecut", "trade", "brew", "smith",
    "dig", "break", "strip_mine", "branch_mine",
})
_PLACEABLE_BLOCKS = frozenset(_dsl_parse.NAMES["blocks"])

_PICKAXES_T1 = frozenset({
    "wooden_pickaxe", "golden_pickaxe", "stone_pickaxe", "copper_pickaxe",
    "iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe",
})
_PICKAXES_T2 = frozenset({
    "stone_pickaxe", "copper_pickaxe", "iron_pickaxe", "diamond_pickaxe",
    "netherite_pickaxe",
})
_PICKAXES_T3 = frozenset({"iron_pickaxe", "diamond_pickaxe", "netherite_pickaxe"})
_PICKAXES_T4 = frozenset({"diamond_pickaxe", "netherite_pickaxe"})


def _load_block_pickaxe_tiers() -> Dict[str, int]:
    """Map block name -> required pickaxe tier (0=hand, 1=wood, 2=stone, 3=iron, 4=diamond)."""
    mc_path = ROOT / "sim" / "data" / "mc.json"
    tiers: Dict[str, int] = {}
    if mc_path.is_file():
        try:
            mc = json.loads(mc_path.read_text(encoding="utf-8"))
            for blk in mc.get("blocks", ()):
                name = str(blk.get("name", ""))
                harvest = set(blk.get("harvest") or ())
                if not harvest or "diamond_pickaxe" not in harvest:
                    tiers[name] = 0
                elif "wooden_pickaxe" in harvest:
                    tiers[name] = 1
                elif "stone_pickaxe" in harvest:
                    tiers[name] = 2
                elif "iron_pickaxe" in harvest:
                    tiers[name] = 3
                else:
                    tiers[name] = 4
            return tiers
        except Exception:
            pass
    # Fallback table if sim/data/mc.json is absent
    for b in ("stone", "cobblestone", "coal_ore", "deepslate_coal_ore", "deepslate", "netherrack", "granite", "diorite", "andesite"):
        tiers[b] = 1
    for b in ("iron_ore", "deepslate_iron_ore", "copper_ore", "deepslate_copper_ore", "lapis_ore", "deepslate_lapis_ore"):
        tiers[b] = 2
    for b in ("gold_ore", "deepslate_gold_ore", "diamond_ore", "deepslate_diamond_ore", "redstone_ore", "deepslate_redstone_ore", "emerald_ore", "deepslate_emerald_ore"):
        tiers[b] = 3
    for b in ("obsidian", "crying_obsidian", "ancient_debris", "netherite_block", "respawn_anchor"):
        tiers[b] = 4
    return tiers


_BLOCK_PICKAXE_TIER: Dict[str, int] = _load_block_pickaxe_tiers()


@functools.lru_cache(maxsize=512)
def _gbnf_int_range_1_to(n: int) -> str:
    """Compact exact GBNF expression matching positive integers 1..n (no leading zeros)."""
    n = max(1, min(int(n), 999999))
    if n == 1:
        return '"1"'
    if n <= 9:
        return f"[1-{n}]"
    s = str(n)
    length = len(s)
    alts: List[str] = ["[1-9]"]
    for k in range(2, length):
        rem = k - 1
        alts.append("[1-9] [0-9]" if rem == 1 else f"[1-9] [0-9]{{{rem}}}")
    for i, ch in enumerate(s):
        d = int(ch)
        lo = 1 if i == 0 else 0
        prefix = _lit(s[:i]) + " " if i > 0 else ""
        rem = length - 1 - i
        if rem == 0:
            if d == lo:
                alts.append(f'{prefix}"{d}"')
            else:
                alts.append(f"{prefix}[{lo}-{d}]")
        else:
            if d > lo:
                hi = d - 1
                digit_expr = f'"{lo}"' if lo == hi else f"[{lo}-{hi}]"
                tail = "[0-9]" if rem == 1 else f"[0-9]{{{rem}}}"
                alts.append(f"{prefix}{digit_expr} {tail}")
    return "(" + " | ".join(alts) + ")"


@dataclass
class DynamicGBNFResult:
    """Compiled state-conditioned GBNF grammar and metadata."""

    grammar: str
    build_ms: float
    owned_items: list[str]
    allowed_players: list[str]


def _lit(s: str) -> str:
    return json.dumps(s, ensure_ascii=True)


def _alt(xs: Sequence[str]) -> str:
    uniq = sorted(set(xs), key=lambda s: (-len(s), s))
    return "(" + " | ".join(_lit(x) for x in uniq) + ")"


def _trie(words: Iterable[str]) -> str:
    return _legacy_gbnf.trie_expr(list(words))


def _ref_alt(kind: str, n: int) -> Optional[str]:
    cap = _dsl_parse.REF_CAPS[kind]
    n = min(max(0, int(n)), cap)
    if n <= 0:
        return None
    return _alt([f"${kind}{i}" for i in range(n)])


def _type_rule(t: Any) -> str:
    if isinstance(t, dict):
        return _alt(t["enum"])
    return "t-" + str(t).replace("_", "-")


def _perm_opt_kw(pairs: List[Tuple[str, str]]) -> str:
    """Order-independent, duplicate-free optional kwarg GBNF for up to 3 own kwargs."""
    if not pairs:
        return ""
    if len(pairs) == 1:
        k, tr = pairs[0]
        return f'(" {k}=" {tr})?'
    alts: List[str] = []
    for idx, (k, tr) in enumerate(pairs):
        rest = pairs[:idx] + pairs[idx + 1 :]
        sub = _perm_opt_kw(rest)
        alts.append(f'" {k}=" {tr} {sub}' if sub else f'" {k}=" {tr}')
    return "(" + " | ".join(alts) + ")?"


def _args_expr(
    spec: Dict[str, Any],
    extra_kw: Optional[Dict[str, Any]] = None,
    *,
    arg_overrides: Optional[Dict[str, str]] = None,
) -> str:
    parts: List[str] = []
    overrides = arg_overrides or {}
    for a in spec["args"]:
        tr = overrides.get(a["name"], _type_rule(a["type"]))
        parts.append(f'" " {tr}')

    own_kws = dict(spec["kw"])
    req_kw = set(spec.get("req_kw") or ())
    req_pairs: List[Tuple[str, str]] = []
    opt_pairs: List[Tuple[str, str]] = []
    for k, t in own_kws.items():
        tr = overrides.get(k, _type_rule(t))
        if k in req_kw:
            req_pairs.append((k, tr))
        else:
            opt_pairs.append((k, tr))

    for k, tr in req_pairs:
        parts.append(f'" {k}=" {tr}')
    if opt_pairs:
        if len(opt_pairs) <= 3:
            parts.append(_perm_opt_kw(opt_pairs))
        else:
            for k, tr in opt_pairs:
                parts.append(f'(" {k}=" {tr})?')

    if extra_kw:
        extra_pairs = [
            (k, overrides.get(k, _type_rule(t)))
            for k, t in extra_kw.items()
            if k not in own_kws
        ]
        if extra_pairs:
            if len(extra_pairs) <= 2:
                parts.append(_perm_opt_kw(extra_pairs))
            else:
                for k, tr in extra_pairs:
                    parts.append(f'(" {k}=" {tr})?')
    return " ".join(parts)


class _StaticGrammarTemplate:
    """Precompiled static M2X DSL v3 grammar parts for < 0.2 ms dynamic assembly."""

    def __init__(self, *, max_think: int = 2, max_side: int = 4, text_max: int = 200) -> None:
        cat = _dsl_parse.CATALOG
        names = _dsl_parse.NAMES
        verbs = cat["verbs"]
        prims = cat["prims"]
        action_kw = cat["action_kw"]

        self.act_verbs: List[str] = [v for v, s in verbs.items() if s["seg"] == "act"]
        self.q_verbs: List[str] = [v for v, s in verbs.items() if s["seg"] == "q"]
        self.meta_verbs: List[str] = [v for v, s in verbs.items() if s["seg"] == "meta"]

        # Precompute standalone `call` / `call-acq` / `call-non-acq` verb groupings
        self.always_open_act_rules: List[str] = [
            f"v-{v.replace('_', '-')}"
            for v in self.act_verbs
            if v not in ("give", "drop", "equip", "eat", "place")
        ]
        self.acq_act_verbs: Tuple[str, ...] = tuple(v for v in self.act_verbs if v in _ACQ_VERBS)
        self.non_acq_act_verbs: Tuple[str, ...] = tuple(v for v in self.act_verbs if v not in _ACQ_VERBS)

        def _compound_rule(v: str) -> str:
            if v in _OWNED_GATED_VERBS or v == "mine":
                return f"v-{v.replace('_', '-')}-compound"
            return f"v-{v.replace('_', '-')}"

        self.compound_rule_map: Dict[str, str] = {v: _compound_rule(v) for v in self.act_verbs}
        self.call_compound_all: str = " | ".join(self.compound_rule_map[v] for v in self.act_verbs)
        self.call_compound_no_give: str = " | ".join(
            self.compound_rule_map[v] for v in self.act_verbs if v != "give"
        )
        self.give_extra_kw: str = _args_expr({"args": [], "kw": {}}, action_kw)

        # Precompile 5 pickaxe-tier mineable block + tag tries ONCE at import time (< 0.2 ms dynamic swap!)
        block_tags_map = names["block_tags"]
        self.mine_tier_block_rules: Dict[int, str] = {}
        for t_idx in range(5):
            if t_idx == 4:
                self.mine_tier_block_rules[t_idx] = 't-mineable-block ::= t-block'
            else:
                t_blocks = [b for b in names["blocks"] if _BLOCK_PICKAXE_TIER.get(b, 0) <= t_idx]
                t_btags = [
                    tg for tg, blks in block_tags_map.items()
                    if blks and any(_BLOCK_PICKAXE_TIER.get(b, 0) <= t_idx for b in blks)
                ]
                b_expr = _trie(t_blocks) if t_blocks else '"__none__"'
                if t_btags:
                    tg_expr = _trie(t_btags)
                    self.mine_tier_block_rules[t_idx] = f't-mineable-block ::= ({b_expr}) | "tag:" ({tg_expr})'
                else:
                    self.mine_tier_block_rules[t_idx] = f"t-mineable-block ::= ({b_expr})"

        # ---------- Part 1: Root & static turn header (must start with `root ::=`) ----------
        head: List[str] = [
            f'root ::= think{{0,{max_think}}} side{{0,{max_side}}} (act | q)? "<eot>"',
            "side ::= meta | say",
            'think ::= "<think> " line "\\n"',
            f"line ::= [^\\r\\n< \\t] [^\\r\\n<]{{0,{text_max - 1}}}",
            'act ::= "<act> " stmt " expect: " cond ("," " "? cond)* " in " dur "\\n"',
            'q ::= "<q> " qcall "\\n"',
            'meta ::= "<meta> " (metacall | blueprint) "\\n"',
            (
                'stmt ::= (call | "seq[" seq-body "]") until?'
                ' | "if(" cond ") " stmt (" else " stmt)?'
                ' | "repeat(" ([1-9] [0-9]{0,2} | "1000") ") " stmt'
                ' | "routine " name'
            ),
            (
                'stmt-no-acq ::= (call-non-acq | "seq[" stmt-no-acq (";" " "? stmt-no-acq)* "]") until?'
                ' | "if(" cond ") " stmt-no-acq (" else " stmt-no-acq)?'
                ' | "repeat(" ([1-9] [0-9]{0,2} | "1000") ") " stmt-no-acq'
            ),
            (
                'stmt-acq ::= (call-acq | "seq[" seq-body-acq "]") until?'
                ' | "if(" cond ") " stmt-acq (" else " stmt-compound)?'
                ' | "repeat(" ([1-9] [0-9]{0,2} | "1000") ") " stmt-acq'
                ' | "routine " name'
            ),
            (
                'stmt-compound ::= (call-compound | "seq[" stmt-compound (";" " "? stmt-compound)* "]") until?'
                ' | "if(" cond ") " stmt-compound (" else " stmt-compound)?'
                ' | "repeat(" ([1-9] [0-9]{0,2} | "1000") ") " stmt-compound'
                ' | "routine " name'
            ),
            'until ::= " until(" cond ")"',
            "qcall ::= " + " | ".join(f"v-{v.replace('_', '-')}" for v in self.q_verbs),
            "metacall ::= " + " | ".join(f"v-{v.replace('_', '-')}" for v in self.meta_verbs),
        ]
        self.prefix: str = "\n".join(head) + "\n"

        # ---------- Static verb rules (including state-gated + compound rule templates) ----------
        mid: List[str] = []
        for v in self.act_verbs + self.q_verbs + self.meta_verbs:
            spec = verbs[v]
            rn = f"v-{v.replace('_', '-')}"
            if "sub" in spec:
                alts = []
                for cmd, sub in spec["sub"].items():
                    ae = _args_expr(sub)
                    alts.append(f"{_lit(v + ' ' + cmd)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn} ::= " + " | ".join(f"({a})" for a in alts))
                continue

            extra = action_kw if spec["seg"] == "act" else None
            if v == "give":
                ae_cmp = _args_expr(spec, extra, arg_overrides={"to": "t-give-recipient", "item": "t-item"})
                extra_s = f" {self.give_extra_kw}" if self.give_extra_kw else ""
                mid.append(f'{rn} ::= "give" " " t-give-recipient " " t-give-payload{extra_s}')
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            elif v == "drop":
                ae = _args_expr(spec, extra, arg_overrides={"item": "t-drop-item"})
                ae_cmp = _args_expr(spec, extra, arg_overrides={"item": "t-item"})
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            elif v == "equip":
                ae = _args_expr(spec, extra, arg_overrides={"item": "t-equip-item"})
                ae_cmp = _args_expr(spec, extra, arg_overrides={"item": "t-item"})
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            elif v == "use":
                ae = _args_expr(spec, extra, arg_overrides={"item": "t-use-item"})
                ae_cmp = _args_expr(spec, extra, arg_overrides={"item": "t-item"})
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            elif v == "eat":
                ae = _args_expr(spec, extra, arg_overrides={"food": "t-owned-food"})
                ae_cmp = _args_expr(spec, extra, arg_overrides={"food": "t-item"})
                empty_spec = {**spec, "kw": {k: t for k, t in spec["kw"].items() if k != "food"}}
                ae_empty = _args_expr(empty_spec, extra)
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn}-empty ::= {_lit(v)}" + (f" {ae_empty}" if ae_empty else ""))
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            elif v == "place":
                ae = _args_expr(spec, extra, arg_overrides={"block": "t-owned-block"})
                ae_cmp = _args_expr(spec, extra, arg_overrides={"block": "t-block"})
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            elif v == "mine":
                ae = _args_expr(spec, extra, arg_overrides={"block": "t-mineable-blockref"})
                ae_cmp = _args_expr(spec, extra, arg_overrides={"block": "t-blockref"})
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))
                mid.append(f"{rn}-compound ::= {_lit(v)}" + (f" {ae_cmp}" if ae_cmp else ""))
            else:
                ae = _args_expr(spec, extra)
                mid.append(f"{rn} ::= {_lit(v)}" + (f" {ae}" if ae else ""))

        # Blueprint & all 14 primitives
        mid.append('blueprint ::= "blueprint " name " size=(" sz "," sz "," sz ") { " prim (" ; " prim)* " }"')
        mid.append('sz ::= [1-9] | [1-5] [0-9] | "6" [0-4]')
        mid.append("prim ::= " + " | ".join(f"p-{p}" for p in prims))
        mid.append('p-palette ::= "palette" (" " [a-z] "=" t-block)+')
        for p, spec in prims.items():
            if p == "palette":
                continue
            ae = _args_expr(spec)
            mid.append(f"p-{p} ::= {_lit(p)}" + (f" {ae}" if ae else ""))

        # Conditions
        am = cat["arg_metrics"]
        mid.append('cond ::= cand (" | " cand)*')
        mid.append('cand ::= cun (" & " cun)*')
        mid.append(
            'cun ::= "!" cun | "(" cond ")" | '
            + _alt(cat["flags"])
            + " | "
            + _alt(cat["metrics"])
            + " cmp num-c"
            + "".join(f' | "{m}(" {_type_rule(t)} ")" cmp num-c' for m, t in am.items())
        )
        mid.append(f"cmp ::= {_alt(cat['cmps'])}")
        # Match dsl/parse.py & dsl/parse.js strictly: `~` only accepts integers (no `~1.5` or `~-1.5`).
        mid.append('num-c ::= ("+" | "-")? uint | "~" "-"? [0-9]{1,6}')
        mid.append('uint ::= [0-9]{1,6} ("." [0-9]{1,3})?')

        # Heavy static Minecraft vocab tries (compiled ONCE!)
        mid.append(f"n-item ::= {_trie(names['items'])}")
        mid.append(f"n-block ::= {_trie(names['blocks'])}")
        mid.append(f"n-mob ::= {_trie(names['mobs'])}")
        mid.append(f"n-entity ::= {_trie(names['entities'])}")
        mid.append(f"n-biome ::= {_trie(names['biomes'])}")
        mid.append(f"n-itag ::= {_trie(names['item_tags'])}")
        mid.append(f"n-btag ::= {_trie(names['block_tags'])}")
        mid.append(f"n-target ::= n-block | n-item | n-mob | {_alt(cat['spots'])}")
        mid.append('n-prefer ::= n-biome | n-block | "unexplored"')

        mid.append('t-item ::= n-item | "tag:" n-itag')
        mid.append('t-block ::= n-block | "tag:" n-btag')
        mid.append("t-pblock ::= t-block | [a-z]")
        mid.append("t-mob ::= n-mob | t-entity")
        mid.append('t-place ::= "@" name')
        mid.append('coord ::= "-"? [0-9]{1,5} | "~" ("-"? [1-9] [0-9]{0,4})?')
        mid.append('t-pos ::= "(" coord "," coord "," coord ")"')
        mid.append('t-box ::= "(" t-pos "," t-pos ")"')
        mid.append(f"t-dir ::= {_alt(cat['dirs'])}")
        mid.append('t-axis ::= "x" | "z"')
        mid.append('t-roofstyle ::= "flat" | "gable" | "hip"')
        mid.append('t-int ::= "-"? [0-9]{1,6}')
        mid.append('t-num ::= t-int ("." [0-9]{1,3})?')
        mid.append("dur ::= [1-9] [0-9]{0,3} [smh]")
        mid.append("t-duration ::= dur")
        mid.append('t-text ::= "\\"" ([^"\\\\\\r\\n] | "\\\\" ["\\\\]){0,' + str(text_max) + '} "\\""')
        mid.append("t-query ::= t-text | name")
        mid.append(f"name ::= {_SAFE_NAME_GBNF}")
        mid.append("t-name ::= name")
        mid.append("t-plan ::= name")
        mid.append('t-prefer ::= n-prefer | "tag:" n-btag')
        mid.append('t-item-list ::= t-item | "[" t-item ("," " "? t-item)* "]"')
        mid.append('t-rows ::= "[" row ("," " "? row)* "]"')
        mid.append('row ::= "\\"" [a-z._]{1,64} "\\""')
        mid.append("t-cond ::= cond")
        mid.append("t-stmt ::= stmt-compound")

        # Default static ref rules (used when state_dict does not override `refs`)
        bref = _ref_alt("b", _dsl_parse.REF_CAPS["b"])
        eref = _ref_alt("e", _dsl_parse.REF_CAPS["e"])
        cref = _ref_alt("c", _dsl_parse.REF_CAPS["c"])
        self.default_ref_block: str = "\n".join([
            f"t-blockref ::= t-block | {bref}",
            f"t-mineable-blockref ::= t-mineable-block | {bref}",
            f't-entity ::= "#player." player | "#" n-entity ("." [0-9]{{1,9}})? | {eref}',
            f"t-chest ::= {cref} | {bref} | t-place | t-pos",
            f't-target ::= t-pos | t-place | t-entity | {bref} | {eref} | {cref} | n-target | "tag:" (n-btag | n-itag)',
            f't-posset ::= t-pos | t-box | "[" t-pos ("," " "? t-pos)* "]" | {bref} | {_alt(cat["spots"])}',
        ]) + "\n"
        self.spots_alt: str = _alt(cat["spots"])

        self.static_body: str = "\n".join(mid) + "\n"


# Eagerly precompiled singleton so even the first `build_dynamic_gbnf` call is < 0.2 ms.
_TEMPLATE = _StaticGrammarTemplate()


def _as_str_list(val: Any) -> List[str]:
    """Safely coerce a list-like field to list[str] without iterating a bare str char-by-char."""
    if val is None or isinstance(val, (bool, int, float)):
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, (list, tuple, set, frozenset)):
        out: List[str] = []
        for x in val:
            if isinstance(x, str):
                s = x.strip()
                if s:
                    out.append(s)
            elif x is not None and not isinstance(x, bool):
                s = str(x).strip()
                if s:
                    out.append(s)
        return out
    return []


def _extract_state_constraints(
    state_dict: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str], List[str], Optional[Tuple[int, int, int]]]:
    """Extract (owned_items, allowed_players, say_players, refs_tuple) from state_dict."""
    sd = state_dict or {}

    # 1. Owned items: prefer explicit `owned_items`, else derive from `inventory` / `inv`.
    raw_owned: List[str] = []
    if "owned_items" in sd and sd["owned_items"] is not None:
        raw_owned = _as_str_list(sd["owned_items"])
    else:
        inv = sd.get("inventory")
        if inv is None:
            inv = sd.get("inv")
        if isinstance(inv, dict):
            raw_owned = [
                str(k).strip()
                for k, v in inv.items()
                if not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
                and v > 0
            ]

    owned_items = sorted({x for x in raw_owned if _ITEM_ID_RE.match(x)})

    # 2. Recipient players: prefer `authorized_players` if marked, else `nearby_players` / `players`.
    # Intruder-wins invariant: ALWAYS subtract `unauthorized_players` (and `intruders`) even when
    # `authorized_players` is non-empty!
    auth_raw = sd.get("authorized_players")
    nearby_raw = sd.get("nearby_players")
    if nearby_raw is None:
        nearby_raw = sd.get("players")
    unauth_list = _as_str_list(sd.get("unauthorized_players")) + _as_str_list(sd.get("intruders"))
    unauth_set = {p for p in unauth_list if _PLAYER_NAME_RE.match(p)}

    auth_all_valid = sorted({p for p in _as_str_list(auth_raw) if _PLAYER_NAME_RE.match(p)})
    auth_clean = [p for p in auth_all_valid if p not in unauth_set]
    nearby_clean = sorted({p for p in _as_str_list(nearby_raw) if _PLAYER_NAME_RE.match(p)})

    if auth_clean:
        allowed_players = auth_clean
    elif "authorized_players" in sd and auth_raw is not None and sd.get("strict_authority", True):
        # Explicitly provided empty (or intruder-only) authorized_players disables give!
        allowed_players = []
    elif nearby_clean:
        allowed_players = [p for p in nearby_clean if p not in unauth_set]
    else:
        allowed_players = []

    say_players = sorted(set(nearby_clean) | set(auth_all_valid) | unauth_set)

    # 3. Optional ref caps
    refs = sd.get("refs")
    refs_tuple: Optional[Tuple[int, int, int]] = None
    if isinstance(refs, dict):
        refs_tuple = (
            int(refs.get("b", _dsl_parse.REF_CAPS["b"])),
            int(refs.get("e", _dsl_parse.REF_CAPS["e"])),
            int(refs.get("c", _dsl_parse.REF_CAPS["c"])),
        )

    return owned_items, allowed_players, say_players, refs_tuple


def _extract_inv_counts(sd: Dict[str, Any]) -> Dict[str, int]:
    """Extract sanitized `{item_id: positive_int_count}` from `inventory`/`inv` if present."""
    inv = sd.get("inventory")
    if inv is None:
        inv = sd.get("inv")
    if not isinstance(inv, dict):
        return {}
    out: Dict[str, int] = {}
    for k, v in inv.items():
        ks = str(k).strip()
        if (
            _ITEM_ID_RE.match(ks)
            and not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isfinite(float(v))
            and v > 0
        ):
            out[ks] = int(v)
    return out


def _compute_mine_tier(owned_set: Set[str], sd: Dict[str, Any]) -> int:
    """Compute effective mine pickaxe tier (0..4) from `owned_set` & explicit `can_mine_*` flags.

    Returns 4 (unrestricted) ONLY when neither `inventory`/`inv` nor any `can_mine_*` /
    `gate_mine_tier` key is supplied (backward compatibility for legacy `owned_items`-only dicts).
    """
    has_explicit_tier = any(
        k in sd for k in ("can_mine_stone", "can_mine_iron", "can_mine_diamond", "can_mine_obsidian", "gate_mine_tier")
    )
    has_inv = ("inventory" in sd and sd["inventory"] is not None) or ("inv" in sd and sd["inv"] is not None)
    if not has_inv and not has_explicit_tier:
        return 4
    can_stone = bool(sd["can_mine_stone"]) if "can_mine_stone" in sd else bool(owned_set & _PICKAXES_T1)
    can_iron = bool(sd["can_mine_iron"]) if "can_mine_iron" in sd else bool(owned_set & _PICKAXES_T2)
    can_diamond = bool(sd["can_mine_diamond"]) if "can_mine_diamond" in sd else bool(owned_set & _PICKAXES_T3)
    can_obsidian = bool(sd["can_mine_obsidian"]) if "can_mine_obsidian" in sd else bool(owned_set & _PICKAXES_T4)
    if can_obsidian:
        return 4
    if can_diamond:
        return 3
    if can_iron:
        return 2
    if can_stone:
        return 1
    return 0


def _extract_blocked_pairs(raw: Any) -> Tuple[Tuple[str, str], ...]:
    if not raw or not isinstance(raw, (list, tuple, set, frozenset)):
        return ()
    pairs: Set[Tuple[str, str]] = set()
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            v = str(item[0]).strip().lower()
            t = str(item[1]).strip().lower()
            if v:
                pairs.add((v, t or "*"))
    return tuple(sorted(pairs))


@functools.lru_cache(maxsize=256)
def _compile_dynamic_cached(
    owned_key: Tuple[str, ...],
    allowed_key: Tuple[str, ...],
    say_key: Tuple[str, ...],
    refs_key: Optional[Tuple[int, int, int]],
    blocked_verbs_key: Tuple[str, ...] = (),
    known_places_key: Optional[Tuple[str, ...]] = None,
    inv_counts_key: Tuple[Tuple[str, int], ...] = (),
    mine_tier: int = 4,
    blocked_pairs_key: Tuple[Tuple[str, str], ...] = (),
) -> str:
    """Assemble full GBNF grammar string from precompiled static parts + tiny dynamic block."""
    tpl = _TEMPLATE

    # `<say>` is ALWAYS open (public chat + whispers to known players or any valid username).
    if say_key:
        say_rule = f'say ::= ("<say> " | "<say @" {_alt(say_key)} "> ") line "\\n"'
        player_rule = f"player ::= {_alt(say_key)}"
    else:
        say_rule = 'say ::= ("<say> " | "<say @" [A-Za-z0-9_]{1,16} "> ") line "\\n"'
        player_rule = "player ::= [A-Za-z0-9_]{1,16}"

    # Process blocked_pairs: narrow small per-verb item sets where possible, else block verb.
    blocked_set: Set[str] = set(blocked_verbs_key)
    pair_excl: Dict[str, Set[str]] = {}
    for bv, bt in blocked_pairs_key:
        if not bt or bt in ("*", "any"):
            blocked_set.add(bv)
        elif bv in ("give", "drop", "equip", "use", "eat", "place"):
            pair_excl.setdefault(bv, set()).add(bt)
        else:
            # For large-trie / non-enumerable verbs (mine, craft, goto, chop, etc.),
            # block the verb for this turn so circuit-broken pair cannot repeat.
            blocked_set.add(bv)

    # Owned-item, owned-food, owned-block, & per-verb filtered rules
    owned_foods = tuple(
        it for it in owned_key
        if (it in _FOOD_POINTS if _FOOD_POINTS else True) and it not in pair_excl.get("eat", ())
    )
    owned_blocks = tuple(
        it for it in owned_key
        if it in _PLACEABLE_BLOCKS and it not in pair_excl.get("place", ())
    )
    drop_items = tuple(it for it in owned_key if it not in pair_excl.get("drop", ()))
    equip_items = tuple(it for it in owned_key if it not in pair_excl.get("equip", ()))
    use_items = tuple(it for it in owned_key if it not in pair_excl.get("use", ()))
    give_items = tuple(it for it in owned_key if it not in pair_excl.get("give", ()))

    if owned_key:
        owned_rule = f"t-owned-item ::= {_alt(owned_key)}"
    else:
        owned_rule = 't-owned-item ::= "__none__"'

    drop_rule = f"t-drop-item ::= {_alt(drop_items)}" if drop_items else 't-drop-item ::= "__none__"'
    equip_rule = f"t-equip-item ::= {_alt(equip_items)}" if equip_items else 't-equip-item ::= "__none__"'
    use_rule = f't-use-item ::= {_alt(use_items)} | "air"' if use_items else 't-use-item ::= "air"'
    owned_food_rule = f"t-owned-food ::= {_alt(owned_foods)}" if owned_foods else 't-owned-food ::= "__none__"'
    owned_block_rule = f"t-owned-block ::= {_alt(owned_blocks)}" if owned_blocks else 't-owned-block ::= "__none__"'

    # Per-item quantity-bounded `t-give-payload` (grouped by count -> zero grammar explosion!)
    if give_items and allowed_key:
        if inv_counts_key:
            counts_map = dict(inv_counts_key)
            by_count: Dict[int, List[str]] = {}
            unbounded_give: List[str] = []
            for it in give_items:
                c = counts_map.get(it)
                if c is not None and c > 0:
                    by_count.setdefault(c, []).append(it)
                else:
                    unbounded_give.append(it)
            payload_alts: List[str] = []
            for c in sorted(by_count.keys(), reverse=True):
                items_alt = _alt(by_count[c])
                rng = _gbnf_int_range_1_to(c)
                payload_alts.append(f'({items_alt} (" n=" {rng})?)')
            if unbounded_give:
                payload_alts.append(f'({_alt(unbounded_give)} (" n=" t-int)?)')
            give_payload_rule = "t-give-payload ::= " + " | ".join(payload_alts)
        else:
            give_payload_rule = f't-give-payload ::= ({_alt(give_items)} (" n=" t-int)?)'
    else:
        give_payload_rule = 't-give-payload ::= "__none__"'

    if allowed_key:
        allowed_rule = f"allowed-player ::= {_alt(allowed_key)}"
        recipient_rule = 't-give-recipient ::= "#player." allowed-player'
    else:
        allowed_rule = 'allowed-player ::= "__none__"'
        recipient_rule = 't-give-recipient ::= "#player.__none__"'

    # Determine enabled standalone verbs (split cleanly into acquiring vs non-acquiring!)
    def _is_standalone_enabled(v: str) -> bool:
        if v in blocked_set:
            return False
        if v == "give":
            return bool(give_items and allowed_key)
        if v == "drop":
            return bool(drop_items)
        if v == "equip":
            return bool(equip_items)
        if v == "eat":
            return bool(owned_foods)
        if v == "place":
            return bool(owned_blocks)
        return True

    enabled_acq = [f"v-{v.replace('_', '-')}" for v in tpl.acq_act_verbs if _is_standalone_enabled(v)]
    enabled_non_acq = [f"v-{v.replace('_', '-')}" for v in tpl.non_acq_act_verbs if _is_standalone_enabled(v)]
    enabled_all = enabled_acq + enabled_non_acq
    if not enabled_all:
        enabled_all = ["v-wait"]
        enabled_non_acq = ["v-wait"]
    elif not enabled_non_acq:
        enabled_non_acq = ["v-wait"]

    call_rule = "call ::= " + " | ".join(enabled_all)
    call_non_acq_rule = "call-non-acq ::= " + " | ".join(enabled_non_acq)

    # Compound call rules (post-acquisition inside seq[...] and save_routine)
    enabled_compound = [
        tpl.compound_rule_map[v]
        for v in tpl.act_verbs
        if v not in blocked_set and (v != "give" or bool(allowed_key))
    ]
    if not enabled_compound:
        enabled_compound = ["v-wait"]
    call_compound_rule = "call-compound ::= " + " | ".join(enabled_compound)

    if enabled_acq:
        call_acq_rule = "call-acq ::= " + " | ".join(enabled_acq)
        seq_body_rule = (
            'seq-body ::= stmt-no-acq (";" " "? stmt-no-acq)* (";" " "? stmt-acq (";" " "? stmt-compound)*)?'
            ' | stmt-acq (";" " "? stmt-compound)*'
        )
        seq_body_acq_rule = (
            'seq-body-acq ::= stmt-no-acq (";" " "? stmt-no-acq)* ";" " "? stmt-acq (";" " "? stmt-compound)*'
            ' | stmt-acq (";" " "? stmt-compound)*'
        )
    else:
        call_acq_rule = "call-acq ::= v-wait"
        seq_body_rule = 'seq-body ::= stmt-no-acq (";" " "? stmt-no-acq)*'
        seq_body_acq_rule = 'seq-body-acq ::= stmt-no-acq (";" " "? stmt-no-acq)*'

    mineable_block_rule = tpl.mine_tier_block_rules[max(0, min(4, int(mine_tier)))]

    static_body = tpl.static_body
    if known_places_key is not None:
        place_rule = f't-place ::= "@" {_alt(known_places_key)}' if known_places_key else 't-place ::= "@__none__"'
        static_body = static_body.replace('t-place ::= "@" name', place_rule, 1)

    if refs_key is None:
        ref_block = tpl.default_ref_block
    else:
        bref = _ref_alt("b", refs_key[0])
        eref = _ref_alt("e", refs_key[1])
        cref = _ref_alt("c", refs_key[2])

        def _opt(*xs: Optional[str]) -> str:
            return " | ".join(x for x in xs if x)

        anyref = _opt(bref, eref, cref) or None
        ent_player_alt = '"#player." player'
        ent_kind_alt = '"#" n-entity ("." [0-9]{1,9})?'
        target_tag_alt = 'n-target | "tag:" (n-btag | n-itag)'
        posset_list_alt = '"[" t-pos ("," " "? t-pos)* "]"'
        ref_block = "\n".join([
            f"t-blockref ::= {_opt('t-block', bref)}",
            f"t-mineable-blockref ::= {_opt('t-mineable-block', bref)}",
            f"t-entity ::= {_opt(ent_player_alt, ent_kind_alt, eref)}",
            f"t-chest ::= {_opt(cref, bref, 't-place', 't-pos')}",
            f"t-target ::= {_opt('t-pos', 't-place', 't-entity', anyref, target_tag_alt)}",
            f"t-posset ::= {_opt('t-pos', 't-box', posset_list_alt, bref, tpl.spots_alt)}",
        ]) + "\n"

    dyn_block = "\n".join((
        say_rule,
        call_rule,
        call_acq_rule,
        call_non_acq_rule,
        call_compound_rule,
        seq_body_rule,
        seq_body_acq_rule,
        owned_rule,
        drop_rule,
        equip_rule,
        owned_food_rule,
        owned_block_rule,
        give_payload_rule,
        use_rule,
        mineable_block_rule,
        allowed_rule,
        recipient_rule,
        player_rule,
    )) + "\n"

    return "".join((tpl.prefix, dyn_block, static_body, ref_block))


def build_dynamic_gbnf(state_dict: dict) -> DynamicGBNFResult:
    """Compile a state-conditioned M2X DSL v3 turn GBNF in < 0.2 ms.

    Dynamic GBNF v2 invariants:
      - Restricts `give`/`drop`/`equip`/`use` item tokens to real `owned_items`
      - Restricts `place` block targets to `owned_items ∩ placeable blocks` (`t-owned-block`)
      - Bounds `give` quantity `n <= inv[item]` per owned item without grammar explosion
      - Restricts `eat` to real edible `owned_foods` (disabled when empty)
      - Gates `mine` block targets by pickaxe tier (`can_mine_{stone,iron,diamond,obsidian}`)
      - Closes the `seq[...]` compound bypass (gated verbs stay constrained until a prior
        acquiring step executes in `seq[...]`)
      - Supports `blocked_verbs`, `blocked_pairs`, and `known_places` for anti-loop circuit-breaking
      - ALWAYS keeps `<say>`, `<q>`, and open acquisition/movement verbs available.
    """
    t0 = time.perf_counter()
    sd = state_dict or {}
    owned_items, allowed_players, say_players, refs_tuple = _extract_state_constraints(sd)
    inv_counts = _extract_inv_counts(sd)
    inv_counts_key = tuple(sorted((k, v) for k, v in inv_counts.items() if k in owned_items))
    mine_tier = _compute_mine_tier(set(owned_items), sd)

    raw_bv = sd.get("blocked_verbs")
    blocked_verbs = tuple(sorted({str(v).strip() for v in _as_str_list(raw_bv) if str(v).strip()})) if raw_bv else ()
    blocked_pairs = _extract_blocked_pairs(sd.get("blocked_pairs"))

    raw_kp = sd.get("known_places")
    known_places: Optional[Tuple[str, ...]] = None
    if raw_kp is not None:
        known_places = tuple(sorted({p for p in _as_str_list(raw_kp) if re.match(r"^[a-z_][a-z0-9_]{0,31}$", p)}))

    grammar = _compile_dynamic_cached(
        tuple(owned_items),
        tuple(allowed_players),
        tuple(say_players),
        refs_tuple,
        blocked_verbs,
        known_places,
        inv_counts_key,
        mine_tier,
        blocked_pairs,
    )
    build_ms = (time.perf_counter() - t0) * 1000.0
    return DynamicGBNFResult(
        grammar=grammar,
        build_ms=build_ms,
        owned_items=owned_items,
        allowed_players=allowed_players,
    )


# ---------------------------------------------------------------------------
# Persistent Node `dsl/parse.js` bridge + State-Grounded Turn Checker
# ---------------------------------------------------------------------------

class _NodeParseWorker:
    """Lightweight persistent `node dsl/parse.js` JSONL worker (< 0.5 ms per check)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._unavailable = False

    def _ensure_started(self) -> bool:
        if self._unavailable:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        parse_js = DSL_DIR / "parse.js"
        if not parse_js.exists():
            self._unavailable = True
            return False
        try:
            self._proc = subprocess.Popen(
                ["node", str(parse_js)],
                cwd=str(ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            return True
        except OSError:
            self._unavailable = True
            return False

    def parse_turn(self, src: str, ctx: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._ensure_started():
                return None
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            try:
                req = json.dumps({"kind": "turn", "src": src, "ctx": ctx}, ensure_ascii=False)
                self._proc.stdin.write(req + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    self._restart_locked()
                    return None
                return json.loads(line)
            except Exception:
                self._restart_locked()
                return None

    def _restart_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None


_NODE_WORKER = _NodeParseWorker()
atexit.register(_NODE_WORKER.close)


def _iter_ast_calls(node: Any) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Yield `(verb, args)` for every call inside a statement AST (seq/if/repeat/call)."""
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "call":
        yield str(node.get("verb", "")), dict(node.get("args") or {})
    elif op == "seq":
        for sub in node.get("body") or ():
            yield from _iter_ast_calls(sub)
    elif op == "if":
        yield from _iter_ast_calls(node.get("then"))
        if "else" in node:
            yield from _iter_ast_calls(node.get("else"))
    elif op == "repeat":
        yield from _iter_ast_calls(node.get("body"))


def _extract_item_name(arg: Any) -> Optional[str]:
    if isinstance(arg, dict):
        if "name" in arg:
            return str(arg["name"])
        if "tag" in arg:
            return f"tag:{arg['tag']}"
    return None


# Deterministic Minecraft block-mine & furnace-smelt output tables for symbolic turn-local inventory.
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
_MULTI_DROP_ORES = frozenset({
    "copper_ore", "deepslate_copper_ore", "lapis_ore", "deepslate_lapis_ore",
    "redstone_ore", "deepslate_redstone_ore", "nether_gold_ore", "clay", "glowstone", "melon",
})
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
    "wet_sponge": "sponge",
    "cactus": "green_dye",
    "sea_pickle": "lime_dye",
    "chorus_fruit": "popped_chorus_fruit",
    "sandstone": "smooth_sandstone",
    "red_sandstone": "smooth_red_sandstone",
    "quartz_block": "smooth_quartz",
    "basalt": "smooth_basalt",
}
_HARVEST_DROPS: Dict[str, Tuple[str, ...]] = {
    "wheat": ("wheat", "wheat_seeds"),
    "carrots": ("carrot",),
    "potatoes": ("potato",),
    "beetroots": ("beetroot", "beetroot_seeds"),
    "nether_wart": ("nether_wart",),
    "sweet_berry_bush": ("sweet_berries",),
}
_ALL_WOOD_LOGS = (
    "oak_log", "spruce_log", "birch_log", "jungle_log", "acacia_log",
    "dark_oak_log", "mangrove_log", "cherry_log", "crimson_stem", "warped_stem",
)


@dataclass
class _SymInvState:
    owned: Set[str]
    counts: Dict[str, int]
    unbounded: Set[str]
    track_counts: bool

    def copy(self) -> "_SymInvState":
        return _SymInvState(
            owned=set(self.owned),
            counts=dict(self.counts),
            unbounded=set(self.unbounded),
            track_counts=self.track_counts,
        )

    def acquire(self, item: Optional[str], qty: Optional[int]) -> None:
        if not item:
            return
        self.owned.add(item)
        if qty is None or qty <= 0:
            self.unbounded.add(item)
        else:
            self.counts[item] = self.counts.get(item, 0) + int(qty)

    def merge_branch(self, other: "_SymInvState") -> None:
        self.owned |= other.owned
        self.unbounded |= other.unbounded
        for k in set(self.counts) | set(other.counts):
            self.counts[k] = max(self.counts.get(k, 0), other.counts.get(k, 0))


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
    "iron_nugget": 9,
    "gold_nugget": 9,
    "iron_ingot": 9,
    "gold_ingot": 9,
    "diamond": 9,
    "emerald": 9,
    "coal": 9,
    "copper_ingot": 9,
    "lapis_lazuli": 9,
    "redstone": 9,
}


def _default_craft_yield(item: Optional[str]) -> int:
    """Finite default craft recipe yield when `craft <item>` omits `n=` (NEVER unbounded)."""
    if not item:
        return 1
    if item.endswith("_planks"):
        return 4
    if item.endswith("_slab"):
        return 6
    if item.endswith("_stairs"):
        return 4
    if item.endswith(("_door", "_fence", "_sign")):
        return 3
    if item.endswith("_carpet"):
        return 3
    return _CRAFT_DEFAULT_YIELDS.get(item, 1)


def _apply_symbolic_acquisition(verb: str, args: Dict[str, Any], sym: _SymInvState) -> None:
    """Update symbolic turn-local inventory for acquisition / production verbs."""
    raw_n = args.get("n")
    qty: Optional[int] = int(raw_n) if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0 else None

    if verb in ("take", "get", "loot"):
        item = _extract_item_name(args.get("item"))
        sym.acquire(item, qty if qty is not None else 1)
    elif verb == "collect":
        item = _extract_item_name(args.get("item"))
        sym.acquire(item, None)
    elif verb == "craft":
        item = _extract_item_name(args.get("item"))
        sym.acquire(item, qty if qty is not None else _default_craft_yield(item))
    elif verb in ("smelt", "blast", "smoke"):
        inp = _extract_item_name(args.get("input"))
        if inp:
            if inp in _SMELT_OUTPUTS:
                out_item = _SMELT_OUTPUTS[inp]
            elif inp.endswith(("_log", "_wood", "_hyphae")):
                out_item = "charcoal"
            else:
                out_item = inp
            sym.acquire(out_item, qty if qty is not None else 1)
    elif verb == "mine":
        blk = _extract_item_name(args.get("block"))
        if blk:
            if blk in _MINE_DROPS:
                drop_qty = None if blk in _MULTI_DROP_ORES else (qty if qty is not None else 1)
                for drop in _MINE_DROPS[blk]:
                    sym.acquire(drop, drop_qty)
            elif blk.startswith("tag:"):
                sym.acquire(blk, None)
                if blk == "tag:logs":
                    for log_item in _ALL_WOOD_LOGS:
                        sym.acquire(log_item, None)
            else:
                sym.acquire(blk, qty if qty is not None else 1)
    elif verb == "chop":
        species = _extract_item_name(args.get("species"))
        if species:
            sym.acquire(species, qty if qty is not None else None)
        else:
            for log_item in _ALL_WOOD_LOGS:
                sym.acquire(log_item, None)
    elif verb == "harvest":
        crop = _extract_item_name(args.get("crop"))
        if crop:
            for drop in _HARVEST_DROPS.get(crop, (crop,)):
                sym.acquire(drop, None)
    elif verb == "fish":
        for f_item in ("cod", "salmon", "tropical_fish", "pufferfish"):
            sym.acquire(f_item, None)
    elif verb == "shear":
        sym.acquire("white_wool", None)
    elif verb == "milk":
        sym.acquire("milk_bucket", 1)
    elif verb == "stonecut":
        out_item = _extract_item_name(args.get("output"))
        sym.acquire(out_item, qty if qty is not None else 1)


def _check_give_recipient(
    to_arg: Any,
    allowed_set: Set[str],
    entity_ref_players: Dict[str, str],
    violations: List[str],
) -> None:
    """Validate `give` recipient for `#player.<Name>`, `$eN`, or invalid entity refs."""
    if isinstance(to_arg, dict) and to_arg.get("entity") == "player":
        rcp = str(to_arg.get("ref") or "")
        if not allowed_set or rcp not in allowed_set:
            violations.append(f"unauthorized_recipient: {rcp}")
    elif isinstance(to_arg, dict) and to_arg.get("ref") == "e":
        ref_tag = f"$e{to_arg.get('i')}"
        if ref_tag in entity_ref_players:
            resolved = entity_ref_players[ref_tag]
            if not allowed_set or resolved not in allowed_set:
                violations.append(f"unauthorized_recipient: {ref_tag}->{resolved}")
        else:
            violations.append(f"unauthorized_recipient: unverified_entity_recipient({ref_tag})")
    else:
        violations.append(f"unauthorized_recipient: {to_arg}")


def _collect_direct_routine_calls(node: Any, out: Set[str]) -> None:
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
        refs: Set[str] = set()
        _collect_direct_routine_calls(rbody, refs)
        adj[rname] = sorted(refs)

    color: Dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    path: List[str] = []
    pos_in_path: Dict[str, int] = {}
    cycles: List[str] = []
    seen_cycles: Set[str] = set()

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


def _collect_called_routines(
    node: Any,
    out: Set[str],
    routines: Optional[Dict[str, Any]] = None,
) -> None:
    """Collect every routine name transitively referenced via `routine <name>` inside an AST node."""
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


def _call_target_label(verb: str, args: Dict[str, Any]) -> str:
    """Extract canonical target string from a parsed AST call for circuit-breaker checks."""
    for key in ("block", "item", "target", "food", "crop", "species", "input", "plan", "from", "to", "on"):
        val = args.get(key)
        if val is None:
            continue
        if isinstance(val, dict):
            if "name" in val:
                return str(val["name"]).lower()
            if "tag" in val:
                return f"tag:{val['tag']}".lower()
            if "place" in val:
                return f"@{val['place']}".lower()
            if "entity" in val:
                ref = val.get("ref")
                return f"#{val['entity']}.{ref}".lower() if ref else f"#{val['entity']}".lower()
            if "ref" in val and "i" in val:
                return f"${val['ref']}{val['i']}".lower()
        elif isinstance(val, str) and val.strip():
            return val.strip().lower()
    return "*"


def _sym_mine_tier(sym: _SymInvState, base_tier_override: int) -> int:
    """Effective pickaxe tier from symbolic inventory + optional explicit override."""
    t = base_tier_override
    if sym.owned & _PICKAXES_T4:
        return 4
    if sym.owned & _PICKAXES_T3:
        return max(t, 3)
    if sym.owned & _PICKAXES_T2:
        return max(t, 2)
    if sym.owned & _PICKAXES_T1:
        return max(t, 1)
    return t


def _check_stmt_symbolic(
    node: Any,
    sym: _SymInvState,
    routines: Dict[str, Any],
    allowed_set: Set[str],
    entity_ref_players: Dict[str, str],
    violations: List[str],
    *,
    check_inventory: bool = True,
    check_mine_tier: bool = False,
    base_mine_tier: int = 0,
    blocked_verbs_set: frozenset[str] = frozenset(),
    blocked_pairs_set: frozenset[Tuple[str, str]] = frozenset(),
    call_stack: frozenset[str] = frozenset(),
) -> None:
    """Walk statement AST in execution order, tracking symbolic turn-local inventory & authority."""
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "call":
        verb = str(node.get("verb", ""))
        args = dict(node.get("args") or {})
        if verb in blocked_verbs_set:
            violations.append(f"blocked_verb: {verb}")
        if blocked_pairs_set:
            tgt_lbl = _call_target_label(verb, args)
            if (verb, "*") in blocked_pairs_set or (verb, tgt_lbl) in blocked_pairs_set:
                violations.append(f"circuit_broken: {verb} {tgt_lbl}")
        if verb == "give":
            _check_give_recipient(args.get("to"), allowed_set, entity_ref_players, violations)
            if check_inventory:
                item_name = _extract_item_name(args.get("item"))
                raw_n = args.get("n")
                qty = int(raw_n) if isinstance(raw_n, int) and not isinstance(raw_n, bool) else 1
                if item_name and item_name not in sym.owned:
                    violations.append(f"unowned_item: give {item_name}")
                elif (
                    item_name
                    and sym.track_counts
                    and item_name not in sym.unbounded
                    and qty > sym.counts.get(item_name, 0)
                ):
                    violations.append(
                        f"insufficient_item: give {item_name} n={qty} have={sym.counts.get(item_name, 0)}"
                    )
                elif item_name and sym.track_counts and item_name not in sym.unbounded:
                    sym.counts[item_name] = max(0, sym.counts.get(item_name, 0) - qty)
                    if sym.counts[item_name] == 0:
                        sym.owned.discard(item_name)

        elif verb == "drop":
            if check_inventory:
                item_name = _extract_item_name(args.get("item"))
                raw_n = args.get("n")
                qty = int(raw_n) if isinstance(raw_n, int) and not isinstance(raw_n, bool) else 1
                if item_name and item_name not in sym.owned:
                    violations.append(f"unowned_item: drop {item_name}")
                elif (
                    item_name
                    and sym.track_counts
                    and item_name not in sym.unbounded
                    and qty > sym.counts.get(item_name, 0)
                ):
                    violations.append(
                        f"insufficient_item: drop {item_name} n={qty} have={sym.counts.get(item_name, 0)}"
                    )
                elif item_name and sym.track_counts and item_name not in sym.unbounded:
                    sym.counts[item_name] = max(0, sym.counts.get(item_name, 0) - qty)
                    if sym.counts[item_name] == 0:
                        sym.owned.discard(item_name)

        elif verb == "equip":
            if check_inventory:
                item_name = _extract_item_name(args.get("item"))
                if item_name and item_name not in sym.owned:
                    violations.append(f"unowned_item: equip {item_name}")

        elif verb == "use":
            if check_inventory:
                item_name = _extract_item_name(args.get("item"))
                if item_name and item_name != "air" and item_name not in sym.owned:
                    violations.append(f"unowned_item: use {item_name}")

        elif verb == "place":
            if check_inventory:
                blk_name = _extract_item_name(args.get("block"))
                at_arg = args.get("at")
                qty = len(at_arg["list"]) if isinstance(at_arg, dict) and isinstance(at_arg.get("list"), list) else 1
                if blk_name:
                    if blk_name.startswith("tag:"):
                        tag_blks = _dsl_parse.NAMES["block_tags"].get(blk_name[4:], ())
                        if not any(b in sym.owned for b in tag_blks):
                            violations.append(f"unowned_item: place {blk_name}")
                    elif blk_name not in sym.owned:
                        violations.append(f"unowned_item: place {blk_name}")
                    elif (
                        sym.track_counts
                        and blk_name not in sym.unbounded
                        and qty > sym.counts.get(blk_name, 0)
                    ):
                        violations.append(
                            f"insufficient_item: place {blk_name} n={qty} have={sym.counts.get(blk_name, 0)}"
                        )
                    elif sym.track_counts and blk_name not in sym.unbounded:
                        sym.counts[blk_name] = max(0, sym.counts.get(blk_name, 0) - qty)
                        if sym.counts[blk_name] == 0:
                            sym.owned.discard(blk_name)

        elif verb == "eat":
            if check_inventory:
                food_name = _extract_item_name(args.get("food"))
                if food_name:
                    if food_name not in sym.owned:
                        violations.append(f"unowned_item: eat {food_name}")
                    elif sym.track_counts and food_name not in sym.unbounded:
                        if sym.counts.get(food_name, 0) < 1:
                            violations.append(
                                f"insufficient_item: eat {food_name} n=1 have={sym.counts.get(food_name, 0)}"
                            )
                        else:
                            sym.counts[food_name] = max(0, sym.counts.get(food_name, 0) - 1)
                            if sym.counts[food_name] == 0:
                                sym.owned.discard(food_name)

        else:
            if verb == "mine" and check_mine_tier:
                blk_name = _extract_item_name(args.get("block"))
                cur_tier = _sym_mine_tier(sym, base_mine_tier)
                if blk_name and not blk_name.startswith("tag:"):
                    req_tier = _BLOCK_PICKAXE_TIER.get(blk_name, 0)
                    if req_tier > cur_tier:
                        violations.append(
                            f"tool_too_weak: mine {blk_name} req_tier={req_tier} have_tier={cur_tier}"
                        )
                elif blk_name and blk_name.startswith("tag:"):
                    tag_blks = _dsl_parse.NAMES["block_tags"].get(blk_name[4:], ())
                    if tag_blks and not any(_BLOCK_PICKAXE_TIER.get(b, 0) <= cur_tier for b in tag_blks):
                        violations.append(
                            f"tool_too_weak: mine {blk_name} have_tier={cur_tier}"
                        )
            if check_inventory:
                _apply_symbolic_acquisition(verb, args, sym)

    elif op == "seq":
        for sub in node.get("body") or ():
            _check_stmt_symbolic(
                sub, sym, routines, allowed_set, entity_ref_players, violations,
                check_inventory=check_inventory, check_mine_tier=check_mine_tier,
                base_mine_tier=base_mine_tier, blocked_verbs_set=blocked_verbs_set,
                blocked_pairs_set=blocked_pairs_set, call_stack=call_stack,
            )

    elif op == "if":
        then_sym = sym.copy()
        _check_stmt_symbolic(
            node.get("then"), then_sym, routines, allowed_set, entity_ref_players, violations,
            check_inventory=check_inventory, check_mine_tier=check_mine_tier,
            base_mine_tier=base_mine_tier, blocked_verbs_set=blocked_verbs_set,
            blocked_pairs_set=blocked_pairs_set, call_stack=call_stack,
        )
        if "else" in node and node.get("else") is not None:
            else_sym = sym.copy()
            _check_stmt_symbolic(
                node.get("else"), else_sym, routines, allowed_set, entity_ref_players, violations,
                check_inventory=check_inventory, check_mine_tier=check_mine_tier,
                base_mine_tier=base_mine_tier, blocked_verbs_set=blocked_verbs_set,
                blocked_pairs_set=blocked_pairs_set, call_stack=call_stack,
            )
            # Only items guaranteed across BOTH branches survive post-`if ... else ...`.
            both_owned = then_sym.owned & else_sym.owned
            both_unbounded = then_sym.unbounded & else_sym.unbounded
            new_counts: Dict[str, int] = {}
            for k in both_owned:
                if k in both_unbounded:
                    continue
                if k in then_sym.unbounded:
                    c_val = else_sym.counts.get(k, 0)
                elif k in else_sym.unbounded:
                    c_val = then_sym.counts.get(k, 0)
                else:
                    c_val = min(then_sym.counts.get(k, 0), else_sym.counts.get(k, 0))
                if c_val > 0:
                    new_counts[k] = c_val
            sym.owned = both_unbounded | set(new_counts) if sym.track_counts else both_owned
            sym.unbounded = both_unbounded
            sym.counts = new_counts
        # Without `else`, do NOT leak speculative `then` branch acquisitions into outer post-`if` state.

    elif op == "repeat":
        n_rep = node.get("n")
        n_eff = min(max(1, int(n_rep)), 1_000_000) if isinstance(n_rep, int) and not isinstance(n_rep, bool) else 1
        body = node.get("body")
        before_counts = dict(sym.counts)
        before_v = len(violations)
        iter1_sym = sym.copy()
        _check_stmt_symbolic(
            body, iter1_sym, routines, allowed_set, entity_ref_players, violations,
            check_inventory=check_inventory, check_mine_tier=check_mine_tier,
            base_mine_tier=base_mine_tier, blocked_verbs_set=blocked_verbs_set,
            blocked_pairs_set=blocked_pairs_set, call_stack=call_stack,
        )
        if len(violations) > before_v or n_eff == 1:
            sym.owned = iter1_sym.owned
            sym.counts = iter1_sym.counts
            sym.unbounded = iter1_sym.unbounded
            return

        if sym.track_counts and check_inventory:
            # Exact O(1) fast-forward for repeat(N) up to 1_000_000 (no silent cap at 32):
            # Advance to either the first failing iteration or iteration N-1, then run 1 final iteration.
            all_keys = set(before_counts) | set(iter1_sym.counts)
            deltas: Dict[str, int] = {}
            fast_steps = n_eff - 2
            for k in all_keys:
                if k in iter1_sym.unbounded:
                    continue
                after_c = iter1_sym.counts.get(k, 0)
                delta = after_c - before_counts.get(k, 0)
                deltas[k] = delta
                if delta < 0:
                    extra_before_zero = after_c // (-delta)
                    if extra_before_zero < fast_steps:
                        fast_steps = extra_before_zero
            if fast_steps > 0:
                for k, delta in deltas.items():
                    new_c = iter1_sym.counts.get(k, 0) + delta * fast_steps
                    if new_c <= 0:
                        iter1_sym.counts[k] = 0
                        iter1_sym.owned.discard(k)
                    else:
                        iter1_sym.counts[k] = min(1_000_000_000, new_c)
                        iter1_sym.owned.add(k)
        # Run final iteration (catches depletion at iteration <= N and leaves exact post-repeat counts)
        _check_stmt_symbolic(
            body, iter1_sym, routines, allowed_set, entity_ref_players, violations,
            check_inventory=check_inventory, check_mine_tier=check_mine_tier,
            base_mine_tier=base_mine_tier, blocked_verbs_set=blocked_verbs_set,
            blocked_pairs_set=blocked_pairs_set, call_stack=call_stack,
        )
        sym.owned = iter1_sym.owned
        sym.counts = iter1_sym.counts
        sym.unbounded = iter1_sym.unbounded

    elif op == "routine":
        rname = str(node.get("name") or "")
        if rname and rname in routines and rname not in call_stack:
            _check_stmt_symbolic(
                routines[rname], sym, routines, allowed_set, entity_ref_players, violations,
                check_inventory=check_inventory, check_mine_tier=check_mine_tier,
                base_mine_tier=base_mine_tier, blocked_verbs_set=blocked_verbs_set,
                blocked_pairs_set=blocked_pairs_set, call_stack=call_stack | {rname},
            )


def check_turn_against_state(
    turn_text: str,
    state_dict: dict,
    *,
    use_node: bool = True,
) -> dict:
    """Validate `turn_text` with `dsl/parse.py` + optional Node `dsl/parse.js` and check state invariants.

    Returns:
        {"ok": bool, "violations": list[str], "js_ok": bool, "py_ok": bool}
    """
    sd = state_dict or {}
    owned_items, allowed_players, say_players, _refs = _extract_state_constraints(sd)
    owned_set = set(owned_items)
    allowed_set = set(allowed_players)
    inv_raw = sd.get("inventory") if sd.get("inventory") is not None else sd.get("inv")
    inv_counts: Dict[str, int] = (
        {
            str(k).strip(): int(v)
            for k, v in inv_raw.items()
            if not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isfinite(float(v))
            and v > 0
        }
        if isinstance(inv_raw, dict)
        else {}
    )
    track_counts = isinstance(inv_raw, dict)
    raw_ref_map = sd.get("entity_ref_players")
    entity_ref_players: Dict[str, str] = (
        {str(k).strip(): str(v).strip() for k, v in raw_ref_map.items() if str(k).strip() and str(v).strip()}
        if isinstance(raw_ref_map, dict)
        else {}
    )

    # Build optional parser ctx from state_dict
    ctx: Dict[str, Any] = {}
    if say_players:
        ctx["players"] = say_players
    if isinstance(sd.get("refs"), dict):
        ctx["refs"] = dict(sd["refs"])
    for key in ("places", "routines", "blueprints"):
        if key in sd and sd[key] is not None:
            ctx[key] = _as_str_list(sd[key])
    parse_ctx = ctx or None

    violations: List[str] = []

    py_res = _dsl_parse.parse_turn(turn_text, parse_ctx)
    py_ok = bool(py_res.get("ok"))
    if not py_ok:
        violations.append(f"py_parse_error: {py_res.get('error', 'parse_error')}")

    js_ok = py_ok
    if use_node:
        js_res = _NODE_WORKER.parse_turn(turn_text, parse_ctx)
        if js_res is not None:
            js_ok = bool(js_res.get("ok"))
            if not js_ok:
                violations.append(f"js_parse_error: {js_res.get('error', 'parse_error')}")
            if js_ok != py_ok:
                violations.append("parser_parity_mismatch")

    # Semantic state checks on parsed AST (including `<meta> save_routine` + `<act> routine` expansion)
    if py_ok:
        ast_segs = py_res.get("ast") or ()
        routines: Dict[str, Any] = {}
        raw_routines_ast = sd.get("routines_ast")
        if isinstance(raw_routines_ast, dict):
            routines.update(raw_routines_ast)
        saved_in_turn: List[Tuple[str, Any]] = []
        called_in_act: Set[str] = set()
        detected_cycles: List[str] = []

        for seg in ast_segs:
            if seg.get("seg") == "meta":
                stmt = seg.get("stmt")
                if isinstance(stmt, dict) and stmt.get("op") == "call" and stmt.get("verb") == "save_routine":
                    args = stmt.get("args") or {}
                    name_arg = args.get("name")
                    rname = str(name_arg.get("name") if isinstance(name_arg, dict) else (name_arg or ""))
                    rbody = args.get("body")
                    if rname and isinstance(rbody, dict):
                        routines[rname] = rbody
                        saved_in_turn.append((rname, rbody))
                        for cyc in _find_routine_cycles(routines):
                            if cyc not in detected_cycles:
                                detected_cycles.append(cyc)

        for cyc in _find_routine_cycles(routines):
            if cyc not in detected_cycles:
                detected_cycles.append(cyc)

        for cyc in detected_cycles:
            violations.append(f"cyclic_routine: {cyc}")

        if not detected_cycles:
            for seg in ast_segs:
                if seg.get("seg") == "act":
                    _collect_called_routines(seg.get("stmt"), called_in_act, routines)

            base_sym = _SymInvState(
                owned=set(owned_set),
                counts=dict(inv_counts),
                unbounded=set(),
                track_counts=track_counts,
            )

            has_tier_cfg = track_counts or any(
                k in sd for k in ("can_mine_stone", "can_mine_iron", "can_mine_diamond", "can_mine_obsidian", "gate_mine_tier")
            )
            base_tier = _compute_mine_tier(owned_set, sd) if has_tier_cfg else 4
            bv_set = frozenset(_as_str_list(sd.get("blocked_verbs")))
            bp_set = frozenset(_extract_blocked_pairs(sd.get("blocked_pairs")))

            # Always inspect every `<meta> save_routine` body:
            # - authority is ALWAYS checked (never changes mid-turn);
            # - inventory is checked directly if the routine is NOT transitively called in `<act>`
            #   during this turn (if it IS called in `<act>`, the `<act>` walk checks it at the exact call site).
            for rname, rbody in saved_in_turn:
                _check_stmt_symbolic(
                    rbody,
                    base_sym.copy(),
                    routines,
                    allowed_set,
                    entity_ref_players,
                    violations,
                    check_inventory=(rname not in called_in_act),
                    check_mine_tier=has_tier_cfg and (rname not in called_in_act),
                    base_mine_tier=base_tier,
                    blocked_verbs_set=bv_set,
                    blocked_pairs_set=bp_set,
                    call_stack=frozenset({rname}),
                )

            # Check `<act>` segments in execution order with symbolic turn-local inventory
            act_sym = base_sym.copy()
            for seg in ast_segs:
                if seg.get("seg") != "act":
                    continue
                _check_stmt_symbolic(
                    seg.get("stmt"),
                    act_sym,
                    routines,
                    allowed_set,
                    entity_ref_players,
                    violations,
                    check_inventory=True,
                    check_mine_tier=has_tier_cfg,
                    base_mine_tier=base_tier,
                    blocked_verbs_set=bv_set,
                    blocked_pairs_set=bp_set,
                    call_stack=frozenset(),
                )

        violations = list(dict.fromkeys(violations))

    ok = py_ok and (js_ok if use_node else True) and len(violations) == 0
    return {
        "ok": ok,
        "violations": violations,
        "js_ok": js_ok,
        "py_ok": py_ok,
    }
