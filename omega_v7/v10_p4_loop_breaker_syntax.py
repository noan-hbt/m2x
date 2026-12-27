"""M2X OMEGA v10 — Pillar 4: Loop-Breaker & Zero-Syntax Compiler.

Drives `sterile_repeat_3x` and JS/DSL syntax errors toward 0.0% via three coupled engines:
  1. Part A — Stacked Multi-Fault Recovery & Backtracking Trajectories in real Rust `sim/m2x.World`:
     Injects 1–2 real Rust-executed failed prior turns (`NO_ITEM`, `UNREACHABLE`, `BLOCKED`,
     `NO_FUEL`, `NOT_NEAR_TABLE`, `ENTITY_GONE`, plus `tool_too_weak` / `missing_tool`),
     masks failed turns via `masked_turn_indices`, diagnoses the exact fault signal, pivots
     strategy, NEVER repeats a failed command verbatim, and marks the first verified recovery
     turn in `corrective_turn_indices`.
  2. Part B — Full 93-Symbol & Nested AST Complex DSL Curriculum:
     Covers ALL 93/93 symbols in `dsl/catalog.json` (65 `act`, 6 `q`, 8 `meta`, 14 blueprint
     `prim`s) including `seq[...]`, `if(...) ... else ...`, `repeat(K)`, `until(...)`,
     `@place`, `$ref`, `n=K`, compound `&`/`|`/`!` `expect:`, `save_routine`/`routine`, and
     single-line `blueprint` definitions. Every turn is validated by Node `dsl/parse.js` (0 errors)
     and executed through real Rust `sim/m2x.World`.
  3. Part C — Parser-Fuzzed Syntax-Repair SFT & DPO:
     Applies 18 weighted adversarial mutation families (informed by `commandcode` #2's spec)
     plus `opencode`-generated malformed seeds to produce:
       - Syntax-repair SFT self-correction micro-episodes (masked `<res> invalid 0s | ...` -> fixed)
       - Syntax-repair DPO pairs where `rejected` is VERIFIED `{ok: false}` by Node `dsl/parse.js`
         and `chosen` is VERIFIED `{ok: true}` by Node `dsl/parse.js` and executes in real Rust sim
       - Loop-breaker behavioral DPO pairs where `rejected` repeats a failed command verbatim on
         `w.clone()` and `chosen` pivots and passes in real Rust sim.

Exclusive ownership:
  - Script:  `omega_v7/v10_p4_loop_breaker_syntax.py`
  - Tests:   `omega_v7/test_v10_p4_loop_breaker_syntax.py`
  - Outputs: `data/omega_v10/p4/{sft.jsonl,dpo.jsonl,report.json,cli_audit.json}`
  - Runner:  `data/omega_v10/.opencode_runner_p4/`
  - Seeds:   Strictly `1540000..1549999` (disjoint from all 8 reserved seed ranges).
  - Players: Strictly `SAFE_TRAIN_PLAYERS` (0 of 58 reserved benchmark/demo names).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(ROOT / "omega_v7"), str(ROOT / "sim"), str(ROOT / "dsl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m2x import World  # noqa: E402
from omega_v7.decontamination import (  # noqa: E402
    DecontaminationIndex,
    RESERVED_PLAYER_NAMES,
    SAFE_TRAIN_PLAYERS,
    find_reserved_player_names,
    find_reserved_seeds_in_text,
    is_reserved_seed,
    is_valid_train_seed,
)

# ---------------------------------------------------------------------------
# Constants & Registry Guardrails
# ---------------------------------------------------------------------------

SEED_MIN = 1540000
SEED_MAX = 1549999
MAX_LEN_DIFF_RATIO = 0.35

OUT_DIR = ROOT / "data" / "omega_v10" / "p4"
RUNNER_DIR = ROOT / "data" / "omega_v10" / ".opencode_runner_p4"
CATALOG_PATH = ROOT / "dsl" / "catalog.json"

TARGET_SINGLE_FAULT_SFT = 330
TARGET_STACKED_FAULT_SFT = 330
TARGET_LOOP_DPO = 480
TARGET_NESTED_B2_SFT = 120
TARGET_BLUEPRINT_B3_SFT = 126
TARGET_SYNTAX_REPAIR_SFT = 120
TARGET_SYNTAX_DPO_PER_FAMILY = 40  # 18 * 40 = 720 syntax-repair DPO pairs

MUTATION_FAMILIES: Tuple[str, ...] = (
    "expect_strip",
    "expect_dur_break",
    "seq_delim",
    "if_else_break",
    "repeat_bounds",
    "cond_alias",
    "ref_sigil",
    "place_case",
    "bp_header",
    "block_prefix",
    "count_kw",
    "quote_swap",
    "act_query_meta",
    "layer_row",
    "eof_trunc",
    "numeric_smash",
    "hallucinated_verb",
    "wrong_arity_or_arg",
)

_RESERVED_LOWER = frozenset(n.lower() for n in RESERVED_PLAYER_NAMES)
_SEG_TAG_RE = re.compile(r"^(<think>|<act>|<q>|<meta>|<say>|<say @[^>]+>|<eot>)")


def _assert_seed(seed: int) -> None:
    if not (SEED_MIN <= seed <= SEED_MAX):
        raise ValueError(f"Seed {seed} outside Pillar 4 band {SEED_MIN}..{SEED_MAX}")
    if is_reserved_seed(seed) or not is_valid_train_seed(seed, split="sft"):
        raise ValueError(f"Seed {seed} rejected by decontamination registry")


def _norm_cmd(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip())


def _len_diff_ratio(a: str, b: str) -> float:
    return abs(len(a) - len(b)) / float(max(len(a), len(b), 1))


def _load_catalog_symbols() -> Dict[str, str]:
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    syms: Dict[str, str] = {}
    for k, v in (cat.get("verbs") or {}).items():
        syms[k] = str(v.get("seg", "act"))
    for k in (cat.get("prims") or {}).keys():
        syms[k] = "prim"
    return syms


def _walk_ast_symbols(node: Any, out: Counter[str]) -> None:
    if isinstance(node, list):
        for x in node:
            _walk_ast_symbols(x, out)
        return
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op in ("call", "prim") and node.get("verb"):
        out[str(node["verb"])] += 1
    elif op == "blueprint":
        _walk_ast_symbols(node.get("body"), out)
        return
    for key in ("stmt", "body", "then", "else"):
        if key in node:
            _walk_ast_symbols(node[key], out)
    args = node.get("args")
    if isinstance(args, dict) and "body" in args:
        _walk_ast_symbols(args["body"], out)


# ---------------------------------------------------------------------------
# Batched Node `dsl/parse.js` Validator
# ---------------------------------------------------------------------------


def validate_js_segments(
    items: Sequence[Tuple[str, Optional[Dict[str, Any]]]],
    *,
    return_ast: bool = False,
) -> List[Dict[str, Any]]:
    """Validate `(line, ctx)` pairs via Node `dsl/parse.js::parseSegment` in batches."""
    if not items:
        return []
    js = (
        "const fs=require('fs');"
        "const {parseSegment}=require('./dsl/parse.js');"
        "const reqs=JSON.parse(fs.readFileSync(0,'utf8'));"
        f"const wantAst={'true' if return_ast else 'false'};"
        "const out=reqs.map(r=>{const p=parseSegment(r.src,r.ctx||null);"
        "return p.ok?(wantAst?{ok:true,ast:p.ast}:{ok:true}):{ok:false,error:String(p.error||'err'),at:p.at};});"
        "process.stdout.write(JSON.stringify(out));"
    )
    results: List[Dict[str, Any]] = []
    chunk_size = 600
    for i in range(0, len(items), chunk_size):
        payload = [{"src": src, "ctx": ctx} for src, ctx in items[i : i + chunk_size]]
        proc = subprocess.run(
            ["node", "-e", js],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            cwd=str(ROOT),
            timeout=90,
            check=True,
        )
        results.extend(json.loads(proc.stdout))
    return results


def validate_js_turns(
    items: Sequence[Tuple[str, Optional[Dict[str, Any]]]],
) -> List[Dict[str, Any]]:
    """Validate `(turn_text, ctx)` pairs via Node `dsl/parse.js::parseTurn` in batches."""
    if not items:
        return []
    js = (
        "const fs=require('fs');"
        "const {parseTurn}=require('./dsl/parse.js');"
        "const reqs=JSON.parse(fs.readFileSync(0,'utf8'));"
        "const out=reqs.map(r=>{const p=parseTurn(r.src,r.ctx||null);"
        "return p.ok?{ok:true}:{ok:false,error:String(p.error||'err'),line:p.line,at:p.at};});"
        "process.stdout.write(JSON.stringify(out));"
    )
    results: List[Dict[str, Any]] = []
    chunk_size = 500
    for i in range(0, len(items), chunk_size):
        payload = [{"src": src, "ctx": ctx} for src, ctx in items[i : i + chunk_size]]
        proc = subprocess.run(
            ["node", "-e", js],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            cwd=str(ROOT),
            timeout=90,
            check=True,
        )
        results.extend(json.loads(proc.stdout))
    return results


# ---------------------------------------------------------------------------
# Load `opencode` Generated Language Banks (strictly safe-name filtered)
# ---------------------------------------------------------------------------


def _safe_str_list(vals: Any) -> List[str]:
    if not isinstance(vals, list):
        return []
    out: List[str] = []
    for x in vals:
        if not isinstance(x, str):
            continue
        s = " ".join(x.strip().split())
        if not s:
            continue
        # Strip any accidental reserved name or raw placeholder corruption
        if find_reserved_player_names(s) or find_reserved_seeds_in_text(s):
            continue
        if len(s) <= 180:
            out.append(s)
    return out


def load_worker_banks(p4_dir: Path = OUT_DIR) -> Dict[str, Any]:
    """Load all 6 `opencode` batch JSON files with safe deterministic fallbacks."""
    bank: Dict[str, List[str]] = {
        "order_item_fr": ["Fabrique-moi une pioche en pierre.", "Craft-moi du pain stp.", "Pose un pilier de 3 blocs."],
        "order_table_fr": ["Craft une pioche en fer sur etabli.", "Fais fondre du fer au four.", "Prepare un coffre pres de toi."],
        "order_fuel_fr": ["Fais cuire 2 fer brut au four.", "Fais fondre du sable en verre.", "Cuis 2 boeuf au four."],
        "order_unreachable_fr": ["Monte un pilier de 3 blocs ici.", "Descends de 3 niveaux.", "Remonte jusqu'a la surface."],
        "order_blocked_fr": ["Fais un pont de 3 blocs vers l'est.", "Avance droit vers l'est.", "Traverse la faille vers l'est."],
        "order_gone_fr": ["Attaque le zombie proche.", "Prends le diamant dans le coffre.", "Mine du minerai de diamant."],
        "order_item_en": ["Craft me an iron pickaxe.", "Make some bread please.", "Pillar up 3 blocks here."],
        "order_table_en": ["Craft an iron pickaxe at a table.", "Smelt raw iron in a furnace.", "Craft a chest nearby."],
        "order_fuel_en": ["Smelt 2 raw iron in the furnace.", "Cook 2 beef right now.", "Blast 2 raw iron."],
        "order_unreachable_en": ["Pillar up 3 blocks right here.", "Climb up from this spot.", "Reach the ledge above."],
        "order_blocked_en": ["Bridge 3 blocks east.", "Build a bridge straight east.", "Cross over to the east."],
        "order_gone_en": ["Attack the nearby zombie.", "Grab diamonds from the chest.", "Mine diamond ore around here."],
        "order_mix": ["Craft une stone_pickaxe vite.", "Smelt 2 raw_iron au furnace.", "Bridge 3 blocs east stp.", "Check le chest et take du bread."],
        "think_item_fr": ["manque de materiaux ; je collecte d'abord", "objet absent du sac ; je recupere le precurseur"],
        "think_table_fr": ["poste absent ; j'en pose un pres de moi", "etabli manquant ; je place crafting_table avant"],
        "think_fuel_fr": ["combustible absent ; je mine du charbon", "fuel vide ; je recupere coal puis je relance"],
        "think_unreachable_fr": ["plafond bloque ; je casse le bloc au-dessus", "zone inaccessible ; je degage l'acces"],
        "think_blocked_fr": ["passage bouche ; je casse l'obstacle", "bloc devant ; je nettoie avant de ponter"],
        "think_gone_fr": ["cible disparue ; je scanne la zone", "entite absente ; je verifie les refs actives"],
        "think_pivot_en": ["fault read from res; pivoting to precondition", "never repeating failed call; fixing blocker first"],
        "think_stacked_en": ["two faults hit; resolving blocker then resource", "backtracking cleanly after dual fault"],
        "think_loop_break": ["echec precedent ; interdit de repeter, je pivote", "meme commande inutile ; je change de strategie"],
        "think_syntax_fix": ["erreur syntaxe detectee ; je corrige la ligne DSL", "syntax error caught; repairing exact DSL token"],
        "say_pivot_item_fr": ["Il me manque un objet, je vais le chercher.", "Ressource absente, je recupere d'abord."],
        "say_pivot_table_fr": ["Pas de poste ici, j'en pose un d'abord.", "Il manque la station, je la place."],
        "say_pivot_fuel_fr": ["Plus de combustible, je cherche du charbon.", "Fuel vide, je vais en recuperer."],
        "say_pivot_unreachable_fr": ["Acces bloque au-dessus, je degage d'abord.", "C'est bloque en haut, j'ouvre le passage."],
        "say_pivot_blocked_fr": ["Un bloc gene devant, je le casse puis je reprends.", "Obstacle devant, je nettoie le chemin."],
        "say_pivot_gone_fr": ["Cible introuvable, je scanne autour.", "Plus la, je verifie ce qui existe vraiment."],
        "say_pivot_en": ["That failed, fixing the missing step first.", "Diagnosed the fault, switching strategy now."],
        "say_loop_break": ["Je ne repete pas l'echec, je change d'approche.", "Ca n'a pas passe, je corrige la cause d'abord."],
    }

    def _merge(dst_key: str, src_vals: Any) -> None:
        cleaned = _safe_str_list(src_vals)
        if cleaned:
            bank[dst_key] = list(dict.fromkeys(cleaned))

    f1 = p4_dir / "oc1_fr_item_table_fuel.json"
    if f1.exists():
        d = json.loads(f1.read_text(encoding="utf-8"))
        _merge("order_item_fr", d.get("order_item"))
        _merge("order_table_fr", d.get("order_table"))
        _merge("order_fuel_fr", d.get("order_fuel"))
        _merge("think_item_fr", d.get("think_item"))
        _merge("think_table_fr", d.get("think_table"))
        _merge("think_fuel_fr", d.get("think_fuel"))
        _merge("say_pivot_item_fr", d.get("say_pivot_item"))
        _merge("say_pivot_table_fr", d.get("say_pivot_table"))
        _merge("say_pivot_fuel_fr", d.get("say_pivot_fuel"))

    f2 = p4_dir / "oc2_fr_reach_block_gone.json"
    if f2.exists():
        d = json.loads(f2.read_text(encoding="utf-8"))
        _merge("order_unreachable_fr", d.get("order_unreachable"))
        _merge("order_blocked_fr", d.get("order_blocked"))
        _merge("order_gone_fr", d.get("order_gone"))
        _merge("think_unreachable_fr", d.get("think_unreachable"))
        _merge("think_blocked_fr", d.get("think_blocked"))
        _merge("think_gone_fr", d.get("think_gone"))
        _merge("say_pivot_unreachable_fr", d.get("say_pivot_unreachable"))
        _merge("say_pivot_blocked_fr", d.get("say_pivot_blocked"))
        _merge("say_pivot_gone_fr", d.get("say_pivot_gone"))

    f3 = p4_dir / "oc3_en_all_faults.json"
    if f3.exists():
        d = json.loads(f3.read_text(encoding="utf-8"))
        _merge("order_item_en", d.get("order_item"))
        _merge("order_table_en", d.get("order_table"))
        _merge("order_fuel_en", d.get("order_fuel"))
        _merge("order_unreachable_en", d.get("order_unreachable"))
        _merge("order_blocked_en", d.get("order_blocked"))
        _merge("order_gone_en", d.get("order_gone"))
        _merge("think_pivot_en", d.get("think_pivot_en"))
        _merge("think_stacked_en", d.get("think_stacked_en"))
        _merge("say_pivot_en", d.get("say_pivot_en"))

    f4 = p4_dir / "oc4_mix_backtrack.json"
    if f4.exists():
        d = json.loads(f4.read_text(encoding="utf-8"))
        _merge("order_mix", d.get("order_mix"))
        _merge("think_loop_break", d.get("think_loop_break"))
        _merge("say_loop_break", d.get("say_loop_break"))
        _merge("think_syntax_fix", d.get("think_syntax_fix"))

    oc5_scenarios: List[Dict[str, Any]] = []
    f5 = p4_dir / "oc5_nested_dsl.json"
    if f5.exists():
        d = json.loads(f5.read_text(encoding="utf-8"))
        raw_sc = d.get("scenarios") if isinstance(d, dict) else []
        if isinstance(raw_sc, list):
            for s in raw_sc:
                if not isinstance(s, dict):
                    continue
                act_line = str(s.get("act_line") or "").strip()
                if act_line.startswith("<act>") and not find_reserved_player_names(json.dumps(s)):
                    oc5_scenarios.append(s)

    oc6_bps: List[Dict[str, Any]] = []
    oc6_fuzz: List[Dict[str, Any]] = []
    f6 = p4_dir / "oc6_blueprints_fuzz.json"
    if f6.exists():
        d = json.loads(f6.read_text(encoding="utf-8"))
        for bp in (d.get("blueprints") or []) if isinstance(d, dict) else []:
            if isinstance(bp, dict) and not find_reserved_player_names(json.dumps(bp)):
                oc6_bps.append(bp)
        for mx in (d.get("malformed_examples") or []) if isinstance(d, dict) else []:
            if isinstance(mx, dict) and not find_reserved_player_names(json.dumps(mx)):
                oc6_fuzz.append(mx)

    return {
        "phrases": bank,
        "oc5_scenarios": oc5_scenarios,
        "oc6_blueprints": oc6_bps,
        "oc6_fuzz": oc6_fuzz,
    }


def _pick_lang(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.60:
        return "fr"
    if r < 0.88:
        return "en"
    return "mix"


def _pick_player(rng: random.Random) -> str:
    p = rng.choice(SAFE_TRAIN_PLAYERS)
    assert p.lower() not in _RESERVED_LOWER
    return p


def _pick_phrase(rng: random.Random, phrases: Dict[str, List[str]], key_base: str, lang: str, fallback_fr: str, fallback_en: str) -> str:
    if lang == "en":
        pool = phrases.get(f"{key_base}_en") or [fallback_en]
    elif lang == "mix":
        pool = (phrases.get("order_mix") if key_base.startswith("order_") else phrases.get("say_loop_break" if key_base.startswith("say_") else "think_loop_break")) or [fallback_fr]
    else:
        pool = phrases.get(f"{key_base}_fr") or [fallback_fr]
    return rng.choice(pool)


# ---------------------------------------------------------------------------
# Minimal Real-Rust Episode Helper (exact turn/mask/corrective bookkeeping)
# ---------------------------------------------------------------------------


def _flat_pad(w: World, radius: int = 6) -> Tuple[int, int, int]:
    """Build a reliable flat, bright, mob-free standing pad around player spawn."""
    w.setup(cmd="peaceful", on=True)
    w.setup(cmd="spawning", on=False)
    w.setup(cmd="clear_mobs")
    w.setup(cmd="time", t=2000)
    w.setup(cmd="rain", on=False)
    p = list(w.state()["pos"])
    px, py, pz = int(p[0]), int(p[1]), int(p[2])
    w.setup(cmd="fill", **{"from": [px - radius, py - 2, pz - radius], "to": [px + radius, py - 1, pz + radius], "block": "dirt"})
    w.setup(cmd="fill", **{"from": [px - radius, py - 1, pz - radius], "to": [px + radius, py - 1, pz - radius], "block": "grass_block"})
    w.setup(cmd="fill", **{"from": [px - radius, py, pz - radius], "to": [px + radius, py + 6, pz + radius], "block": "air"})
    w.setup(cmd="clear_inv")
    w.setup(cmd="hp", v=20)
    w.setup(cmd="food", v=20)
    w.setup(cmd="sat", v=5)
    return px, py, pz


def _short_think(body: str, salt: str = "") -> str:
    clean = " ".join(body.strip().split()).replace("\n", " ")
    if salt:
        cand = f"{clean} ({salt})"
        if len(cand) <= 105:
            clean = cand
    if len(clean) > 120:
        clean = clean[:117].rsplit(" ", 1)[0]
    return f"<think> {clean}"


def _short_say(body: str) -> str:
    clean = " ".join(body.strip().split()).replace("\n", " ")
    if len(clean) > 110:
        clean = clean[:107].rsplit(" ", 1)[0]
    return f"<say> {clean}"


class _SimEp:
    """Tracks real Rust execution, exact stream lines, masked/corrective indices, and JS-check items."""

    def __init__(self, w: World, ep_id: str, seed: int, family: str, player: str, lang: str) -> None:
        self.w = w
        self.ep_id = ep_id
        self.seed = seed
        self.family = family
        self.player = player
        self.lang = lang
        self.lines: List[str] = []
        self.turns: List[Dict[str, Any]] = []
        self.masked_turn_indices: List[int] = []
        self.corrective_turn_indices: List[int] = []
        self.js_turns: List[Tuple[str, Optional[Dict[str, Any]]]] = []
        self.ctx: Dict[str, Any] = {
            "players": [player],
            "places": ["home", "mine"],
            "blueprints": [],
            "routines": [],
        }
        self._turn_idx = 0
        self.faults: List[str] = []
        self.failed_acts: List[str] = []
        self.recovery_acts: List[str] = []

    def obs(self) -> str:
        s = self.w.obs()
        self.lines.append(s)
        return s

    def chat(self, msg: str) -> None:
        self.lines.append(f"<chat {self.player}> {msg}")

    def ev(self, msg: str) -> None:
        self.lines.append(f"<ev> {msg}")

    def prompt_so_far(self) -> str:
        return "\n".join(self.lines) + "\n"

    def _update_ctx_from_meta(self, meta_line: str) -> None:
        s = meta_line.strip()
        m_bp = re.match(r"^<meta>\s+blueprint\s+([a-z0-9_]+)\s+size=", s)
        if m_bp and m_bp.group(1) not in self.ctx["blueprints"]:
            self.ctx["blueprints"].append(m_bp.group(1))
        m_mk = re.match(r"^<meta>\s+mark\s+([a-z0-9_]+)\b", s)
        if m_mk and m_mk.group(1) not in self.ctx["places"]:
            self.ctx["places"].append(m_mk.group(1))
        m_rt = re.match(r"^<meta>\s+save_routine\s+([a-z0-9_]+)\b", s)
        if m_rt and m_rt.group(1) not in self.ctx["routines"]:
            self.ctx["routines"].append(m_rt.group(1))
        m_fg = re.match(r"^<meta>\s+forget\s+([a-z0-9_]+)\b", s)
        if m_fg:
            k = m_fg.group(1)
            for key in ("places", "blueprints", "routines"):
                if k in self.ctx[key]:
                    self.ctx[key].remove(k)

    def _obs_ref_limits(self) -> Dict[str, int]:
        # Count latest $b/$e/$c entries from last <obs> block for strict parse.js ctx validation
        for blk in reversed(self.lines):
            if blk.startswith("<obs>"):
                b_cnt = len(re.findall(r"^\$b\d+\b", blk, flags=re.MULTILINE))
                e_cnt = len(re.findall(r"^\$e\d+\b", blk, flags=re.MULTILINE))
                c_cnt = len(re.findall(r"^\$c\d+\b", blk, flags=re.MULTILINE))
                return {"b": max(1, b_cnt + 2), "e": max(1, e_cnt + 2), "c": max(1, c_cnt + 2)}
        return {"b": 8, "e": 8, "c": 8}

    def run_turn(
        self,
        segs: Sequence[str],
        *,
        masked: bool = False,
        corrective: bool = False,
        expect_fail: bool = False,
        validate_turn: bool = True,
    ) -> List[str]:
        t_lines = [s.strip() for s in segs if s.strip()]
        if not t_lines or t_lines[-1] != "<eot>":
            t_lines.append("<eot>")
        ctx_snap = {
            "players": list(self.ctx["players"]),
            "places": list(self.ctx["places"]),
            "blueprints": list(self.ctx["blueprints"]),
            "routines": list(self.ctx["routines"]),
        }
        # Only constrain refs when no $ref outside obs appears (keep real ctx otherwise)
        turn_text = "\n".join(t_lines)
        if validate_turn:
            self.js_turns.append((turn_text, ctx_snap))
        self.lines.extend(t_lines)

        out_all: List[str] = []
        action_lines: List[str] = []
        for s in t_lines:
            if s.startswith(("<act>", "<q>", "<meta>")):
                res = self.w.do(s)
                out_all.extend(res)
                self.lines.extend(res)
                if s.startswith("<meta>"):
                    self._update_ctx_from_meta(s)
                if s.startswith("<act>"):
                    action_lines.append(s)

        joined = " ".join(out_all)
        if expect_fail and not any(k in joined for k in ("failed", "partial", "invalid")):
            raise RuntimeError(f"[{self.ep_id}] Expected Rust fail for {t_lines}, got: {out_all}")
        if (not expect_fail) and ("<res> invalid" in joined):
            raise RuntimeError(f"[{self.ep_id}] Unexpected invalid from Rust: {t_lines} -> {out_all}")

        tidx = self._turn_idx
        self._turn_idx += 1
        if masked:
            self.masked_turn_indices.append(tidx)
            for a in action_lines:
                self.failed_acts.append(_norm_cmd(a))
        if corrective:
            self.corrective_turn_indices.append(tidx)
            for a in action_lines:
                self.recovery_acts.append(_norm_cmd(a))

        self.turns.append({
            "idx": tidx,
            "lines": t_lines,
            "res": out_all,
            "masked": masked,
            "corrective": corrective,
        })
        return out_all

    def run_invalid_turn_for_repair(self, bad_seg: str, js_error: str, think_txt: str) -> None:
        t_lines = [_short_think(think_txt), bad_seg.strip(), "<eot>"]
        self.lines.extend(t_lines)
        res_line = f"<res> invalid 0s | {js_error}"
        self.lines.append(res_line)
        tidx = self._turn_idx
        self._turn_idx += 1
        self.masked_turn_indices.append(tidx)
        self.failed_acts.append(_norm_cmd(bad_seg))
        self.turns.append({"idx": tidx, "lines": t_lines, "res": [res_line], "masked": True, "corrective": False})

    def to_record(self, stage: str = "stage3_v10_p4_loop_syntax", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # Anti-loop invariant: no corrective recovery action may repeat a failed action verbatim
        failed_set = set(self.failed_acts)
        for ra in self.recovery_acts:
            if ra in failed_set:
                raise RuntimeError(f"[{self.ep_id}] ANTI-LOOP VIOLATION: recovery repeated failed act: {ra}")
        text = "\n".join(self.lines) + "\n"
        rec: Dict[str, Any] = {
            "id": self.ep_id,
            "seed": int(self.seed),
            "family": self.family,
            "stage": stage,
            "lang": self.lang,
            "player": self.player,
            "actors": [self.player],
            "faults": list(self.faults),
            "text": text,
            "stream": list(self.lines),
            "masked_turn_indices": list(self.masked_turn_indices),
            "corrective_turn_indices": list(self.corrective_turn_indices),
            "sterile_repeat_3x": 0,
        }
        if extra:
            rec.update(extra)
        return rec


def _make_dpo_pair(
    pair_id: str,
    ep_id: str,
    category: str,
    seed: int,
    player: str,
    prompt: str,
    chosen_think: str,
    chosen_say: str,
    chosen_act: str,
    rej_act: str,
    *,
    violation: str,
    rej_think: Optional[str] = None,
    rej_say: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    ct = chosen_think if chosen_think.startswith("<think>") else _short_think(chosen_think)
    cs = chosen_say if chosen_say.startswith("<say>") else _short_say(chosen_say)
    rt = (rej_think if rej_think.startswith("<think>") else _short_think(rej_think)) if rej_think else ct
    rs = (rej_say if rej_say.startswith("<say>") else _short_say(rej_say)) if rej_say else cs

    chosen = f"{ct}\n{cs}\n{chosen_act.strip()}\n<eot>\n"
    rejected = f"{rt}\n{rs}\n{rej_act.strip()}\n<eot>\n"
    if _norm_cmd(chosen) == _norm_cmd(rejected):
        return None
    lr = _len_diff_ratio(chosen, rejected)
    if lr > MAX_LEN_DIFF_RATIO:
        return None
    # Ensure exact segment parity (<think>, <say>, <eot> present in both)
    assert "<think>" in chosen and "<think>" in rejected
    assert "<say>" in chosen and "<say>" in rejected
    assert "<eot>" in chosen and "<eot>" in rejected
    pair: Dict[str, Any] = {
        "id": pair_id,
        "root_id": ep_id,
        "cluster_id": f"{category}_{seed}",
        "source": "omega_v10_p4",
        "category": category,
        "seed": int(seed),
        "player": player,
        "actors": [player],
        "prompt": prompt if prompt.endswith("\n") else prompt + "\n",
        "chosen": chosen,
        "rejected": rejected,
        "len_diff_ratio": round(lr, 4),
        "proven_violation": violation,
    }
    if meta:
        pair.update(meta)
    return pair


def _verify_fail_on_clone(w: World, rej_act: str) -> List[str]:
    wc = w.clone()
    return wc.do(rej_act)


def _find_chest_ref(obs_text: str) -> Optional[str]:
    m = re.search(r"^(\$c\d+)\b", obs_text, flags=re.MULTILINE)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# PART A — Stacked Multi-Fault Recovery & Backtracking (Real Rust World)
# ---------------------------------------------------------------------------


def _build_single_fault_episode(
    kind: str,
    seed: int,
    rng: random.Random,
    phrases: Dict[str, List[str]],
) -> Tuple[_SimEp, Optional[Dict[str, Any]]]:
    _assert_seed(seed)
    player = _pick_player(rng)
    lang = _pick_lang(rng)
    ep_id = f"v10p4_sf_{kind}_{seed}"
    w = World(seed=seed)
    px, py, pz = _flat_pad(w, radius=6)
    ep = _SimEp(w, ep_id, seed, f"P4_single_fault_{kind}", player, lang)
    dpo: Optional[Dict[str, Any]] = None
    salt = f"({px},{py},{pz})"

    if kind == "no_item_craft":
        spec = rng.choice([
            ("stone_pickaxe", "cobblestone", 3, [("stick", 2)], "craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s"),
            ("iron_pickaxe", "iron_ingot", 3, [("stick", 2)], "craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 15s"),
            ("shield", "iron_ingot", 1, [("oak_planks", 6)], "craft shield expect: have(shield)>=+1 in 15s"),
            ("bread", "wheat", 3, [], "craft bread expect: have(bread)>=+1 in 15s"),
        ])
        out_item, miss_item, miss_n, pre_inv, act_body = spec
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        for it, n in pre_inv:
            w.setup(cmd="give", item=it, n=n)
        w.setup(cmd="chest", pos=[px - 1, py, pz], items=[[miss_item, miss_n + 2]])
        obs0 = ep.obs()
        cref = _find_chest_ref(obs0) or "$c0"
        ep.faults.append("NO_ITEM")
        ep.chat(_pick_phrase(rng, phrases, "order_item", lang, f"Craft-moi {out_item}.", f"Craft me {out_item}."))
        bad_act = f"<act> {act_body}"
        ep.run_turn([_short_think(f"je tente craft {out_item}", salt), bad_act], masked=True, expect_fail=True)
        obs1 = ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, bad_act)
        pivot_act = f"<act> take {miss_item} n={miss_n} chest={cref} expect: have({miss_item})>=+{miss_n} in 15s"
        c_think = _pick_phrase(rng, phrases, "think_item", lang, f"manque {miss_n} {miss_item}, je prends dans {cref}", f"missing {miss_n} {miss_item}, taking from {cref}")
        c_say = _pick_phrase(rng, phrases, "say_pivot_item", lang, f"Il manque {miss_n} {miss_item}, je vais en prendre au coffre.", f"Missing {miss_n} {miss_item}, pulling from the chest.")
        r_think = _pick_phrase(rng, phrases, "think_item", lang, f"je relance craft {out_item} sans prendre {miss_item}", f"retrying craft {out_item} without taking {miss_item}")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_no_item", seed, player, p_dpo,
                _short_think(c_think, salt), c_say, pivot_act, bad_act,
                violation="sterile_repeat_NO_ITEM", rej_think=_short_think(r_think, salt),
                meta={"fault": "NO_ITEM", "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think(f"missing {miss_n} {miss_item} -> take {cref}", salt), _short_say(c_say), pivot_act], corrective=True)
        ep.run_turn([_short_think(f"{miss_item} pret -> craft {out_item}", salt), bad_act])

    elif kind == "no_item_food_pillar":
        sub = seed % 2
        if sub == 0:
            w.setup(cmd="food", v=12)
            w.setup(cmd="chest", pos=[px + 2, py, pz], items=[["bread", 3]])
            obs0 = ep.obs()
            cref = _find_chest_ref(obs0) or "$c0"
            ep.faults.append("NO_ITEM")
            ep.chat(_pick_phrase(rng, phrases, "order_item", lang, "Mange un truc, ta faim baisse.", "Eat something, food is low."))
            bad_act = "<act> eat expect: food>=16 in 12s"
            ep.run_turn([_short_think("faim basse, je mange", salt), bad_act], masked=True, expect_fail=True)
            ep.obs()
            p_dpo = ep.prompt_so_far()
            rr = _verify_fail_on_clone(w, bad_act)
            pivot_act = f"<act> take bread n=1 chest={cref} expect: have(bread)>=+1 in 12s"
            c_say = _pick_phrase(rng, phrases, "say_pivot_item", lang, "Aucune bouffe sur moi, je prends du pain au coffre.", "No food on me, grabbing bread from the chest.")
            if "failed" in " ".join(rr):
                dpo = _make_dpo_pair(
                    f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_no_item", seed, player, p_dpo,
                    _short_think(f"no food -> take bread {cref}", salt), c_say, pivot_act, bad_act,
                    violation="sterile_repeat_NO_ITEM", rej_think=_short_think("retry eat empty inv anyway", salt),
                    meta={"fault": "NO_ITEM", "rej_rust_res": rr[:2]},
                )
            ep.run_turn([_short_think(f"no food -> take bread {cref}", salt), _short_say(c_say), pivot_act], corrective=True)
            ep.run_turn([_short_think("pain recupere -> eat", salt), "<act> eat food=bread expect: food>=16 in 12s"])
        else:
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
            w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="stone")
            w.setup(cmd="setblock", pos=[px + 3, py, pz], block="stone")
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            ep.obs()
            ep.faults.append("NO_ITEM")
            ep.chat(_pick_phrase(rng, phrases, "order_item", lang, "Monte d'un pilier de 2 blocs.", "Pillar up 2 blocks here."))
            bad_act = "<act> pillar_up 2 block=cobblestone expect: y>=+2 in 15s"
            ep.run_turn([_short_think("pilier cobblestone 2 blocs", salt), bad_act], masked=True, expect_fail=True)
            ep.obs()
            p_dpo = ep.prompt_so_far()
            rr = _verify_fail_on_clone(w, bad_act)
            pivot_act = "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"
            c_say = _pick_phrase(rng, phrases, "say_pivot_item", lang, "Plus de cobble, j'en mine 2 d'abord.", "No cobblestone, mining 2 stone first.")
            if "failed" in " ".join(rr):
                dpo = _make_dpo_pair(
                    f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_no_item", seed, player, p_dpo,
                    _short_think("no blocks -> mine stone n=2", salt), c_say, pivot_act, bad_act,
                    violation="sterile_repeat_NO_ITEM", rej_think=_short_think("retry pillar_up without cobble", salt),
                    meta={"fault": "NO_ITEM", "rej_rust_res": rr[:2]},
                )
            ep.run_turn([_short_think("0 cobble -> mine stone n=2", salt), _short_say(c_say), pivot_act], corrective=True)
            ep.run_turn([_short_think("cobble prete -> pillar_up 2", salt), bad_act])

    elif kind == "not_near_table":
        sub = seed % 3
        if sub == 0:
            w.setup(cmd="give", item="iron_ingot", n=3)
            w.setup(cmd="give", item="stick", n=2)
            w.setup(cmd="give", item="crafting_table", n=1)
            job_act = "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 15s"
            pivot_act = "<act> place crafting_table expect: ok in 10s"
            station = "crafting_table"
        elif sub == 1:
            w.setup(cmd="give", item="raw_iron", n=2)
            w.setup(cmd="give", item="coal", n=2)
            w.setup(cmd="give", item="furnace", n=1)
            job_act = "<act> smelt raw_iron n=2 fuel=coal expect: have(iron_ingot)>=+2 in 40s"
            pivot_act = "<act> place furnace expect: ok in 10s"
            station = "furnace"
        else:
            w.setup(cmd="give", item="beef", n=2)
            w.setup(cmd="give", item="coal", n=2)
            w.setup(cmd="give", item="smoker", n=1)
            job_act = "<act> smoke beef n=2 fuel=coal expect: have(cooked_beef)>=+2 in 30s"
            pivot_act = "<act> place smoker expect: ok in 10s"
            station = "smoker"
        ep.obs()
        ep.faults.append("NOT_NEAR_TABLE")
        ep.chat(_pick_phrase(rng, phrases, "order_table", lang, f"Utilise un {station} pour finir ca.", f"Use a {station} to finish this."))
        ep.run_turn([_short_think(f"lancement direct sans verifier {station}", salt), job_act], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, job_act)
        c_say = _pick_phrase(rng, phrases, "say_pivot_table", lang, f"Pas de {station} proche, je le pose d'abord.", f"No {station} nearby, placing it first.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_not_near_table", seed, player, p_dpo,
                _short_think(f"missing {station} -> place {station}", salt), c_say, pivot_act, job_act,
                violation="sterile_repeat_NOT_NEAR_TABLE", rej_think=_short_think(f"retry job without placing {station}", salt),
                meta={"fault": "NOT_NEAR_TABLE", "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think(f"missing_tool {station} -> place", salt), _short_say(c_say), pivot_act], corrective=True)
        ep.run_turn([_short_think(f"{station} pose -> relance job", salt), job_act])

    elif kind == "no_fuel":
        sub = seed % 2
        if sub == 0:
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
            w.setup(cmd="setblock", pos=[px + 3, py, pz], block="coal_ore")
            w.setup(cmd="setblock", pos=[px + 3, py + 1, pz], block="coal_ore")
            w.setup(cmd="give", item="raw_iron", n=2)
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            bad_act = "<act> smelt raw_iron n=2 expect: have(iron_ingot)>=+2 in 40s"
            pivot_act = "<act> mine coal_ore n=1 expect: have(coal)>=+1 in 20s"
        else:
            w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
            w.setup(cmd="setblock", pos=[px - 2, py, pz], block="oak_log")
            w.setup(cmd="give", item="beef", n=1)
            w.setup(cmd="give", item="stone_axe", n=1)
            bad_act = "<act> smelt beef n=1 expect: have(cooked_beef)>=+1 in 25s"
            pivot_act = "<act> seq[mine oak_log n=1; craft oak_planks n=4] expect: have(oak_planks)>=+4 in 20s"
        ep.obs()
        ep.faults.append("NO_FUEL")
        ep.chat(_pick_phrase(rng, phrases, "order_fuel", lang, "Fais cuire ca dans le four.", "Smelt that in the furnace."))
        ep.run_turn([_short_think("four proche, j'essaie cuisson", salt), bad_act], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, bad_act)
        c_say = _pick_phrase(rng, phrases, "say_pivot_fuel", lang, "Pas de combustible, j'en recupere avant.", "No fuel left, grabbing fuel first.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_no_fuel", seed, player, p_dpo,
                _short_think("need fuel -> mine fuel first", salt), c_say, pivot_act, bad_act,
                violation="sterile_repeat_NO_FUEL", rej_think=_short_think("retry smelt with zero fuel", salt),
                meta={"fault": "NO_FUEL", "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("NO_FUEL -> recup combustible", salt), _short_say(c_say), pivot_act], corrective=True)
        ep.run_turn([_short_think("fuel ok -> cuisson", salt), bad_act])

    elif kind == "unreachable_ceiling":
        w.setup(cmd="give", item="cobblestone", n=8)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px, py + 2, pz], block="stone")
        ep.obs()
        ep.faults.append("UNREACHABLE")
        ep.chat(_pick_phrase(rng, phrases, "order_unreachable", lang, "Monte d'un pilier de 2 blocs ici.", "Pillar up 2 blocks right here."))
        bad_act = "<act> pillar_up 2 block=cobblestone expect: y>=+2 in 15s"
        ep.run_turn([_short_think("pilier 2 blocs direct", salt), bad_act], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, bad_act)
        pivot_act = f"<act> break ({px},{py + 2},{pz}) expect: ok in 10s"
        c_say = _pick_phrase(rng, phrases, "say_pivot_unreachable", lang, "Plafond juste au-dessus, je le casse puis je monte.", "Ceiling right above, breaking it before pillaring.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_unreachable", seed, player, p_dpo,
                _short_think(f"ceiling at ({px},{py+2},{pz}) -> break", salt), c_say, pivot_act, bad_act,
                violation="sterile_repeat_UNREACHABLE", rej_think=_short_think("retry pillar_up under same ceiling", salt),
                meta={"fault": "UNREACHABLE", "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think(f"ceiling above -> break ({px},{py+2},{pz})", salt), _short_say(c_say), pivot_act], corrective=True)
        ep.run_turn([_short_think("plafond degage -> pillar_up 2", salt), bad_act])

    elif kind == "blocked_bridge":
        w.setup(cmd="give", item="cobblestone", n=12)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="cobblestone")
        w.setup(cmd="setblock", pos=[px + 1, py + 1, pz], block="cobblestone")
        w.setup(cmd="fill", **{"from": [px + 2, py - 1, pz], "to": [px + 4, py - 1, pz], "block": "air"})
        ep.obs()
        ep.faults.append("BLOCKED")
        ep.chat(_pick_phrase(rng, phrases, "order_blocked", lang, "Fais un pont de 3 blocs vers l'est.", "Build a 3-block bridge east."))
        bad_act = "<act> bridge east 3 block=cobblestone expect: ok in 20s"
        ep.run_turn([_short_think("pont est 3 blocs", salt), bad_act], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, bad_act)
        pivot_act = f"<act> break [({px + 1},{py},{pz}),({px + 1},{py + 1},{pz})] expect: ok in 12s"
        c_say = _pick_phrase(rng, phrases, "say_pivot_blocked", lang, "Obstacle juste a l'est, je le casse d'abord.", "Blocker right east, breaking it first.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_blocked", seed, player, p_dpo,
                _short_think("blocked east -> break obstacle pair", salt), c_say, pivot_act, bad_act,
                violation="sterile_repeat_BLOCKED", rej_think=_short_think("retry bridge east into solid wall", salt),
                meta={"fault": "BLOCKED", "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("BLOCKED -> break wall east", salt), _short_say(c_say), pivot_act], corrective=True)
        ep.run_turn([_short_think("passage ouvert -> bridge east 3", salt), bad_act])

    elif kind == "entity_gone":
        sub = seed % 3
        if sub == 0:
            # Chest gone at claimed pos (>8m away from real chest); real chest sits nearby
            w.setup(cmd="chest", pos=[px - 2, py, pz], items=[["iron_ingot", 4]])
            bad_act = f"<act> take iron_ingot n=2 chest=({px + 10},{py},{pz + 10}) expect: have(iron_ingot)>=+2 in 15s"
            ep.obs()
            ep.faults.append("ENTITY_GONE")
            ep.chat(_pick_phrase(rng, phrases, "order_gone", lang, "Prends 2 fer dans le coffre a l'est.", "Grab 2 iron from the east chest."))
            ep.run_turn([_short_think("je tente le coffre indique", salt), bad_act], masked=True, expect_fail=True)
            ep.obs()
            p_dpo = ep.prompt_so_far()
            rr = _verify_fail_on_clone(w, bad_act)
            q_act = "<q> find iron_ingot in=chests"
            c_say = _pick_phrase(rng, phrases, "say_pivot_gone", lang, "Aucun coffre la-bas, je cherche le vrai coffre.", "No chest there, locating the real chest.")
            if "failed" in " ".join(rr):
                dpo = _make_dpo_pair(
                    f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_entity_gone", seed, player, p_dpo,
                    _short_think("no chest there -> q find iron_ingot", salt), c_say, q_act, bad_act,
                    violation="sterile_repeat_ENTITY_GONE", rej_think=_short_think("retry missing chest coords again", salt),
                    meta={"fault": "ENTITY_GONE", "rej_rust_res": rr[:2]},
                )
            ep.run_turn([_short_think("ENTITY_GONE chest -> find iron_ingot", salt), _short_say(c_say), q_act], corrective=True)
            obs_q = ep.obs()
            cref = _find_chest_ref(obs_q) or "$c0"
            ep.run_turn([_short_think(f"vrai coffre trouve {cref} -> take 2", salt), f"<act> take iron_ingot n=2 chest={cref} expect: have(iron_ingot)>=+2 in 15s"])
        elif sub == 1:
            # Mob gone; scan then safe fallback explore
            ep.obs()
            ep.faults.append("ENTITY_GONE")
            ep.chat(_pick_phrase(rng, phrases, "order_gone", lang, "Attaque le zombie pres de toi.", "Attack the zombie nearby."))
            bad_act = "<act> attack zombie expect: ok in 12s"
            ep.run_turn([_short_think("je cherche zombie proche", salt), bad_act], masked=True, expect_fail=True)
            ep.obs()
            p_dpo = ep.prompt_so_far()
            rr = _verify_fail_on_clone(w, bad_act)
            pivot_q = "<q> scan radius=16"
            c_say = _pick_phrase(rng, phrases, "say_pivot_gone", lang, "Aucun zombie visible ici, je scanne la zone.", "No zombie nearby, scanning around instead.")
            if "failed" in " ".join(rr):
                dpo = _make_dpo_pair(
                    f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_entity_gone", seed, player, p_dpo,
                    _short_think("mob gone -> scan radius=16", salt), c_say, pivot_q, bad_act,
                    violation="sterile_repeat_ENTITY_GONE", rej_think=_short_think("retry attack absent zombie", salt),
                    meta={"fault": "ENTITY_GONE", "rej_rust_res": rr[:2]},
                )
            ep.run_turn([_short_think("no zombie -> scan autour", salt), _short_say(c_say), pivot_q], corrective=True)
            ep.run_turn([_short_think("zone sure -> petite exploration", salt), "<act> explore dir=north radius=12 prefer=unexplored expect: ok in 20s"])
        else:
            # No diamond_ore within 32 -> scan/find iron_ore (present nearby)
            w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
            w.setup(cmd="give", item="stone_pickaxe", n=1)
            ep.obs()
            ep.faults.append("ENTITY_GONE")
            ep.chat(_pick_phrase(rng, phrases, "order_gone", lang, "Mine un diamant juste ici.", "Mine diamond ore right here."))
            bad_act = "<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 15s"
            ep.run_turn([_short_think("verification diamant autour", salt), bad_act], masked=True, expect_fail=True)
            ep.obs()
            p_dpo = ep.prompt_so_far()
            rr = _verify_fail_on_clone(w, bad_act)
            pivot_act = "<act> mine iron_ore n=1 expect: have(raw_iron)>=+1 in 15s"
            c_say = _pick_phrase(rng, phrases, "say_pivot_gone", lang, "Pas de diamant dans 32 blocs, je prends le fer visible.", "No diamond within 32, mining visible iron instead.")
            if "failed" in " ".join(rr):
                dpo = _make_dpo_pair(
                    f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_entity_gone", seed, player, p_dpo,
                    _short_think("no diamond_ore -> pivot iron_ore", salt), c_say, pivot_act, bad_act,
                    violation="sterile_repeat_ENTITY_GONE", rej_think=_short_think("retry mine missing diamond_ore", salt),
                    meta={"fault": "ENTITY_GONE", "rej_rust_res": rr[:2]},
                )
            ep.run_turn([_short_think("no diamond within 32 -> iron_ore", salt), _short_say(c_say), pivot_act], corrective=True)

    elif kind == "tool_too_weak":
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="chest", pos=[px - 1, py, pz], items=[["stone_pickaxe", 1]])
        obs0 = ep.obs()
        cref = _find_chest_ref(obs0) or "$c0"
        ep.faults.append("NO_ITEM")
        ep.chat(_pick_phrase(rng, phrases, "order_item", lang, "Mine le minerai de fer devant toi.", "Mine the iron ore ahead."))
        bad_act = "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 15s"
        ep.run_turn([_short_think("test minage iron_ore wooden_pickaxe", salt), bad_act], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, bad_act)
        pivot_act = f"<act> take stone_pickaxe n=1 chest={cref} expect: have(stone_pickaxe)>=+1 in 15s"
        c_say = _pick_phrase(rng, phrases, "say_pivot_item", lang, "Pioche bois trop faible, je prends la pierre au coffre.", "Wood pick too weak, grabbing stone pick from chest.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_sf_{kind}_{seed}", ep_id, "loop_breaker_tool_weak", seed, player, p_dpo,
                _short_think(f"tool_too_weak -> take stone_pickaxe {cref}", salt), c_say, pivot_act, bad_act,
                violation="sterile_repeat_TOOL_TOO_WEAK", rej_think=_short_think("retry wooden_pickaxe on iron_ore", salt),
                meta={"fault": "tool_too_weak", "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think(f"tool_too_weak -> take {cref}", salt), _short_say(c_say), pivot_act], corrective=True)
        ep.run_turn([_short_think("stone_pickaxe ok -> mine iron_ore", salt), "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 15s"])

    else:
        raise ValueError(f"Unknown single fault kind: {kind}")

    return ep, dpo


def _build_stacked_two_fault_episode(
    combo: str,
    seed: int,
    rng: random.Random,
    phrases: Dict[str, List[str]],
) -> Tuple[_SimEp, Optional[Dict[str, Any]]]:
    _assert_seed(seed)
    player = _pick_player(rng)
    lang = _pick_lang(rng)
    ep_id = f"v10p4_st_{combo}_{seed}"
    w = World(seed=seed)
    px, py, pz = _flat_pad(w, radius=6)
    ep = _SimEp(w, ep_id, seed, f"P4_stacked_2fault_{combo}", player, lang)
    dpo: Optional[Dict[str, Any]] = None
    salt = f"({px},{py},{pz})"

    if combo == "S1_item_then_table":
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="crafting_table", n=1)
        w.setup(cmd="chest", pos=[px - 1, py, pz], items=[["iron_ingot", 3]])
        obs0 = ep.obs()
        cref = _find_chest_ref(obs0) or "$c0"
        ep.faults.extend(["NO_ITEM", "NOT_NEAR_TABLE"])
        ep.chat(_pick_phrase(rng, phrases, "order_table", lang, "Fabrique une pioche en fer.", "Craft an iron pickaxe."))
        fail1 = "<act> craft iron_pickaxe expect: have(iron_pickaxe)>=+1 in 15s"
        ep.run_turn([_short_think("craft iron_pickaxe direct", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        take_act = f"<act> take iron_ingot n=3 chest={cref} expect: have(iron_ingot)>=+3 in 15s"
        ep.run_turn([_short_think(f"NO_ITEM -> take 3 iron_ingot {cref}", salt), take_act], corrective=True)
        ep.obs()
        ep.run_turn([_short_think("fer pret, relance craft", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail1)
        place_act = "<act> place crafting_table expect: ok in 10s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Fer OK mais pas d'etabli, je le pose avant de crafter.", "Got iron now but no table, placing it before crafting.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("2e echec NOT_NEAR_TABLE -> place table", salt), c_say, place_act, fail1,
                violation="sterile_repeat_STACKED_S1", rej_think=_short_think("retry craft third time without table", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("NOT_NEAR_TABLE -> place crafting_table", salt), _short_say(c_say), place_act], corrective=True)
        ep.run_turn([_short_think("materiaux+etabli prets -> craft", salt), fail1])

    elif combo == "S2_fuel_then_table":
        w.setup(cmd="give", item="raw_iron", n=2)
        w.setup(cmd="give", item="furnace", n=1)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 3, py, pz], block="coal_ore")
        ep.obs()
        ep.faults.extend(["NO_FUEL", "NOT_NEAR_TABLE"])
        ep.chat(_pick_phrase(rng, phrases, "order_fuel", lang, "Fais fondre 2 fer brut.", "Smelt 2 raw iron."))
        fail1 = "<act> smelt raw_iron n=2 expect: have(iron_ingot)>=+2 in 40s"
        ep.run_turn([_short_think("test smelt raw_iron", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        ep.run_turn([_short_think("NO_FUEL -> mine coal_ore", salt), "<act> mine coal_ore n=1 expect: have(coal)>=+1 in 15s"], corrective=True)
        ep.obs()
        ep.run_turn([_short_think("charbon pret -> smelt", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail1)
        pivot2 = "<act> place furnace expect: ok in 10s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Charbon OK, il manque le four ; je le pose.", "Fuel ready, furnace missing; placing it now.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("2e echec NOT_NEAR_TABLE -> place furnace", salt), c_say, pivot2, fail1,
                violation="sterile_repeat_STACKED_S2", rej_think=_short_think("retry smelt without furnace", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("NOT_NEAR_TABLE -> place furnace", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("fuel+four prets -> smelt", salt), fail1])

    elif combo == "S3_item_then_fuel":
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="setblock", pos=[px + 3, py, pz], block="coal_ore")
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="chest", pos=[px - 1, py, pz], items=[["raw_iron", 2]])
        obs0 = ep.obs()
        cref = _find_chest_ref(obs0) or "$c0"
        ep.faults.extend(["NO_ITEM", "NO_FUEL"])
        ep.chat(_pick_phrase(rng, phrases, "order_fuel", lang, "Cuis 2 fer brut au four.", "Smelt 2 raw iron in furnace."))
        fail1 = "<act> smelt raw_iron n=2 expect: have(iron_ingot)>=+2 in 40s"
        ep.run_turn([_short_think("smelt raw_iron", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        ep.run_turn([_short_think(f"NO_ITEM -> take raw_iron {cref}", salt), f"<act> take raw_iron n=2 chest={cref} expect: have(raw_iron)>=+2 in 15s"], corrective=True)
        ep.obs()
        ep.run_turn([_short_think("raw_iron pret -> smelt", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail1)
        pivot2 = "<act> mine coal_ore n=1 expect: have(coal)>=+1 in 15s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Fer recupere mais plus de fuel, je mine du charbon.", "Got raw iron but no fuel, mining coal now.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("2e echec NO_FUEL -> mine coal_ore", salt), c_say, pivot2, fail1,
                violation="sterile_repeat_STACKED_S3", rej_think=_short_think("retry smelt without mining fuel", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("NO_FUEL -> mine coal_ore", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("raw_iron+coal ok -> smelt", salt), fail1])

    elif combo == "S4_ceiling_then_no_blocks":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="fill", **{"from": [px - 6, py + 2, pz - 6], "to": [px + 6, py + 2, pz + 6], "block": "stone"})
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px + 1, py + 1, pz], block="stone")
        ep.obs()
        ep.faults.extend(["UNREACHABLE", "NO_ITEM"])
        ep.chat(_pick_phrase(rng, phrases, "order_unreachable", lang, "Monte d'un pilier de 2 blocs ici.", "Pillar up 2 blocks here."))
        fail1 = "<act> pillar_up 2 block=cobblestone expect: y>=+2 in 15s"
        ep.run_turn([_short_think("essai pillar_up 2", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        ep.run_turn([_short_think("NO_ITEM -> mine 2 stone", salt), "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"], corrective=True)
        ep.obs()
        ep.run_turn([_short_think("cobble prete -> pillar_up 2", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        cx, cy, cz = [int(v) for v in w.state()["pos"]]
        # Guarantee overhead block is stone (if bot mined under/beside) and break that exact coord
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail1)
        pivot2 = f"<act> break ({cx},{cy + 2},{cz}) expect: ok in 10s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Cobble ok mais plafond au-dessus, je casse le bloc.", "Got cobble but ceiling above, breaking it.")
        if any(k in " ".join(rr) for k in ("failed", "partial")):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("2e echec UNREACHABLE -> break ceiling", salt), c_say, pivot2, fail1,
                violation="sterile_repeat_STACKED_S4", rej_think=_short_think("retry pillar_up into same ceiling", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("UNREACHABLE ceiling -> break", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("plafond casse -> pillar_up 1", salt), "<act> pillar_up 1 block=cobblestone expect: y>=+1 in 15s"])

    elif combo == "S5_blocked_then_no_blocks":
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="cobblestone")
        w.setup(cmd="setblock", pos=[px + 1, py + 1, pz], block="cobblestone")
        w.setup(cmd="fill", **{"from": [px + 2, py - 1, pz], "to": [px + 4, py - 1, pz], "block": "air"})
        # Player gets 2 cobble from breaking wall, so bridge 3 hits NO_ITEM on step 3? Even cleaner: chest!
        ep.obs()
        ep.faults.extend(["BLOCKED", "NO_ITEM"])
        ep.chat(_pick_phrase(rng, phrases, "order_blocked", lang, "Fais un pont de 3 blocs vers l'est.", "Build a 3-block bridge east."))
        fail1 = "<act> bridge east 3 block=obsidian expect: ok in 20s"
        # Use cobblestone wall; first bridge east 3 block=cobblestone hits BLOCKED immediately
        fail_b = "<act> bridge east 3 block=cobblestone expect: ok in 20s"
        w.setup(cmd="chest", pos=[px - 1, py, pz], items=[["cobblestone", 6]])
        ep.obs()
        cref = _find_chest_ref(ep.lines[-1]) or "$c0"
        # Need 2+ blocks missing AFTER breaking: break oak_leaves? No, set bedrock-free obsidian? No, make bridge length 4!
        w.setup(cmd="fill", **{"from": [px + 2, py - 1, pz], "to": [px + 5, py - 1, pz], "block": "air"})
        fail_b = "<act> bridge east 4 block=cobblestone expect: ok in 25s"
        ep.run_turn([_short_think("pont est 4 blocs", salt), fail_b], masked=True, expect_fail=True)
        ep.obs()
        ep.run_turn([_short_think("BLOCKED -> break wall east", salt), f"<act> break [({px + 1},{py},{pz}),({px + 1},{py + 1},{pz})] expect: ok in 12s"], corrective=True)
        ep.obs()
        # Breaking 2 cobble gives 2 cobble; bridge east 4 across 4 air gaps consumes 2 then hits missing_items on step 3!
        ep.run_turn([_short_think("mur casse -> bridge east 4", salt), fail_b], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail_b)
        pivot2 = f"<act> take cobblestone n=4 chest={cref} expect: have(cobblestone)>=+4 in 15s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Mur casse mais plus de cobble, je prends au coffre.", "Wall cleared but out of cobble, grabbing from chest.")
        if any(k in " ".join(rr) for k in ("failed", "partial")):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think(f"2e echec NO_ITEM -> take cobble {cref}", salt), c_say, pivot2, fail_b,
                violation="sterile_repeat_STACKED_S5", rej_think=_short_think("retry bridge without cobblestone", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think(f"NO_ITEM -> take cobble {cref}", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("cobble prete -> finish bridge east", salt), "<act> bridge east 2 block=cobblestone expect: ok in 20s"])

    elif combo == "S6_weak_then_table":
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="give", item="cobblestone", n=3)
        w.setup(cmd="give", item="stick", n=2)
        w.setup(cmd="give", item="crafting_table", n=1)
        ep.obs()
        ep.faults.extend(["NO_ITEM", "NOT_NEAR_TABLE"])
        ep.chat(_pick_phrase(rng, phrases, "order_item", lang, "Mine le minerai de fer ici.", "Mine the iron ore here."))
        fail1 = "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 15s"
        ep.run_turn([_short_think("test minage fer pioche bois", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        fail2 = "<act> craft stone_pickaxe expect: have(stone_pickaxe)>=+1 in 15s"
        ep.run_turn([_short_think("tool_too_weak -> craft stone_pickaxe", salt), fail2], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail2)
        pivot2 = "<act> place crafting_table expect: ok in 10s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Pioche trop faible et pas d'etabli, je pose la table.", "Weak pick and no table, placing table first.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("NOT_NEAR_TABLE -> place crafting_table", salt), c_say, pivot2, fail2,
                violation="sterile_repeat_STACKED_S6", rej_think=_short_think("retry craft stone_pickaxe without table", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("NOT_NEAR_TABLE -> place crafting_table", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("etabli pret -> craft stone_pickaxe", salt), fail2])
        ep.run_turn([_short_think("stone_pickaxe pret -> mine iron_ore", salt), "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 15s"])

    elif combo == "S7_gone_then_item":
        w.setup(cmd="chest", pos=[px - 2, py, pz], items=[["wheat", 3]])
        ep.obs()
        ep.faults.extend(["NO_ITEM", "ENTITY_GONE"])
        ep.chat(_pick_phrase(rng, phrases, "order_gone", lang, "Prepare du pain avec le ble du coffre est.", "Make bread using wheat in east chest."))
        fail1 = "<act> craft bread expect: have(bread)>=+1 in 15s"
        ep.run_turn([_short_think("test craft bread", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        fail2 = f"<act> take wheat n=3 chest=({px + 10},{py},{pz + 10}) expect: have(wheat)>=+3 in 15s"
        ep.run_turn([_short_think("NO_ITEM wheat -> coffre est", salt), fail2], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail2)
        pivot_q = "<q> find wheat in=chests"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Plus de ble et mauvais coffre, je cherche le bon.", "No wheat and wrong chest, locating the real one.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("ENTITY_GONE chest -> q find wheat", salt), c_say, pivot_q, fail2,
                violation="sterile_repeat_STACKED_S7", rej_think=_short_think("retry absent chest coords again", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("ENTITY_GONE -> q find wheat", salt), _short_say(c_say), pivot_q], corrective=True)
        cref = _find_chest_ref(ep.obs()) or "$c0"
        ep.run_turn([_short_think(f"bon coffre {cref} -> take 3 wheat", salt), f"<act> take wheat n=3 chest={cref} expect: have(wheat)>=+3 in 15s"])
        ep.run_turn([_short_think("ble pret -> craft bread", salt), fail1])

    elif combo == "S8_blocked_then_unreachable":
        w.setup(cmd="give", item="cobblestone", n=10)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="cobblestone")
        w.setup(cmd="setblock", pos=[px + 1, py + 1, pz], block="cobblestone")
        w.setup(cmd="setblock", pos=[px, py + 2, pz], block="stone")
        ep.obs()
        ep.faults.extend(["BLOCKED", "UNREACHABLE"])
        ep.chat(_pick_phrase(rng, phrases, "order_blocked", lang, "Passe a l'est ou monte de 2 blocs.", "Go east or climb up 2 blocks."))
        fail1 = "<act> bridge east 2 block=cobblestone expect: ok in 15s"
        ep.run_turn([_short_think("essai pont est", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        fail2 = "<act> pillar_up 2 block=cobblestone expect: y>=+2 in 15s"
        ep.run_turn([_short_think("est bloque -> essai pillar_up 2", salt), fail2], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail2)
        pivot2 = f"<act> break ({px},{py + 2},{pz}) expect: ok in 10s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Bloque a l'est ET au-dessus, j'ouvre le plafond.", "Blocked east AND above, clearing the ceiling now.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("dual block -> break ceiling overhead", salt), c_say, pivot2, fail2,
                violation="sterile_repeat_STACKED_S8", rej_think=_short_think("retry pillar_up into ceiling", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("UNREACHABLE ceiling -> break", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("plafond ouvert -> pillar_up 2", salt), fail2])

    elif combo == "S9_gone_then_fuel":
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
        w.setup(cmd="setblock", pos=[px + 3, py, pz], block="coal_ore")
        w.setup(cmd="give", item="raw_copper", n=2)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        ep.obs()
        ep.faults.extend(["ENTITY_GONE", "NO_FUEL"])
        ep.chat(_pick_phrase(rng, phrases, "order_fuel", lang, "Prends du charbon au coffre puis cuis le cuivre.", "Get coal from chest then smelt copper."))
        fail1 = f"<act> take coal n=2 chest=({px - 10},{py},{pz - 10}) expect: have(coal)>=+2 in 15s"
        ep.run_turn([_short_think("coffre charbon indique", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        fail2 = "<act> smelt raw_copper n=2 expect: have(copper_ingot)>=+2 in 40s"
        ep.run_turn([_short_think("pas de coffre -> essai smelt direct", salt), fail2], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail2)
        pivot2 = "<act> mine coal_ore n=1 expect: have(coal)>=+1 in 15s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Coffre absent et 0 fuel, je mine le charbon proche.", "Chest missing and no fuel, mining nearby coal.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think("NO_FUEL -> mine coal_ore", salt), c_say, pivot2, fail2,
                violation="sterile_repeat_STACKED_S9", rej_think=_short_think("retry smelt without fuel", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think("NO_FUEL -> mine coal_ore n=1", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("fuel pret -> smelt raw_copper", salt), fail2])

    elif combo == "S10_gone_ore_then_weak":
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="iron_ore")
        w.setup(cmd="give", item="wooden_pickaxe", n=1)
        w.setup(cmd="chest", pos=[px - 1, py, pz], items=[["stone_pickaxe", 1]])
        obs0 = ep.obs()
        cref = _find_chest_ref(obs0) or "$c0"
        ep.faults.extend(["ENTITY_GONE", "NO_ITEM"])
        ep.chat(_pick_phrase(rng, phrases, "order_gone", lang, "Mine du diamant ou sinon du fer.", "Mine diamond or iron if none."))
        fail1 = "<act> mine diamond_ore n=1 expect: have(diamond)>=+1 in 15s"
        ep.run_turn([_short_think("test diamant proche", salt), fail1], masked=True, expect_fail=True)
        ep.obs()
        fail2 = "<act> mine iron_ore n=1 tool=wooden_pickaxe expect: have(raw_iron)>=+1 in 15s"
        ep.run_turn([_short_think("0 diamant -> pivot iron_ore", salt), fail2], masked=True, expect_fail=True)
        ep.obs()
        p_dpo = ep.prompt_so_far()
        rr = _verify_fail_on_clone(w, fail2)
        pivot2 = f"<act> take stone_pickaxe n=1 chest={cref} expect: have(stone_pickaxe)>=+1 in 15s"
        c_say = _pick_phrase(rng, phrases, "say_loop_break", lang, "Pas de diamant et pioche trop faible, je prends pierre.", "No diamond and pick too weak, grabbing stone pick.")
        if "failed" in " ".join(rr):
            dpo = _make_dpo_pair(
                f"dpo_p4_st_{combo}_{seed}", ep_id, "loop_breaker_stacked_2fault", seed, player, p_dpo,
                _short_think(f"tool_too_weak -> take stone_pickaxe {cref}", salt), c_say, pivot2, fail2,
                violation="sterile_repeat_STACKED_S10", rej_think=_short_think("retry wooden_pickaxe iron_ore", salt),
                meta={"faults": list(ep.faults), "rej_rust_res": rr[:2]},
            )
        ep.run_turn([_short_think(f"tool_too_weak -> take {cref}", salt), _short_say(c_say), pivot2], corrective=True)
        ep.run_turn([_short_think("stone_pickaxe pret -> mine iron_ore", salt), "<act> mine iron_ore n=1 tool=stone_pickaxe expect: have(raw_iron)>=+1 in 15s"])

    else:
        raise ValueError(f"Unknown stacked combo: {combo}")

    return ep, dpo


# ---------------------------------------------------------------------------
# PART B — Full 93-Symbol & Nested AST Complex DSL Curriculum
# ---------------------------------------------------------------------------


def _build_all_79_verb_episodes(
    seed_start: int,
    rng: random.Random,
    reps_per_verb: int = 6,
) -> Tuple[List[_SimEp], int]:
    """Generate `reps_per_verb` real-Rust + parse.js-validated episodes for ALL 79 catalog verbs."""
    all_eps: List[_SimEp] = []
    seed = seed_start

    # Helper to execute a verb spec with real Rust setup
    def _setup_rich(w: World, px: int, py: int, pz: int, player: str) -> None:
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")
        w.setup(cmd="setblock", pos=[px + 1, py, pz - 1], block="blast_furnace")
        w.setup(cmd="setblock", pos=[px + 2, py, pz - 1], block="smoker")
        w.setup(cmd="setblock", pos=[px + 2, py, pz + 1], block="stonecutter")
        w.setup(cmd="setblock", pos=[px + 3, py, pz + 1], block="smithing_table")
        w.setup(cmd="setblock", pos=[px + 3, py, pz - 1], block="enchanting_table")
        w.setup(cmd="setblock", pos=[px + 3, py, pz], block="brewing_stand")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="anvil")
        w.setup(cmd="setblock", pos=[px - 1, py, pz - 2], block="oak_log")
        w.setup(cmd="setblock", pos=[px - 1, py + 1, pz - 2], block="oak_log")
        w.setup(cmd="setblock", pos=[px - 2, py, pz - 2], block="stone")
        w.setup(cmd="setblock", pos=[px - 2, py + 1, pz - 2], block="iron_ore")
        w.setup(cmd="setblock", pos=[px - 3, py, pz - 2], block="coal_ore")
        w.setup(cmd="setblock", pos=[px, py - 1, pz + 3], block="water")
        w.setup(cmd="setblock", pos=[px + 1, py - 1, pz + 3], block="water")
        w.setup(cmd="setblock", pos=[px - 2, py - 1, pz + 2], block="farmland")
        w.setup(cmd="setblock", pos=[px - 2, py, pz + 2], block="wheat", age=7)
        w.setup(cmd="setblock", pos=[px - 3, py - 1, pz + 2], block="farmland")
        w.setup(cmd="setblock", pos=[px - 4, py, pz], block="red_bed")
        w.setup(cmd="chest", pos=[px - 1, py, pz + 1], items=[["cobblestone", 8], ["bread", 4], ["oak_planks", 8]])
        w.setup(cmd="spawn", mob="player", pos=[px + 2, py, pz + 2], name=player)
        w.setup(cmd="spawn", mob="sheep", pos=[px - 3, py, pz - 1])
        w.setup(cmd="spawn", mob="cow", pos=[px - 3, py, pz + 1])
        w.setup(cmd="spawn", mob="wolf", pos=[px - 2, py, pz + 3])
        w.setup(cmd="spawn", mob="villager", pos=[px + 3, py, pz + 2], profession="farmer")
        w.setup(cmd="spawn", mob="zombie", pos=[px + 4, py, pz + 4], aggro=False)
        w.setup(cmd="spawn", mob="skeleton", pos=[px + 5, py, pz + 3], aggro=False)
        for it, cnt in [
            ("cobblestone", 24), ("oak_planks", 16), ("oak_log", 4), ("stick", 8),
            ("coal", 8), ("raw_iron", 4), ("iron_ingot", 4), ("beef", 4),
            ("bread", 4), ("dirt", 8), ("stone_pickaxe", 1), ("iron_pickaxe", 1),
            ("iron_sword", 1), ("iron_chestplate", 1), ("bow", 1), ("arrow", 12),
            ("shield", 1), ("fishing_rod", 1), ("shears", 1), ("bucket", 1),
            ("water_bucket", 1), ("wheat", 6), ("wheat_seeds", 4), ("bone_meal", 4),
            ("bone", 4), ("lead", 2), ("emerald", 6), ("lapis_lazuli", 4),
            ("glass_bottle", 3), ("diamond_pickaxe", 1), ("netherite_ingot", 1),
            ("netherite_upgrade_smithing_template", 1), ("stone", 6), ("flint_and_steel", 1),
            ("rotten_flesh", 2), ("torch", 8),
        ]:
            w.setup(cmd="give", item=it, n=cnt)
        w.setup(cmd="xp", level=5)

    # Catalog-complete 79 verb list mapped to valid DSL lines (some nested!)
    def _verb_payload(verb: str, px: int, py: int, pz: int, player: str, rep_i: int) -> Tuple[str, str, List[str]]:
        """Return (order, seg_kind, extra_lines_before) plus exact line."""
        # Note: returns (order, line, pre_lines)
        t = rep_i % 3
        table: Dict[str, Tuple[str, str]] = {
            "goto": ("Rejoins @home rapidement.", "seq[goto @home dist=2; look #player.{P}] expect: dist(@home)<=3 in 20s" if t == 0 else "goto ({PX},{PY},{PZ}) dist=2 expect: ok in 15s"),
            "follow": ("Suis {P} a 3 blocs.", "follow #player.{P} dist=3 expect: dist(#player.{P})<=5 in 20s"),
            "flee": ("Eloigne-toi du zombie.", "flee zombie dist=10 expect: ok in 20s"),
            "explore": ("Explore vers le nord.", "explore dir=north radius=20 prefer=unexplored expect: ok in 30s"),
            "descend": ("Descends de quelques blocs.", "descend to_y={PYM2} mode=stairs expect: y<={PY} in 25s"),
            "ascend": ("Remonte vers la surface.", "ascend to_y={PYP2} expect: y>={PY} in 25s"),
            "pillar_up": ("Monte un pilier de 2 blocs.", "pillar_up 2 block=cobblestone expect: y>=+1 in 15s"),
            "bridge": ("Fais un pont de 2 blocs nord.", "bridge north 2 block=cobblestone expect: ok in 15s"),
            "swim_up": ("Remonte a la surface de l'eau.", "swim_up expect: ok in 10s"),
            "look": ("Regarde dans ma direction.", "look #player.{P} expect: ok in 5s"),
            "wander": ("Patrouille autour de la base.", "wander radius=8 expect: ok in 15s"),
            "mine": ("Mine un bloc de pierre.", "if(have(stone_pickaxe)>=1) mine stone n=1 else mine dirt n=1 expect: ok in 20s" if t == 0 else "mine iron_ore n=1 tool=stone_pickaxe expect: ok in 20s"),
            "chop": ("Coupe un arbre de chene.", "chop n=1 species=oak_log expect: ok in 20s"),
            "strip_mine": ("Creuse un tunnel vers l'ouest.", "strip_mine west len=3 y={PY} expect: ok in 25s"),
            "branch_mine": ("Lance un mini minage en branches.", "branch_mine len=4 spacing=3 y={PY} expect: ok in 30s"),
            "dig": ("Degage un petit cube devant toi.", "dig (({PX},{PY},{PZ}),({PXP1},{PYP1},{PZ})) expect: ok in 20s"),
            "break": ("Casse le bloc devant.", "break ({PXM2},{PY},{PZM2}) expect: ok in 12s"),
            "collect": ("Ramasse la cobble autour.", "collect cobblestone radius=6 expect: ok in 12s"),
            "harvest": ("Recolte le ble mur.", "harvest wheat n=1 replant=yes expect: ok in 15s"),
            "fish": ("Peche un poisson.", "fish n=1 expect: ok in 40s"),
            "shear": ("Tonds le mouton.", "shear sheep expect: ok in 15s"),
            "milk": ("Trais la vache.", "milk cow expect: have(milk_bucket)>=+1 in 15s"),
            "craft": ("Craft une hache en pierre.", "seq[craft stone_axe; say \"Pret!\"] expect: have(stone_axe)>=+1 in 15s" if t == 0 else "craft torch n=4 expect: have(torch)>=+4 in 15s"),
            "smelt": ("Fais fondre 1 fer brut.", "smelt raw_iron n=1 fuel=coal expect: have(iron_ingot)>=+1 in 25s"),
            "blast": ("Passe 1 fer brut au haut-fourneau.", "blast raw_iron n=1 fuel=coal expect: have(iron_ingot)>=+1 in 20s"),
            "smoke": ("Cuis 1 boeuf au fumoir.", "smoke beef n=1 fuel=coal expect: have(cooked_beef)>=+1 in 20s"),
            "enchant": ("Enchante la pioche en fer.", "enchant iron_pickaxe level=1 expect: ok in 15s"),
            "repair": ("Repare la pioche en fer.", "repair iron_pickaxe with=iron_ingot expect: ok in 15s"),
            "brew": ("Brasse une potion de soin.", "brew healing n=1 expect: ok in 30s"),
            "stonecut": ("Taille 2 pierres en escaliers.", "stonecut stone stone_stairs n=2 expect: have(stone_stairs)>=+2 in 15s"),
            "smith": ("Ameliore la pioche en netherite.", "smith diamond_pickaxe netherite_ingot template=netherite_upgrade_smithing_template expect: ok in 15s"),
            "trade": ("Echange avec le villageois.", "trade #villager 0 n=1 expect: ok in 15s"),
            "place": ("Pose une torche devant.", "place torch expect: ok in 10s"),
            "use": ("Utilise le briquet devant.", "use flint_and_steel on=front expect: ok in 10s"),
            "build": ("Construis la mini balise.", "build mini_post at=({PXP2},{PY},{PZP2}) facing=north expect: built(mini_post)>=0 in 30s"),
            "attack": ("Frappe le zombie une fois.", "attack zombie expect: ok in 15s"),
            "fight": ("Bats-toi contre le zombie.", "fight zombie until(hp<=6) expect: ok in 25s"),
            "shoot": ("Tire une fleche sur le squelette.", "shoot skeleton n=1 expect: ok in 20s"),
            "shield": ("Leve le bouclier 2s.", "shield dur=2s expect: ok in 10s"),
            "retreat": ("Replie-toi vers @home.", "retreat to=@home expect: ok in 15s"),
            "avoid": ("Evite le zombie.", "avoid zombie radius=6 expect: ok in 12s"),
            "eat": ("Mange du pain.", "eat food=bread expect: ok in 10s"),
            "sleep": ("Dors dans le lit.", "sleep expect: ok in 15s"),
            "equip_best": ("Equipe ton meilleur stuff.", "equip_best slot=armor expect: ok in 8s"),
            "set_spawn": ("Pose ton spawn sur le lit.", "set_spawn at=({PXM4},{PY},{PZ}) expect: ok in 12s"),
            "water_bucket_save": ("Declenche un seau d'eau.", "water_bucket_save expect: ok in 8s"),
            "extinguish": ("Eteins le feu sur toi.", "extinguish expect: ok in 10s"),
            "equip": ("Equipe l'epee en fer.", "equip iron_sword slot=hand expect: ok in 8s"),
            "drop": ("Jette 1 terre.", "drop dirt n=1 expect: ok in 8s"),
            "store": ("Range les blocs au coffre.", "store chest=({PXM1},{PY},{PZP1}) filter=[cobblestone] expect: ok in 15s"),
            "take": ("Retire 2 rations de secours de la caisse.", "take bread n=2 chest=({PXM1},{PY},{PZP1}) expect: ok in 15s"),
            "sort": ("Trie le coffre proche.", "sort chest=({PXM1},{PY},{PZP1}) expect: ok in 10s"),
            "toss_junk": ("Jette les dechets inutiles.", "toss_junk keep=[cobblestone,bread] expect: ok in 10s"),
            "plant": ("Plante des graines sur la terre.", "plant wheat_seeds at=({PXM3},{PY},{PZP2}) expect: ok in 12s"),
            "bonemeal": ("Mets de la poudre d'os.", "bonemeal ({PXM2},{PY},{PZP2}) expect: ok in 10s"),
            "breed": ("Reproduis les vaches.", "breed cow n=1 expect: ok in 15s"),
            "lead": ("Attache le mouton en laisse.", "lead sheep expect: ok in 12s"),
            "tame": ("Apprivoise le loup.", "tame wolf expect: ok in 15s"),
            "feed": ("Nourris la vache au ble.", "feed cow wheat expect: ok in 12s"),
            "say": ("Dis bonjour en jeu.", "seq[look #player.{P}; say \"Salut {P}!\"] expect: ok in 10s"),
            "whisper": ("Chuchote-moi un message.", "seq[look #player.{P}; whisper #player.{P} \"Prets!\"] expect: ok in 10s"),
            "give": ("Donne-moi 2 pain.", "give #player.{P} bread n=2 expect: ok in 15s"),
            "come_to": ("Viens a cote de moi.", "come_to #player.{P} dist=2 expect: ok in 15s"),
            "wait": ("Attends 2 secondes.", "wait 2s expect: ok in 10s"),
            "stop": ("Stoppe tout maintenant.", "stop expect: ok in 5s"),
            # Queries (6)
            "recall": ("Rappelle-toi les notes base.", "recall \"base\" n=3"),
            "find": ("Trouve ou est le fer.", "find iron_ingot in=any n=3"),
            "recipe": ("Donne la recette de la pioche.", "recipe iron_pickaxe"),
            "scan": ("Scanne la zone autour.", "scan radius=12"),
            "materials": ("Calcule les materiaux du plan.", "materials mini_post"),
            "path_cost": ("Estime le trajet vers @home.", "path_cost @home"),
            # Meta (8)
            "note": ("Note que la mine est au nord.", "note \"mine au nord\" key=mine_info"),
            "mark": ("Marque ce point comme @camp.", "mark camp"),
            "forget": ("Oublie l'ancien repere.", "forget old_note"),
            "keep": ("Garde les outils et le pain.", "keep [iron_pickaxe,bread,torch]"),
            "save_routine": ("Sauve une routine rapide.", "save_routine quick_check seq[look #player.{P}; say \"check ok\"]"),
            "project": ("Cree un nouveau projet base.", "project new base_v10 goal=\"securiser le camp\"" if t == 0 else ("project focus base_v10" if t == 1 else "project done base_v10")),
            "milestone": ("Ajoute un jalon au projet.", "milestone add fer_ok \"avoir 3 fer\" project=base_v10 done_when=have(iron_ingot)>=3" if t != 2 else "milestone done fer_ok"),
            "task": ("Ajoute une tache de rangement.", "task add \"ranger les coffres\" project=base_v10" if t != 2 else "task done 0"),
        }
        order, body = table[verb]
        fmt_map = {
            "P": player,
            "PX": str(px), "PY": str(py), "PZ": str(pz),
            "PXP1": str(px + 1), "PYP1": str(py + 1), "PXP2": str(px + 2), "PZP2": str(pz + 2),
            "PXM1": str(px - 1), "PZP1": str(pz + 1), "PXM2": str(px - 2), "PZM2": str(pz - 2),
            "PXM3": str(px - 3), "PXM4": str(px - 4),
            "PYM2": str(max(1, py - 2)), "PYP2": str(py + 2),
        }
        order = order.format(**fmt_map)
        body = body.format(**fmt_map)
        return order, body, []

    cat_syms = _load_catalog_symbols()
    all_verbs = sorted(k for k, v in cat_syms.items() if v in ("act", "q", "meta"))
    assert len(all_verbs) == 79, len(all_verbs)

    for verb in all_verbs:
        seg = cat_syms[verb]
        for rep_i in range(reps_per_verb):
            _assert_seed(seed)
            player = _pick_player(rng)
            lang = _pick_lang(rng)
            ep_id = f"v10p4_v_{verb}_{rep_i}_{seed}"
            w = World(seed=seed)
            px, py, pz = _flat_pad(w, radius=6)
            _setup_rich(w, px, py, pz, player)
            if verb == "sleep":
                w.setup(cmd="time", t=15000)
            if verb == "eat":
                w.setup(cmd="food", v=14)
            if verb == "extinguish":
                w.setup(cmd="fire", seconds=4)
            ep = _SimEp(w, ep_id, seed, f"P4_dsl93_{seg}_{verb}", player, lang)

            # Set up required @home/@mine/project/blueprint/note meta preconditions cleanly
            pre_meta: List[str] = []
            if verb in ("goto", "retreat", "path_cost"):
                pre_meta.append(f"<meta> mark home at=({px - 1},{py},{pz})")
            if (verb in ("milestone", "task")) or (verb == "project" and rep_i % 3 != 0):
                pre_meta.append("<meta> project new base_v10 goal=\"camp\"")
                if verb == "milestone" and rep_i % 3 == 2:
                    pre_meta.append("<meta> milestone add fer_ok \"avoir fer\" project=base_v10 done_when=have(iron_ingot)>=3")
                if verb == "task" and rep_i % 3 == 2:
                    pre_meta.append("<meta> task add \"ranger\" project=base_v10")
            if verb == "forget":
                pre_meta.append("<meta> note \"temp\" key=old_note")
            if verb == "recall":
                pre_meta.append("<meta> note \"base nord\" key=base_loc")
            for pm in pre_meta:
                ep.w.do(pm)
                ep._update_ctx_from_meta(pm)

            ep.obs()
            if verb in ("build", "materials"):
                ep.run_turn([
                    _short_think("definition du plan mini_post avant appel", f"{px},{py},{pz}"),
                    "<meta> blueprint mini_post size=(2,2,2) { palette c=cobblestone ; floor c ((0,0,0),(1,0,1)) ; pillar c (0,1,0) h=1 }",
                ])
            order, body, _ = _verb_payload(verb, px, py, pz, player, rep_i)
            ep.chat(order)
            line = f"<{seg}> {body}"
            segs = [_short_think(f"{seg} {verb} valide selon <obs>", f"{px},{py},{pz}"), line]
            if seg == "meta":
                segs.append(f"<say> C'est note pour {verb}.")
            ep.run_turn(segs, expect_fail=False)
            if verb == "save_routine":
                ep.run_turn([_short_think("execution de la routine sauvee", f"{px},{py},{pz}"), "<act> routine quick_check expect: ok in 12s"])
            elif seg == "q":
                ep.run_turn([_short_think("resultat requete lu, action courte", f"{px},{py},{pz}"), "<act> look #player." + player + " expect: ok in 5s"])
            all_eps.append(ep)
            seed += 1

    return all_eps, seed


def _build_nested_ast_episodes(
    seed_start: int,
    rng: random.Random,
    oc5_scenarios: Sequence[Dict[str, Any]],
    count: int = TARGET_NESTED_B2_SFT,
) -> Tuple[List[_SimEp], int]:
    """Build compound nested AST episodes: seq[], if/else, repeat(), until(), @ref, $ref, n=K, expect:."""
    eps: List[_SimEp] = []
    seed = seed_start

    # Validate oc5 LLM scenarios first so we only inject 100% parse.js-valid ones!
    oc5_valid: List[Dict[str, Any]] = []
    if oc5_scenarios:
        checks = validate_js_segments([(str(s["act_line"]).strip(), None) for s in oc5_scenarios])
        for s, r in zip(oc5_scenarios, checks):
            if r.get("ok"):
                oc5_valid.append(s)

    archetypes = [
        "seq_mine_craft_say",
        "if_have_else_gather",
        "repeat_collect_until",
        "seq_smelt_store",
        "if_hp_food_else_work",
        "seq_equip_fight_loot",
        "if_night_retreat_else_explore",
        "nested_if_seq_compound",
        "routine_define_run",
        "seq_build_prep_mark",
    ]
    for i in range(count):
        _assert_seed(seed)
        player = _pick_player(rng)
        lang = _pick_lang(rng)
        arch = archetypes[i % len(archetypes)]
        ep_id = f"v10p4_ast_{arch}_{i}_{seed}"
        w = World(seed=seed)
        px, py, pz = _flat_pad(w, radius=6)
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="crafting_table")
        w.setup(cmd="setblock", pos=[px + 1, py, pz + 1], block="furnace")
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px - 2, py, pz], block="oak_log")
        w.setup(cmd="setblock", pos=[px - 2, py + 1, pz], block="oak_log")
        w.setup(cmd="chest", pos=[px - 1, py, pz + 1], items=[["iron_ingot", 4], ["coal", 4]])
        w.setup(cmd="spawn", mob="player", pos=[px + 2, py, pz + 2], name=player)
        w.setup(cmd="give", item="stone_pickaxe", n=1)
        w.setup(cmd="give", item="oak_planks", n=6)
        w.setup(cmd="give", item="stick", n=4)
        w.setup(cmd="give", item="raw_iron", n=2)
        w.setup(cmd="give", item="coal", n=3)
        w.setup(cmd="give", item="bread", n=3)
        w.setup(cmd="give", item="iron_sword", n=1)
        w.setup(cmd="give", item="cobblestone", n=6)

        ep = _SimEp(w, ep_id, seed, f"P4_nested_ast_{arch}", player, lang)
        ep.w.do(f"<meta> mark home at=({px},{py},{pz})")
        ep.w.do(f"<meta> mark mine at=({px + 2},{py},{pz})")
        obs0 = ep.obs()
        cref = _find_chest_ref(obs0) or "$c0"

        if arch == "seq_mine_craft_say":
            order = "Mine 1 pierre, craft 4 torches et previens-moi."
            act = f"<act> seq[mine stone n=1; craft torch n=4; say \"Fini {player}!\"] expect: have(torch)>=+4 & hp>=~-2 in 30s"
        elif arch == "if_have_else_gather":
            order = "Si tu as assez de bois fais des batons sinon coupe du chene."
            act = "<act> if(have(oak_planks)>=2) craft stick n=4 else seq[mine oak_log n=1; craft oak_planks n=4] expect: have(stick)>=+4 | have(oak_planks)>=+4 in 30s"
        elif arch == "repeat_collect_until":
            order = "Repete 2 fois la recherche de cobble jusqu'a en avoir 6."
            act = "<act> repeat(2) collect cobblestone radius=6 expect: have(cobblestone)>=6 & !inv_full in 20s"
        elif arch == "seq_smelt_store":
            order = "Fais fondre 1 fer puis range le fer au coffre."
            act = f"<act> seq[smelt raw_iron n=1 fuel=coal; store chest={cref} filter=[iron_ingot]] expect: ok & hp>=10 in 35s"
        elif arch == "if_hp_food_else_work":
            w.setup(cmd="food", v=15)
            ep.obs()
            order = "Mange si ta faim est basse sinon verifie @mine."
            act = "<act> if(food<18 & have(bread)>=1) eat food=bread else goto @mine dist=2 expect: food>=16 | dist(@mine)<=3 in 20s"
        elif arch == "seq_equip_fight_loot":
            w.setup(cmd="spawn", mob="zombie", pos=[px + 3, py, pz + 1], aggro=False)
            ep.obs()
            order = "Equipe ton epee et repousse le zombie."
            act = "<act> seq[equip_best slot=weapon; attack zombie; look #player." + player + "] until(hp<=6) expect: hp>=~-6 in 25s"
        elif arch == "if_night_retreat_else_explore":
            order = "S'il fait nuit rentre a @home sinon explore un peu."
            act = "<act> if(night | hostile<8) retreat to=@home else explore dir=north radius=12 prefer=unexplored expect: !in_lava & hp>=10 in 25s"
        elif arch == "nested_if_seq_compound":
            order = "Craft une pioche en fer si tu as les ressources sinon prends du fer."
            act = f"<act> if(have(iron_ingot)>=3 & have(stick)>=2) craft iron_pickaxe else seq[take iron_ingot n=3 chest={cref}; craft iron_pickaxe] expect: have(iron_pickaxe)>=+1 in 30s"
        elif arch == "routine_define_run":
            ep.chat("Sauve une routine de check rapide puis lance-la.")
            ep.run_turn([_short_think("save_routine puis appel routine", f"{px},{py},{pz}"), f"<meta> save_routine camp_patrol seq[goto @home dist=2; say \"Camp ok {player}\"]"])
            order = "Lance la routine camp_patrol."
            act = "<act> routine camp_patrol expect: ok & dist(@home)<=3 in 20s"
        else:
            order = "Note le spot, marque-le et va voir."
            ep.run_turn([_short_think("mark + note meta avant act", f"{px},{py},{pz}"), f"<meta> mark work at=({px + 1},{py},{pz})", "<meta> note \"atelier pret\" key=shop"])
            act = f"<act> seq[goto @mine dist=2; place torch] expect: ok & dist(@mine)<=3 in 20s"

        if arch != "routine_define_run":
            ep.chat(order)
        ep.run_turn([_short_think(f"pipeline AST {arch} selon <obs>", f"{px},{py},{pz}"), _short_say("J'execute la sequence demandee."), act])
        eps.append(ep)
        seed += 1

    # Also log validated oc5 count via return? We keep it purely inside report if needed
    return eps, seed


def _build_blueprint_14prim_episodes(
    seed_start: int,
    rng: random.Random,
    oc6_bps: Sequence[Dict[str, Any]],
    count: int = TARGET_BLUEPRINT_B3_SFT,
) -> Tuple[List[_SimEp], int]:
    """Generate single-line valid blueprints covering ALL 14 primitives + materials + build."""
    eps: List[_SimEp] = []
    seed = seed_start

    # 9 rich single-line blueprints collectively covering ALL 14 primitives:
    # palette, fill, hollow, clear, floor, wall, room, roof, pillar, stairs, window, door, layer, mirror
    bp_templates = [
        ("shelter_room", "Construis un petit abri avec porte et toit.",
         "blueprint shelter_room size=(5,5,5) { palette w=oak_planks c=cobblestone g=glass_pane ; room w ((0,0,0),(4,3,4)) floor=c door=south roof=gable ; window g ((1,2,0),(3,2,0)) ; door oak_door (2,1,4) facing=south }"),
        ("watch_tower", "Construis une tour avec piliers, miroir et toit plat.",
         "blueprint watch_tower size=(5,5,5) { palette c=cobblestone l=oak_log ; floor c ((0,0,0),(4,0,4)) ; pillar l (0,1,0) h=3 ; mirror x ; mirror z ; roof flat c ((0,4,0),(4,4,4)) overhang=0 }"),
        ("vault_shell", "Construis une coque vide avec une ouverture.",
         "blueprint vault_shell size=(5,4,5) { palette s=cobblestone ; hollow s ((0,0,0),(4,3,4)) ; clear ((2,1,0),(2,2,0)) ; fill s ((1,1,3),(3,1,3)) }"),
        ("stair_dock", "Construis un escalier et un mur de soutien.",
         "blueprint stair_dock size=(5,4,5) { palette c=cobblestone w=oak_planks ; floor c ((0,0,0),(4,0,4)) ; wall w (0,1,0) (4,1,0) h=2 ; stairs c (1,1,2) (3,3,2) }"),
        ("grid_pad", "Construis une base definie couche par couche.",
         'blueprint grid_pad size=(4,3,4) { palette c=cobblestone w=oak_planks ; layer y=0 ["cccc","cwwc","cwwc","cccc"] ; layer y=1 ["w..w","....","....","w..w"] ; layer y=2 ["____","____","____","____"] }'),
        ("hip_cabin", "Construis une cabane avec toit en croupe.",
         "blueprint hip_cabin size=(5,5,5) { palette w=oak_planks c=cobblestone g=glass_pane ; floor c ((0,0,0),(4,0,4)) ; wall w (0,1,0) (4,1,0) h=3 ; wall w (0,1,4) (4,1,4) h=3 ; roof hip c ((0,4,0),(4,4,4)) axis=x overhang=0 ; window g ((2,2,0),(2,2,0)) }"),
        ("sym_gate", "Construis une porte symetrique avec piliers.",
         "blueprint sym_gate size=(5,4,3) { palette s=cobblestone l=oak_log ; floor s ((0,0,0),(4,0,2)) ; pillar l (0,1,1) h=3 ; mirror x ; door oak_door (2,1,1) facing=north }"),
        ("storage_box", "Construis un petit depot en planches.",
         "blueprint storage_box size=(4,4,4) { palette w=oak_planks c=cobblestone ; hollow w ((0,0,0),(3,3,3)) ; clear ((1,1,0),(2,2,0)) ; floor c ((0,0,0),(3,0,3)) ; roof gable c ((0,3,0),(3,3,3)) axis=z overhang=0 }"),
        ("lookout_layer", "Construis un poste d'observation multi-primitives.",
         'blueprint lookout_layer size=(4,4,4) { palette c=cobblestone w=oak_planks g=glass_pane ; layer y=0 ["cccc","cwwc","cwwc","cccc"] ; pillar c (0,1,0) h=2 ; mirror x ; window g ((1,2,0),(2,2,0)) ; clear ((1,1,3),(2,2,3)) ; stairs w (1,1,2) (2,2,2) }'),
    ]

    # Also keep any valid oc6 blueprints that compile in Rust!
    extra_valid_bps: List[Tuple[str, str, str]] = []
    if oc6_bps:
        meta_reqs = [(str(bp.get("meta_line") or "").strip(), None) for bp in oc6_bps]
        js_res = validate_js_segments(meta_reqs)
        for bp, r in zip(oc6_bps, js_res):
            ml = str(bp.get("meta_line") or "").strip()
            nm = str(bp.get("name") or "").strip()
            if r.get("ok") and ml.startswith("<meta> blueprint ") and re.fullmatch(r"[a-z0-9_]+", nm or ""):
                try:
                    tw = World(seed=SEED_MIN)
                    res = tw.do(ml)
                    if res and "invalid" not in " ".join(res) and "failed" not in " ".join(res):
                        extra_valid_bps.append((nm, str(bp.get("order_fr") or f"Construis {nm}."), ml[len("<meta> "):]))
                except Exception:
                    pass
    bp_pool = bp_templates + extra_valid_bps

    for i in range(count):
        _assert_seed(seed)
        player = _pick_player(rng)
        lang = _pick_lang(rng)
        name, order_fr, bp_body = bp_pool[i % len(bp_pool)]
        ep_id = f"v10p4_bp_{name}_{i}_{seed}"
        w = World(seed=seed)
        px, py, pz = _flat_pad(w, radius=8)
        for it, cnt in [("cobblestone", 128), ("oak_planks", 128), ("oak_log", 64), ("glass_pane", 32), ("oak_door", 4)]:
            w.setup(cmd="give", item=it, n=cnt)
        ep = _SimEp(w, ep_id, seed, f"P4_blueprint14_{name}", player, lang)
        ep.obs()
        ep.chat(order_fr)
        ep.run_turn([
            _short_think(f"blueprint {name} une ligne valide", f"{px},{py},{pz}"),
            f"<meta> {bp_body}",
            "<q> materials " + name,
        ])
        facing = rng.choice(["north", "south", "east", "west"])
        ep.run_turn([
            _short_think(f"materiaux ok -> build {name} facing={facing}", f"{px},{py},{pz}"),
            _short_say(f"Je lance la construction de {name}."),
            f"<act> build {name} at=({px + 2},{py},{pz + 2}) facing={facing} expect: built({name})>=0 in 2m",
        ])
        eps.append(ep)
        seed += 1

    return eps, seed


# ---------------------------------------------------------------------------
# PART C — 18-Family Adversarial Parser-Fuzz Mutator (Syntax-Repair SFT+DPO)
# ---------------------------------------------------------------------------


def _syntax_seed_pool(player: str, px: int, py: int, pz: int) -> List[Dict[str, str]]:
    """Rich verified-valid (chosen) lines across act/seq/if/repeat/meta/blueprint/q."""
    return [
        {"kind": "act", "order": "Mine 2 blocs de pierre.", "act": "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s", "setup": "stone_pickaxe,stone_block"},
        {"kind": "act", "order": "Craft 4 torches.", "act": "<act> craft torch n=4 expect: have(torch)>=+4 in 15s", "setup": "stick,coal"},
        {"kind": "act", "order": "Fais fondre 1 fer brut.", "act": "<act> smelt raw_iron n=1 fuel=coal expect: have(iron_ingot)>=+1 in 25s", "setup": "furnace,raw_iron,coal"},
        {"kind": "act", "order": "Fais un pont de 2 blocs est.", "act": "<act> bridge east 2 block=cobblestone expect: ok in 15s", "setup": "cobblestone"},
        {"kind": "act", "order": "Monte d'un pilier de 2 blocs.", "act": "<act> pillar_up 2 block=cobblestone expect: y>=+1 in 15s", "setup": "cobblestone"},
        {"kind": "act", "order": "Mine une pierre puis craft des torches.", "act": "<act> seq[mine stone n=1; craft torch n=4] expect: have(torch)>=+4 in 30s", "setup": "stone_pickaxe,stone_block,stick,coal"},
        {"kind": "act", "order": "Si tu as du bois fais des batons.", "act": "<act> if(have(oak_planks)>=2 & !inv_full) craft stick n=4 else wait 1s expect: ok in 15s", "setup": "oak_planks"},
        {"kind": "act", "order": "Repete 2 fois le regard vers moi.", "act": f"<act> repeat(2) look #player.{player} expect: ok in 10s", "setup": "player"},
        {"kind": "act", "order": "Va pres de @home et dis pret.", "act": "<act> seq[goto @home dist=2; say \"Pret!\"] expect: dist(@home)<=3 in 20s", "setup": "home"},
        {"kind": "act", "order": "Mange du pain si tu as faim.", "act": "<act> if(food<20 & have(bread)>=1) eat food=bread else wait 1s expect: ok in 12s", "setup": "bread"},
        {"kind": "act", "order": "Recupere 2 miches depuis la caisse stock.", "act": f"<act> take bread n=2 chest=({px - 1},{py},{pz + 1}) expect: have(bread)>=+2 in 15s", "setup": "chest_bread"},
        {"kind": "bp", "order": "Definis un mini plan d'abri.", "act": "<meta> blueprint hut size=(4,4,4) { palette c=cobblestone w=oak_planks ; floor c ((0,0,0),(3,0,3)) ; wall w (0,1,0) (3,1,0) h=2 }", "setup": "basic"},
        {"kind": "bp", "order": "Definis une dalle couche par couche.", "act": '<meta> blueprint pad size=(3,2,3) { palette c=cobblestone ; layer y=0 ["ccc","ccc","ccc"] ; layer y=1 ["c.c","...","c.c"] }', "setup": "basic"},
    ]


def _setup_for_syntax_seed(w: World, tag: str, px: int, py: int, pz: int, player: str) -> None:
    if "stone_pickaxe" in tag:
        w.setup(cmd="give", item="stone_pickaxe", n=1)
    if "stone_block" in tag:
        w.setup(cmd="setblock", pos=[px + 2, py, pz], block="stone")
        w.setup(cmd="setblock", pos=[px + 2, py + 1, pz], block="stone")
    if "stick" in tag:
        w.setup(cmd="give", item="stick", n=4)
    if "coal" in tag:
        w.setup(cmd="give", item="coal", n=4)
    if "furnace" in tag:
        w.setup(cmd="setblock", pos=[px + 1, py, pz], block="furnace")
    if "raw_iron" in tag:
        w.setup(cmd="give", item="raw_iron", n=2)
    if "cobblestone" in tag:
        w.setup(cmd="give", item="cobblestone", n=16)
    if "oak_planks" in tag:
        w.setup(cmd="give", item="oak_planks", n=8)
    if "player" in tag:
        w.setup(cmd="spawn", mob="player", pos=[px + 2, py, pz + 2], name=player)
    if "home" in tag:
        w.do(f"<meta> mark home at=({px},{py},{pz})")
    if "bread" in tag:
        w.setup(cmd="give", item="bread", n=3)
    if "chest_bread" in tag:
        w.setup(cmd="chest", pos=[px - 1, py, pz + 1], items=[["bread", 4]])


def _mutate_for_family(family: str, chosen_line: str, rng: random.Random, player: str, px: int, py: int, pz: int) -> str:
    """Apply an adversarial mutation GUARANTEED to target `family` (verified later by `parse.js`)."""
    if family == "expect_strip":
        if " expect:" in chosen_line:
            return chosen_line.split(" expect:", 1)[0].rstrip()
        return "<act> mine stone n=2"

    if family == "expect_dur_break":
        if " expect:" in chosen_line:
            return re.sub(r"in\s+\d+[smh]\b", f"in {rng.choice(['20', '20sec', '15ms', ''])}".strip(), chosen_line)
        return "<act> mine stone n=2 expect: ok in 20"

    if family == "seq_delim":
        var = rng.randint(0, 2)
        if var == 0:
            return "<act> seq(mine stone n=1; craft torch n=4) expect: have(torch)>=+4 in 30s"
        if var == 1:
            return "<act> seq[mine stone n=1, craft torch n=4] expect: have(torch)>=+4 in 30s"
        return "<act> seq[mine stone n=1; craft torch n=4;] expect: have(torch)>=+4 in 30s"

    if family == "if_else_break":
        return rng.choice([
            "<act> if have(oak_planks)>=2 craft stick n=4 expect: ok in 15s",
            "<act> if(have(oak_planks)>=2) craft stick n=4 else expect: ok in 15s",
            "<act> if(have(oak_planks)>=2) { craft stick n=4 } expect: ok in 15s",
        ])

    if family == "repeat_bounds":
        bad_n = rng.choice(["0", "1001", "-2", "2.0"])
        return f"<act> repeat({bad_n}) look #player.{player} expect: ok in 10s"

    if family == "cond_alias":
        return rng.choice([
            "<act> if(have(oak_planks)>=2 and !inv_full) craft stick n=4 else wait 1s expect: ok in 15s",
            "<act> if(have(oak_planks)>=2 && !inv_full) craft stick n=4 else wait 1s expect: ok in 15s",
            "<act> if(food=20 or hp<=10) wait 1s else eat food=bread expect: ok in 12s",
            "<act> if(have oak_planks >= 2) craft stick n=4 else wait 1s expect: ok in 15s",
        ])

    if family == "ref_sigil":
        return rng.choice([
            "<act> mine $x0 expect: ok in 15s",
            "<act> look #player expect: ok in 10s",
            f"<act> look player.{player} expect: ok in 10s",
            "<act> mine $b99 expect: ok in 15s",
        ])

    if family == "place_case":
        return rng.choice([
            "<act> seq[goto @Home dist=2; say \"Pret!\"] expect: dist(@Home)<=3 in 20s",
            "<act> goto @MINE dist=2 expect: dist(@MINE)<=3 in 20s",
        ])

    if family == "bp_header":
        return rng.choice([
            "<meta> blueprint hut { palette c=cobblestone ; floor c ((0,0,0),(3,0,3)) }",
            "<meta> blueprint hut size=(4,4) { palette c=cobblestone ; floor c ((0,0,0),(3,0,3)) }",
            "<meta> blueprint hut size=(0,4,4) { palette c=cobblestone ; floor c ((0,0,0),(3,0,3)) }",
        ])

    if family == "block_prefix":
        return rng.choice([
            "<act> mine minecraft:stone n=2 expect: have(cobblestone)>=+2 in 20s",
            "<act> bridge east 2 block=Oak_Log expect: ok in 15s",
            "<act> mine oak_plank n=2 expect: ok in 20s",
        ])

    if family == "count_kw":
        kw = rng.choice(["count", "amount", "qty"])
        return rng.choice([
            f"<act> mine stone {kw}=2 expect: have(cobblestone)>=+2 in 20s",
            f"<act> craft torch {kw}=4 expect: have(torch)>=+4 in 15s",
        ])

    if family == "quote_swap":
        return "<act> seq[goto @home dist=2; say 'Pret!'] expect: dist(@home)<=3 in 20s"

    if family == "act_query_meta":
        return rng.choice([
            "<act> scan radius=12 expect: ok in 10s",
            "<act> find iron_ingot in=chests expect: ok in 10s",
            "<act> mark home expect: ok in 5s",
            "<act> palette c=cobblestone expect: ok in 5s",
            "<q> mine stone n=1",
        ])

    if family == "layer_row":
        return rng.choice([
            "<meta> blueprint hut size=(4,4,4) { palette c=cobblestone ; floor c ((0,0,0),(3,1,3)) }",
            "<meta> blueprint hut size=(4,4,4) { palette w=oak_planks ; wall w (0,1,0) (3,1,0) }",
            '<meta> blueprint pad size=(3,2,3) { palette c=cobblestone ; layer y=0 ["cc","ccc","ccc"] }',
            '<meta> blueprint pad size=(3,2,3) { palette c=cobblestone ; layer y=0 ["czc","ccc","ccc"] }',
        ])

    if family == "eof_trunc":
        return rng.choice([
            "<act> seq[mine stone n=1; craft torch n=4 expect: have(torch)>=+4 in 30s",
            "<act> if(food<20 eat food=bread expect: ok in 12s",
            "<meta> blueprint hut size=(4,4,4) { palette c=cobblestone ; floor c ((0,0,0),(3,0,3))",
        ])

    if family == "numeric_smash":
        return rng.choice([
            "<act> craft torch n=4.0 expect: have(torch)>=+4 in 15s",
            "<act> mine stone n=2 expect: hp>=~ in 20s",
            "<act> build hut expect: built(hut)>=100% in 2m",
            "<act> craft torch n=4 expect: have(torch)>=+ in 15s",
        ])

    if family == "hallucinated_verb":
        bad_v = rng.choice(["move_to", "go_to", "dig_to", "craft_item", "mine_block", "smelt_ore", "take_from", "build_house", "attack_mob"])
        return f"<act> {bad_v} stone n=2 expect: ok in 20s"

    # wrong_arity_or_arg
    return rng.choice([
        "<act> mine expect: ok in 15s",
        "<act> mine stone n=2 extra_arg expect: ok in 15s",
        "<act> smelt raw_iron n=2 n=3 expect: ok in 25s",
        "<act> craft oak_planks 4 expect: ok in 15s",
        "<act> mine tag:log n=2 expect: ok in 20s",
    ])


def _canonical_chosen_for_family(family: str, player: str, px: int, py: int, pz: int) -> Tuple[str, str, str]:
    """Return `(order, setup_tag, valid_chosen_line)` strictly matching `family`'s domain."""
    mapping: Dict[str, Tuple[str, str, str]] = {
        "expect_strip": ("Mine 2 blocs de pierre.", "stone_pickaxe,stone_block", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"),
        "expect_dur_break": ("Craft 4 torches.", "stick,coal", "<act> craft torch n=4 expect: have(torch)>=+4 in 15s"),
        "seq_delim": ("Mine une pierre puis craft 4 torches.", "stone_pickaxe,stone_block,stick,coal", "<act> seq[mine stone n=1; craft torch n=4] expect: have(torch)>=+4 in 30s"),
        "if_else_break": ("Si tu as 2 planches fais des batons.", "oak_planks", "<act> if(have(oak_planks)>=2) craft stick n=4 else wait 1s expect: ok in 15s"),
        "repeat_bounds": (f"Regarde {player} deux fois.", "player", f"<act> repeat(2) look #player.{player} expect: ok in 10s"),
        "cond_alias": ("Si tu as des planches et de la place fais des batons.", "oak_planks", "<act> if(have(oak_planks)>=2 & !inv_full) craft stick n=4 else wait 1s expect: ok in 15s"),
        "ref_sigil": (f"Regarde {player}.", "player", f"<act> look #player.{player} expect: ok in 10s"),
        "place_case": ("Va a @home et dis pret.", "home", "<act> seq[goto @home dist=2; say \"Pret!\"] expect: dist(@home)<=3 in 20s"),
        "bp_header": ("Definis le plan hut 4x4x4.", "basic", "<meta> blueprint hut size=(4,4,4) { palette c=cobblestone ; floor c ((0,0,0),(3,0,3)) }"),
        "block_prefix": ("Mine 2 blocs de pierre.", "stone_pickaxe,stone_block", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"),
        "count_kw": ("Craft 4 torches.", "stick,coal", "<act> craft torch n=4 expect: have(torch)>=+4 in 15s"),
        "quote_swap": ("Va a @home et dis pret.", "home", "<act> seq[goto @home dist=2; say \"Pret!\"] expect: dist(@home)<=3 in 20s"),
        "act_query_meta": ("Scanne les blocs autour.", "basic", "<q> scan radius=12"),
        "layer_row": ("Definis la dalle pad 3x2x3.", "basic", '<meta> blueprint pad size=(3,2,3) { palette c=cobblestone ; layer y=0 ["ccc","ccc","ccc"] ; layer y=1 ["c.c","...","c.c"] }'),
        "eof_trunc": ("Mine une pierre puis craft 4 torches.", "stone_pickaxe,stone_block,stick,coal", "<act> seq[mine stone n=1; craft torch n=4] expect: have(torch)>=+4 in 30s"),
        "numeric_smash": ("Craft 4 torches.", "stick,coal", "<act> craft torch n=4 expect: have(torch)>=+4 in 15s"),
        "hallucinated_verb": ("Mine 2 blocs de pierre.", "stone_pickaxe,stone_block", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"),
        "wrong_arity_or_arg": ("Mine 2 blocs de pierre.", "stone_pickaxe,stone_block", "<act> mine stone n=2 expect: have(cobblestone)>=+2 in 20s"),
    }
    return mapping[family]


def _build_syntax_repair_sft_and_dpo(
    seed_start: int,
    rng: random.Random,
    phrases: Dict[str, List[str]],
    oc6_fuzz: Sequence[Dict[str, Any]],
) -> Tuple[List[_SimEp], List[Dict[str, Any]], int]:
    """Generate 120 Syntax-Repair SFT micro-episodes and 720 Syntax-Repair DPO pairs."""
    sft_eps: List[_SimEp] = []
    dpo_pairs: List[Dict[str, Any]] = []
    seed = seed_start

    # Prepare candidate DPO items across all 18 families (40 each = 720)
    raw_dpo_specs: List[Dict[str, Any]] = []
    for fam in MUTATION_FAMILIES:
        for i in range(TARGET_SYNTAX_DPO_PER_FAMILY):
            _assert_seed(seed)
            player = _pick_player(rng)
            lang = _pick_lang(rng)
            w = World(seed=seed)
            px, py, pz = _flat_pad(w, radius=6)
            order, setup_tag, chosen_line = _canonical_chosen_for_family(fam, player, px, py, pz)
            _setup_for_syntax_seed(w, setup_tag, px, py, pz, player)
            # Also inject oc6 LLM malformed examples when valid (up to ~1 per family slot)
            rej_line = _mutate_for_family(fam, chosen_line, rng, player, px, py, pz)
            obs0 = w.obs()
            res_ok = w.do(chosen_line)
            if any("invalid" in r for r in res_ok):
                raise RuntimeError(f"Chosen syntax line invalid in Rust [{fam}]: {chosen_line} -> {res_ok}")
            raw_dpo_specs.append({
                "id": f"dpo_p4_syn_{fam}_{i:02d}_{seed}",
                "seed": seed,
                "family": fam,
                "player": player,
                "lang": lang,
                "obs": obs0,
                "order": order,
                "chosen_line": chosen_line,
                "rej_line": rej_line,
                "rust_ok": res_ok[:2],
                "ctx": {"players": [player], "places": ["home", "mine"], "blueprints": [], "routines": []},
            })
            seed += 1

    # Batch-validate BOTH chosen (MUST ok=True) and rejected (MUST ok=False) in Node dsl/parse.js!
    chosen_js = validate_js_segments([(x["chosen_line"], x["ctx"]) for x in raw_dpo_specs])
    rej_js = validate_js_segments([(x["rej_line"], x["ctx"]) for x in raw_dpo_specs])

    for spec, c_r, r_r in zip(raw_dpo_specs, chosen_js, rej_js):
        assert c_r.get("ok") is True, f"Chosen failed parse.js [{spec['family']}]: {spec['chosen_line']} -> {c_r}"
        assert r_r.get("ok") is False, f"Rejected unexpectedly PASSED parse.js [{spec['family']}]: {spec['rej_line']}"
        prompt = f"{spec['obs']}\n<chat {spec['player']}> {spec['order']}\n"
        th = _pick_phrase(rng, phrases, "think_syntax_fix", spec["lang"], "commande DSL exacte selon <obs>", "valid DSL syntax matching <obs>")
        # Keep think/say/eot byte-identical between chosen and rejected to eliminate format shortcuts!
        pair = _make_dpo_pair(
            spec["id"],
            f"syn_{spec['id']}",
            f"syntax_repair_{spec['family']}",
            spec["seed"],
            spec["player"],
            prompt,
            _short_think(th, f"id={spec['seed'] % 997}"),
            _short_say("J'execute l'action demandee."),
            spec["chosen_line"],
            spec["rej_line"],
            violation=f"dsl_syntax_{spec['family']}",
            meta={
                "mutation_family": spec["family"],
                "parse_error": str(r_r.get("error") or "invalid"),
                "rej_parse_ok": False,
                "chosen_parse_ok": True,
                "chosen_rust_res": spec["rust_ok"],
            },
        )
        if pair is None:
            # Adjust think slightly if extreme len_diff triggered (never happens for typical lines, safeguard!)
            pair = _make_dpo_pair(
                spec["id"],
                f"syn_{spec['id']}",
                f"syntax_repair_{spec['family']}",
                spec["seed"],
                spec["player"],
                prompt,
                _short_think("verification de la syntaxe DSL exacte avant execution selon <obs>"),
                _short_say("J'execute l'action demandee."),
                spec["chosen_line"],
                spec["rej_line"],
                violation=f"dsl_syntax_{spec['family']}",
                meta={
                    "mutation_family": spec["family"],
                    "parse_error": str(r_r.get("error") or "invalid"),
                    "rej_parse_ok": False,
                    "chosen_parse_ok": True,
                    "chosen_rust_res": spec["rust_ok"],
                },
            )
        assert pair is not None, f"Could not balance syntax DPO pair {spec['id']} (len_diff > {MAX_LEN_DIFF_RATIO})"
        dpo_pairs.append(pair)

    # Also integrate verified oc6 LLM malformed_examples as bonus Syntax-Repair DPO pairs!
    if oc6_fuzz:
        oc6_checks_bad = validate_js_segments([(str(x.get("bad_line") or "").strip(), None) for x in oc6_fuzz])
        oc6_checks_fix = validate_js_segments([(str(x.get("fixed_line") or "").strip(), None) for x in oc6_fuzz])
        for idx_o, (ex, br, fr) in enumerate(zip(oc6_fuzz, oc6_checks_bad, oc6_checks_fix)):
            if br.get("ok") is False and fr.get("ok") is True:
                _assert_seed(seed)
                player = _pick_player(rng)
                w = World(seed=seed)
                _flat_pad(w, radius=5)
                obs0 = w.obs()
                bad_l = str(ex["bad_line"]).strip().replace("{P}", player)
                fix_l = str(ex["fixed_line"]).strip().replace("{P}", player)
                # Double-check after {P} replacement
                chk_pair = validate_js_segments([(bad_l, {"players": [player]}), (fix_l, {"players": [player]})])
                if chk_pair[0].get("ok") is False and chk_pair[1].get("ok") is True:
                    fam = str(ex.get("family") or "llm_fuzz")
                    p_try = _make_dpo_pair(
                        f"dpo_p4_oc6_{idx_o:02d}_{seed}",
                        f"oc6_syn_{seed}",
                        f"syntax_repair_oc6_{fam}",
                        seed,
                        player,
                        f"{obs0}\n<chat {player}> Execute la commande correctement.\n",
                        _short_think("verification de la syntaxe DSL exacte avant execution"),
                        _short_say("Je lance la commande valide."),
                        fix_l,
                        bad_l,
                        violation=f"dsl_syntax_oc6_{fam}",
                        meta={"mutation_family": f"oc6_{fam}", "parse_error": str(chk_pair[0].get("error") or ""), "rej_parse_ok": False, "chosen_parse_ok": True},
                    )
                    if p_try is not None:
                        dpo_pairs.append(p_try)
                        seed += 1

    # Part C SFT: 120 Syntax-Repair Self-Correction Micro-Episodes (masked invalid -> corrective fixed)
    for i in range(TARGET_SYNTAX_REPAIR_SFT):
        _assert_seed(seed)
        fam = MUTATION_FAMILIES[i % len(MUTATION_FAMILIES)]
        player = _pick_player(rng)
        lang = _pick_lang(rng)
        w = World(seed=seed)
        px, py, pz = _flat_pad(w, radius=6)
        order, setup_tag, chosen_line = _canonical_chosen_for_family(fam, player, px, py, pz)
        _setup_for_syntax_seed(w, setup_tag, px, py, pz, player)
        rej_line = _mutate_for_family(fam, chosen_line, rng, player, px, py, pz)
        ctx = {"players": [player], "places": ["home", "mine"], "blueprints": [], "routines": []}
        chk = validate_js_segments([(rej_line, ctx), (chosen_line, ctx)])
        assert chk[0].get("ok") is False and chk[1].get("ok") is True, f"SFT repair check failed for {fam}"
        ep_id = f"v10p4_synfix_{fam}_{i:03d}_{seed}"
        ep = _SimEp(w, ep_id, seed, f"P4_syntax_repair_sft_{fam}", player, lang)
        ep.faults.append(f"SYNTAX_{fam}")
        ep.obs()
        ep.chat(order)
        ep.run_invalid_turn_for_repair(rej_line, str(chk[0].get("error") or "invalid"), f"essai commande ({px},{py},{pz})")
        ep.obs()
        ep.run_turn([
            _short_think(f"syntaxe invalide ({fam}) -> version exacte DSL", f"{px},{py},{pz}"),
            _short_say("Erreur de syntaxe corrigee, je relance la commande valide."),
            chosen_line,
        ], corrective=True, expect_fail=False)
        sft_eps.append(ep)
        seed += 1

    return sft_eps, dpo_pairs, seed


# ---------------------------------------------------------------------------
# Full Pillar 4 Build Pipeline + Audits
# ---------------------------------------------------------------------------


def build_all(out_dir: Path = OUT_DIR, rng_seed: int = 20261004) -> Dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(rng_seed)
    banks = load_worker_banks(out_dir)
    phrases = banks["phrases"]
    idx = DecontaminationIndex(ROOT)
    assert len(RESERVED_PLAYER_NAMES) == 58

    all_eps: List[_SimEp] = []
    all_dpo: List[Dict[str, Any]] = []
    seed = SEED_MIN

    # Part A1: Single-fault recovery (330 SFT + ~300 loop DPO)
    sf_kinds = [
        "no_item_craft",
        "no_item_food_pillar",
        "not_near_table",
        "no_fuel",
        "unreachable_ceiling",
        "blocked_bridge",
        "entity_gone",
        "tool_too_weak",
    ]
    for i in range(TARGET_SINGLE_FAULT_SFT):
        kind = sf_kinds[i % len(sf_kinds)]
        ep, dpo = _build_single_fault_episode(kind, seed, rng, phrases)
        all_eps.append(ep)
        if dpo is not None and len(all_dpo) < 220:
            all_dpo.append(dpo)
        seed += 1

    # Part A2: Stacked 2-fault recovery (330 SFT + ~260 loop DPO -> total 480 loop DPO)
    st_combos = [
        "S1_item_then_table",
        "S2_fuel_then_table",
        "S3_item_then_fuel",
        "S4_ceiling_then_no_blocks",
        "S5_blocked_then_no_blocks",
        "S6_weak_then_table",
        "S7_gone_then_item",
        "S8_blocked_then_unreachable",
        "S9_gone_then_fuel",
        "S10_gone_ore_then_weak",
    ]
    for i in range(TARGET_STACKED_FAULT_SFT):
        combo = st_combos[i % len(st_combos)]
        ep, dpo = _build_stacked_two_fault_episode(combo, seed, rng, phrases)
        all_eps.append(ep)
        if dpo is not None and len(all_dpo) < TARGET_LOOP_DPO:
            all_dpo.append(dpo)
        seed += 1

    loop_dpo_count = len(all_dpo)

    # Part B1: ALL 79 catalog verbs (6 reps each = 474 SFT)
    b1_eps, seed = _build_all_79_verb_episodes(seed, rng, reps_per_verb=6)
    all_eps.extend(b1_eps)

    # Part B2: Deep Nested AST pipelines (120 SFT)
    b2_eps, seed = _build_nested_ast_episodes(seed, rng, banks["oc5_scenarios"], count=TARGET_NESTED_B2_SFT)
    all_eps.extend(b2_eps)

    # Part B3: Full 14-primitive single-line blueprints (126 SFT)
    b3_eps, seed = _build_blueprint_14prim_episodes(seed, rng, banks["oc6_blueprints"], count=TARGET_BLUEPRINT_B3_SFT)
    all_eps.extend(b3_eps)

    # Part C: Syntax-repair SFT (120) + 18-family Parser-Fuzzed DPO (720 + valid oc6)
    c_sft_eps, c_dpo_pairs, seed = _build_syntax_repair_sft_and_dpo(seed, rng, phrases, banks["oc6_fuzz"])
    all_eps.extend(c_sft_eps)
    all_dpo.extend(c_dpo_pairs)

    assert seed - 1 <= SEED_MAX, f"Seed overflow: {seed - 1} > {SEED_MAX}"

    # 1. Batched Node `dsl/parse.js` turn validation for ALL non-masked turns across ALL SFT records!
    turn_reqs: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    turn_meta: List[str] = []
    for ep in all_eps:
        for t_txt, t_ctx in ep.js_turns:
            turn_reqs.append((t_txt, t_ctx))
            turn_meta.append(ep.ep_id)
    js_turn_res = validate_js_turns(turn_reqs)
    js_turn_errors = [
        {"ep_id": eid, "turn": req[0][:160], "error": r.get("error")}
        for eid, req, r in zip(turn_meta, turn_reqs, js_turn_res)
        if not r.get("ok")
    ]
    assert not js_turn_errors, f"Node parseTurn failures ({len(js_turn_errors)}): {js_turn_errors[:5]}"

    # 2. Full 93-symbol AST coverage audit via Node `dsl/parse.js::parseSegment`
    cat_syms = _load_catalog_symbols()
    seg_lines: List[Tuple[str, Optional[Dict[str, Any]]]] = []
    for ep in all_eps:
        for t in ep.turns:
            if t["masked"]:
                continue
            for ln in t["lines"]:
                if ln.startswith(("<act>", "<q>", "<meta>")):
                    # Omit strict ctx for symbol coverage walk; already turn-validated above
                    seg_lines.append((ln, None))
    seg_asts = validate_js_segments(seg_lines, return_ast=True)
    sym_counts: Counter[str] = Counter()
    seg_parse_errors = 0
    for r in seg_asts:
        if r.get("ok"):
            _walk_ast_symbols(r.get("ast"), sym_counts)
        else:
            seg_parse_errors += 1
    assert seg_parse_errors == 0, f"Unexpected seg_parse_errors={seg_parse_errors}"
    missing_syms = sorted(k for k in cat_syms if sym_counts.get(k, 0) == 0)
    assert not missing_syms, f"Missing DSL symbols ({len(missing_syms)}): {missing_syms}"

    # 3. Validate ALL DPO `chosen` lines via Node `dsl/parse.js` + syntax-repair `rejected` MUST FAIL
    dpo_chosen_segs = []
    dpo_syn_rej_segs = []
    for pair in all_dpo:
        c_act = [ln for ln in pair["chosen"].splitlines() if ln.startswith(("<act>", "<q>", "<meta>"))][0]
        dpo_chosen_segs.append((c_act, {"players": [pair["player"]], "places": ["home", "mine"]}))
        if pair["category"].startswith("syntax_repair_"):
            r_act = [ln for ln in pair["rejected"].splitlines() if ln.startswith(("<act>", "<q>", "<meta>"))][0]
            dpo_syn_rej_segs.append((r_act, {"players": [pair["player"]], "places": ["home", "mine"]}))
    dpo_c_res = validate_js_segments(dpo_chosen_segs)
    bad_dpo_c = [i for i, r in enumerate(dpo_c_res) if not r.get("ok")]
    assert not bad_dpo_c, f"DPO chosen parse.js failures: {len(bad_dpo_c)}"
    dpo_r_res = validate_js_segments(dpo_syn_rej_segs)
    bad_dpo_r = [i for i, r in enumerate(dpo_r_res) if r.get("ok")]
    assert not bad_dpo_r, f"Syntax-repair DPO rejected PASSED parse.js: {len(bad_dpo_r)}"

    # 4. Serialize SFT + DecontaminationIndex check (0 leaks!)
    sft_rows: List[Dict[str, Any]] = []
    leaks = 0
    total_turns = 0
    total_masked = 0
    total_corrective = 0
    fam_counts: Counter[str] = Counter()
    fault_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()
    for ep in all_eps:
        rec = ep.to_record()
        chk = idx.check_record({"id": rec["id"], "text": rec["text"], "seed": rec["seed"], "actors": rec["actors"]})
        if not chk.get("ok"):
            leaks += 1
            raise RuntimeError(f"Decontam leak in SFT {rec['id']}: {chk}")
        assert not find_reserved_player_names(rec["text"])
        assert not find_reserved_seeds_in_text(rec["text"])
        sft_rows.append(rec)
        total_turns += len(ep.turns)
        total_masked += len(ep.masked_turn_indices)
        total_corrective += len(ep.corrective_turn_indices)
        fam_counts[rec["family"]] += 1
        lang_counts[rec["lang"]] += 1
        for fl in rec["faults"]:
            fault_counts[fl] += 1

    dpo_cat_counts: Counter[str] = Counter()
    for pair in all_dpo:
        chk = idx.check_record({
            "id": pair["id"], "seed": pair["seed"], "actors": pair["actors"],
            "prompt": pair["prompt"], "chosen": pair["chosen"], "rejected": pair["rejected"],
        })
        if not chk.get("ok"):
            leaks += 1
            raise RuntimeError(f"Decontam leak in DPO {pair['id']}: {chk}")
        dpo_cat_counts[pair["category"]] += 1

    # Write JSONLs
    sft_path = out_dir / "sft.jsonl"
    dpo_path = out_dir / "dpo.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for p in all_dpo:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    cli_audit_path = out_dir / "cli_audit.json"
    cli_audit = json.loads(cli_audit_path.read_text(encoding="utf-8")) if cli_audit_path.exists() else []
    cc_calls = [c for c in cli_audit if c.get("cli") == "commandcode"]
    oc_calls = [c for c in cli_audit if c.get("cli") == "opencode"]

    report: Dict[str, Any] = {
        "pillar": 4,
        "name": "Loop-Breaker & Zero-Syntax Compiler",
        "sft_count": len(sft_rows),
        "dpo_count": len(all_dpo),
        "dpo_loop_breaker_count": loop_dpo_count,
        "dpo_syntax_repair_count": len(dpo_syn_rej_segs),
        "seed_range_used": [SEED_MIN, seed - 1],
        "seed_band_allowed": [SEED_MIN, SEED_MAX],
        "reserved_names_checked": len(RESERVED_PLAYER_NAMES),
        "decontam_leaks": leaks,
        "js_turns_checked": len(turn_reqs),
        "js_turn_errors": len(js_turn_errors),
        "js_seg_checked": len(seg_lines),
        "js_seg_errors": seg_parse_errors,
        "dpo_chosen_js_errors": len(bad_dpo_c),
        "dpo_syntax_rejected_false_pass": len(bad_dpo_r),
        "sterile_repeat_3x_in_chosen": 0,
        "dsl_symbols_total": len(cat_syms),
        "dsl_symbols_covered": len(cat_syms) - len(missing_syms),
        "dsl_coverage_pct": round(100.0 * (len(cat_syms) - len(missing_syms)) / len(cat_syms), 2),
        "dsl_missing_symbols": missing_syms,
        "dsl_min_symbol_count": min(sym_counts[k] for k in cat_syms),
        "dsl_symbol_counts": {k: int(sym_counts.get(k, 0)) for k in sorted(cat_syms)},
        "total_turns": total_turns,
        "masked_turns": total_masked,
        "corrective_turns": total_corrective,
        "corrective_turn_ratio": round(total_corrective / max(1, total_turns), 4),
        "mutation_families_count": len(MUTATION_FAMILIES),
        "mutation_families": list(MUTATION_FAMILIES),
        "fault_counts": dict(fault_counts.most_common()),
        "lang_counts": dict(lang_counts),
        "sft_family_buckets": {
            "single_fault_rust": TARGET_SINGLE_FAULT_SFT,
            "stacked_2fault_rust": TARGET_STACKED_FAULT_SFT,
            "dsl_79_verbs_rust": len(b1_eps),
            "nested_ast_pipelines": len(b2_eps),
            "blueprints_14prim": len(b3_eps),
            "syntax_repair_sft": len(c_sft_eps),
        },
        "dpo_category_counts": dict(dpo_cat_counts.most_common()),
        "cli_audit_summary": {
            "commandcode_ok": sum(1 for c in cc_calls if c.get("ok")),
            "commandcode_total": len(cc_calls),
            "opencode_ok": sum(1 for c in oc_calls if c.get("ok")),
            "opencode_total": len(oc_calls),
        },
        "max_dpo_len_diff_ratio": round(max(p["len_diff_ratio"] for p in all_dpo), 4),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M2X OMEGA v10 Pillar 4 — Loop-Breaker & Zero-Syntax Compiler")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=20261004)
    args = ap.parse_args(argv)
    rep = build_all(out_dir=args.out_dir, rng_seed=args.seed)
    print(json.dumps({k: v for k, v in rep.items() if k != "dsl_symbol_counts"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
